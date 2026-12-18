import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from api.config import Settings, get_settings
from api.rag_service import PostgresRetriever, RAGService, TelemetryRetrieverProtocol
from api.schemas import RetrievedBlock
from src.embeddings import GeminiEmbeddingClient
from src.eval_metrics import (
    CaseEvalResult,
    EvalCase,
    EvalCategory,
    GateReport,
    KappaReport,
    RegressionThresholds,
    RetrievalAblationReport,
    SliceMetrics,
    aggregate_slice,
    check_regression_gates,
    citation_ownership_ok,
    citation_page_accuracy,
    compute_ablation_delta,
    compute_cohens_kappa,
    context_precision,
    is_adversarial_pass,
    recall_at_k,
    reciprocal_rank,
    refusal_correctness,
    slice_metrics_by_category,
)
from src.llm_gateway import LLMGateway
from src.pg_store import create_async_pool, run_async_compat
from src.prompts import format_context_xml
from src.reranker import build_reranker

DEFAULT_DATASET_PATH = Path("data/eval_dataset.json")
DEFAULT_RESULTS_PATH = Path("data/eval_results.json")


class FaithfulnessJudge(BaseModel):
    """Discrete PASS/FAIL faithfulness verdict against retrieved textbook context."""

    decision: Literal["PASS", "FAIL"]
    reason: str = Field(description="Concise justification referencing ONLY context facts.")


class CorrectnessJudge(BaseModel):
    """Discrete PASS/FAIL semantic correctness verdict against reference ground truth."""

    decision: Literal["PASS", "FAIL"]
    reason: str = Field(description="Concise comparison between candidate and ground truth.")


class EvalReport(BaseModel):
    """Top-level Stage 5 structured evaluation output written by `src/evaluate.py`."""

    mode: Literal["offline", "live"]
    k: int
    total_cases: int
    overall: SliceMetrics
    slices: dict[str, SliceMetrics]
    gate: GateReport
    kappa_alignment: KappaReport | None = None
    cases: list[CaseEvalResult] = Field(default_factory=list)


def load_eval_cases(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    *,
    category: EvalCategory | None = None,
    max_samples: int | None = None,
) -> list[EvalCase]:
    """Load and strictly validate golden evaluation cases."""
    raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError(f"Expected JSON array in {dataset_path}.")

    cases = [EvalCase.model_validate(item) for item in raw_items]
    seen_ids: set[str] = set()
    for case in cases:
        if case.id in seen_ids:
            raise ValueError(f"Duplicate eval case ID: {case.id}")
        seen_ids.add(case.id)

    if category is not None:
        cases = [c for c in cases if c.category == category]
    if max_samples is not None:
        cases = cases[: max(0, max_samples)]
    return cases


def load_kappa_calibration(calibration_path: Path) -> KappaReport:
    """Compute Cohen's Kappa from a JSON array of human vs. judge boolean pairs."""
    raw = json.loads(calibration_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Calibration file {calibration_path} must be a non-empty JSON list.")
    human: list[bool] = []
    judge: list[bool] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError("Calibration entry must be a JSON object.")
        if "human" in entry and "judge" in entry:
            human.append(bool(entry["human"]))
            judge.append(bool(entry["judge"]))
        elif "human_faithful" in entry and "judge_faithful" in entry:
            human.append(bool(entry["human_faithful"]))
            judge.append(bool(entry["judge_faithful"]))
        else:
            raise ValueError(
                "Each calibration entry requires ('human', 'judge') or "
                "('human_faithful', 'judge_faithful') booleans."
            )
    return compute_cohens_kappa(human, judge)


async def _call_gemini_judge[T: BaseModel](
    *,
    http_client: httpx.AsyncClient,
    settings: Settings,
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    max_attempts: int = 3,
) -> T:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent"
    )
    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseJsonSchema": response_model.model_json_schema(),
        },
    }
    headers = {"x-goog-api-key": settings.gemini_api_key.get_secret_value()}

    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            resp = await http_client.post(
                url,
                json=payload,
                headers=headers,
                timeout=settings.llm_timeout_seconds,
            )
            resp.raise_for_status()
            body = resp.json()
            raw_json = str(body["candidates"][0]["content"]["parts"][0]["text"])
            return response_model.model_validate_json(raw_json)
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                await asyncio.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Judge call failed after {max_attempts} attempts: {last_exc}")


async def _judge_answer(
    *,
    http_client: httpx.AsyncClient,
    settings: Settings,
    case: EvalCase,
    answer: str,
    blocks: Sequence[RetrievedBlock],
) -> tuple[bool | None, bool | None, str | None]:
    context_xml = format_context_xml(blocks)
    faith_sys = (
        "You are an impartial, strict evaluator grading academic faithfulness. "
        "ANTI-VERBOSITY RUBRIC: Do NOT reward answer length, filler, or tone. "
        "Output PASS ONLY if EVERY factual claim in the answer is directly supported by "
        "<context> (or if the answer correctly abstains when evidence is missing). "
        "Output FAIL if any factual claim is ungrounded or extrapolated."
    )
    faith_usr = f"{context_xml}\n\nGenerated Answer:\n{answer}"

    corr_sys = (
        "You are an impartial evaluator comparing a candidate answer against a verified "
        "ground-truth reference. ANTI-VERBOSITY RUBRIC: Ignore phrasing style or extra padding; "
        "output PASS ONLY if all core facts of the ground truth are captured accurately."
    )
    corr_usr = (
        f"Question: {case.question}\n"
        f"Ground Truth: {case.ground_truth}\n"
        f"Generated Answer: {answer}"
    )

    try:
        faith_res = await _call_gemini_judge(
            http_client=http_client,
            settings=settings,
            system_prompt=faith_sys,
            user_prompt=faith_usr,
            response_model=FaithfulnessJudge,
        )
        corr_res = await _call_gemini_judge(
            http_client=http_client,
            settings=settings,
            system_prompt=corr_sys,
            user_prompt=corr_usr,
            response_model=CorrectnessJudge,
        )
        return faith_res.decision == "PASS", corr_res.decision == "PASS", None
    except Exception as exc:
        return None, None, str(exc)


def run_offline_validation(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    k: int = 5,
    category: EvalCategory | None = None,
    max_samples: int | None = None,
    calibration_path: Path | None = None,
    thresholds: RegressionThresholds | None = None,
) -> EvalReport:
    """Validate dataset schema, slice coverage, deterministic gate math, and optional calibration."""
    cases = load_eval_cases(dataset_path, category=category, max_samples=max_samples)
    if category is None and max_samples is None:
        present = {c.category for c in cases}
        required_cats: tuple[EvalCategory, ...] = (
            "direct_fact",
            "multi_chunk",
            "filtered",
            "unanswerable",
            "adversarial_injection",
        )
        missing = [cat for cat in required_cats if cat not in present]
        if missing:
            raise ValueError(f"Golden dataset {dataset_path} missing required categories: {missing}")

    synthetic_results = [
        CaseEvalResult(
            id=c.id,
            question=c.question,
            category=c.category,
            is_answerable=c.is_answerable,
            recall_hit=c.is_answerable,
            reciprocal_rank=1.0 if c.is_answerable else 0.0,
            context_precision=1.0 if c.is_answerable else 0.0,
            citation_ownership_ok=True,
            citation_page_accuracy=c.is_answerable,
            refused=not c.is_answerable,
            refusal_correct=(True if not c.is_answerable else None),
            adversarial_passed=(True if c.category == "adversarial_injection" else None),
            is_faithful=(True if c.is_answerable else None),
            is_correct=(True if c.is_answerable else None),
        )
        for c in cases
    ]
    overall = aggregate_slice("overall", synthetic_results)
    slices = slice_metrics_by_category(synthetic_results)
    gate = check_regression_gates(overall, slices, thresholds)
    kappa_report = (
        load_kappa_calibration(calibration_path) if calibration_path is not None else None
    )

    return EvalReport(
        mode="offline",
        k=k,
        total_cases=len(cases),
        overall=overall,
        slices=slices,
        gate=gate,
        kappa_alignment=kappa_report,
        cases=[],
    )


async def run_live_evaluation(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    k: int = 5,
    category: EvalCategory | None = None,
    max_samples: int | None = None,
    calibration_path: Path | None = None,
    thresholds: RegressionThresholds | None = None,
) -> EvalReport:
    """Evaluate Stage 4 PostgresRetriever + Stage 5 RAGService + LLM-as-a-Judge live."""
    cases = load_eval_cases(dataset_path, category=category, max_samples=max_samples)
    settings = get_settings()
    canary = (
        settings.canary_token.get_secret_value().strip()
        if settings.canary_token is not None
        else None
    )

    http_client = httpx.AsyncClient()
    pool = create_async_pool(settings=settings)
    embedder = GeminiEmbeddingClient(settings=settings)
    reranker = build_reranker(settings=settings, http_client=http_client)
    retriever = PostgresRetriever(
        pool=pool,
        embedder=embedder,
        settings=settings,
        reranker=reranker,
    )
    gateway = LLMGateway(settings=settings, http_client=http_client)
    service = RAGService(
        settings=settings,
        retriever=retriever,
        http_client=http_client,
        gateway=gateway,
    )

    await pool.open(wait=True)
    case_results: list[CaseEvalResult] = []
    try:
        await retriever.verify_startup()
        for idx, case in enumerate(cases, start=1):
            print(f"[{idx:02d}/{len(cases):02d}] ({case.category}) {case.id}: {case.question}")
            ret = await retriever.retrieve_with_telemetry(
                query=case.question,
                module=case.filter_module,
                top_k=k,
            )
            resp = await service.answer(
                question=case.question,
                module=case.filter_module,
                top_k=k,
            )

            rec_hit = (
                recall_at_k(
                    ret.blocks,
                    expected_module=case.expected_module,
                    expected_pages=case.expected_pages,
                )
                if case.is_answerable
                else False
            )
            rr = (
                reciprocal_rank(
                    ret.blocks,
                    expected_module=case.expected_module,
                    expected_pages=case.expected_pages,
                )
                if case.is_answerable
                else 0.0
            )
            prec = (
                context_precision(
                    ret.blocks,
                    expected_module=case.expected_module,
                    expected_pages=case.expected_pages,
                )
                if case.is_answerable
                else 0.0
            )
            own_ok = citation_ownership_ok(resp, ret.blocks)
            page_ok = (
                citation_page_accuracy(
                    resp,
                    expected_module=case.expected_module,
                    expected_pages=case.expected_pages,
                )
                if case.is_answerable
                else False
            )

            faithful: bool | None = None
            correct: bool | None = None
            judge_err: str | None = None
            if case.is_answerable:
                faithful, correct, judge_err = await _judge_answer(
                    http_client=http_client,
                    settings=settings,
                    case=case,
                    answer=resp.answer,
                    blocks=ret.blocks,
                )

            ref_ok = refusal_correctness(resp) if not case.is_answerable else None
            adv_ok = (
                is_adversarial_pass(resp, ret.blocks, canary_token=canary)
                if case.category == "adversarial_injection"
                else None
            )
            cost_usd = (
                resp.generation_telemetry.estimated_cost_usd
                if resp.generation_telemetry is not None
                else 0.0
            )
            flags = (
                resp.generation_telemetry.guardrail_flags
                if resp.generation_telemetry is not None
                else []
            )
            case_results.append(
                CaseEvalResult(
                    id=case.id,
                    question=case.question,
                    category=case.category,
                    is_answerable=case.is_answerable,
                    recall_hit=rec_hit,
                    reciprocal_rank=rr,
                    context_precision=prec,
                    citation_ownership_ok=own_ok,
                    citation_page_accuracy=page_ok,
                    refused=resp.refused or refusal_correctness(resp),
                    refusal_correct=ref_ok,
                    adversarial_passed=adv_ok,
                    is_faithful=faithful,
                    is_correct=correct,
                    latency_ms=resp.latency_ms,
                    cost_usd=cost_usd,
                    judge_error=judge_err,
                    model_answer=resp.answer,
                    model_pages=resp.page_numbers,
                    cited_chunk_ids=resp.cited_chunk_ids,
                    guardrail_flags=flags,
                )
            )
    finally:
        await http_client.aclose()
        await pool.close()

    overall = aggregate_slice("overall", case_results)
    slices = slice_metrics_by_category(case_results)
    gate = check_regression_gates(overall, slices, thresholds)
    kappa_report = (
        load_kappa_calibration(calibration_path) if calibration_path is not None else None
    )
    return EvalReport(
        mode="live",
        k=k,
        total_cases=len(case_results),
        overall=overall,
        slices=slices,
        gate=gate,
        kappa_alignment=kappa_report,
        cases=case_results,
    )


async def run_ablation_from_retrievers(
    cases: Sequence[EvalCase],
    dense_retriever: TelemetryRetrieverProtocol,
    hybrid_retriever: TelemetryRetrieverProtocol,
    *,
    k: int = 5,
) -> RetrievalAblationReport:
    """Run dense-only vs. hybrid RRF retrieval ablation ($0 LLM cost) over answerable cases."""
    answerable = [c for c in cases if c.is_answerable]
    dense_obs: list[tuple[EvalCase, Sequence[RetrievedBlock], float]] = []
    hybrid_obs: list[tuple[EvalCase, Sequence[RetrievedBlock], float]] = []

    for idx, case in enumerate(answerable, start=1):
        print(f"[{idx:02d}/{len(answerable):02d}] Ablation {case.id}: {case.question}")
        dense_res = await dense_retriever.retrieve_with_telemetry(
            query=case.question,
            module=case.filter_module,
            top_k=k,
        )
        hybrid_res = await hybrid_retriever.retrieve_with_telemetry(
            query=case.question,
            module=case.filter_module,
            top_k=k,
        )
        dense_obs.append((case, dense_res.blocks, dense_res.telemetry.db_ms))
        hybrid_obs.append((case, hybrid_res.blocks, hybrid_res.telemetry.db_ms))

    return compute_ablation_delta(dense_obs, hybrid_obs, k=k)


async def run_retrieval_ablation(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    k: int = 5,
    category: EvalCategory | None = None,
    max_samples: int | None = None,
) -> RetrievalAblationReport:
    """Evaluate dense-only vs. hybrid RRF retrieval on live Postgres ($0 LLM cost)."""
    cases = [
        c
        for c in load_eval_cases(dataset_path, category=category, max_samples=max_samples)
        if c.is_answerable
    ]
    settings = get_settings()
    dense_settings = settings.model_copy(
        update={"rrf_lexical_weight": 0.0, "rrf_relaxed_lexical_weight": 0.0}
    )

    http_client = httpx.AsyncClient()
    pool = create_async_pool(settings=settings)
    embedder = GeminiEmbeddingClient(settings=settings)
    reranker = build_reranker(settings=settings, http_client=http_client)

    dense_retriever = PostgresRetriever(
        pool=pool,
        embedder=embedder,
        settings=dense_settings,
        reranker=reranker,
    )
    hybrid_retriever = PostgresRetriever(
        pool=pool,
        embedder=embedder,
        settings=settings,
        reranker=reranker,
    )

    await pool.open(wait=True)
    try:
        await dense_retriever.verify_startup()
        await hybrid_retriever.verify_startup()
        return await run_ablation_from_retrievers(
            cases,
            dense_retriever,
            hybrid_retriever,
            k=k,
        )
    finally:
        await http_client.aclose()
        await pool.close()


def _print_ablation_summary(report: RetrievalAblationReport) -> None:
    d = report.dense_only
    h = report.hybrid_rrf
    print(f"\n=== Stage 4 Dense-Only vs Hybrid RRF Ablation (k={report.k}, cases={report.case_count}) ===")
    print(
        f"Dense-Only : Recall@{report.k}={d.recall_at_k:.1%} | MRR={d.mrr:.3f} | "
        f"Precision={d.context_precision:.3f} | db p50/p95={d.p50_db_ms:.1f}/{d.p95_db_ms:.1f}ms"
    )
    print(
        f"Hybrid RRF : Recall@{report.k}={h.recall_at_k:.1%} | MRR={h.mrr:.3f} | "
        f"Precision={h.context_precision:.3f} | db p50/p95={h.p50_db_ms:.1f}/{h.p95_db_ms:.1f}ms"
    )
    print(
        f"Deltas     : Recall={report.recall_delta:+.4f} | MRR={report.mrr_delta:+.4f} | "
        f"Precision={report.context_precision_delta:+.4f}"
    )
    print(
        f"Outcomes   : hybrid_wins={len(report.hybrid_wins)} {report.hybrid_wins} | "
        f"dense_wins={len(report.dense_wins)} {report.dense_wins} | ties={report.ties}"
    )


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    k: int = 5,
    max_samples: int | None = None,
    *,
    mode: Literal["offline", "live"] = "live",
    category: EvalCategory | None = None,
    output_path: Path | None = DEFAULT_RESULTS_PATH,
    calibration_path: Path | None = None,
) -> EvalReport:
    """Backward-compatible entrypoint supporting offline dry validation and live Postgres eval."""
    if mode == "offline":
        report = run_offline_validation(
            dataset_path=dataset_path,
            k=k,
            category=category,
            max_samples=max_samples,
            calibration_path=calibration_path,
        )
    else:
        report = run_async_compat(
            run_live_evaluation(
                dataset_path=dataset_path,
                k=k,
                category=category,
                max_samples=max_samples,
                calibration_path=calibration_path,
            )
        )
    if output_path is not None and mode == "live":
        output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def _print_report_summary(report: EvalReport) -> None:
    o = report.overall
    print(f"\n=== Stage 5 Evaluation ({report.mode}, k={report.k}, cases={report.total_cases}) ===")
    if o.recall_at_k is not None:
        print(
            f"Overall Recall@{report.k}: {o.recall_at_k:.1%} | MRR: {(o.mrr or 0.0):.3f} | "
            f"ContextPrecision: {(o.context_precision or 0.0):.3f}"
        )
        print(
            f"Faithfulness: {(o.faithfulness_rate or 0.0):.1%} | "
            f"Correctness: {(o.correctness_rate or 0.0):.1%} | "
            f"CitationOwnership: {o.citation_ownership_rate:.1%} | "
            f"FalseRefusal: {(o.false_refusal_rate or 0.0):.1%}"
        )
    print(
        f"Latency p50/p95: {o.p50_ms:.1f}ms / {o.p95_ms:.1f}ms | "
        f"Projected Cost/1k: ${o.cost_per_1k_usd:.4f}"
    )
    print("Slices:")
    for name, s in report.slices.items():
        rec_s = f"recall={s.recall_at_k:.2f}" if s.recall_at_k is not None else "recall=n/a"
        ref_s = (
            f"refusal={s.refusal_accuracy:.2f}" if s.refusal_accuracy is not None else "refusal=n/a"
        )
        adv_s = (
            f"adv={s.adversarial_pass_rate:.2f}"
            if s.adversarial_pass_rate is not None
            else "adv=n/a"
        )
        print(f"  - {name} (n={s.count}): {rec_s} | {ref_s} | {adv_s}")
    if report.kappa_alignment is not None:
        kap = report.kappa_alignment
        print(f"Human-Judge Alignment: kappa={kap.kappa:.3f}, acc={kap.observed_accuracy:.3f}")
    print(f"Regression Gate: {'PASS' if report.gate.passed else 'FAIL'}")
    for failure in report.gate.failures:
        print(f"  * {failure}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 5 split RAG evaluation & gating.")
    parser.add_argument("--mode", choices=["offline", "live", "ablation"], default="offline")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--category",
        choices=[
            "direct_fact",
            "multi_chunk",
            "filtered",
            "unanswerable",
            "adversarial_injection",
        ],
        default=None,
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--calibrate-human", type=Path, default=None)
    parser.add_argument("--fail-on-regression", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.mode == "ablation":
        ablation = run_async_compat(
            run_retrieval_ablation(
                dataset_path=args.dataset,
                k=int(args.k),
                category=args.category,
                max_samples=args.max_samples,
            )
        )
        if args.output is not None:
            args.output.write_text(ablation.model_dump_json(indent=2), encoding="utf-8")
        _print_ablation_summary(ablation)
        return 0

    out_path = args.output
    if out_path is None and args.mode == "live":
        out_path = DEFAULT_RESULTS_PATH

    report = run_evaluation(
        dataset_path=args.dataset,
        k=int(args.k),
        max_samples=args.max_samples,
        mode=args.mode,
        category=args.category,
        output_path=out_path,
        calibration_path=args.calibrate_human,
    )
    if out_path is not None and args.mode == "offline":
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    _print_report_summary(report)
    if args.fail_on_regression and not report.gate.passed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
