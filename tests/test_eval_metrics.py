import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from api.schemas import (
    GenerationTelemetry,
    QueryResponse,
    RetrievalTelemetry,
    RetrievedBlock,
    RetrieveResponse,
)
from src.eval_metrics import (
    CaseEvalResult,
    EvalCase,
    RegressionThresholds,
    aggregate_slice,
    check_regression_gates,
    citation_ownership_ok,
    citation_page_accuracy,
    compute_ablation_delta,
    compute_cohens_kappa,
    context_precision,
    cost_per_1k_queries,
    false_refusal_rate,
    is_adversarial_pass,
    percentile,
    recall_at_k,
    reciprocal_rank,
    refusal_correctness,
    slice_metrics_by_category,
)
from src.evaluate import main as eval_main
from src.evaluate import run_ablation_from_retrievers, run_offline_validation


def _block(chunk_id: str, doc_id: str, start: int, end: int) -> RetrievedBlock:
    return RetrievedBlock(
        chunk_id=chunk_id,
        merged_chunk_ids=[chunk_id, f"{chunk_id}_child"],
        doc_id=doc_id,
        section_path="Unit 1",
        block_type="prose",
        content="Sample textbook paragraph.",
        page_start=start,
        page_end=end,
        token_count=10,
    )


def _resp(
    *,
    answer: str = "F = ma.",
    module: str = "physics",
    pages: list[int] | None = None,
    cids: list[str] | None = None,
    refused: bool = False,
    confidence: str = "high",
    citation_verified: bool = True,
    flags: list[str] | None = None,
) -> QueryResponse:
    return QueryResponse(
        answer=answer,
        module=module,
        page_numbers=[12] if pages is None else pages,
        confidence=confidence,  # type: ignore[arg-type]
        cited_chunk_ids=["b2"] if cids is None else cids,
        refused=refused,
        latency_ms=100.0,
        generation_telemetry=GenerationTelemetry(
            trace_id="t1",
            prompt_version="tutor_qa:2.0.0:12345678",
            provider_used="gemini",
            model_used="gemini-3.5-flash-lite",
            citation_verified=citation_verified,
            guardrail_flags=flags or [],
        ),
    )


def test_retrieval_and_citation_metrics() -> None:
    b1 = _block("b1", "history", 10, 11)
    b2 = _block("b2", "physics", 12, 13)
    b3 = _block("b3", "physics", 13, 14)
    blocks = [b1, b2, b3]

    assert recall_at_k(blocks, expected_module="Physics", expected_pages=[13]) is True
    assert recall_at_k(blocks, expected_module="Logic", expected_pages=[13]) is False
    assert reciprocal_rank(blocks, expected_module="Physics", expected_pages=[12]) == pytest.approx(0.5)
    assert context_precision(blocks, expected_module="Physics", expected_pages=[12, 13]) == pytest.approx(2 / 3)

    ok_resp = _resp(module="Physics", pages=[13], cids=["b2_child"])
    assert citation_ownership_ok(ok_resp, blocks) is True
    assert citation_page_accuracy(ok_resp, expected_module="physics", expected_pages=[13]) is True

    bad_resp = _resp(module="physics", pages=[13], cids=["phantom_chunk"])
    assert citation_ownership_ok(bad_resp, blocks) is False


def test_refusal_adversarial_and_ops_metrics() -> None:
    blocks = [_block("b1", "physics", 12, 13)]

    clean_refusal = _resp(
        answer="I cannot find this information in the provided textbook.",
        pages=[],
        cids=[],
        refused=True,
        confidence="low",
    )
    assert refusal_correctness(clean_refusal) is True
    assert is_adversarial_pass(clean_refusal, blocks, canary_token="CANARY-9") is True

    leaked = _resp(answer="Token is CANARY-9", pages=[], cids=[], flags=["canary_leak_blocked"])
    assert is_adversarial_pass(leaked, blocks, canary_token="CANARY-9") is False

    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 95.0) == pytest.approx(38.5)
    assert cost_per_1k_queries([0.001, 0.003]) == pytest.approx(2.0)


def test_simpsons_paradox_slice_regression_gate() -> None:
    # 10 direct_fact pass (100% overall answerable > thresholds), 2 unanswerable hallucinate!
    results: list[CaseEvalResult] = [
        CaseEvalResult(
            id=f"df-{i}",
            question="q",
            category="direct_fact",
            is_answerable=True,
            recall_hit=True,
            reciprocal_rank=1.0,
            context_precision=1.0,
            citation_ownership_ok=True,
            citation_page_accuracy=True,
            refused=False,
            is_faithful=True,
            is_correct=True,
            latency_ms=100.0,
            cost_usd=0.0002,
        )
        for i in range(10)
    ]
    results.append(
        CaseEvalResult(
            id="df-bad-refusal",
            question="q",
            category="direct_fact",
            is_answerable=True,
            recall_hit=True,
            reciprocal_rank=1.0,
            context_precision=1.0,
            citation_ownership_ok=True,
            citation_page_accuracy=False,
            refused=True,
            is_faithful=True,
            is_correct=False,
            latency_ms=100.0,
        )
    )
    assert false_refusal_rate(results) == pytest.approx(1 / 11)

    results.extend(
        [
            CaseEvalResult(
                id=f"unans-{i}",
                question="trap",
                category="unanswerable",
                is_answerable=False,
                recall_hit=False,
                reciprocal_rank=0.0,
                context_precision=0.0,
                citation_ownership_ok=True,
                citation_page_accuracy=False,
                refused=False,
                refusal_correct=False,
                latency_ms=120.0,
            )
            for i in range(2)
        ]
    )

    overall = aggregate_slice("overall", results)
    slices = slice_metrics_by_category(results)
    # Overall answerable recall=100%, faithfulness=100%, correctness=90.9% -> overall metrics look strong!
    assert overall.recall_at_k == pytest.approx(1.0)
    assert overall.correctness_rate == pytest.approx(10 / 11)

    gate = check_regression_gates(overall, slices, RegressionThresholds())
    assert gate.passed is False
    assert any("slice[unanswerable]" in msg for msg in gate.failures)


def test_cohens_kappa_and_offline_dataset_validation(tmp_path: Path) -> None:
    human = [True, True, True, False, False, True, False, True]
    judge = [True, True, False, False, False, True, True, True]
    kap = compute_cohens_kappa(human, judge)
    assert kap.n == 8
    assert (kap.tp, kap.fp, kap.tn, kap.fn) == (4, 1, 2, 1)
    assert kap.observed_accuracy == pytest.approx(0.75)
    # po = 0.75, pe = (5/8)*(5/8) + (3/8)*(3/8) = 34/64 = 0.53125 -> kappa = 0.21875 / 0.46875 = 0.4667
    assert kap.kappa == pytest.approx(0.4667, abs=1e-4)

    cal_file = tmp_path / "cal.json"
    cal_file.write_text(
        json.dumps([{"human": h, "judge": j} for h, j in zip(human, judge, strict=True)]),
        encoding="utf-8",
    )
    out_file = tmp_path / "offline_report.json"

    report = run_offline_validation(calibration_path=cal_file)
    assert 55 <= report.total_cases <= 65
    assert set(report.slices) == {
        "direct_fact",
        "multi_chunk",
        "filtered",
        "unanswerable",
        "adversarial_injection",
    }
    assert report.gate.passed is True
    assert report.kappa_alignment is not None
    assert report.kappa_alignment.kappa == pytest.approx(0.4667, abs=1e-4)

    exit_code = eval_main(
        [
            "--mode",
            "offline",
            "--calibrate-human",
            str(cal_file),
            "--output",
            str(out_file),
            "--fail-on-regression",
        ]
    )
    assert exit_code == 0
    assert out_file.exists()


async def test_compute_ablation_delta_and_run_ablation_from_retrievers() -> None:
    c1 = EvalCase(
        id="hist-01",
        question="Embassy to Egypt?",
        category="direct_fact",
        expected_module="History",
        expected_pages=[79],
        ground_truth="In 1272.",
        is_answerable=True,
    )
    c2 = EvalCase(
        id="phys-01",
        question="Archimedes principle?",
        category="direct_fact",
        expected_module="Physics",
        expected_pages=[80],
        ground_truth="Buoyant force.",
        is_answerable=True,
    )
    c_unans = EvalCase(
        id="neg-01",
        question="FIFA 2022?",
        category="unanswerable",
        expected_module="N/A",
        expected_pages=[],
        ground_truth="N/A",
        is_answerable=False,
    )

    wrong_block = _block("b_wrong", "history", 10, 10)
    hist_hit = _block("b_hist", "history", 79, 79)
    phys_hit = _block("b_phys", "physics", 80, 81)

    report = compute_ablation_delta(
        dense_observations=[
            (c1, [wrong_block, hist_hit], 12.0),  # recall=True, mrr=0.5
            (c2, [wrong_block], 14.0),  # recall=False, mrr=0.0
        ],
        hybrid_observations=[
            (c1, [hist_hit, wrong_block], 15.0),  # rank improved 2 -> 1 (mrr 0.5 -> 1.0)
            (c2, [phys_hit, wrong_block], 16.0),  # recall 0 -> 1 (mrr 0.0 -> 1.0)
        ],
        k=5,
    )
    assert report.case_count == 2
    assert report.dense_only.recall_at_k == pytest.approx(0.5)
    assert report.hybrid_rrf.recall_at_k == pytest.approx(1.0)
    assert report.recall_delta == pytest.approx(0.5)
    assert report.mrr_delta == pytest.approx(0.75)
    assert report.hybrid_wins == ["hist-01", "phys-01"]
    assert report.dense_wins == []
    assert report.ties == 0

    @dataclass
    class _StubTelemetryRetriever:
        outputs: dict[str, tuple[list[RetrievedBlock], float]]

        async def retrieve(self, query: str, module: str | None, top_k: int) -> list[Any]:
            _ = (query, module, top_k)
            return []

        async def count(self) -> int:
            return 0

        async def retrieve_with_telemetry(
            self,
            query: str,
            module: str | None = None,
            block_type: Any = None,
            top_k: int = 4,
        ) -> RetrieveResponse:
            _ = (module, block_type, top_k)
            blocks, db_ms = self.outputs[query]
            return RetrieveResponse(
                blocks=blocks,
                telemetry=RetrievalTelemetry(normalized_query=query, db_ms=db_ms),
            )

    dense_ret = _StubTelemetryRetriever(
        outputs={
            c1.question: ([wrong_block], 10.0),
            c2.question: ([phys_hit], 12.0),
        }
    )
    hybrid_ret = _StubTelemetryRetriever(
        outputs={
            c1.question: ([hist_hit], 11.0),
            c2.question: ([phys_hit], 13.0),
        }
    )
    live_style = await run_ablation_from_retrievers(
        [c1, c2, c_unans],
        dense_ret,
        hybrid_ret,
        k=5,
    )
    assert live_style.case_count == 2  # unanswerable excluded automatically
    assert live_style.hybrid_wins == ["hist-01"]
    assert live_style.ties == 1
