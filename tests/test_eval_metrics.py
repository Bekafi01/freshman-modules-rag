import json
from pathlib import Path

import pytest

from api.schemas import GenerationTelemetry, QueryResponse, RetrievedBlock
from src.eval_metrics import (
    CaseEvalResult,
    RegressionThresholds,
    aggregate_slice,
    check_regression_gates,
    citation_ownership_ok,
    citation_page_accuracy,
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
from src.evaluate import run_offline_validation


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
