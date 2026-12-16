import pytest

from src.retrieval_pre import (
    NoOpQueryEnhancer,
    build_relaxed_or_tsquery,
    detect_explicit_module,
    normalize_module_filter,
    normalize_query,
    validate_block_type_filter,
)


def test_normalize_query_collapses_space_and_unicode_punctuation() -> None:
    raw = "  What\u2014is  Newton\u2019s  \u201csecond\u201d\u2013law \u2212 motion?\n  "
    assert normalize_query(raw) == 'What-is Newton\'s "second"-law - motion?'


def test_normalize_module_filter_aliases() -> None:
    assert normalize_module_filter(None) is None
    assert normalize_module_filter("   ") is None
    assert normalize_module_filter("Emerging Tech") == "emerging_technologies"
    assert normalize_module_filter("emerging-tech") == "emerging_technologies"
    assert normalize_module_filter("Emerging Technologies") == "emerging_technologies"
    assert normalize_module_filter("emtech") == "emerging_technologies"
    assert normalize_module_filter("History of Ethiopia and the Horn") == "history"
    assert normalize_module_filter("Logic and Critical Thinking") == "logic"
    assert normalize_module_filter("General Physics") == "physics"


def test_detect_explicit_module_conservative_unambiguous() -> None:
    assert detect_explicit_module("Explain IoT in emerging technologies") == "emerging_technologies"
    assert detect_explicit_module("From the emerging-tech module explain AR") == "emerging_technologies"
    assert detect_explicit_module("In history module, what was Gadaa?") == "history"
    assert detect_explicit_module("Explain syllogisms in logic module") == "logic"
    assert detect_explicit_module("Derive kinematics in physics module") == "physics"

    # Ambiguous ordinary words must NOT trigger a module filter
    assert detect_explicit_module("What is the history of computing?") is None
    assert detect_explicit_module("Give a logical argument for democracy") is None
    assert detect_explicit_module("Explain Newton's laws of force and motion") is None
    # Conflicting multiple modules must stay unfiltered
    assert detect_explicit_module("Compare physics module and logic module") is None


def test_validate_block_type_filter_and_relaxed_tsquery() -> None:
    assert validate_block_type_filter(None) is None
    assert validate_block_type_filter("  ") is None
    assert validate_block_type_filter(" Table ") == "table"
    assert validate_block_type_filter("math") == "math"

    with pytest.raises(ValueError, match="Unsupported block_type"):
        validate_block_type_filter("diagram")

    assert (
        build_relaxed_or_tsquery("What is Newton's second law of motion?")
        == "newton | s | second | law | motion"
    )
    assert build_relaxed_or_tsquery("what is it") == "what | is | it"
    assert build_relaxed_or_tsquery("???!!!") is None


async def test_noop_query_enhancer() -> None:
    enhancer = NoOpQueryEnhancer()
    assert await enhancer.enhance("normalized query", mode="none") == ["normalized query"]
