import argparse
from collections.abc import Sequence

import httpx

from api.config import get_settings
from api.rag_service import PostgresRetriever
from api.schemas import RetrieveResponse
from src.embeddings import GeminiEmbeddingClient
from src.pg_store import create_async_pool, run_async_compat
from src.reranker import build_reranker
from src.retrieval_pre import validate_block_type_filter
from src.schemas import BlockType


def format_cli_report(response: RetrieveResponse, *, raw: bool = False) -> str:
    """Format Stage 4 retrieval telemetry and assembled blocks for CLI inspection."""
    tel = response.telemetry
    lines = [
        "=== Stage 4 Hybrid Retrieval Telemetry ===",
        f"Query: {tel.normalized_query}",
        (
            f"Filters: module={tel.effective_module or 'ALL'} "
            f"(auto={tel.auto_detected_module or 'none'}), "
            f"block_type={tel.block_type or 'ALL'}"
        ),
        (
            f"Mode: {tel.retrieval_mode} | low_confidence={tel.low_confidence} "
            f"| degraded={tel.degraded} ({tel.degraded_reason or 'none'})"
        ),
        (
            f"Candidates: total={tel.candidate_count} | dense={tel.dense_hits} "
            f"| strict_lex={tel.strict_lexical_hits} "
            f"| relaxed_lex={tel.relaxed_lexical_hits} (used={tel.relaxed_lexical_used})"
        ),
        (
            f"Rerank: applied={tel.rerank_applied} "
            f"(skipped={tel.rerank_skipped_reason or 'none'}) "
            f"| blocks={tel.expanded_blocks_count} | tokens={tel.total_context_tokens}"
        ),
        (
            f"Timings (ms): embed={tel.embed_ms:.2f}, db={tel.db_ms:.2f}, "
            f"rerank={tel.rerank_ms:.2f}, expand={tel.expand_ms:.2f}, total={tel.total_ms:.2f}"
        ),
        "",
    ]

    if not response.blocks:
        lines.append("No matching blocks found.")
        return "\n".join(lines)

    for rank, block in enumerate(response.blocks, start=1):
        page_label = (
            f"Page {block.page_start}"
            if block.page_end == block.page_start
            else f"Pages {block.page_start}-{block.page_end}"
        )
        section = block.section_path or "Unsectioned"
        scores = (
            f"dense={block.dense_score:.4f}" if block.dense_score is not None else "dense=none"
        )
        lex_str = (
            f"lexical={block.lexical_score:.4f}"
            if block.lexical_score is not None
            else "lexical=none"
        )
        rrf_str = f"rrf={block.rrf_score:.4f}" if block.rrf_score is not None else "rrf=none"
        rerank_str = (
            f"rerank={block.rerank_score:.4f}"
            if block.rerank_score is not None
            else "rerank=none"
        )
        body = block.content if raw else (
            block.content[:300] + ("..." if len(block.content) > 300 else "")
        )
        lines.extend(
            [
                f"--- Block {rank}: {block.doc_id} | {section} | {page_label} ---",
                (
                    f"chunk_id={block.chunk_id} (merged={len(block.merged_chunk_ids)}) "
                    f"| block_type={block.block_type} | expanded={block.is_expanded}"
                ),
                f"Scores: {scores} | {lex_str} | {rrf_str} | {rerank_str}",
                body,
                "",
            ]
        )

    return "\n".join(lines)


async def run_retrieve(
    *,
    query: str,
    module: str | None = None,
    block_type: BlockType | None = None,
    top_k: int = 4,
) -> RetrieveResponse:
    """Execute Stage 4 hybrid retrieval against Neon Postgres."""
    settings = get_settings()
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

    await pool.open(wait=True)
    try:
        await retriever.verify_startup()
        return await retriever.retrieve_with_telemetry(
            query=query,
            module=module,
            block_type=block_type,
            top_k=top_k,
        )
    finally:
        await http_client.aclose()
        await pool.close()


def main(argv: Sequence[str] | None = None) -> RetrieveResponse:
    parser = argparse.ArgumentParser(
        description="Inspect Stage 4 Neon Postgres hybrid retrieval + RRF + neighbor merging."
    )
    parser.add_argument(
        "--query",
        default="When did Yekuno-Amlak send embassy to Egypt?",
        help="Question or search query to execute.",
    )
    parser.add_argument(
        "--module",
        default=None,
        help="Optional module filter (e.g. history, physics, logic, emerging_technologies).",
    )
    parser.add_argument(
        "--block-type",
        default=None,
        dest="block_type",
        help="Optional block type filter (prose, table, math, code, list, mixed).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        dest="top_k",
        help="Maximum primary chunks to retrieve before neighbor expansion (1-8).",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Print full untruncated block content.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    validated_block = validate_block_type_filter(args.block_type)

    response = run_async_compat(
        run_retrieve(
            query=str(args.query),
            module=args.module,
            block_type=validated_block,
            top_k=int(args.top_k),
        )
    )
    print(format_cli_report(response, raw=bool(args.raw)))
    return response


if __name__ == "__main__":
    main()
