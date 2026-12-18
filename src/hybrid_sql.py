from collections.abc import Sequence
from typing import Any

from langchain_core.documents import Document
from pgvector import Vector

from src.schemas import BlockType

SELECT_CHUNK_COLUMNS = """
SELECT
    chunk_id,
    doc_id,
    chunk_index,
    prev_chunk_id,
    next_chunk_id,
    search_text,
    content,
    section_path,
    block_type,
    page_start,
    page_end,
    printed_page_start,
    printed_page_end
FROM chunks
"""


def row_to_document(
    row: Sequence[Any],
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> Document:
    """Convert a Postgres `chunks` row (first 13 standard columns) to a LangChain Document."""
    (
        chunk_id,
        doc_id,
        chunk_index,
        prev_chunk_id,
        next_chunk_id,
        search_text,
        content,
        section_path,
        block_type,
        page_start,
        page_end,
        printed_page_start,
        printed_page_end,
    ) = row[:13]

    if isinstance(section_path, (list, tuple)):
        section_str = " > ".join(str(part) for part in section_path if str(part).strip())
    else:
        section_str = str(section_path or "").strip()

    page_start_int = int(page_start)
    page_end_int = int(page_end)
    metadata: dict[str, Any] = {
        "chunk_id": str(chunk_id),
        "doc_id": str(doc_id),
        "module": str(doc_id),
        "chunk_index": int(chunk_index),
        "prev_chunk_id": str(prev_chunk_id) if prev_chunk_id is not None else None,
        "next_chunk_id": str(next_chunk_id) if next_chunk_id is not None else None,
        "section_path": section_str,
        "block_type": str(block_type),
        "page_start": page_start_int,
        "page_end": page_end_int,
        "page_number": page_start_int,
        "printed_page_start": (
            str(printed_page_start) if printed_page_start is not None else None
        ),
        "printed_page_end": (
            str(printed_page_end) if printed_page_end is not None else None
        ),
        "display_content": str(content),
        "is_expanded": False,
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return Document(page_content=str(search_text), metadata=metadata, id=str(chunk_id))


def build_search_sql_and_params(
    *,
    normalized_query: str,
    relaxed_tsquery: str | None,
    query_vector: Vector | None,
    effective_module: str | None,
    block_type: BlockType | None,
    candidate_k: int,
    rrf_k: int,
    rrf_dense_weight: float,
    rrf_lexical_weight: float,
    rrf_relaxed_lexical_weight: float,
    min_strict_lexical_hits: int,
    allowed_roles: Sequence[str] | None = None,
) -> tuple[str, tuple[Any, ...]]:
    """Build a single-round-trip hybrid (or lexical-only fallback) RRF CTE SQL query."""
    base_filters: list[str] = []
    base_params: list[Any] = []
    if effective_module is not None:
        base_filters.append("doc_id = %s")
        base_params.append(effective_module)
    if block_type is not None:
        base_filters.append("block_type = %s")
        base_params.append(block_type)
    if allowed_roles is not None:
        base_filters.append("allowed_roles && %s::text[]")
        base_params.append(list(allowed_roles))

    filter_where = f"WHERE {' AND '.join(base_filters)}" if base_filters else ""
    strict_clause = "search_tsv @@ websearch_to_tsquery('english', %s)"
    strict_where = f"WHERE {' AND '.join([*base_filters, strict_clause])}"

    params: list[Any] = []
    if query_vector is not None:
        dense_cte = f"""
        dense_raw AS (
            SELECT
                chunk_id,
                1.0 - (embedding <=> %s) AS dense_score
            FROM chunks
            {filter_where}
            ORDER BY embedding <=> %s ASC
            LIMIT %s
        ),
        dense AS (
            SELECT
                chunk_id,
                dense_score,
                ROW_NUMBER() OVER (ORDER BY dense_score DESC)::int AS dense_rank
            FROM dense_raw
        )"""
        params.extend([query_vector, *base_params, query_vector, candidate_k])
    else:
        dense_cte = """
        dense AS (
            SELECT
                NULL::text AS chunk_id,
                NULL::float8 AS dense_score,
                NULL::int AS dense_rank
            WHERE FALSE
        )"""

    strict_cte = f"""
        lexical_strict_raw AS (
            SELECT
                chunk_id,
                ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s), 32) AS lexical_score
            FROM chunks
            {strict_where}
            ORDER BY lexical_score DESC
            LIMIT %s
        ),
        lexical_strict AS (
            SELECT
                chunk_id,
                lexical_score,
                ROW_NUMBER() OVER (ORDER BY lexical_score DESC)::int AS lexical_rank
            FROM lexical_strict_raw
        ),
        strict_count AS (
            SELECT COUNT(*)::int AS cnt FROM lexical_strict
        )"""
    params.extend([normalized_query, *base_params, normalized_query, candidate_k])

    if relaxed_tsquery is not None:
        relaxed_clause = "search_tsv @@ to_tsquery('english', %s)"
        relaxed_where = f"WHERE {' AND '.join([*base_filters, relaxed_clause])}"
        relaxed_cte = f"""
        lexical_relaxed_raw AS (
            SELECT
                chunk_id,
                ts_rank_cd(search_tsv, to_tsquery('english', %s), 32) AS relaxed_score
            FROM chunks
            {relaxed_where}
              AND (SELECT cnt FROM strict_count) < %s
            ORDER BY relaxed_score DESC
            LIMIT %s
        ),
        lexical_relaxed AS (
            SELECT
                chunk_id,
                relaxed_score,
                ROW_NUMBER() OVER (ORDER BY relaxed_score DESC)::int AS relaxed_rank
            FROM lexical_relaxed_raw
        )"""
        params.extend(
            [
                relaxed_tsquery,
                *base_params,
                relaxed_tsquery,
                min_strict_lexical_hits,
                candidate_k,
            ]
        )
    else:
        relaxed_cte = """
        lexical_relaxed AS (
            SELECT
                NULL::text AS chunk_id,
                NULL::float8 AS relaxed_score,
                NULL::int AS relaxed_rank
            WHERE FALSE
        )"""

    fused_sql = f"""
        WITH
        {dense_cte},
        {strict_cte},
        {relaxed_cte},
        fused AS (
            SELECT
                COALESCE(d.chunk_id, ls.chunk_id, lr.chunk_id) AS chunk_id,
                d.dense_score,
                d.dense_rank,
                COALESCE(ls.lexical_score, lr.relaxed_score) AS lexical_score,
                ls.lexical_rank AS strict_lexical_rank,
                lr.relaxed_rank AS relaxed_lexical_rank,
                (SELECT cnt FROM strict_count) AS strict_lexical_hits,
                (
                    COALESCE(%s / (%s + d.dense_rank), 0.0)
                    + COALESCE(%s / (%s + ls.lexical_rank), %s / (%s + lr.relaxed_rank), 0.0)
                ) AS rrf_score
            FROM dense d
            FULL OUTER JOIN lexical_strict ls USING (chunk_id)
            FULL OUTER JOIN lexical_relaxed lr USING (chunk_id)
        )
        SELECT
            c.chunk_id,
            c.doc_id,
            c.chunk_index,
            c.prev_chunk_id,
            c.next_chunk_id,
            c.search_text,
            c.content,
            c.section_path,
            c.block_type,
            c.page_start,
            c.page_end,
            c.printed_page_start,
            c.printed_page_end,
            f.dense_score,
            f.dense_rank,
            f.lexical_score,
            f.strict_lexical_rank,
            f.relaxed_lexical_rank,
            f.strict_lexical_hits,
            f.rrf_score
        FROM fused f
        JOIN chunks c ON c.chunk_id = f.chunk_id
        ORDER BY f.rrf_score DESC, f.dense_score DESC NULLS LAST
        LIMIT %s
    """
    params.extend(
        [
            rrf_dense_weight if query_vector is not None else 0.0,
            rrf_k,
            rrf_lexical_weight,
            rrf_k,
            rrf_relaxed_lexical_weight,
            rrf_k,
            candidate_k,
        ]
    )
    return fused_sql, tuple(params)
