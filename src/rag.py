import logging
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any, cast

import psycopg
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableConfig, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from pgvector import Vector
from pgvector.psycopg import register_vector
from pydantic import BaseModel, Field

from api.config import Settings, get_settings, resolve_database_url, resolve_gemini_api_key
from src.embeddings import EmbeddingClient, GeminiEmbeddingClient
from src.hybrid_sql import SELECT_CHUNK_COLUMNS, build_search_sql_and_params, row_to_document
from src.rag_context import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    ChunkLookupStore,
    expand_neighbor_chunks,
    format_context_docs,
    prune_near_duplicates,
)
from src.retrieval_pre import (
    build_relaxed_or_tsquery,
    detect_explicit_module,
    normalize_module_filter,
    normalize_query,
    validate_block_type_filter,
)
from src.schemas import BlockType

logger = logging.getLogger(__name__)


def _extract_filter_values(
    raw_filter: dict[str, Any] | None,
) -> tuple[str | None, BlockType | None]:
    if not raw_filter:
        return None, None
    raw_module = raw_filter.get("module")
    if isinstance(raw_module, dict):
        candidates = raw_module.get("$in")
        if isinstance(candidates, (list, tuple)) and candidates:
            raw_module = candidates[0]
        else:
            raw_module = None
    module_filter = (
        normalize_module_filter(str(raw_module)) if isinstance(raw_module, str) else None
    )
    raw_block = raw_filter.get("block_type")
    block_filter = (
        validate_block_type_filter(str(raw_block)) if isinstance(raw_block, str) else None
    )
    return module_filter, block_filter


class PostgresSyncVectorStore:
    """Lazy synchronous Postgres hybrid vectorstore compatible with LangChain & ChunkLookupStore."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        dsn: str | None = None,
        embedder: EmbeddingClient | None = None,
        connect_fn: Callable[[str], Any] | None = None,
    ) -> None:
        self._settings_override = settings
        self._dsn_override = dsn
        self._embedder_override = embedder
        self._connect_fn = connect_fn
        self._resolved_settings: Settings | None = settings
        self._resolved_dsn: str | None = dsn
        self._supports_iterative_scan: bool | None = None

    def _get_settings(self) -> Settings:
        if self._resolved_settings is None:
            self._resolved_settings = get_settings()
        return self._resolved_settings

    def _get_dsn(self) -> str:
        if self._resolved_dsn is None or not self._resolved_dsn.strip():
            settings = self._settings_override
            if settings is None:
                try:
                    settings = self._get_settings()
                except Exception:
                    settings = None
            self._resolved_dsn = resolve_database_url(
                database_url=self._dsn_override,
                settings=settings,
                direct=False,
            )
        return self._resolved_dsn

    def _get_embedder(self) -> EmbeddingClient:
        if self._embedder_override is None:
            self._embedder_override = GeminiEmbeddingClient(settings=self._get_settings())
        return self._embedder_override

    def _connect(self, *, with_vector: bool = True) -> Any:
        dsn = self._get_dsn()
        if self._connect_fn is not None:
            return self._connect_fn(dsn)
        timeout = int(max(1.0, self._get_settings().pg_connect_timeout))
        conn = psycopg.connect(dsn, connect_timeout=timeout)
        if with_vector:
            register_vector(conn)
        return conn

    def _ensure_iterative_scan_probed(self, conn: Any) -> bool:
        if self._supports_iterative_scan is not None:
            return self._supports_iterative_scan
        try:
            cur = conn.execute("SELECT 1 FROM pg_settings WHERE name = 'hnsw.iterative_scan'")
            self._supports_iterative_scan = cur.fetchone() is not None
        except Exception:
            self._supports_iterative_scan = False
        return self._supports_iterative_scan

    def count(self) -> int:
        """Return total indexed chunks in Postgres."""
        with self._connect(with_vector=False) as conn:
            row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0]) if row is not None else 0

    def get(
        self,
        *,
        ids: list[str] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        """Lookup chunks by `chunk_id` list (implements `ChunkLookupStore`)."""
        _ = include
        if not ids:
            return {"ids": [], "documents": [], "metadatas": []}
        sql = f"{SELECT_CHUNK_COLUMNS}\nWHERE chunk_id = ANY(%s)"
        with self._connect(with_vector=False) as conn:
            rows = conn.execute(sql, (list(ids),)).fetchall()
        docs = [row_to_document(row) for row in rows]
        return {
            "ids": [str(doc.id) for doc in docs],
            "documents": [doc.page_content for doc in docs],
            "metadatas": [dict(doc.metadata) for doc in docs],
        }

    def similarity_search(
        self,
        query: str,
        *,
        k: int = 4,
        module: str | None = None,
        block_type: BlockType | None = None,
    ) -> list[Document]:
        """Run Stage 4 hybrid dense + FTS + RRF + near-dup pruning synchronously."""
        normalized_query = normalize_query(query)
        if k <= 0 or not normalized_query:
            return []

        effective_module = (
            normalize_module_filter(module)
            if module is not None and module.strip()
            else detect_explicit_module(normalized_query)
        )
        validated_block = validate_block_type_filter(block_type)
        relaxed_tsquery = build_relaxed_or_tsquery(normalized_query)

        query_vector: Vector | None = None
        try:
            query_vector = Vector(self._get_embedder().embed_query(normalized_query))
        except Exception as exc:
            logger.warning("Sync query embedding failed; using lexical fallback: %s", exc)

        cfg = self._settings_override
        candidate_k = cfg.retrieval_candidate_k if cfg is not None else 20
        rrf_k = cfg.rrf_k if cfg is not None else 60
        rrf_dense_weight = cfg.rrf_dense_weight if cfg is not None else 1.0
        rrf_lexical_weight = cfg.rrf_lexical_weight if cfg is not None else 1.0
        rrf_relaxed_weight = cfg.rrf_relaxed_lexical_weight if cfg is not None else 0.65
        min_strict_hits = cfg.min_strict_lexical_hits if cfg is not None else 3
        jaccard_threshold = cfg.near_dup_jaccard_threshold if cfg is not None else 0.85
        max_per_doc = (
            None
            if effective_module is not None
            else (cfg.max_chunks_per_doc_unfiltered if cfg is not None else 4)
        )

        sql, params = build_search_sql_and_params(
            normalized_query=normalized_query,
            relaxed_tsquery=relaxed_tsquery,
            query_vector=query_vector,
            effective_module=effective_module,
            block_type=validated_block,
            candidate_k=max(candidate_k, k),
            rrf_k=rrf_k,
            rrf_dense_weight=rrf_dense_weight,
            rrf_lexical_weight=rrf_lexical_weight,
            rrf_relaxed_lexical_weight=rrf_relaxed_weight,
            min_strict_lexical_hits=min_strict_hits,
        )

        is_filtered = effective_module is not None or validated_block is not None
        with self._connect(with_vector=True) as conn:
            use_iter = (
                is_filtered
                and query_vector is not None
                and self._ensure_iterative_scan_probed(conn)
            )
            if use_iter:
                tx_fn = getattr(conn, "transaction", None)
                if callable(tx_fn):
                    with tx_fn():
                        conn.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
                        rows = conn.execute(sql, params).fetchall()
                else:
                    conn.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
                    rows = conn.execute(sql, params).fetchall()
            else:
                rows = conn.execute(sql, params).fetchall()

        docs: list[Document] = []
        for row in rows:
            dense_score = row[13] if len(row) > 13 else None
            dense_rank = row[14] if len(row) > 14 else None
            lexical_score = row[15] if len(row) > 15 else None
            strict_rank = row[16] if len(row) > 16 else None
            relaxed_rank = row[17] if len(row) > 17 else None
            rrf_score = row[19] if len(row) > 19 else None
            docs.append(
                row_to_document(
                    row,
                    extra_metadata={
                        "dense_score": dense_score,
                        "dense_rank": dense_rank,
                        "lexical_score": lexical_score,
                        "lexical_rank": strict_rank if strict_rank is not None else relaxed_rank,
                        "rrf_score": rrf_score,
                    },
                )
            )

        deduped = prune_near_duplicates(
            docs,
            jaccard_threshold=jaccard_threshold,
            max_per_doc=max_per_doc,
        )
        return deduped[:k]

    def as_retriever(
        self,
        *,
        search_kwargs: dict[str, Any] | None = None,
    ) -> "PostgresSyncRetriever":
        """Create a LangChain Runnable retriever over this sync Postgres store."""
        kwargs = dict(search_kwargs or {})
        raw_k = kwargs.get("k", 4)
        k = int(raw_k) if isinstance(raw_k, (int, float)) else 4
        raw_filter = kwargs.get("filter")
        module_filter, block_filter = _extract_filter_values(
            raw_filter if isinstance(raw_filter, dict) else None
        )
        return PostgresSyncRetriever(
            store=self,
            k=k,
            module=module_filter,
            block_type=block_filter,
        )


class PostgresSyncRetriever(Runnable[str, list[Document]]):
    """LangChain Runnable retriever executing Stage 4 hybrid SQL synchronously."""

    def __init__(
        self,
        *,
        store: PostgresSyncVectorStore,
        k: int = 4,
        module: str | None = None,
        block_type: BlockType | None = None,
    ) -> None:
        self._store = store
        self._k = k
        self._module = module
        self._block_type = block_type

    def invoke(
        self,
        input: str,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> list[Document]:
        _ = (config, kwargs)
        return self._store.similarity_search(
            input,
            k=self._k,
            module=self._module,
            block_type=self._block_type,
        )


vectorstore = PostgresSyncVectorStore()
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


def format_docs(docs: Sequence[Document]) -> str:
    """Format retrieved chunks with module, section, and page citations."""
    return format_context_docs(docs)


def expand_with_neighbors(
    docs: Sequence[Document],
    vectorstore: ChunkLookupStore,
    forward_steps: int = 1,
    backward_steps: int = 1,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
) -> list[Document]:
    """Expand retrieved chunks bidirectionally via metadata neighbor links."""
    return expand_neighbor_chunks(
        docs,
        vectorstore,
        forward_steps=forward_steps,
        backward_steps=backward_steps,
        max_context_tokens=max_context_tokens,
    )


class CitedAnswer(BaseModel):
    """Answer to the student's question with exact textbook citations."""

    answer: str = Field(
        description="The direct answer to the question based strictly on the context."
    )
    module: str = Field(
        description="The textbook module where the answer was found, e.g. 'History', 'Physics'."
    )
    page_numbers: list[int] = Field(
        description="List of exact page numbers containing the evidence, e.g. [79]."
    )
    confidence: str = Field(description="Confidence level: 'high', 'medium', or 'low'.")


prompt_template = """You are an academic tutor for Ethiopian university freshman students.
Answer the question clearly and concisely based ONLY on the following textbook context.
Always cite the module and page number where you found the information.
If the answer cannot be found in the context, say "I cannot find this information in the provided textbook."

Context:
{context}

Question: {question}

Answer (with citation):"""

prompt = ChatPromptTemplate.from_template(prompt_template)

contextualize_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given a chat history and the latest user question which might reference context "
            "in the chat history, formulate a standalone question that can be understood "
            "without the chat history. Do NOT answer the question, just reformulate it if needed "
            "and otherwise return it as is.",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ]
)

qa_system_prompt = """You are an academic tutor for Ethiopian university freshman students.
Answer the question clearly and concisely based ONLY on the following textbook context.
Always cite the module and page number where you found the information.
If the answer cannot be found in the context, say "I cannot find this information in the provided textbook."

Context:
{context}"""

qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ]
)


@lru_cache
def _get_chat_llm() -> ChatGoogleGenerativeAI:
    api_key = resolve_gemini_api_key()
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=api_key)


class _LazyChainRunnable[InputT, OutputT](Runnable[InputT, OutputT]):
    """Defers LLM client instantiation until invocation so offline imports stay key-free."""

    def __init__(self, factory: Callable[[], Runnable[InputT, OutputT]]) -> None:
        self._factory = factory
        self._inner: Runnable[InputT, OutputT] | None = None

    def invoke(
        self,
        input: InputT,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> OutputT:
        if self._inner is None:
            self._inner = self._factory()
        return self._inner.invoke(input, config=config, **kwargs)


rephrase_chain: Runnable[dict[str, Any], str] = _LazyChainRunnable(
    lambda: contextualize_prompt | _get_chat_llm() | StrOutputParser()
)
answer_chain: Runnable[dict[str, Any], Any] = _LazyChainRunnable(
    lambda: qa_prompt | _get_chat_llm().with_structured_output(CitedAnswer)
)


def get_rag_chain(module: str | None = None) -> Runnable[str, Any]:
    """Build a standalone single-turn RAG chain optionally filtered by module."""
    search_kwargs: dict[str, Any] = {"k": 3}
    normalized = normalize_module_filter(module)
    if normalized:
        search_kwargs["filter"] = {"module": normalized}

    module_retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)
    return _LazyChainRunnable(
        lambda: (
            {"context": module_retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | _get_chat_llm().with_structured_output(CitedAnswer)
        )
    )


if __name__ == "__main__":
    chat_history: list[BaseMessage] = []
    print("Freshman RAG Tutor is ready! (Type 'exit' to quit)\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input or user_input.lower() in ["exit", "quit", "q"]:
            break

        try:
            if chat_history:
                search_query = str(
                    rephrase_chain.invoke(
                        {
                            "chat_history": chat_history,
                            "question": user_input,
                        }
                    )
                ).strip()
                print(f"   (Searching database for: '{search_query}')")
            else:
                search_query = user_input

            raw_docs = retriever.invoke(search_query)
            docs = expand_with_neighbors(raw_docs, vectorstore)
            context = format_docs(docs)

            response = cast(
                CitedAnswer,
                answer_chain.invoke(
                    {
                        "context": context,
                        "chat_history": chat_history,
                        "question": user_input,
                    }
                ),
            )

            print(f"\nTutor: {response.answer}")
            print(
                f"[{response.module} | Pages: {response.page_numbers} | "
                f"Confidence: {response.confidence}]\n"
            )

            chat_history.append(HumanMessage(content=user_input))
            chat_history.append(AIMessage(content=response.answer))

        except Exception as exc:
            print(f"\nTransient API error ({exc}). Please try asking again!\n")
