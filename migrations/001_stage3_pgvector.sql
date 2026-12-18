CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS index_state (
    doc_id TEXT PRIMARY KEY,
    file_name TEXT NOT NULL,
    doc_hash TEXT NOT NULL,
    parser_version TEXT NOT NULL,
    chunker_version TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    indexed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    file_name TEXT NOT NULL,
    doc_hash TEXT NOT NULL,
    parser_version TEXT NOT NULL,
    chunker_version TEXT NOT NULL,
    chunk_hash TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    prev_chunk_id TEXT,
    next_chunk_id TEXT,
    content TEXT NOT NULL,
    search_text TEXT NOT NULL,
    section_path TEXT[] NOT NULL DEFAULT '{}',
    block_type TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    content_token_count INTEGER NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    printed_page_start TEXT,
    printed_page_end TEXT,
    source_mode TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    embedding vector(1536) NOT NULL,
    search_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', search_text)) STORED,
    indexed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_block_type ON chunks (block_type);
CREATE INDEX IF NOT EXISTS idx_chunks_search_tsv ON chunks USING gin (search_tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
