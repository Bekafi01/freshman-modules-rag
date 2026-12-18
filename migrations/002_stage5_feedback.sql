CREATE TABLE IF NOT EXISTS query_feedback (
    feedback_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    rating SMALLINT NOT NULL CHECK (rating IN (-1, 1)),
    category TEXT,
    comment TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_query_feedback_trace_id ON query_feedback (trace_id);
