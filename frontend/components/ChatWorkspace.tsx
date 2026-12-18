"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { DefaultChatTransport } from "ai";
import { useChat } from "@ai-sdk/react";
import {
  BookOpen,
  LogIn,
  LogOut,
  Menu,
  MessageSquare,
  Plus,
  Send,
  Sparkles,
  Square,
  Trash2,
  X,
} from "lucide-react";

import { BackendWarmupBanner } from "@/components/BackendWarmupBanner";
import { MessageBubble } from "@/components/MessageBubble";
import type {
  BlockTypeFilter,
  ChatSession,
  SessionDetailResponse,
  TutorUIMessage,
  UserProfile,
} from "@/lib/types";

const MODULE_OPTIONS = [
  { value: "", label: "All Modules" },
  { value: "history", label: "History" },
  { value: "physics", label: "Physics" },
  { value: "logic", label: "Logic" },
  { value: "emerging_technologies", label: "Emerging Technologies" },
] as const;

const BLOCK_TYPE_OPTIONS: ReadonlyArray<{ value: "" | BlockTypeFilter; label: string }> = [
  { value: "", label: "All Block Types" },
  { value: "prose", label: "Prose" },
  { value: "table", label: "Table" },
  { value: "math", label: "Math" },
  { value: "list", label: "List" },
  { value: "code", label: "Code" },
  { value: "mixed", label: "Mixed" },
];

const STARTER_PROMPTS = [
  {
    moduleLabel: "History",
    moduleValue: "history",
    question: "Why was the royal prison of Amba-Gishen established, and during whose reign?",
  },
  {
    moduleLabel: "Physics",
    moduleValue: "physics",
    question: "State Kirchhoff's two circuit rules and the conservation laws they depend on.",
  },
  {
    moduleLabel: "Logic",
    moduleValue: "logic",
    question: "What distinguishes a sound deductive argument from a cogent inductive argument?",
  },
  {
    moduleLabel: "Emerging Tech",
    moduleValue: "emerging_technologies",
    question: "What are the five key activities in the Big Data Value Chain?",
  },
] as const;

export function ChatWorkspace() {
  const router = useRouter();

  const [user, setUser] = useState<UserProfile | null>(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [moduleFilter, setModuleFilter] = useState<string>("");
  const [blockTypeFilter, setBlockTypeFilter] = useState<"" | BlockTypeFilter>("");
  const [topK, setTopK] = useState<number>(4);
  const [inputText, setInputText] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);

  const loadSessions = useCallback(async () => {
    const res = await fetch("/api/sessions", { cache: "no-store" });
    if (res.ok) {
      const list = (await res.json()) as ChatSession[];
      setSessions(list);
    }
  }, []);

  const refreshUserAndSessions = useCallback(async () => {
    try {
      const meRes = await fetch("/api/auth/me", { cache: "no-store" });
      if (meRes.ok) {
        const profile = (await meRes.json()) as UserProfile;
        setUser(profile);
        await loadSessions();
      } else {
        setUser(null);
        setSessions([]);
      }
    } finally {
      setAuthLoading(false);
    }
  }, [loadSessions]);

  useEffect(() => {
    let active = true;
    const bootstrap = async () => {
      try {
        const meRes = await fetch("/api/auth/me", { cache: "no-store" });
        if (!active) {
          return;
        }
        if (meRes.ok) {
          const profile = (await meRes.json()) as UserProfile;
          setUser(profile);
          const sessRes = await fetch("/api/sessions", { cache: "no-store" });
          if (active && sessRes.ok) {
            const list = (await sessRes.json()) as ChatSession[];
            setSessions(list);
          }
        } else {
          setUser(null);
          setSessions([]);
        }
      } finally {
        if (active) {
          setAuthLoading(false);
        }
      }
    };
    void bootstrap();
    return () => {
      active = false;
    };
  }, []);

  const transport = useMemo(
    () =>
      new DefaultChatTransport<TutorUIMessage>({
        api: "/api/chat",
      }),
    []
  );

  const { messages, setMessages, sendMessage, status, stop, error, clearError } =
    useChat<TutorUIMessage>({
      id: activeSessionId ?? "ephemeral",
      transport,
      onFinish: () => {
        if (user) {
          void refreshUserAndSessions();
        }
      },
    });

  const isStreaming = status === "submitted" || status === "streaming";

  const handleSelectSession = async (sessionId: string) => {
    clearError();
    setStatusNotice(null);
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
      cache: "no-store",
    });
    if (!res.ok) {
      setStatusNotice("Could not load selected chat session.");
      return;
    }
    const detail = (await res.json()) as SessionDetailResponse;
    setActiveSessionId(detail.session.session_id);
    if (detail.session.module_filter) {
      setModuleFilter(detail.session.module_filter);
    }
    const mapped: TutorUIMessage[] = detail.messages.map((msg) => {
      const parts: TutorUIMessage["parts"] = [{ type: "text", text: msg.content }];
      if (msg.role === "assistant" && msg.citations) {
        parts.push({
          type: "data-citations",
          data: {
            module: msg.citations.module ?? "Unknown",
            page_numbers: msg.citations.page_numbers ?? [],
            cited_chunk_ids: msg.citations.cited_chunk_ids ?? [],
            confidence: msg.citations.confidence ?? "medium",
            refused: Boolean(msg.citations.refused),
            citation_verified: msg.citations.citation_verified ?? true,
          },
        });
      }
      return {
        id: msg.message_id,
        role: msg.role,
        parts,
      };
    });
    setMessages(mapped);
    setSidebarOpen(false);
  };

  const handleNewChat = async () => {
    clearError();
    setStatusNotice(null);
    if (!user) {
      setActiveSessionId(null);
      setMessages([]);
      setSidebarOpen(false);
      return;
    }
    const res = await fetch("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: "New Chat",
        module_filter: moduleFilter || null,
      }),
    });
    if (!res.ok) {
      setStatusNotice("Could not create a new Neon chat session.");
      return;
    }
    const created = (await res.json()) as ChatSession;
    setSessions((prev) => [created, ...prev]);
    setActiveSessionId(created.session_id);
    setMessages([]);
    setSidebarOpen(false);
  };

  const handleDeleteSession = async (sessionId: string) => {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
    });
    if (!res.ok) {
      setStatusNotice("Failed to delete chat session.");
      return;
    }
    setSessions((prev) => prev.filter((s) => s.session_id !== sessionId));
    if (activeSessionId === sessionId) {
      setActiveSessionId(null);
      setMessages([]);
    }
  };

  const handleLogout = async () => {
    await fetch("/api/auth/logout", { method: "POST" });
    setUser(null);
    setSessions([]);
    setActiveSessionId(null);
    setMessages([]);
    router.push("/login");
    router.refresh();
  };

  const dispatchQuestion = async (rawQuestion: string, overrideModule?: string) => {
    const trimmed = rawQuestion.trim();
    if (!trimmed || isStreaming) {
      return;
    }
    clearError();
    setStatusNotice(null);

    let targetSessionId = activeSessionId;
    if (user && !targetSessionId) {
      const createRes = await fetch("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: "New Chat",
          module_filter: (overrideModule ?? moduleFilter) || null,
        }),
      });
      if (createRes.ok) {
        const created = (await createRes.json()) as ChatSession;
        targetSessionId = created.session_id;
        setActiveSessionId(created.session_id);
        setSessions((prev) => [created, ...prev]);
      }
    }

    const activeModule = overrideModule !== undefined ? overrideModule : moduleFilter;
    if (overrideModule !== undefined) {
      setModuleFilter(overrideModule);
    }

    setInputText("");
    await sendMessage(
      { text: trimmed },
      {
        body: {
          sessionId: targetSessionId,
          module: activeModule || null,
          blockType: blockTypeFilter || null,
          topK,
        },
      }
    );
  };

  const handleFormSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    await dispatchQuestion(inputText);
  };

  const budgetPercent = user
    ? Math.min(100, Math.round((user.tokens_used_today / Math.max(1, user.daily_token_limit)) * 100))
    : 0;

  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-100">
      {/* Mobile Sidebar Backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-20 bg-black/60 lg:hidden"
          aria-hidden="true"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Left Sidebar: Sessions, Filters & Token Budget */}
      <aside
        aria-label="Workspace controls and chat history"
        className={`fixed inset-y-0 left-0 z-30 flex w-76 flex-col border-r border-slate-800 bg-slate-900 transition-transform lg:static lg:translate-x-0 ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3.5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-400">
              <BookOpen className="h-4 w-4" aria-hidden="true" />
            </div>
            <div>
              <p className="text-sm font-semibold text-slate-50">Freshman RAG</p>
              <p className="text-[11px] text-slate-400">MoSHE Curriculum</p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close sidebar"
            className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 lg:hidden"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="p-3">
          <button
            type="button"
            onClick={() => void handleNewChat()}
            className="flex min-h-10 w-full items-center justify-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-2 text-xs font-semibold text-emerald-300 transition hover:bg-emerald-500/25 focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400"
          >
            <Plus className="h-4 w-4" aria-hidden="true" />
            <span>New Chat</span>
          </button>
        </div>

        {/* Retrieval Filters */}
        <section aria-label="Retrieval filters" className="space-y-3 border-y border-slate-800/80 px-4 py-3">
          <div className="flex flex-col gap-1">
            <label htmlFor="module-filter" className="text-xs font-medium text-slate-300">
              Module Filter
            </label>
            <select
              id="module-filter"
              value={moduleFilter}
              onChange={(e) => setModuleFilter(e.target.value)}
              className="rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400"
            >
              {MODULE_OPTIONS.map((opt) => (
                <option key={opt.value || "all"} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div className="flex flex-col gap-1">
              <label htmlFor="block-type-filter" className="text-xs font-medium text-slate-300">
                Block Type
              </label>
              <select
                id="block-type-filter"
                value={blockTypeFilter}
                onChange={(e) => setBlockTypeFilter(e.target.value as "" | BlockTypeFilter)}
                className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-100 focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400"
              >
                {BLOCK_TYPE_OPTIONS.map((opt) => (
                  <option key={opt.value || "all"} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex flex-col gap-1">
              <label htmlFor="topk-select" className="text-xs font-medium text-slate-300">
                Sources (top_k)
              </label>
              <select
                id="topk-select"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-100 focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400"
              >
                {[1, 2, 3, 4, 5, 6, 7, 8].map((val) => (
                  <option key={val} value={val}>
                    Top {val}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </section>

        {/* Session List */}
        <nav aria-label="Saved chat sessions" className="flex-1 overflow-y-auto px-3 py-3">
          <p className="mb-2 px-1 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
            Saved Sessions
          </p>
          {authLoading ? (
            <p className="px-2 text-xs text-slate-500">Loading sessions...</p>
          ) : !user ? (
            <p className="px-2 text-xs text-slate-400">
              Sign in to save multi-turn history in Neon Postgres.
            </p>
          ) : sessions.length === 0 ? (
            <p className="px-2 text-xs text-slate-500">No saved chats yet.</p>
          ) : (
            <ul className="space-y-1">
              {sessions.map((sess) => {
                const isActive = sess.session_id === activeSessionId;
                return (
                  <li key={sess.session_id} className="group flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => void handleSelectSession(sess.session_id)}
                      className={`flex min-w-0 flex-1 items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs transition ${
                        isActive
                          ? "bg-slate-800 font-medium text-emerald-300"
                          : "text-slate-300 hover:bg-slate-800/60"
                      }`}
                    >
                      <MessageSquare className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                      <span className="truncate">{sess.title}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleDeleteSession(sess.session_id)}
                      aria-label={`Delete session ${sess.title}`}
                      className="rounded p-1.5 text-slate-500 opacity-75 transition hover:bg-slate-800 hover:text-rose-300 group-hover:opacity-100"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </nav>

        {/* User Profile & Daily Token Budget */}
        <div className="border-t border-slate-800 p-4">
          {user ? (
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <p className="truncate text-xs font-medium text-slate-200">{user.email}</p>
                  <span className="mt-0.5 inline-block rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-emerald-300">
                    {user.role}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => void handleLogout()}
                  aria-label="Sign out"
                  className="inline-flex items-center gap-1 rounded-md border border-slate-700 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800 hover:text-white"
                >
                  <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Sign out</span>
                </button>
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-[11px] text-slate-400">
                  <span>Daily token budget</span>
                  <span className="font-mono">
                    {user.tokens_used_today.toLocaleString()} /{" "}
                    {user.daily_token_limit.toLocaleString()}
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full transition-all ${
                      budgetPercent >= 90 ? "bg-rose-400" : "bg-emerald-400"
                    }`}
                    style={{ width: `${budgetPercent}%` }}
                  />
                </div>
              </div>
            </div>
          ) : (
            <div className="flex items-center gap-2">
              <Link
                href="/login"
                className="flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-400"
              >
                <LogIn className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Sign in</span>
              </Link>
              <Link
                href="/register"
                className="flex flex-1 items-center justify-center rounded-lg border border-slate-700 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
              >
                Register
              </Link>
            </div>
          )}
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between border-b border-slate-800 bg-slate-950/90 px-4 py-3">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open sidebar"
              className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 lg:hidden"
            >
              <Menu className="h-5 w-5" aria-hidden="true" />
            </button>
            <h1 className="text-base font-semibold text-slate-100">
              Freshman Modules RAG Tutor
            </h1>
          </div>
          <span className="hidden rounded-full border border-slate-800 bg-slate-900 px-3 py-1 text-xs text-slate-400 sm:inline-block">
            Strict Textbook Grounding · Verified Citations
          </span>
        </header>

        <BackendWarmupBanner />

        <main className="flex flex-1 flex-col justify-between overflow-y-auto px-4 py-6 sm:px-6">
          <div className="mx-auto w-full max-w-4xl flex-1 space-y-5 pb-6">
            {statusNotice && (
              <div
                role="status"
                aria-live="polite"
                className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200"
              >
                {statusNotice}
              </div>
            )}

            {error && (
              <div
                role="alert"
                aria-live="assertive"
                className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200"
              >
                <span>{error.message}</span>
                {error.message.toLowerCase().includes("authentication") && (
                  <Link
                    href="/login"
                    className="rounded-md bg-rose-500 px-3 py-1 text-xs font-semibold text-white hover:bg-rose-400"
                  >
                    Sign in to continue
                  </Link>
                )}
              </div>
            )}

            {messages.length === 0 ? (
              <div className="mt-8 space-y-6">
                <div className="space-y-2 text-center">
                  <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-emerald-500/15 text-emerald-400">
                    <Sparkles className="h-6 w-6" aria-hidden="true" />
                  </div>
                  <h2 className="text-xl font-semibold text-slate-100">
                    Ask across all four MoSHE freshman modules
                  </h2>
                  <p className="mx-auto max-w-xl text-sm text-slate-400">
                    Every answer streams directly from hybrid pgvector + FTS search and enforces
                    deterministic chunk and page verification.
                  </p>
                </div>

                <div className="grid gap-3 sm:grid-cols-2">
                  {STARTER_PROMPTS.map((item) => (
                    <button
                      key={item.moduleValue}
                      type="button"
                      onClick={() => void dispatchQuestion(item.question, item.moduleValue)}
                      className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-left transition hover:border-emerald-500/40 hover:bg-slate-900 focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400"
                    >
                      <span className="mb-1.5 inline-block rounded bg-emerald-500/15 px-2 py-0.5 text-[11px] font-semibold text-emerald-300">
                        {item.moduleLabel}
                      </span>
                      <p className="text-sm text-slate-200">{item.question}</p>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="space-y-4">
                {messages.map((msg) => (
                  <MessageBubble key={msg.id} message={msg} sessionId={activeSessionId} />
                ))}
              </div>
            )}
          </div>

          {/* Sticky Composer */}
          <div className="sticky bottom-0 mx-auto w-full max-w-4xl border-t border-slate-800/80 bg-slate-950/95 pt-4">
            <form onSubmit={handleFormSubmit} className="flex items-end gap-2.5">
              <div className="flex flex-1 flex-col gap-1">
                <label htmlFor="chat-question-input" className="sr-only">
                  Ask a textbook question
                </label>
                <textarea
                  id="chat-question-input"
                  name="question"
                  rows={2}
                  value={inputText}
                  onChange={(e) => setInputText(e.target.value)}
                  onKeyDown={(e) => {
                    if (
                      e.key === "Enter" &&
                      !e.shiftKey &&
                      !e.nativeEvent.isComposing
                    ) {
                      e.preventDefault();
                      void dispatchQuestion(inputText);
                    }
                  }}
                  placeholder="Ask a question grounded in History, Physics, Logic, or Emerging Technologies..."
                  className="max-h-40 min-h-14 w-full resize-y rounded-xl border border-slate-700 bg-slate-900 px-4 py-3 text-sm text-slate-100 placeholder:text-slate-500 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-400"
                />
              </div>

              {isStreaming ? (
                <button
                  type="button"
                  onClick={() => void stop()}
                  aria-label="Stop generation"
                  className="flex h-12 shrink-0 items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-500/20 px-4 text-xs font-semibold text-rose-200 hover:bg-rose-500/30"
                >
                  <Square className="h-4 w-4" aria-hidden="true" />
                  <span>Stop</span>
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={!inputText.trim()}
                  aria-label="Send question"
                  className="flex h-12 shrink-0 items-center gap-1.5 rounded-xl bg-emerald-500 px-4 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <Send className="h-4 w-4" aria-hidden="true" />
                  <span>Ask</span>
                </button>
              )}
            </form>
          </div>
        </main>
      </div>
    </div>
  );
}
