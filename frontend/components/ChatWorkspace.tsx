"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { DefaultChatTransport } from "ai";
import { useChat } from "@ai-sdk/react";
import {
  ArrowUp,
  BookOpen,
  LogIn,
  LogOut,
  Menu,
  MessageSquare,
  PanelRight,
  Plus,
  Square,
  Trash2,
  X,
} from "lucide-react";

import {
  BackendStatusPill,
  BackendWakingStrip,
  useBackendHealth,
} from "@/components/BackendWarmupBanner";
import { EvidenceInspector } from "@/components/EvidenceInspector";
import { MessageBubble } from "@/components/MessageBubble";
import { ThemeToggle } from "@/components/ThemeToggle";
import {
  CURRICULUM_MODULES,
  extractMessageEvidence,
  getModuleMeta,
} from "@/lib/curriculum";
import type {
  BlockTypeFilter,
  ChatSession,
  SessionDetailResponse,
  TutorUIMessage,
  UserProfile,
} from "@/lib/types";

const BLOCK_TYPE_OPTIONS: ReadonlyArray<{ value: "" | BlockTypeFilter; label: string }> = [
  { value: "", label: "All Types" },
  { value: "prose", label: "Prose" },
  { value: "table", label: "Table" },
  { value: "math", label: "Math & Equations" },
  { value: "list", label: "Structured Lists" },
  { value: "code", label: "Code Blocks" },
  { value: "mixed", label: "Mixed Blocks" },
];

export function ChatWorkspace() {
  const router = useRouter();
  const { state: healthState, vectorCount } = useBackendHealth();

  const [user, setUser] = useState<UserProfile | null>(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [moduleFilter, setModuleFilter] = useState<string>("");
  const [blockTypeFilter, setBlockTypeFilter] = useState<"" | BlockTypeFilter>("");
  const [topK, setTopK] = useState<number>(4);
  const [inputText, setInputText] = useState("");
  const [statusNotice, setStatusNotice] = useState<string | null>(null);

  const [selectedTurnId, setSelectedTurnId] = useState<string | null>(null);
  const [highlightedChunkId, setHighlightedChunkId] = useState<string | null>(null);
  const [desktopInspectorOpen, setDesktopInspectorOpen] = useState<boolean>(false);
  const [mobileRailOpen, setMobileRailOpen] = useState<boolean>(false);
  const [mobileInspectorOpen, setMobileInspectorOpen] = useState<boolean>(false);

  const mobileRailDialogRef = useRef<HTMLDialogElement | null>(null);
  const mobileInspectorDialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dialog = mobileRailDialogRef.current;
    if (!dialog) {
      return;
    }
    if (mobileRailOpen && !dialog.open) {
      dialog.showModal();
    } else if (!mobileRailOpen && dialog.open) {
      dialog.close();
    }
  }, [mobileRailOpen]);

  useEffect(() => {
    const dialog = mobileInspectorDialogRef.current;
    if (!dialog) {
      return;
    }
    if (mobileInspectorOpen && !dialog.open) {
      dialog.showModal();
    } else if (!mobileInspectorOpen && dialog.open) {
      dialog.close();
    }
  }, [mobileInspectorOpen]);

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

  const assistantTurns = useMemo(
    () => messages.filter((msg) => msg.role === "assistant"),
    [messages]
  );

  const activeTurnId = useMemo(() => {
    if (selectedTurnId && assistantTurns.some((m) => m.id === selectedTurnId)) {
      return selectedTurnId;
    }
    return assistantTurns.at(-1)?.id ?? null;
  }, [assistantTurns, selectedTurnId]);

  const activeEvidence = useMemo(() => {
    if (!activeTurnId) {
      return null;
    }
    const idx = messages.findIndex((m) => m.id === activeTurnId);
    if (idx === -1) {
      return null;
    }
    const target = messages[idx];
    let precedingQuestion = "";
    for (let i = idx - 1; i >= 0; i--) {
      if (messages[i].role === "user") {
        precedingQuestion = messages[i].parts
          .filter((p): p is { type: "text"; text: string } => p.type === "text")
          .map((p) => p.text)
          .join("");
        break;
      }
    }
    return extractMessageEvidence(target, precedingQuestion);
  }, [activeTurnId, messages]);

  const handleInspectTurn = (messageId: string, chunkId?: string) => {
    setSelectedTurnId(messageId);
    if (chunkId) {
      setHighlightedChunkId(chunkId);
    }
    setDesktopInspectorOpen(true);
    if (typeof window !== "undefined" && window.innerWidth < 1280) {
      setMobileInspectorOpen(true);
    }
  };

  const handleToggleInspector = () => {
    if (typeof window !== "undefined" && window.innerWidth < 1280) {
      setMobileInspectorOpen((prev) => !prev);
    } else {
      setDesktopInspectorOpen((prev) => !prev);
    }
  };

  const handleSelectSession = async (sessionId: string) => {
    clearError();
    setStatusNotice(null);
    setSelectedTurnId(null);
    setHighlightedChunkId(null);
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
    setMobileRailOpen(false);
  };

  const handleNewChat = async () => {
    clearError();
    setStatusNotice(null);
    setSelectedTurnId(null);
    setHighlightedChunkId(null);
    if (!user) {
      setActiveSessionId(null);
      setMessages([]);
      setMobileRailOpen(false);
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
    setMobileRailOpen(false);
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
      setSelectedTurnId(null);
      setHighlightedChunkId(null);
    }
  };

  const handleLogout = async () => {
    await fetch("/api/auth/logout", { method: "POST" });
    setUser(null);
    setSessions([]);
    setActiveSessionId(null);
    setMessages([]);
    setSelectedTurnId(null);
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
    setSelectedTurnId(null);
    setHighlightedChunkId(null);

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

  const activeCourseMeta = getModuleMeta(moduleFilter);
  const budgetPercent = user
    ? Math.min(100, Math.round((user.tokens_used_today / Math.max(1, user.daily_token_limit)) * 100))
    : 0;
  const activeEvidenceCount = activeEvidence?.entries.length ?? 0;

  const renderRailContent = (idPrefix: string, onClose?: () => void) => (
    <div className="flex h-full min-h-0 flex-col bg-[var(--paper-rail)] text-[var(--ink-primary)]">
      <div className="flex items-center justify-between border-b border-[var(--border-hairline)] px-4 py-3">
        <span className="font-serif text-sm font-semibold tracking-tight text-[var(--ink-primary)]">
          Study Sessions
        </span>
        {onClose && (
          <button
            type="button"
            onClick={onClose}
            aria-label="Close session rail"
            className="rounded-md p-1.5 text-[var(--ink-muted)] hover:bg-[var(--paper-hover)] hover:text-[var(--ink-primary)]"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        )}
      </div>

      <div className="p-3">
        <button
          type="button"
          onClick={() => void handleNewChat()}
          className="flex min-h-10 w-full items-center justify-center gap-2 rounded-lg border border-[var(--accent-terracotta)]/45 bg-[var(--paper-card)] px-3 py-2 text-xs font-semibold text-[var(--accent-terracotta)] transition hover:bg-[var(--accent-terracotta-soft)]"
        >
          <Plus className="h-4 w-4" aria-hidden="true" />
          <span>New Study Query</span>
        </button>
      </div>

      {/* Explicit Scope Filters */}
      <section
        aria-label="Curriculum retrieval filters"
        className="space-y-3 border-y border-[var(--border-hairline)] px-4 py-3"
      >
        <div className="flex flex-col gap-1">
          <label
            htmlFor={`${idPrefix}-module-filter`}
            className="text-xs font-medium text-[var(--ink-primary)]"
          >
            Course Module
          </label>
          <select
            id={`${idPrefix}-module-filter`}
            value={moduleFilter}
            onChange={(e) => setModuleFilter(e.target.value)}
            className="min-h-9 rounded-md border border-[var(--border-hairline)] bg-[var(--paper-card)] px-2.5 py-1.5 text-xs text-[var(--ink-primary)]"
          >
            <option value="">All Freshman Modules</option>
            {CURRICULUM_MODULES.map((mod) => (
              <option key={mod.id} value={mod.id}>
                {mod.title}
              </option>
            ))}
          </select>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div className="flex flex-col gap-1">
            <label
              htmlFor={`${idPrefix}-block-type`}
              className="text-xs font-medium text-[var(--ink-primary)]"
            >
              Block Type
            </label>
            <select
              id={`${idPrefix}-block-type`}
              value={blockTypeFilter}
              onChange={(e) => setBlockTypeFilter(e.target.value as "" | BlockTypeFilter)}
              className="min-h-9 rounded-md border border-[var(--border-hairline)] bg-[var(--paper-card)] px-2 py-1.5 text-xs text-[var(--ink-primary)]"
            >
              {BLOCK_TYPE_OPTIONS.map((opt) => (
                <option key={opt.value || "all"} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-col gap-1">
            <label
              htmlFor={`${idPrefix}-topk`}
              className="text-xs font-medium text-[var(--ink-primary)]"
            >
              Passages (k)
            </label>
            <select
              id={`${idPrefix}-topk`}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="min-h-9 rounded-md border border-[var(--border-hairline)] bg-[var(--paper-card)] px-2 py-1.5 text-xs text-[var(--ink-primary)]"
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

      {/* Saved Sessions Navigation */}
      <nav
        aria-label="Saved study sessions"
        className="pane-scroll min-h-0 flex-1 overflow-y-auto px-2.5 py-3"
      >
        <p className="mb-2 px-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
          Session Archive
        </p>
        {authLoading ? (
          <p className="px-2 text-xs text-[var(--ink-muted)]">Loading sessions…</p>
        ) : !user ? (
          <p className="px-2 text-xs leading-relaxed text-[var(--ink-muted)]">
            Sign in to archive multi-turn study notes in Neon Postgres.
          </p>
        ) : sessions.length === 0 ? (
          <p className="px-2 text-xs text-[var(--ink-muted)]">No saved sessions yet.</p>
        ) : (
          <ul className="space-y-1">
            {sessions.map((sess) => {
              const isActive = sess.session_id === activeSessionId;
              return (
                <li key={sess.session_id} className="group flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => void handleSelectSession(sess.session_id)}
                    className={`flex min-h-9 min-w-0 flex-1 items-center gap-2 rounded-r-md px-2.5 py-1.5 text-left text-xs transition ${
                      isActive
                        ? "border-l-2 border-[var(--accent-terracotta)] bg-[var(--paper-card)] font-semibold text-[var(--ink-primary)]"
                        : "border-l-2 border-transparent text-[var(--ink-muted)] hover:bg-[var(--paper-hover)] hover:text-[var(--ink-primary)]"
                    }`}
                  >
                    <MessageSquare className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span className="truncate">{sess.title}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleDeleteSession(sess.session_id)}
                    aria-label={`Delete session ${sess.title}`}
                    className="inline-flex min-h-8 min-w-8 items-center justify-center rounded-md text-[var(--ink-muted)] opacity-70 transition hover:bg-[var(--paper-card)] hover:text-[var(--accent-terracotta)] focus-visible:opacity-100 group-hover:opacity-100"
                  >
                    <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </nav>

      {/* Account & Token Ledger Footer */}
      <div className="border-t border-[var(--border-hairline)] p-3.5">
        {user ? (
          <div className="space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <p className="truncate text-xs font-medium text-[var(--ink-primary)]">
                  {user.email}
                </p>
                <span className="mt-0.5 inline-block rounded border border-[var(--border-hairline)] bg-[var(--paper-card)] px-1.5 py-0.5 font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                  {user.role}
                </span>
              </div>
              <button
                type="button"
                onClick={() => void handleLogout()}
                aria-label="Sign out"
                className="inline-flex min-h-8 items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--paper-card)] px-2 py-1 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--paper-hover)]"
              >
                <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Sign out</span>
              </button>
            </div>

            <div className="space-y-1">
              <div className="flex justify-between font-mono text-[10px] text-[var(--ink-muted)]">
                <span>Daily token ledger</span>
                <span>
                  {user.tokens_used_today.toLocaleString()} /{" "}
                  {user.daily_token_limit.toLocaleString()}
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--border-hairline)]">
                <div
                  className="h-full transition-all"
                  style={{
                    width: `${budgetPercent}%`,
                    backgroundColor:
                      budgetPercent >= 90
                        ? "var(--accent-terracotta)"
                        : "var(--accent-pine)",
                  }}
                />
              </div>
            </div>
          </div>
        ) : (
          <div className="flex items-center gap-2">
            <Link
              href="/login"
              className="flex min-h-9 flex-1 items-center justify-center gap-1.5 rounded-md bg-[var(--accent-terracotta)] px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-[var(--accent-terracotta-hover)]"
            >
              <LogIn className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Sign in</span>
            </Link>
            <Link
              href="/register"
              className="flex min-h-9 flex-1 items-center justify-center rounded-md border border-[var(--border-hairline)] bg-[var(--paper-card)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--paper-hover)]"
            >
              Register
            </Link>
          </div>
        )}
      </div>
    </div>
  );

  return (
    <div className="flex h-dvh flex-col overflow-hidden bg-[var(--paper-canvas)] text-[var(--ink-primary)]">
      <a href="#main-content" className="skip-link">
        Skip to reading thread
      </a>

      {/* Compact Single-Row Workbench Header (< 56px) */}
      <header className="flex min-h-13 shrink-0 items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--paper-canvas)] px-3 py-1.5 sm:px-4">
        <div className="flex min-w-0 items-center gap-2.5">
          <button
            type="button"
            onClick={() => setMobileRailOpen(true)}
            aria-controls="session-rail-mobile"
            aria-expanded={mobileRailOpen}
            aria-label="Open study session rail"
            className="inline-flex min-h-9 min-w-9 items-center justify-center rounded-md border border-[var(--border-hairline)] bg-[var(--paper-card)] text-[var(--ink-primary)] hover:bg-[var(--paper-hover)] lg:hidden"
          >
            <Menu className="h-4 w-4" aria-hidden="true" />
          </button>

          <div className="flex min-w-0 items-center gap-2">
            <BookOpen
              className="h-4 w-4 shrink-0 text-[var(--accent-terracotta)]"
              aria-hidden="true"
            />
            <span className="truncate font-serif text-base font-semibold tracking-tight text-[var(--ink-primary)]">
              Freshman Modules Reader
            </span>
          </div>

          {activeCourseMeta && (
            <span className="hidden rounded border border-[var(--border-hairline)] bg-[var(--paper-rail)] px-2 py-0.5 font-mono text-[11px] font-medium text-[var(--ink-muted)] sm:inline-block">
              {activeCourseMeta.code} · {activeCourseMeta.shortTitle}
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-2">
          <BackendStatusPill state={healthState} vectorCount={vectorCount} />
          <ThemeToggle />

          <button
            type="button"
            onClick={handleToggleInspector}
            aria-expanded={desktopInspectorOpen || mobileInspectorOpen}
            aria-label={`Toggle evidence inspector (${activeEvidenceCount} passages)`}
            className="inline-flex min-h-9 items-center gap-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--paper-card)] px-2.5 py-1.5 text-xs font-medium text-[var(--ink-primary)] transition hover:bg-[var(--paper-hover)]"
          >
            <PanelRight className="h-3.5 w-3.5 text-[var(--accent-terracotta)]" aria-hidden="true" />
            <span>Evidence ({activeEvidenceCount})</span>
          </button>

          {user ? (
            <button
              type="button"
              onClick={() => void handleLogout()}
              className="hidden min-h-9 items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--paper-card)] px-2.5 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--paper-hover)] sm:inline-flex"
            >
              <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Sign out</span>
            </button>
          ) : (
            <Link
              href="/login"
              className="hidden min-h-9 items-center gap-1 rounded-md bg-[var(--accent-terracotta)] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[var(--accent-terracotta-hover)] sm:inline-flex"
            >
              <LogIn className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Sign in</span>
            </Link>
          )}
        </div>
      </header>

      <BackendWakingStrip state={healthState} />

      {/* 3-Pane Workbench Body */}
      <div className="flex min-h-0 flex-1 overflow-hidden">
        {/* Left Docked Session & Filter Rail (Desktop) */}
        <aside
          id="session-rail"
          aria-label="Study sessions and curriculum filters"
          className="hidden w-[268px] shrink-0 border-r border-[var(--border-hairline)] lg:block"
        >
          {renderRailContent("desktop")}
        </aside>

        {/* Center Editorial Reading Thread */}
        <main
          id="main-content"
          tabIndex={-1}
          className="flex min-h-0 min-w-0 flex-1 flex-col bg-[var(--paper-canvas)]"
        >
          <div className="pane-scroll min-h-0 flex-1 overflow-y-auto px-4 py-6 sm:px-8">
            <div className="mx-auto w-full max-w-[65ch] space-y-5">
              {statusNotice && (
                <div
                  role="status"
                  aria-live="polite"
                  className="rounded-lg border border-[var(--accent-amber)]/40 bg-[var(--accent-amber-soft)] px-4 py-2.5 text-xs font-medium text-[var(--accent-amber)]"
                >
                  {statusNotice}
                </div>
              )}

              {error && (
                <div
                  role="alert"
                  aria-live="assertive"
                  className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[var(--accent-terracotta)]/45 bg-[var(--accent-terracotta-soft)] px-4 py-3 text-sm text-[var(--ink-primary)]"
                >
                  <span>{error.message}</span>
                  {error.message.toLowerCase().includes("authentication") && (
                    <Link
                      href="/login"
                      className="rounded-md bg-[var(--accent-terracotta)] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[var(--accent-terracotta-hover)]"
                    >
                      Sign in to continue
                    </Link>
                  )}
                </div>
              )}

              {messages.length === 0 ? (
                <section aria-label="Curriculum subject index" className="pt-4 sm:pt-8">
                  <div className="border-b border-[var(--border-hairline)] pb-6">
                    <p className="font-mono text-xs font-medium uppercase tracking-widest text-[var(--accent-terracotta)]">
                      MoSHE Curriculum Archive · 678 Indexed Passages
                    </p>
                    <h1 className="mt-2 font-serif text-3xl font-semibold tracking-tight text-[var(--ink-primary)] sm:text-4xl">
                      Study the Ethiopian Freshman Curriculum
                    </h1>
                    <p className="mt-3 text-sm leading-relaxed text-[var(--ink-muted)]">
                      Ask course questions across the four official freshman textbooks and verify
                      every claim inline against printed page citations.
                    </p>
                  </div>

                  <div className="mt-6 grid gap-3 sm:grid-cols-2">
                    {CURRICULUM_MODULES.map((mod) => (
                      <button
                        key={mod.id}
                        type="button"
                        onClick={() => void dispatchQuestion(mod.starterPrompt, mod.id)}
                        className="group flex flex-col justify-between rounded-xl border border-[var(--border-hairline)] bg-[var(--paper-card)] p-4 text-left transition hover:border-[var(--accent-terracotta)]"
                      >
                        <div>
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--accent-terracotta)]">
                              {mod.code}
                            </span>
                            <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                              {mod.chunksCount} passages
                            </span>
                          </div>
                          <h2 className="mt-1.5 font-serif text-base font-semibold text-[var(--ink-primary)] group-hover:text-[var(--accent-terracotta)]">
                            {mod.title}
                          </h2>
                          <p className="mt-1 text-xs leading-relaxed text-[var(--ink-muted)]">
                            {mod.summary}
                          </p>
                        </div>
                        <p className="mt-3 border-t border-[var(--border-hairline)]/70 pt-2.5 text-xs font-medium text-[var(--ink-primary)]">
                          “{mod.starterPrompt}”
                        </p>
                      </button>
                    ))}
                  </div>
                </section>
              ) : (
                <div className="space-y-6 pb-4">
                  {messages.map((msg, index) => {
                    let precedingQuestion = "";
                    if (msg.role === "assistant") {
                      for (let i = index - 1; i >= 0; i--) {
                        if (messages[i].role === "user") {
                          precedingQuestion = messages[i].parts
                            .filter((p): p is { type: "text"; text: string } => p.type === "text")
                            .map((p) => p.text)
                            .join("");
                          break;
                        }
                      }
                    }
                    return (
                      <MessageBubble
                        key={msg.id}
                        message={msg}
                        precedingQuestion={precedingQuestion}
                        sessionId={activeSessionId}
                        isInspected={msg.id === activeTurnId}
                        onInspectTurn={handleInspectTurn}
                      />
                    );
                  })}
                </div>
              )}
            </div>
          </div>

          {/* Archival Paper Bottom Composer */}
          <div className="shrink-0 border-t border-[var(--border-hairline)] bg-[var(--paper-canvas)] px-4 py-3 sm:px-8">
            <div className="mx-auto w-full max-w-[48rem]">
              <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-[var(--ink-muted)]">
                <span>
                  Scope: {activeCourseMeta ? activeCourseMeta.title : "All 4 Modules"}
                  {blockTypeFilter ? ` · ${blockTypeFilter}` : ""} · Top {topK}
                </span>
                <span>Enter to ask · Shift+Enter for newline</span>
              </div>

              <form onSubmit={handleFormSubmit} className="flex items-end gap-2">
                <div className="flex-1">
                  <label htmlFor="workbench-question-input" className="sr-only">
                    Ask a question across the freshman textbook modules
                  </label>
                  <textarea
                    id="workbench-question-input"
                    name="question"
                    rows={2}
                    value={inputText}
                    onChange={(e) => setInputText(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                        e.preventDefault();
                        void dispatchQuestion(inputText);
                      }
                    }}
                    placeholder="Ask a curriculum question grounded in History, Physics, Logic, or Emerging Technologies…"
                    className="min-h-13 max-h-40 w-full resize-y rounded-xl border border-[var(--border-hairline)] bg-[var(--paper-card)] px-3.5 py-2.5 text-sm text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)]"
                  />
                </div>

                {isStreaming ? (
                  <button
                    type="button"
                    onClick={() => void stop()}
                    aria-label="Stop response stream"
                    className="inline-flex min-h-11 min-w-11 shrink-0 items-center justify-center gap-1.5 rounded-xl border border-[var(--accent-terracotta)] bg-[var(--accent-terracotta-soft)] px-4 text-xs font-semibold text-[var(--accent-terracotta)]"
                  >
                    <Square className="h-4 w-4" aria-hidden="true" />
                    <span>Stop</span>
                  </button>
                ) : (
                  <button
                    type="submit"
                    disabled={!inputText.trim()}
                    aria-label="Submit textbook query"
                    className="inline-flex min-h-11 min-w-11 shrink-0 items-center justify-center gap-1.5 rounded-xl bg-[var(--accent-terracotta)] px-4 text-xs font-semibold text-white transition hover:bg-[var(--accent-terracotta-hover)] disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    <ArrowUp className="h-4 w-4" aria-hidden="true" />
                    <span>Ask</span>
                  </button>
                )}
              </form>
            </div>
          </div>
        </main>

        {/* Right Docked Evidence Inspector (Desktop xl+) */}
        {desktopInspectorOpen && (
          <aside
            aria-label="Evidence inspector"
            className="hidden w-[396px] shrink-0 border-l border-[var(--border-hairline)] xl:block"
          >
            <EvidenceInspector
              evidence={activeEvidence}
              highlightedChunkId={highlightedChunkId}
              onSelectChunk={(cid) => setHighlightedChunkId(cid)}
            />
          </aside>
        )}
      </div>

      {/* Native Accessible Mobile Session Rail Drawer */}
      <dialog
        ref={mobileRailDialogRef}
        id="session-rail-mobile"
        aria-label="Study sessions and filters"
        onClose={() => setMobileRailOpen(false)}
        onClick={(e) => {
          if (e.target === mobileRailDialogRef.current) {
            setMobileRailOpen(false);
          }
        }}
        className="m-0 h-full max-h-none w-80 max-w-[85vw] border-r border-[var(--border-hairline)] bg-[var(--paper-rail)] p-0 backdrop:bg-black/45 lg:hidden"
      >
        {renderRailContent("mobile", () => setMobileRailOpen(false))}
      </dialog>

      {/* Native Accessible Mobile/Tablet Evidence Inspector Sheet */}
      <dialog
        ref={mobileInspectorDialogRef}
        aria-label="Evidence inspector sheet"
        onClose={() => setMobileInspectorOpen(false)}
        onClick={(e) => {
          if (e.target === mobileInspectorDialogRef.current) {
            setMobileInspectorOpen(false);
          }
        }}
        className="my-0 ml-auto mr-0 h-full max-h-none w-[420px] max-w-[92vw] border-l border-[var(--border-hairline)] bg-[var(--paper-rail)] p-0 backdrop:bg-black/45 xl:hidden"
      >
        <EvidenceInspector
          evidence={activeEvidence}
          highlightedChunkId={highlightedChunkId}
          onSelectChunk={(cid) => setHighlightedChunkId(cid)}
          onCloseMobile={() => setMobileInspectorOpen(false)}
        />
      </dialog>
    </div>
  );
}
