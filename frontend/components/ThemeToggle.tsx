"use client";

import { useSyncExternalStore } from "react";
import { Moon, Sun } from "lucide-react";

export type RagTheme = "light" | "dark";

const STORAGE_KEY = "rag-theme";
const LOCAL_EVENT = "rag-theme-change";

function applyThemeToDom(theme: RagTheme): void {
  document.documentElement.dataset.theme = theme;
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) {
    meta.setAttribute("content", theme);
  }
}

function subscribeTheme(onStoreChange: () => void): () => void {
  const onStorage = (event: StorageEvent) => {
    if (event.key === STORAGE_KEY) {
      applyThemeToDom(getThemeSnapshot());
      onStoreChange();
    }
  };
  window.addEventListener("storage", onStorage);
  window.addEventListener(LOCAL_EVENT, onStoreChange);
  return () => {
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(LOCAL_EVENT, onStoreChange);
  };
}

function getThemeSnapshot(): RagTheme {
  try {
    return localStorage.getItem(STORAGE_KEY) === "dark" ? "dark" : "light";
  } catch {
    return "light";
  }
}

function getServerThemeSnapshot(): RagTheme {
  return "light";
}

export function ThemeToggle() {
  const theme = useSyncExternalStore(
    subscribeTheme,
    getThemeSnapshot,
    getServerThemeSnapshot
  );

  const handleToggle = () => {
    const next: RagTheme = theme === "light" ? "dark" : "light";
    applyThemeToDom(next);
    try {
      localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Safe no-op when storage is blocked
    }
    window.dispatchEvent(new Event(LOCAL_EVENT));
  };

  const isDark = theme === "dark";

  return (
    <button
      type="button"
      onClick={handleToggle}
      aria-pressed={isDark}
      aria-label={
        isDark
          ? "Switch to Archival Paper light theme"
          : "Switch to Night Library dark theme"
      }
      className="inline-flex min-h-9 items-center gap-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--paper-card)] px-2.5 py-1.5 text-xs font-medium text-[var(--ink-primary)] transition hover:bg-[var(--paper-hover)]"
    >
      {isDark ? (
        <>
          <Sun className="h-3.5 w-3.5 text-[var(--accent-amber)]" aria-hidden="true" />
          <span className="hidden sm:inline">Archival Paper</span>
        </>
      ) : (
        <>
          <Moon className="h-3.5 w-3.5 text-[var(--ink-muted)]" aria-hidden="true" />
          <span className="hidden sm:inline">Night Library</span>
        </>
      )}
    </button>
  );
}
