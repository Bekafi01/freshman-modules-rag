"use client";

import { useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { BookOpen, Eye, EyeOff, Loader2, ShieldCheck } from "lucide-react";

import { ThemeToggle } from "@/components/ThemeToggle";
import { CURRICULUM_MODULES } from "@/lib/curriculum";

type AuthFormProps = {
  mode: "login" | "register";
};

export function AuthForm({ mode }: AuthFormProps) {
  const router = useRouter();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const isRegister = mode === "register";
  const heading = isRegister ? "Create Student Account" : "Sign In to Research Workbench";
  const submitLabel = isRegister ? "Create student account" : "Sign in to workbench";

  const handleSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (submitting) {
      return;
    }

    const cleanEmail = email.trim();
    if (!cleanEmail.includes("@")) {
      setErrorMessage("Please enter a valid university or personal email address.");
      return;
    }
    if (isRegister && password.length < 8) {
      setErrorMessage("Password must be at least 8 characters long.");
      return;
    }

    setSubmitting(true);
    setErrorMessage(null);

    try {
      const endpoint = isRegister ? "/api/auth/register" : "/api/auth/login";
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: cleanEmail, password }),
      });

      const data = (await res.json().catch(() => ({}))) as { detail?: string };
      if (!res.ok) {
        setErrorMessage(data.detail ?? `Authentication failed (HTTP ${res.status}).`);
        return;
      }

      router.push("/");
      router.refresh();
    } catch {
      setErrorMessage("Unable to reach the server. Please try again.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen bg-[var(--paper-canvas)] text-[var(--ink-primary)]">
      <a href="#auth-main" className="skip-link">
        Skip to authentication form
      </a>

      <header className="flex min-h-14 items-center justify-between border-b border-[var(--border-hairline)] px-4 py-2 sm:px-8">
        <Link href="/" className="inline-flex items-center gap-2">
          <BookOpen className="h-4 w-4 text-[var(--accent-terracotta)]" aria-hidden="true" />
          <span className="font-serif text-base font-semibold tracking-tight text-[var(--ink-primary)]">
            Freshman Modules Reader
          </span>
        </Link>
        <ThemeToggle />
      </header>

      <main
        id="auth-main"
        className="mx-auto grid max-w-6xl gap-8 px-4 py-10 sm:px-8 lg:grid-cols-12 lg:items-start lg:gap-12 lg:py-16"
      >
        {/* Left Academic Folio Column */}
        <section aria-label="Curriculum overview" className="space-y-6 lg:col-span-7">
          <div className="border-b border-[var(--border-hairline)] pb-6">
            <p className="font-mono text-xs font-medium uppercase tracking-widest text-[var(--accent-terracotta)]">
              Ethiopian University Press · Research Edition
            </p>
            <h1 className="mt-2 font-serif text-3xl font-semibold tracking-tight text-[var(--ink-primary)] sm:text-4xl">
              Grounded Textbook Study with Verified Page Citations
            </h1>
            <p className="mt-3 max-w-[60ch] text-sm leading-relaxed text-[var(--ink-muted)]">
              Retrieve answers exclusively across 678 structure-aware passages from the four official
              MoSHE freshman modules, backed by hybrid pgvector + FTS search, printed page spans,
              and persistent session archives.
            </p>
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            {CURRICULUM_MODULES.map((mod) => (
              <div
                key={mod.id}
                className="rounded-xl border border-[var(--border-hairline)] bg-[var(--paper-card)] p-4"
              >
                <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
                  <span className="font-semibold text-[var(--accent-terracotta)]">{mod.code}</span>
                  <span className="text-[var(--ink-muted)]">{mod.chunksCount} passages</span>
                </div>
                <h2 className="mt-1.5 font-serif text-base font-semibold text-[var(--ink-primary)]">
                  {mod.title}
                </h2>
                <p className="mt-1 text-xs leading-relaxed text-[var(--ink-muted)]">
                  {mod.summary}
                </p>
              </div>
            ))}
          </div>
        </section>

        {/* Right Auth Panel */}
        <section
          aria-labelledby="auth-form-heading"
          className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--paper-card)] p-6 shadow-sm sm:p-7 lg:col-span-5"
        >
          <p className="font-mono text-[11px] font-medium uppercase tracking-wider text-[var(--accent-terracotta)]">
            {isRegister ? "New Student Folio" : "Scholar Sign-In"}
          </p>
          <h2
            id="auth-form-heading"
            className="mt-1 font-serif text-2xl font-semibold tracking-tight text-[var(--ink-primary)]"
          >
            {heading}
          </h2>
          <p className="mt-1.5 text-xs text-[var(--ink-muted)]">
            Session credentials stay inside an <code className="font-mono">HttpOnly</code> cookie.
          </p>

          {errorMessage && (
            <div
              id="auth-error-summary"
              role="alert"
              aria-live="assertive"
              className="mt-5 rounded-lg border border-[var(--accent-terracotta)]/45 bg-[var(--accent-terracotta-soft)] px-3.5 py-2.5 text-sm text-[var(--ink-primary)]"
            >
              {errorMessage}
            </div>
          )}

          <form
            onSubmit={handleSubmit}
            aria-labelledby="auth-form-heading"
            className="mt-5 space-y-4"
            noValidate
          >
            <div className="flex flex-col gap-1.5">
              <label htmlFor="auth-email" className="text-sm font-medium text-[var(--ink-primary)]">
                Email address <span aria-hidden="true" className="text-[var(--accent-terracotta)]">*</span>
              </label>
              <input
                id="auth-email"
                name="email"
                type="email"
                autoComplete="email"
                autoCorrect="off"
                autoCapitalize="none"
                spellCheck={false}
                required
                aria-invalid={errorMessage ? "true" : undefined}
                aria-describedby={errorMessage ? "auth-error-summary" : undefined}
                value={email}
                onChange={(e) => {
                  setEmail(e.target.value);
                  if (errorMessage) {
                    setErrorMessage(null);
                  }
                }}
                placeholder="student@aau.edu.et"
                className="min-h-11 rounded-lg border border-[var(--border-hairline)] bg-[var(--paper-canvas)] px-3.5 py-2 text-base text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)]"
              />
            </div>

            <div className="flex flex-col gap-1.5">
              <label
                htmlFor="auth-password"
                className="text-sm font-medium text-[var(--ink-primary)]"
              >
                Password <span aria-hidden="true" className="text-[var(--accent-terracotta)]">*</span>
              </label>
              {isRegister && (
                <span id="password-hint" className="text-xs text-[var(--ink-muted)]">
                  Minimum 8 characters required for student registration.
                </span>
              )}
              <div className="relative flex items-center">
                <input
                  id="auth-password"
                  name="password"
                  type={showPassword ? "text" : "password"}
                  autoComplete={isRegister ? "new-password" : "current-password"}
                  minLength={isRegister ? 8 : 1}
                  required
                  aria-invalid={errorMessage ? "true" : undefined}
                  aria-describedby={
                    isRegister
                      ? errorMessage
                        ? "password-hint auth-error-summary"
                        : "password-hint"
                      : errorMessage
                        ? "auth-error-summary"
                        : undefined
                  }
                  value={password}
                  onChange={(e) => {
                    setPassword(e.target.value);
                    if (errorMessage) {
                      setErrorMessage(null);
                    }
                  }}
                  className="min-h-11 w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--paper-canvas)] py-2 pl-3.5 pr-11 text-base text-[var(--ink-primary)]"
                />
                <button
                  type="button"
                  aria-pressed={showPassword}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  onClick={() => setShowPassword((prev) => !prev)}
                  className="absolute right-1.5 inline-flex min-h-9 min-w-9 items-center justify-center rounded-md text-[var(--ink-muted)] hover:bg-[var(--paper-hover)] hover:text-[var(--ink-primary)]"
                >
                  {showPassword ? (
                    <EyeOff className="h-4 w-4" aria-hidden="true" />
                  ) : (
                    <Eye className="h-4 w-4" aria-hidden="true" />
                  )}
                </button>
              </div>
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="mt-2 flex min-h-11 w-full items-center justify-center gap-2 rounded-lg bg-[var(--accent-terracotta)] px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-[var(--accent-terracotta-hover)] disabled:cursor-not-allowed disabled:opacity-60"
            >
              {submitting ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  <span>Verifying…</span>
                </>
              ) : (
                <>
                  <ShieldCheck className="h-4 w-4" aria-hidden="true" />
                  <span>{submitLabel}</span>
                </>
              )}
            </button>
          </form>

          <p className="mt-6 border-t border-[var(--border-hairline)] pt-4 text-center text-xs text-[var(--ink-muted)]">
            {isRegister ? (
              <>
                Already registered?{" "}
                <Link
                  href="/login"
                  className="font-semibold text-[var(--accent-cobalt)] underline-offset-4 hover:underline"
                >
                  Sign in to workbench
                </Link>
              </>
            ) : (
              <>
                Need an account?{" "}
                <Link
                  href="/register"
                  className="font-semibold text-[var(--accent-cobalt)] underline-offset-4 hover:underline"
                >
                  Create a student account
                </Link>
              </>
            )}
          </p>
        </section>
      </main>
    </div>
  );
}
