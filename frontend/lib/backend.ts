import { cookies } from "next/headers";

export const AUTH_COOKIE_NAME = "rag_token";

export function getBackendApiUrl(): string {
  const raw = process.env.BACKEND_API_URL?.trim();
  if (raw && raw.length > 0) {
    return raw.replace(/\/+$/, "");
  }
  return "http://127.0.0.1:8000";
}

export async function getAuthToken(): Promise<string | null> {
  const cookieStore = await cookies();
  const token = cookieStore.get(AUTH_COOKIE_NAME)?.value?.trim();
  return token && token.length > 0 ? token : null;
}

export async function buildBackendAuthHeaders(
  extraHeaders?: Record<string, string>
): Promise<Record<string, string>> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(extraHeaders ?? {}),
  };
  const token = await getAuthToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  return headers;
}

export async function extractBackendError(response: Response): Promise<string> {
  const rawText = await response.text().catch(() => "");
  if (!rawText) {
    return `Backend request failed with HTTP ${response.status}.`;
  }
  try {
    const parsed = JSON.parse(rawText) as { detail?: unknown; error?: unknown };
    if (typeof parsed.detail === "string" && parsed.detail.trim().length > 0) {
      return parsed.detail;
    }
    if (typeof parsed.error === "string" && parsed.error.trim().length > 0) {
      return parsed.error;
    }
  } catch {
    // Fall back to plain text body below
  }
  return rawText.slice(0, 300);
}

export function authCookieOptions(maxAgeSeconds = 60 * 60 * 24) {
  return {
    name: AUTH_COOKIE_NAME,
    httpOnly: true,
    sameSite: "lax" as const,
    secure: process.env.NODE_ENV === "production",
    path: "/",
    maxAge: maxAgeSeconds,
  };
}
