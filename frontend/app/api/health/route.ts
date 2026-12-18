import { NextResponse } from "next/server";

import { getBackendApiUrl } from "@/lib/backend";

export async function GET(): Promise<NextResponse> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 5000);
  try {
    const res = await fetch(`${getBackendApiUrl()}/health`, {
      cache: "no-store",
      signal: controller.signal,
    });
    if (!res.ok) {
      return NextResponse.json(
        { status: "waking", detail: `Backend returned HTTP ${res.status}` },
        { status: res.status }
      );
    }
    const data = await res.json();
    return NextResponse.json(data, { status: 200 });
  } catch {
    return NextResponse.json(
      { status: "waking", detail: "Backend is waking up or unreachable." },
      { status: 503 }
    );
  } finally {
    clearTimeout(timeout);
  }
}
