import { NextResponse } from "next/server";

import { buildBackendAuthHeaders, extractBackendError, getBackendApiUrl } from "@/lib/backend";

export async function GET(): Promise<NextResponse> {
  try {
    const headers = await buildBackendAuthHeaders();
    const backendRes = await fetch(`${getBackendApiUrl()}/auth/me`, {
      method: "GET",
      headers,
      cache: "no-store",
    });

    if (!backendRes.ok) {
      return NextResponse.json(
        { detail: await extractBackendError(backendRes) },
        { status: backendRes.status }
      );
    }

    const user = await backendRes.json();
    return NextResponse.json(user, { status: 200 });
  } catch {
    return NextResponse.json(
      { detail: "Failed to fetch profile from backend." },
      { status: 502 }
    );
  }
}
