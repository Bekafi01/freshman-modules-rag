import { NextResponse } from "next/server";

import { buildBackendAuthHeaders, extractBackendError, getBackendApiUrl } from "@/lib/backend";

type RouteContext = {
  params: Promise<{ sessionId: string }>;
};

export async function GET(_request: Request, context: RouteContext): Promise<NextResponse> {
  const { sessionId } = await context.params;
  try {
    const headers = await buildBackendAuthHeaders();
    const backendRes = await fetch(
      `${getBackendApiUrl()}/sessions/${encodeURIComponent(sessionId)}`,
      {
        method: "GET",
        headers,
        cache: "no-store",
      }
    );
    if (!backendRes.ok) {
      return NextResponse.json(
        { detail: await extractBackendError(backendRes) },
        { status: backendRes.status }
      );
    }
    return NextResponse.json(await backendRes.json(), { status: 200 });
  } catch {
    return NextResponse.json(
      { detail: "Failed to fetch chat session." },
      { status: 502 }
    );
  }
}

export async function DELETE(_request: Request, context: RouteContext): Promise<NextResponse> {
  const { sessionId } = await context.params;
  try {
    const headers = await buildBackendAuthHeaders();
    const backendRes = await fetch(
      `${getBackendApiUrl()}/sessions/${encodeURIComponent(sessionId)}`,
      {
        method: "DELETE",
        headers,
      }
    );
    if (!backendRes.ok) {
      return NextResponse.json(
        { detail: await extractBackendError(backendRes) },
        { status: backendRes.status }
      );
    }
    return new NextResponse(null, { status: 204 });
  } catch {
    return NextResponse.json(
      { detail: "Failed to delete chat session." },
      { status: 502 }
    );
  }
}
