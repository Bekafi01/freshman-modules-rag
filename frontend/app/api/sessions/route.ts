import { NextResponse } from "next/server";

import { buildBackendAuthHeaders, extractBackendError, getBackendApiUrl } from "@/lib/backend";

export async function GET(): Promise<NextResponse> {
  try {
    const headers = await buildBackendAuthHeaders();
    const backendRes = await fetch(`${getBackendApiUrl()}/sessions`, {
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

    return NextResponse.json(await backendRes.json(), { status: 200 });
  } catch {
    return NextResponse.json(
      { detail: "Failed to list chat sessions." },
      { status: 502 }
    );
  }
}

export async function POST(request: Request): Promise<NextResponse> {
  try {
    const body = (await request.json().catch(() => ({}))) as {
      title?: string;
      module_filter?: string | null;
    };
    const headers = await buildBackendAuthHeaders();
    const backendRes = await fetch(`${getBackendApiUrl()}/sessions`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        title: body.title ?? "New Chat",
        module_filter: body.module_filter ?? null,
      }),
    });

    if (!backendRes.ok) {
      return NextResponse.json(
        { detail: await extractBackendError(backendRes) },
        { status: backendRes.status }
      );
    }

    return NextResponse.json(await backendRes.json(), { status: 201 });
  } catch {
    return NextResponse.json(
      { detail: "Failed to create chat session." },
      { status: 502 }
    );
  }
}
