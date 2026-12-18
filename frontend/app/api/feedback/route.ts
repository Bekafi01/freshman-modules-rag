import { NextResponse } from "next/server";

import { buildBackendAuthHeaders, extractBackendError, getBackendApiUrl } from "@/lib/backend";

export async function POST(request: Request): Promise<NextResponse> {
  try {
    const body = (await request.json()) as {
      trace_id?: string;
      rating?: -1 | 1;
      category?: string | null;
      comment?: string | null;
      session_id?: string | null;
    };
    const headers = await buildBackendAuthHeaders();
    const backendRes = await fetch(`${getBackendApiUrl()}/feedback`, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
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
      { detail: "Failed to submit feedback." },
      { status: 502 }
    );
  }
}
