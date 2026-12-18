import { NextResponse } from "next/server";

import { authCookieOptions, extractBackendError, getBackendApiUrl } from "@/lib/backend";
import type { UserProfile } from "@/lib/types";

export async function POST(request: Request): Promise<NextResponse> {
  try {
    const body = (await request.json()) as { email?: string; password?: string };
    const backendRes = await fetch(`${getBackendApiUrl()}/auth/register`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        email: body.email ?? "",
        password: body.password ?? "",
        role: "student",
      }),
    });

    if (!backendRes.ok) {
      return NextResponse.json(
        { detail: await extractBackendError(backendRes) },
        { status: backendRes.status }
      );
    }

    const data = (await backendRes.json()) as {
      access_token: string;
      user: UserProfile;
    };
    const response = NextResponse.json({ user: data.user }, { status: 201 });
    const opts = authCookieOptions();
    response.cookies.set(opts.name, data.access_token, opts);
    return response;
  } catch {
    return NextResponse.json(
      { detail: "Failed to reach registration backend." },
      { status: 502 }
    );
  }
}
