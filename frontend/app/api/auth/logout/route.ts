import { NextResponse } from "next/server";

import { AUTH_COOKIE_NAME } from "@/lib/backend";

export async function POST(): Promise<NextResponse> {
  const response = NextResponse.json({ status: "logged_out" }, { status: 200 });
  response.cookies.set(AUTH_COOKIE_NAME, "", {
    httpOnly: true,
    sameSite: "lax",
    secure: process.env.NODE_ENV === "production",
    path: "/",
    maxAge: 0,
  });
  return response;
}
