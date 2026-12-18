import type { Metadata } from "next";
import { IBM_Plex_Mono, Newsreader, Plus_Jakarta_Sans } from "next/font/google";
import "./globals.css";

const newsreader = Newsreader({
  variable: "--font-serif",
  subsets: ["latin"],
  display: "swap",
});

const plusJakartaSans = Plus_Jakarta_Sans({
  variable: "--font-sans",
  subsets: ["latin"],
  display: "swap",
});

const ibmPlexMono = IBM_Plex_Mono({
  variable: "--font-mono",
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "Freshman Modules Reader — MoSHE Curriculum Workbench",
  description:
    "Editorial citation-verified research assistant for Ethiopian university freshman modules powered by Neon Postgres & hybrid RAG.",
};

const THEME_INIT_SCRIPT = `(function(){try{var t=localStorage.getItem("rag-theme");var m=document.querySelector('meta[name="color-scheme"]');if(t==="dark"){document.documentElement.dataset.theme="dark";if(m)m.setAttribute("content","dark");}else{document.documentElement.dataset.theme="light";if(m)m.setAttribute("content","light");}}catch(e){document.documentElement.dataset.theme="light";}})();`;

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${newsreader.variable} ${plusJakartaSans.variable} ${ibmPlexMono.variable} h-full antialiased`}
    >
      <head>
        <meta name="color-scheme" content="light" />
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
      </head>
      <body className="min-h-full bg-[var(--paper-canvas)] text-[var(--ink-primary)] font-sans selection:bg-[var(--accent-terracotta-soft)]">
        {children}
      </body>
    </html>
  );
}
