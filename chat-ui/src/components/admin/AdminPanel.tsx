// src/components/admin/AdminPanel.tsx
"use client";

import Link from "next/link";
import UsersPanel from "./UsersPanel";
import type { User } from "@/lib/types";

export default function AdminPanel({ user }: { user: User }) {
  return (
    <div className="min-h-screen px-6 py-8 md:px-12">
      {/* Header */}
      <div className="mb-8 flex items-center justify-between">
        <div>
          <Link
            href="/"
            className="mb-3 inline-flex items-center gap-1.5 text-xs text-slate/60 hover:text-ember transition-colors"
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="m15 18-6-6 6-6" /></svg>
            Back to app
          </Link>
          <h1 className="font-display text-3xl text-ink">Admin panel</h1>
          <p className="mt-1 text-sm text-slate/60">Signed in as <span className="font-medium text-ink">{user.email}</span></p>
        </div>
      </div>

      {/* Panel content */}
      <div className="panel rounded-2xl p-6">
        <UsersPanel />
      </div>
    </div>
  );
}
