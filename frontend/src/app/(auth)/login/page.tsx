"use client";

import { useState, useEffect, useRef } from "react";
import Link from "next/link";
import { Activity, Loader2, PlayCircle } from "lucide-react";
import { useRouter } from "next/navigation";
import { CareAI } from "@/lib/api";

// The public demo account, seeded by backend/scripts/seed_demo_account.py.
//
// Yes, this password is in the client bundle. It is also in the README: the
// account exists to be signed into by strangers, holds nothing but synthetic
// patients, and is rebuilt by the seed script whenever a visitor changes it.
// A credential that is published on purpose is not a leaked credential - and
// routing it through the backend instead would only move the same public
// string behind an endpoint anyone can call.
const DEMO_EMAIL = "demo@careai.app";
const DEMO_PASSWORD = "CareAI-Demo-2026!";

// The API sleeps on Render's free tier and takes roughly a minute to wake,
// measured at 38.6 s from cold. A button that sits and spins through that
// reads as broken, so after this long it says what is actually happening.
const COLD_START_NOTICE_MS = 6000;

export default function LoginPage() {
  const router = useRouter();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [isDemoLoading, setIsDemoLoading] = useState(false);
  const [waking, setWaking] = useState(false);
  const wakeTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    // Check if already authenticated by pinging the profile endpoint
    import("@/lib/api").then(({ CareAI }) =>
      CareAI.getProfile()
        .then(() => router.push("/dashboard"))
        .catch(() => {/* not logged in, stay on page */})
    );
  }, [router]);

  // Clear the cold-start notice timer if the page goes away mid-login.
  useEffect(() => () => {
    if (wakeTimer.current) clearTimeout(wakeTimer.current);
  }, []);

  const signIn = async (
    username: string,
    secret: string,
    setBusy: (busy: boolean) => void,
  ) => {
    setError("");
    setBusy(true);
    wakeTimer.current = setTimeout(() => setWaking(true), COLD_START_NOTICE_MS);

    try {
      const params = new URLSearchParams();
      params.append("username", username);
      params.append("password", secret);

      await CareAI.login(params);
      router.push("/dashboard");
    } catch (err: any) {
      setError(err.message || "Invalid credentials. Please try again.");
    } finally {
      if (wakeTimer.current) clearTimeout(wakeTimer.current);
      setWaking(false);
      setBusy(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await signIn(email, password, setIsLoading);
  };

  const handleDemo = () => signIn(DEMO_EMAIL, DEMO_PASSWORD, setIsDemoLoading);

  const busy = isLoading || isDemoLoading;

  return (
    <div className="min-h-[calc(100vh-4rem)] flex flex-col justify-center items-center p-4">
      <div className="w-full max-w-md bg-white border border-slate-200 rounded-2xl shadow-xl overflow-hidden animate-in fade-in zoom-in-95 duration-500">
        <div className="bg-blue-600 p-8 text-center text-white">
          <div className="bg-white/20 p-3 rounded-2xl inline-block mb-3">
             <Activity className="h-8 w-8 text-white" />
          </div>
          <h1 className="text-2xl font-bold tracking-tight">Welcome Back</h1>
          <p className="text-blue-100 mt-1 text-sm">Securely log into CareAI</p>
        </div>
        
        {/* Most people arriving here came from a link and have no account.
            Asking them to register before they can see anything loses them,
            so the demo is the first thing on the card, not a footnote. */}
        <div className="px-8 pt-8">
          {/* One error slot for both buttons. A demo failure reported down
              inside the form would be below the button that caused it. */}
          {error && (
            <div className="bg-red-50 text-red-600 text-sm p-3 rounded-lg border border-red-100 font-medium mb-5">
              {error}
            </div>
          )}

          <button
            type="button"
            onClick={handleDemo}
            disabled={busy}
            className="w-full bg-emerald-600 text-white rounded-lg py-3 font-semibold shadow hover:bg-emerald-700 hover:shadow-md transition-all flex items-center justify-center gap-2 disabled:opacity-70"
          >
            {isDemoLoading ? (
              <Loader2 className="h-5 w-5 animate-spin" />
            ) : (
              <>
                <PlayCircle className="h-5 w-5" />
                Try the live demo
              </>
            )}
          </button>
          <p className="text-center text-xs text-slate-500 mt-2">
            Four years of one synthetic patient&apos;s lab reports. No sign-up, no real data.
          </p>

          {waking && (
            <p className="text-center text-xs text-amber-700 bg-amber-50 border border-amber-100 rounded-lg p-2 mt-3">
              Waking the server — it sleeps when idle on the free tier, so the
              first request takes up to a minute.
            </p>
          )}

          <div className="flex items-center gap-3 mt-6">
            <div className="h-px bg-slate-200 flex-1" />
            <span className="text-xs text-slate-400 font-medium">or sign in</span>
            <div className="h-px bg-slate-200 flex-1" />
          </div>
        </div>

        <form onSubmit={handleSubmit} className="px-8 pb-8 pt-5 space-y-5">
          <div className="space-y-1">
            <label className="text-sm font-semibold text-slate-700">Email Address</label>
            <input 
              type="email" 
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full border border-slate-300 rounded-lg px-4 py-2.5 focus:ring-2 focus:ring-blue-600 focus:border-transparent outline-none transition-all"
              placeholder="you@example.com"
            />
          </div>

          <div className="space-y-1">
            <label className="text-sm font-semibold text-slate-700">Password</label>
            <input 
              type="password" 
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full border border-slate-300 rounded-lg px-4 py-2.5 focus:ring-2 focus:ring-blue-600 focus:border-transparent outline-none transition-all"
              placeholder="••••••••"
            />
          </div>

          <button 
            type="submit"
            disabled={busy}
            className="w-full bg-blue-600 text-white rounded-lg py-3 font-semibold shadow hover:bg-blue-700 hover:shadow-md transition-all flex items-center justify-center disabled:opacity-70 mt-4"
          >
            {isLoading ? <Loader2 className="h-5 w-5 animate-spin" /> : "Sign In securely"}
          </button>

          <p className="text-center text-sm text-slate-500 mt-6">
            Don't have an account?{" "}
            <Link href="/register" className="text-blue-600 font-semibold hover:underline">
              Register here
            </Link>
          </p>
        </form>
      </div>
    </div>
  );
}
