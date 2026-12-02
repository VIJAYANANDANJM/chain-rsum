import { useState, type FormEvent } from "react";
import { api, ApiError } from "../lib/api";
import type { User } from "../lib/types";
import { Button } from "./ui";

export function AuthPage({ onAuth }: { onAuth: (u: User) => void }) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      onAuth(await api<User>(`/auth/${mode}`, { method: "POST", json: { username, password } }));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not reach the server.");
    } finally {
      setBusy(false);
    }
  }

  const input = "h-10 w-full rounded-lg border border-line bg-bg px-3 text-sm text-fg placeholder:text-muted focus:border-accent focus:outline-none";
  return (
    <div className="flex min-h-full items-center justify-center bg-bg px-4">
      <div className="w-full max-w-sm">
        <div className="mb-8 text-center">
          <div className="mx-auto mb-4 flex size-10 items-center justify-center rounded-xl bg-fg text-bg">
            <svg viewBox="0 0 32 32" className="size-6" aria-hidden><circle cx="10" cy="16" r="3.5" fill="currentColor" /><circle cx="22" cy="16" r="3.5" fill="currentColor" /><rect x="12" y="15" width="8" height="2" fill="currentColor" /></svg>
          </div>
          <h1 className="text-xl font-semibold">ChainRsum</h1>
          <p className="mt-1 text-sm text-muted">An assistant that remembers you, version by version.</p>
        </div>
        <form onSubmit={submit} className="space-y-3 rounded-2xl border border-line p-6">
          <h2 className="text-base font-medium">{mode === "login" ? "Log in" : "Create an account"}</h2>
          <label className="block space-y-1">
            <span className="text-[13px] text-muted">Username</span>
            <input className={input} value={username} onChange={(e) => setUsername(e.target.value)}
              autoComplete="username" autoFocus required />
          </label>
          <label className="block space-y-1">
            <span className="text-[13px] text-muted">Password</span>
            <input className={input} type="password" value={password} onChange={(e) => setPassword(e.target.value)}
              autoComplete={mode === "login" ? "current-password" : "new-password"} required
              minLength={mode === "register" ? 8 : undefined} />
          </label>
          {error && <p className="text-[13px] text-danger" role="alert">{error}</p>}
          <Button variant="primary" className="w-full" type="submit" loading={busy}>
            {mode === "login" ? "Log in" : "Create account"}
          </Button>
        </form>
        <p className="mt-4 text-center text-[13px] text-muted">
          {mode === "login" ? "New here? " : "Already have an account? "}
          <button className="text-accent hover:underline cursor-pointer"
            onClick={() => { setMode(mode === "login" ? "register" : "login"); setError(""); }}>
            {mode === "login" ? "Create an account" : "Log in"}
          </button>
        </p>
        <p className="mt-6 text-center text-[12px] text-muted">Accounts are stored locally on this machine.</p>
      </div>
    </div>
  );
}
