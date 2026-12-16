import { Lock, Sparkles } from "lucide-react";
import { useState, type FormEvent } from "react";
import { api, ApiError } from "../lib/api";
import type { User } from "../lib/types";
import { cx } from "../lib/util";
import { Button, LogoMark } from "./ui";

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

  const input =
    "h-10 w-full rounded-xl border border-line bg-bg px-3.5 text-[13.5px] text-fg placeholder:text-muted-soft " +
    "transition-all duration-150 focus:border-accent focus:bg-elevated focus:ring-3 focus:ring-accent/15 focus:outline-none";

  return (
    <div className="relative flex min-h-full items-center justify-center overflow-hidden bg-bg px-4 py-12">
      {/* Ambient subtle radial lighting */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0"
        style={{
          background:
            "radial-gradient(600px 400px at 50% 18%, rgba(196, 107, 78, 0.10), transparent 70%)",
        }}
      />

      <div className="animate-enter relative w-full max-w-[400px]">
        <div className="mb-7 text-center">
          <div className="mx-auto mb-4 inline-flex size-12 items-center justify-center rounded-2xl border border-line bg-elevated text-fg shadow-[var(--shadow-sm)]">
            <LogoMark className="size-6" />
          </div>
          <h1 className="font-serif text-[34px] leading-[1.1] tracking-[-0.02em] text-fg">
            ChainRsum
          </h1>
          <p className="mt-2 text-[13.5px] leading-relaxed text-muted">
            Long-term dialogue memory that evolves version by version, without overwriting history.
          </p>
        </div>

        <form
          onSubmit={submit}
          className="rounded-2xl border border-line bg-elevated p-6 shadow-[var(--shadow-lg)]"
        >
          <div role="tablist" aria-label="Account action" className="mb-5 grid grid-cols-2 rounded-xl bg-panel p-1 border border-line/70">
            {(
              [
                ["login", "Log in"],
                ["register", "Create account"],
              ] as const
            ).map(([m, label]) => (
              <button
                key={m}
                type="button"
                role="tab"
                aria-selected={mode === m}
                onClick={() => {
                  setMode(m);
                  setError("");
                }}
                className={cx(
                  "h-8 rounded-lg text-[12.5px] font-medium transition-all duration-150 cursor-pointer",
                  mode === m
                    ? "bg-elevated text-fg shadow-[var(--shadow-xs)]"
                    : "text-muted hover:text-fg",
                )}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="space-y-3.5">
            <label className="block space-y-1.5">
              <span className="block text-[12px] font-medium text-muted">Username</span>
              <input
                className={input}
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="Enter your username"
                autoComplete="username"
                autoFocus
                required
              />
            </label>
            <label className="block space-y-1.5">
              <span className="flex items-center justify-between text-[12px] font-medium text-muted">
                <span>Password</span>
                {mode === "register" && <span className="text-[11px] font-normal">At least 8 characters</span>}
              </span>
              <input
                className={input}
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••"
                autoComplete={mode === "login" ? "current-password" : "new-password"}
                required
                minLength={mode === "register" ? 8 : undefined}
              />
            </label>
          </div>

          {error && (
            <p className="mt-3.5 rounded-lg border border-danger/25 bg-danger-soft px-3 py-2 text-[12.5px] text-danger" role="alert">
              {error}
            </p>
          )}

          <Button variant="primary" className="mt-5 h-10 w-full rounded-xl text-[13.5px]" type="submit" loading={busy}>
            <Sparkles className="size-3.5" />
            {mode === "login" ? "Continue to workspace" : "Create workspace account"}
          </Button>
        </form>

        <div className="mt-5 flex items-center justify-center gap-1.5 text-[12px] text-muted">
          <Lock className="size-3" />
          <span>Accounts and memory stay local to this machine.</span>
        </div>
      </div>
    </div>
  );
}
