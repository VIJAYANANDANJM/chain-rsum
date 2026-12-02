import { Loader2, X } from "lucide-react";
import type { ButtonHTMLAttributes, ReactNode } from "react";
import { cx } from "../lib/util";

type Variant = "primary" | "secondary" | "ghost" | "danger";

const VARIANTS: Record<Variant, string> = {
  primary: "bg-accent text-accent-fg hover:opacity-90 border border-transparent",
  secondary: "bg-bg text-fg border border-line hover:bg-panel-2",
  ghost: "bg-transparent text-fg border border-transparent hover:bg-panel-2",
  danger: "bg-bg text-danger border border-line hover:bg-panel-2",
};

export function Button({ variant = "secondary", size = "md", className, children, loading, ...rest }:
  ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: "sm" | "md"; loading?: boolean }) {
  return (
    <button
      {...rest}
      disabled={rest.disabled || loading}
      className={cx(
        "inline-flex items-center justify-center gap-1.5 rounded-lg font-medium transition-colors",
        "disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer whitespace-nowrap",
        size === "sm" ? "h-8 px-2.5 text-[13px]" : "h-9 px-3.5 text-sm",
        VARIANTS[variant], className)}
    >
      {loading && <Loader2 className="size-4 animate-spin" />}
      {children}
    </button>
  );
}

export function IconButton({ label, className, children, ...rest }:
  ButtonHTMLAttributes<HTMLButtonElement> & { label: string }) {
  return (
    <button
      {...rest}
      aria-label={label}
      title={label}
      className={cx("inline-flex size-8 items-center justify-center rounded-lg text-muted",
        "hover:bg-panel-2 hover:text-fg transition-colors cursor-pointer disabled:opacity-40", className)}
    >
      {children}
    </button>
  );
}

export function Badge({ tone = "neutral", children, className }:
  { tone?: "neutral" | "accent" | "ok" | "warn" | "danger"; children: ReactNode; className?: string }) {
  const tones = {
    neutral: "bg-panel-2 text-muted",
    accent: "bg-accent-soft text-accent",
    ok: "text-ok bg-panel-2",
    warn: "text-warn bg-panel-2",
    danger: "text-danger bg-panel-2",
  };
  return (
    <span className={cx("inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-medium",
      tones[tone], className)}>
      {children}
    </span>
  );
}

export function Spinner({ className }: { className?: string }) {
  return <Loader2 className={cx("size-4 animate-spin text-muted", className)} />;
}

export interface Toast {
  id: number;
  tone: "ok" | "danger" | "neutral";
  text: string;
}

export function Toasts({ toasts, dismiss }: { toasts: Toast[]; dismiss: (id: number) => void }) {
  return (
    <div className="pointer-events-none fixed right-4 top-14 z-50 flex w-80 flex-col gap-2" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id}
          className="pointer-events-auto flex items-start gap-2 rounded-xl border border-line bg-bg px-3 py-2.5 text-[13px] shadow-sm">
          <span className={cx("mt-1 size-2 shrink-0 rounded-full",
            t.tone === "ok" ? "bg-ok" : t.tone === "danger" ? "bg-danger" : "bg-muted")} />
          <span className="flex-1">{t.text}</span>
          <button onClick={() => dismiss(t.id)} className="text-muted hover:text-fg cursor-pointer" aria-label="Dismiss">
            <X className="size-3.5" />
          </button>
        </div>
      ))}
    </div>
  );
}
