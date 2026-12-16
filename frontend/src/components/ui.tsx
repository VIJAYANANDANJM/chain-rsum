import { Loader2, X } from "lucide-react";
import type { ButtonHTMLAttributes, ReactNode } from "react";
import { cx } from "../lib/util";

type Variant = "primary" | "secondary" | "ghost" | "danger";

const VARIANTS: Record<Variant, string> = {
  primary:
    "bg-accent text-accent-fg border border-black/10 shadow-[var(--shadow-xs)] hover:bg-accent-hover active:scale-[0.985]",
  secondary:
    "bg-elevated text-fg border border-line shadow-[var(--shadow-xs)] hover:bg-panel hover:border-line-strong active:scale-[0.985]",
  ghost:
    "bg-transparent text-muted border border-transparent hover:bg-panel-2/80 hover:text-fg active:scale-[0.985]",
  danger:
    "bg-elevated text-danger border border-line shadow-[var(--shadow-xs)] hover:bg-danger-soft hover:border-danger/30 active:scale-[0.985]",
};

export function LogoMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={cx("size-5 shrink-0", className)} aria-hidden="true">
      <circle cx="9.5" cy="16" r="3.5" fill="var(--accent)" />
      <circle cx="22.5" cy="10" r="3" fill="currentColor" opacity="0.88" />
      <circle cx="22.5" cy="22" r="3" fill="currentColor" opacity="0.55" />
      <path
        d="M12.7 14.7 L19.6 11.2 M12.7 17.3 L19.6 20.8"
        stroke="currentColor"
        strokeWidth="1.9"
        strokeLinecap="round"
        opacity="0.75"
      />
    </svg>
  );
}

export function Button({
  variant = "secondary",
  size = "md",
  className,
  children,
  loading,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: Variant;
  size?: "sm" | "md";
  loading?: boolean;
}) {
  return (
    <button
      {...rest}
      disabled={rest.disabled || loading}
      className={cx(
        "inline-flex items-center justify-center gap-1.5 rounded-lg font-medium transition-all duration-150",
        "disabled:opacity-45 disabled:cursor-not-allowed disabled:active:scale-100 cursor-pointer whitespace-nowrap",
        size === "sm" ? "h-8 px-2.5 text-[12.5px]" : "h-9 px-3.5 text-[13.5px]",
        VARIANTS[variant],
        className,
      )}
    >
      {loading && <Loader2 className="size-3.5 animate-spin" />}
      {children}
    </button>
  );
}

export function IconButton({
  label,
  className,
  children,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { label: string }) {
  return (
    <button
      {...rest}
      aria-label={label}
      title={label}
      className={cx(
        "inline-flex size-8 items-center justify-center rounded-lg text-muted transition-all duration-150",
        "hover:bg-panel-2/90 hover:text-fg active:scale-95 cursor-pointer disabled:opacity-40",
        className,
      )}
    >
      {children}
    </button>
  );
}

export function Badge({
  tone = "neutral",
  children,
  className,
}: {
  tone?: "neutral" | "accent" | "ok" | "warn" | "danger" | "rsum";
  children: ReactNode;
  className?: string;
}) {
  const tones = {
    neutral: "bg-panel-2/90 text-muted border-line",
    accent: "bg-accent-soft text-accent border-accent/20",
    ok: "bg-ok-soft text-ok border-ok/20",
    warn: "bg-warn-soft text-warn border-warn/20",
    danger: "bg-danger-soft text-danger border-danger/20",
    rsum: "bg-rsum text-rsum-line border-rsum-line/25",
  };
  return (
    <span
      className={cx(
        "inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[10.5px] font-medium leading-none tracking-[0.01em]",
        tones[tone],
        className,
      )}
    >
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
    <div className="pointer-events-none fixed right-4 top-14 z-50 flex w-84 max-w-[calc(100vw-2rem)] flex-col gap-2" aria-live="polite">
      {toasts.map((t) => (
        <div
          key={t.id}
          className="animate-enter pointer-events-auto flex items-start gap-2.5 rounded-xl border border-line bg-elevated/95 px-3.5 py-2.5 text-[13px] shadow-[var(--shadow-md)] backdrop-blur-md"
        >
          <span
            className={cx(
              "mt-1.5 size-2 shrink-0 rounded-full",
              t.tone === "ok" ? "bg-ok" : t.tone === "danger" ? "bg-danger" : "bg-accent",
            )}
          />
          <span className="flex-1 leading-snug text-fg">{t.text}</span>
          <button
            onClick={() => dismiss(t.id)}
            className="mt-0.5 rounded p-0.5 text-muted hover:bg-panel-2 hover:text-fg cursor-pointer"
            aria-label="Dismiss"
          >
            <X className="size-3.5" />
          </button>
        </div>
      ))}
    </div>
  );
}
