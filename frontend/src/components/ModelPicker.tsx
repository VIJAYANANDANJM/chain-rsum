import { Check, ChevronDown, Search } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { Catalogue, ModelChoice } from "../lib/types";
import { cx } from "../lib/util";
import { Badge } from "./ui";

/** Provider + model dropdown docked inside the composer toolbar. */
export function ModelPicker({
  catalogue,
  value,
  onChange,
}: {
  catalogue: Catalogue | null;
  value: ModelChoice | null;
  onChange: (c: ModelChoice) => void;
}) {
  const [open, setOpen] = useState(false);
  const [filter, setFilter] = useState("");
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(false);
    };
    const esc = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", esc);
    };
  }, [open]);

  const current =
    value &&
    catalogue?.providers
      .find((p) => p.id === value.provider)
      ?.models.find((m) => m.id === value.model);
  const providerLabel = catalogue?.providers.find((p) => p.id === value?.provider)?.label ?? value?.provider;

  return (
    <div className="relative" ref={ref}>
      <button
        type="button"
        onClick={() => setOpen(!open)}
        aria-haspopup="listbox"
        aria-expanded={open}
        className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[12.5px] text-muted transition-colors hover:bg-panel-2/75 hover:text-fg cursor-pointer"
      >
        <span className="font-medium text-fg">{value?.model ?? "Choose a model"}</span>
        {providerLabel && <span className="hidden text-muted-soft sm:inline">· {providerLabel}</span>}
        {current && current.status !== "ok" && (
          <Badge tone="danger">{current.status === "quota" ? "daily limit" : "unavailable"}</Badge>
        )}
        <ChevronDown className={cx("size-3.5 transition-transform duration-150", open && "rotate-180")} />
      </button>

      {open && catalogue && (
        <div
          role="listbox"
          className="animate-modal absolute bottom-full left-0 z-30 mb-2 max-h-96 w-84 overflow-y-auto scroll-thin rounded-2xl border border-line bg-elevated p-2 shadow-[var(--shadow-lg)]"
        >
          <div className="sticky top-0 mb-1.5 flex items-center gap-2 rounded-xl border border-line bg-bg px-2.5 focus-within:border-accent">
            <Search className="size-3.5 text-muted" />
            <input
              autoFocus
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Filter models…"
              className="h-8 w-full bg-transparent text-[12.5px] text-fg placeholder:text-muted-soft focus:outline-none"
            />
          </div>
          {catalogue.providers.map((p) => {
            const models = p.models.filter((m) => m.id.toLowerCase().includes(filter.toLowerCase()));
            if (!models.length && !p.error) return null;
            return (
              <div key={p.id} className="py-1">
                <div className="px-2.5 py-1 text-[10.5px] font-semibold uppercase tracking-[0.06em] text-muted-soft">
                  {p.label}
                </div>
                {p.error && <div className="px-2.5 py-1 text-[12px] text-danger">{p.error}</div>}
                {models.map((m) => {
                  const sel = value?.provider === p.id && value?.model === m.id;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      role="option"
                      aria-selected={sel}
                      onClick={() => {
                        onChange({ provider: p.id, model: m.id });
                        setOpen(false);
                      }}
                      title={m.note || undefined}
                      className={cx(
                        "flex w-full items-center gap-2 rounded-xl px-2.5 py-1.5 text-left text-[12.5px] transition-colors cursor-pointer",
                        sel ? "bg-accent-soft text-fg" : "hover:bg-panel-2/75",
                        m.status !== "ok" && "text-muted",
                      )}
                    >
                      <span className="flex-1 truncate font-mono text-[12px]">{m.id}</span>
                      {m.status === "quota" && <Badge tone="danger">limit</Badge>}
                      {m.status === "unavailable" && <Badge tone="danger">unavailable</Badge>}
                      {sel && <Check className="size-3.5 shrink-0 text-accent" />}
                    </button>
                  );
                })}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
