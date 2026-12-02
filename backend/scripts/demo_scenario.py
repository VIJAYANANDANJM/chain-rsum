"""Run the Health/Work demo scenario (spec §7) headlessly for one or more engines.

    python -m scripts.demo_scenario --engines rsum,context_only
    python -m scripts.demo_scenario --engines rsum --provider gemini --model gemini-3.8-flash

Writes sessions S1, S2, then asks questions A, B, C in a fresh session 3 and
prints memory, injected tokens, LLM calls and replies.
"""
from __future__ import annotations

import argparse
import sys
import textwrap

from app.dialogue import USER, Turn
from app.engines import make_engine
from app.llm.factory import make_embedder, make_llm
from app.llm.meter import metered
from app.presets import get_preset
from app.trace import Trace

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


def wrap(s: str, indent: str = "    ") -> str:
    return textwrap.indent(textwrap.fill(s, 100), indent)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="rsum")
    ap.add_argument("--preset", default="health_work")
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--style", default="paper", choices=["paper", "chat"])
    a = ap.parse_args()

    preset = get_preset(a.preset)
    if preset is None:
        raise SystemExit(f"unknown or unavailable preset {a.preset!r}")
    llm = make_llm(a.provider, a.model)
    emb = make_embedder() if "chainrsum" in a.engines else None
    print(f"model: {llm.provider}/{llm.model}" + (f" | embeddings: {emb.model}" if emb else "") + "\n")

    for name in a.engines.split(","):
        kw = {"embedder": emb} if name.startswith("chainrsum") else {}
        engine = make_engine(name, llm, style=a.style, **kw)
        print("=" * 100 + f"\nENGINE: {name}\n" + "=" * 100)
        with metered() as wm:
            for s in preset["sessions"]:
                tr = Trace()
                engine.write(s, tr)
                for ev in tr.of_type("memory_updated"):
                    print(f"  after session {s.session_id}, memory:")
                    print(wrap(ev["after"]))
                for ev in tr.of_type("node_created"):
                    print(f"  session {s.session_id} -> {ev['node_id']}: {ev['text'][:150]}")
        print(f"  write cost: {wm.summary()['total_calls']} calls\n")
        for q in preset["questions"]:
            reply = engine.respond([Turn(USER, q["text"])])
            u = reply.usage
            for ev in reply.trace:
                if ev["type"] in ("categories_selected", "anchor", "sufficiency", "expand",
                                  "shared_jump", "stop_reason"):
                    detail = {k: v for k, v in ev.items() if k not in ("type", "t", "scores", "available")}
                    print(f"      · {ev['type']}: {detail}")
            print(f"  [{q['id']}] {q['text']}")
            print(f"      expect: {q['expect']}")
            print(f"      memory injected: ~{reply.retrieval.tokens} tokens | "
                  f"LLM calls: {u['total_calls']}")
            print(wrap(reply.text, "      > "))
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
