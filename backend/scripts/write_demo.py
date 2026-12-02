"""Run the ChainRsum write path (W1-W8) on a preset or dataset dialogue and print
the write trace and resulting chains. Uses a throwaway in-memory store; LLM and
embedding calls still use the shared cache.

    python -m scripts.write_demo                         # Health/Work preset
    python -m scripts.write_demo --dataset carecall --index 0
    python -m scripts.write_demo --gamma 0.6 --K 6
"""
from __future__ import annotations

import argparse
import sys
import textwrap

from app.db import Database
from app.llm.factory import make_embedder, make_llm
from app.llm.meter import metered
from app.memory.store import MemoryStore
from app.pipeline.config import ChainRsumConfig
from app.pipeline.writer import write_session
from app.presets import get_preset
from app.trace import Trace

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


def show_event(e: dict) -> None:
    t = e["type"]
    if t == "facts_extracted":
        print(f"  facts ({'ok' if e['parse_ok'] else 'FALLBACK'}, attempts={e['attempts']}):")
        for f in e["facts"]:
            print(f"    - [{f['category']}] ({f['speaker']}) {f['fact']}")
    elif t == "category_assigned":
        sim = "" if e["similarity"] is None else f" sim={e['similarity']:.3f} vs γ={e['gamma']}"
        near = f" nearest={e.get('nearest')}" if e["action"] == "created" and e.get("nearest") else ""
        near += f" via split {e['via']}" if e["action"] == "routed" else ""
        print(f"  category: {e['label']!r} -> {e['assigned_to']!r} ({e['action']}{sim}{near})")
    elif t == "node_created":
        sh = f" shared_with={e['shared_with']}" if e["shared_with"] else ""
        print(f"  NEW NODE {e['node_id']}{sh}\n" + textwrap.indent(textwrap.fill(e["text"], 96), "      ")
              + f"\n      delta: {e['delta'][:160]}")
    elif t == "split_check":
        what = f"SPLIT -> {e['subtopics']}" if e["split"] else "keep as one topic"
        print(f"  split check: {e['category']} v{e['version']} is full ({e['sentences']} sentences): {what}")
    elif t == "category_split":
        print(f"  ** {e['category']} split into {e['children']}")
    elif t == "category_merged":
        print(f"  ** merged {e['source']} into {e['into']} (cos {e['similarity']})")
    elif t == "node_skipped":
        print(f"  skipped {e['category']}: {e['reason']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="health_work")
    ap.add_argument("--dataset", choices=["msc", "carecall"])
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--gamma", type=float, default=ChainRsumConfig.gamma)
    ap.add_argument("--K", type=int, default=ChainRsumConfig.K)
    ap.add_argument("--provider")
    ap.add_argument("--model")
    a = ap.parse_args()

    if a.dataset:
        from eval.datasets import load_dataset
        sample = load_dataset(a.dataset, n=a.index + 1)[a.index]
        sessions, title = sample.past_sessions, sample.id
    else:
        preset = get_preset(a.preset)
        if preset is None:
            raise SystemExit(f"unknown or unavailable preset {a.preset!r}")
        sessions, title = preset["sessions"], a.preset

    llm, emb = make_llm(a.provider, a.model), make_embedder()
    store = MemoryStore(Database(":memory:"), profile=title, embed_model=emb.model)
    cfg = ChainRsumConfig(gamma=a.gamma, K=a.K)
    print(f"{title} | llm={llm.provider}/{llm.model} | emb={emb.model} | {cfg.to_dict()}")

    with metered() as m:
        for s in sessions:
            print(f"\n=== session {s.session_id} ({len(s.turns)} turns)")
            tr = Trace(sink=show_event)
            write_session(s, store, llm, emb, cfg, tr)

    print("\n=== CATEGORY TREE")
    cats = store.categories()
    ordered: list = []

    def walk(parent):
        for c in cats:
            if c.parent == parent:
                ordered.append(c)
                walk(c.name)

    walk(None)
    for c in ordered:
        chain = store.chain(c.name)
        indent = "    " * (c.depth - 1)
        tag = "" if c.status == "active" else f"  [{c.status}{' -> ' + c.merged_into if c.merged_into else ''}]"
        print(f"  {indent}{c.leaf_name}: " + " -> ".join(f"v{n.version}(s{n.session_id})" for n in chain) + tag)
        if c.parent and chain:
            print(textwrap.indent(textwrap.fill(chain[0].text, 92), f"  {indent}    "))
    u = m.summary()
    print(f"\ncost: {u['total_calls']} LLM calls ({u['cached_calls']} cached), "
          f"{u['prompt_tokens']}+{u['completion_tokens']} tokens, {u['embed_calls']} embed calls")
    return 0


if __name__ == "__main__":
    sys.exit(main())
