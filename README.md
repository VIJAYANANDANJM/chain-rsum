# ChainRsum

Long-term dialogue memory for LLM chatbots. This repo implements and compares two memory engines:

- **Rsum**: the baseline from Wang et al., *Recursively summarizing enables long-term dialogue memory in large language models* (Neurocomputing 639, 2025). It keeps one global summary, rewrites it after every session and injects it into every reply.
- **ChainRsum**: our system. It keeps a chain of *versioned* recursive summaries per category, so old facts are never overwritten. For each query it reads memory with a reflective search (category selection → similarity anchor → bidirectional neighbour expansion → LLM sufficiency check).

> Status: **Phase 1** (Rsum baseline, dataset loaders, benchmark runner). ChainRsum engine, web app and full evaluation are in progress. See `CLAUDE.md` for the current state.

## Requirements
- Python 3.11+ (Docker image uses 3.11)
- Node 20+ (frontend, later phases)
- Free API keys: [Groq](https://console.groq.com/keys) and/or [Google AI Studio](https://aistudio.google.com/apikey). Use your **own** keys, because rate limits are per key.

## Setup: plain Python route (daily development)
```bash
git clone https://github.com/VIJAYANANDANJM/chain-rsum.git
cd chain-rsum
cp .env.example .env          # then put your keys in .env (never commit it)

python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt

cd backend
python -m pytest -q                       # unit tests (no network)
python -m scripts.check_providers --list  # live model lists for your keys
python -m scripts.check_providers         # chat + JSON + embeddings check
```
Set `LLM_MODEL` / `EMBED_MODEL` in `.env` to a model that passes the check, or leave them empty to auto-pick.

### Datasets (not in git; download into `data/raw/`)
| Dataset | Download | Save to |
|---|---|---|
| MSC | http://parl.ai/downloads/msc/msc_v0.1.tar.gz (extract) | `data/raw/msc/` |
| CareCall (English) | https://raw.githubusercontent.com/naver-ai/carecall-memory/master/data/carecall-memory_en_auto_translated.json | `data/raw/carecall/` |
| LoCoMo | https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json | `data/raw/locomo/` |

### Run the baseline
```bash
cd backend
python -m scripts.demo_scenario --engines rsum,context_only           # spec §7 example
python -m eval.runner --dataset msc --n 20 --engines rsum,context_only # MSC session 5
```
Runs are saved in `data/runs/<run_id>/` and resume automatically when re-run with the same `--run-id`.

Optional offline embeddings: `pip install -r backend/requirements-local.txt` and set `EMBED_PROVIDER=local`.

## Setup: Docker route (for sharing)
Coming in Phase 4: `cp .env.example .env`, add your key, `docker compose up --build`, open http://localhost:3000.

## Project layout
```
backend/   FastAPI app, memory engines, LLM provider layer, eval harness, tests
frontend/  React + TypeScript UI (Phase 4)
data/      local SQLite DB, datasets and run outputs (git-ignored)
```

## Contributing
- Work on a feature branch (`feat/...`, `fix/...`, `chore/...`) and open a pull request into `main`.
- Never commit `.env`, keys, datasets or the `data/` folder.
- Run `python -m pytest -q` in `backend/` before pushing.
