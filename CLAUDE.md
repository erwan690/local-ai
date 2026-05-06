# Local AI Agent — Codebase Guide

## What this is

Offline AI agent stack: llama.cpp (Metal) + LangGraph ReAct + ChromaDB RAG. Runs on Apple Silicon, no cloud.

## Entry points

- `./run.sh` — everything goes through here. See README for subcommands.
- `main.py` — interactive chat loop + one-shot mode
- `agent/agent.py` — LangGraph graph definition

## Key files

| File | Purpose |
|------|---------|
| `agent/agent.py` | LangGraph `StateGraph`, tool binding, ReAct loop |
| `agent/config.py` | All tunable settings — edit here first |
| `agent/tools/*.py` | Tool implementations (one file per tool group) |
| `agent/memory/vector_store.py` | ChromaDB + BM25 hybrid search with RRF fusion |
| `agent/memory/loaders.py` | File/URL/repo text extraction |
| `agent/memory/chunker.py` | Doc chunking (recursive char split) |
| `agent/memory/code_chunker.py` | Code chunking (per-function, language-aware) |
| `scripts/gen_server_args.py` | Compute optimal llama-server flags from hardware |
| `scripts/hardware.py` | Detect RAM, P-cores, Apple Silicon |
| `scripts/browse_models.py` | HuggingFace GGUF browser with hardware compat check |
| `scripts/ingest.py` | CLI bulk ingest into RAG |

## Adding a new tool

1. Create or add to a file in `agent/tools/`
2. Decorate with `@tool` from `langchain_core.tools`
3. Import and add to `TOOLS` list in `agent/agent.py`

## Adding a new ingest format

1. Add loader function to `agent/memory/loaders.py`
2. Register in `LOADERS` dict
3. If code format, add split pattern to `agent/memory/code_chunker.py` → `_SPLIT_PATTERNS`

## Servers

- LLM: `http://127.0.0.1:8080` — OpenAI-compatible, llama.cpp
- Embed: `http://127.0.0.1:8081` — `/v1/embeddings`, nomic-embed-text
- Health check: `GET /health` → `{"status":"ok"}`

## Deps and venv

```bash
.venv/          # never commit
pip install -r requirements.txt
```

Venv python: `.venv/bin/python`

## Known quirks

- `localhost` resolves to IPv6 `::1` on macOS — always use `127.0.0.1` in config
- macOS ships bash 3.2 — avoid `mapfile`, use `while read` loops in shell scripts
- `-fa` flag (flash-attn short form) has optional arg — use `--flash-attn on` to avoid arg parsing collision
- `Reviver()` in langchain_core emits `PendingDeprecationWarning` — patched in `main.py` before imports
- `--defrag-thold` deprecated in latest llama.cpp — ignored silently, safe to keep
