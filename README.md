# Local AI Agent

High-performance local AI agent — Qwen3 + LangGraph + RAG. Runs fully offline on Apple Silicon.

## Requirements

- macOS (Apple Silicon)
- Python 3.10+
- llama.cpp (`brew install llama.cpp`)

## Setup

```bash
./setup.sh          # create venv + install deps
./run.sh browse     # download a model from HuggingFace
./run.sh            # start agent
```

## Usage Modes

### 1. Interactive agent (`run.sh`)

LangGraph ReAct agent with full tool access. Auto-starts llama-server + embed server.

```bash
./run.sh                        # interactive chat
./run.sh "one-shot prompt"      # single query, exit
./run.sh --verbose              # show llama-server logs
./run.sh model                  # reset saved model preference
./run.sh browse                 # search & download model from HuggingFace
./run.sh browse qwen3 14b
./run.sh ingest file.pdf
./run.sh ingest ./docs/
./run.sh ingest https://...
./run.sh ingest https://github.com/user/repo
```

### 2. API server + MCP (`serve.sh`)

For use with **OpenCode**, **Claude Desktop**, or any MCP-compatible editor.
Starts llama-server and prints config snippet.

```bash
./serve.sh
```

OpenCode config (`~/.config/opencode/config.json`):
```json
{
  "providers": {
    "openai": {
      "baseURL": "http://127.0.0.1:8080/v1",
      "apiKey": "local"
    }
  },
  "mcp": {
    "local-ai": {
      "type": "local",
      "command": "/path/to/.venv/bin/python",
      "args": ["/path/to/mcp_server.py"]
    }
  }
}
```

MCP tools exposed:

| Tool | Description |
|------|-------------|
| `python` | Execute Python code |
| `bash` | Execute shell command |
| `search` | DuckDuckGo web search |
| `read` / `write` / `ls` | File operations |
| `rag_search` | Hybrid semantic search over ingested docs |
| `rag_insert` / `rag_ls` / `rag_rm` | Manage vector store |

MCP server transport: **stdio** (spawned by client on demand, no extra port needed).
SSE mode: `python mcp_server.py --sse --port 3000`

## RAG Ingestion

```bash
./run.sh ingest file.pdf
./run.sh ingest ./docs/
./run.sh ingest https://example.com
./run.sh ingest https://github.com/user/repo   # git clone --depth 1
./run.sh ingest a.pdf b.md ./folder/ https://url.com

# custom chunking
./run.sh ingest docs/ --chunk-size 600 --overlap 80
```

**Documents** — character-based chunking:

| Format | Notes |
|--------|-------|
| `.txt` `.md` | recursive char split |
| `.pdf` | per page → char split |
| `.csv` | per row |
| `.json` | pretty print → char split |
| `http(s)://` | scrape, strip nav/footer/scripts |

**Code** — split per function/class:
`.py` `.js` `.jsx` `.ts` `.tsx` `.go` `.rs` `.java` `.kt` `.rb` `.php` `.cs` `.c` `.cpp` `.swift`

**Config/script** — line-based fallback:
`.sh` `.yaml` `.yml` `.toml` `.ini` `.sql` `.graphql` `.proto` `.tf` `.hcl`

Auto-skipped: `.git` `node_modules` `__pycache__` `.venv` `dist` `build` `target` `vendor`, binaries, images, files > 500KB.

## Architecture

```
llama.cpp server  :8080  (Metal GPU, auto-tuned params)
embed server      :8081  (nomic-embed-text-v1.5)

Mode A — run.sh (agent)       Mode B — serve.sh (API/MCP)
┌──────────────────────┐      ┌──────────────────────────┐
│  LangGraph ReAct     │      │  OpenCode / Claude Desktop│
│  ├─ execute_python   │      │  via MCP stdio            │
│  ├─ execute_bash     │      │  ├─ python / bash         │
│  ├─ web_search       │      │  ├─ search                │
│  ├─ read/write/ls    │      │  ├─ read/write/ls         │
│  ├─ rag_query        │      │  └─ rag_search / rag_*    │
│  └─ rag_add/list/del │      └──────────────────────────┘
└──────────────────────┘
         │
    ChromaDB — BM25 + semantic → RRF hybrid search
```

Server params auto-tuned per hardware (`scripts/gen_server_args.py`):
- `--n-gpu-layers 99` on Apple Silicon
- `--ctx-size` computed from free RAM after model load
- `--threads` / `--threads-batch` = P-core count via `sysctl`
- `--cache-type-k/v` = `q4_0` if RAM tight, `q8_0` otherwise

## Config

`agent/config.py`:

| Field | Default | Description |
|-------|---------|-------------|
| `llm_base_url` | `http://127.0.0.1:8080/v1` | LLM server |
| `embed_base_url` | `http://127.0.0.1:8081/v1` | Embed server |
| `max_tokens` | `4096` | Max output tokens |
| `temperature` | `0.6` | Sampling temperature |
| `chroma_path` | `./data/chroma` | Vector store path |
| `max_iterations` | `20` | Max agent steps |
| `code_exec_timeout` | `30` | Seconds before code kill |

## Models

| Model | Size | Use |
|-------|------|-----|
| Qwen3-8B Q4_K_M | 5.2GB | Recommended — best balance |
| Qwen3-4B Q4_K_M | 2.8GB | Faster |
| nomic-embed-text-v1.5 Q8_0 | 274MB | Embeddings (RAG) |

Download via `./run.sh browse`. Hardware compatibility shown before download.

## Project Structure

```
local-ai/
├── agent/
│   ├── agent.py             # LangGraph graph + ReAct loop
│   ├── config.py            # all settings
│   ├── tools/
│   │   ├── code_exec.py     # Python + bash sandboxed execution
│   │   ├── web_search.py    # DuckDuckGo search
│   │   └── file_ops.py      # read / write / list
│   └── memory/
│       ├── vector_store.py  # ChromaDB + BM25+semantic RRF hybrid
│       ├── chunker.py       # recursive text splitter
│       ├── code_chunker.py  # language-aware code splitter
│       └── loaders.py       # file, URL, git repo loaders
├── scripts/
│   ├── browse_models.py     # HuggingFace model browser + hardware check
│   ├── gen_server_args.py   # auto-tune llama-server params for hardware
│   ├── hardware.py          # RAM, P-cores, Apple Silicon detection
│   ├── ingest.py            # bulk RAG ingestion CLI
│   ├── start_server.sh      # LLM server
│   ├── start_embed_server.sh
│   └── download_model.sh
├── data/
│   ├── docs/                # drop documents here for ingestion
│   └── chroma/              # vector store (auto-created)
├── models/                  # GGUF files
├── main.py                  # agent entry point
├── mcp_server.py            # MCP server (stdio + SSE)
├── run.sh                   # agent mode entrypoint
├── serve.sh                 # API/MCP mode entrypoint
├── setup.sh
└── requirements.txt
```
