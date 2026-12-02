# Drug LLM — RAG Assistant for Antidepressants

A **local LLM chat with a hybrid RAG system** designed for **trustworthy, grounded
medical answers**. Instead of relying on the model's memory, every response is built
from **retrieved evidence** — vector fragments of official drug leaflets (**Qdrant**)
combined with a structured knowledge graph of "drug — ingredient — effect" relations
(**Neo4j**). This makes the assistant **careful with medical information**:
it does not invent facts, cites its sources, and explicitly says when something
is not in the retrieved context.

The LLM itself runs locally via **Ollama** — **any model supported by Ollama** can
be used, from compact `qwen3:1.7b` for low-end hardware to `qwen2.5:7b-instruct`
or larger for higher quality. The active model is selected via `MODEL` in `.env`,
no code changes required. All three pipeline roles (NER → answer → answer-grader)
share that one model by default: **Ollama keeps one loaded copy per model name**,
so three roles on one model cost one copy in RAM, while a separate
`MODEL_EXTRACT`/`MODEL_GRADER` costs an extra copy plus a model reload on every switch.

Streaming WebSocket chat built on **FastAPI** and **LangChain**, fully containerized,
with automatic database bootstrap from Hugging Face. The answer **streams smoothly
token by token** — the reply starts appearing immediately instead of waiting for the
whole generation to finish, so the chat feels responsive even on CPU-only hardware.

> ⚠️ **Important:** This assistant is **not a substitute for a doctor**. For severe
> depression or suicidal thoughts, the assistant **always redirects to professional
> medical help**. If you are in crisis, contact emergency services immediately.

---

> 💚 **Encouraged:** This project is meant for **public benefit** and to **help people
> living with depression**. You are welcome to deploy it widely on specialized
> health-related resources, patient support platforms, and mental health communities —
> anywhere it can make medical information more accessible and reduce harm.

---

## Tech stack

| Layer | Technology | Role |
|---|---|---|
| **LLM** | [Ollama](https://ollama.com) | runs the local model; no data leaves your machine |
| **LLM** | [LangChain](https://python.langchain.com) | prompt templates, streaming, dialogue memory |
| **RAG** | [Qdrant](https://qdrant.tech) | vector search over drug leaflet fragments (embeddings) |
| **RAG** | [Neo4j](https://neo4j.com) | knowledge graph of "drug — ingredient — effect" relations |
| **Backend** | [FastAPI](https://fastapi.tiangolo.com) | HTTP/WebSocket API, UI routing, token streaming to the browser |
| **Embeddings** | `intfloat/multilingual-e5-large` | multilingual embeddings shared by indexing and queries |

Python 3.12 · Docker Compose · Jinja2 templates · vanilla JS frontend.

---

## Two interfaces

| Interface | URL | Purpose |
|---|---|---|
| **Standalone chat** | `http://YOUR_DOMAIN:8000/ui_lc` | full-page chat with dialogue memory, Markdown rendering, streaming |
| **Widget chat-bot** | `http://YOUR_DOMAIN:8000/widget` | compact embeddable version for third-party websites via `<iframe>` |

### Embed the widget on any website

```html
<iframe src="http://YOUR_DOMAIN:8000/widget"
        style="position: fixed; right: 20px; bottom: 20px;
               width: 380px; height: 600px; border: none;
               border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.15);">
</iframe>
```

## Screenshots

### Chat — variants

![Chat 1](assets/images/chat1.png)
![Chat 2](assets/images/chat2.png)
![Chat 3](assets/images/chat3.png)

### Graph — variants

![Graph 1](assets/images/graph1.png)
![Graph 3](assets/images/graph3.png)
![Graph 4](assets/images/graph4.png)

### Vector search

![Vector](assets/images/vector.png)
![Vector 1](assets/images/vector1.png)

---

## Architecture

| Service | Port (localhost only) | Purpose |
|---|---|---|
| `storage-init` | — | one-off download of the databases (~740 MB) from Hugging Face into `./storage` |
| `qdrant` | 6333 / 6334 | vector database with leaflet fragments |
| `neo4j` | 7474 / 7687 | knowledge graph |
| `app` | 8000 | FastAPI + UI, talks to Ollama on the host |

```
browser → app:8000 → Qdrant (chunks)
                   → Neo4j (relations)
                   → Ollama on the host (answer generation)
```

---

## Requirements

- Docker Engine 24+ / Docker Desktop with Compose v2
- **Ollama on the host** (not in Docker): <https://ollama.com/download>
- RAM: 8 GB minimum, 16 GB recommended (7B model + embeddings)
- Disk: ~6 GB (databases 0.8 GB + models ~4 GB)
- Free ports: 8000, 6333, 6334, 7474, 7687

---

## Quick start

### 1. Clone the repository

```bash
# репозиторий приватный: git запросит логин и токен с доступом к нему
git clone https://github.com/OlegChausov/Drug_LLM_2.0.git
cd Drug_LLM_2.0
```

### 2. Prepare Ollama

```bash
ollama pull qwen2.5:7b-instruct
```

Allow access from the container (**required**, otherwise the app cannot reach the LLM):

```bash
# Linux
sudo systemctl edit ollama
# in the file that opens:
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
sudo systemctl restart ollama

# Windows (PowerShell, then restart Ollama from the tray)
setx OLLAMA_HOST 0.0.0.0:11434
```

Check: `curl http://localhost:11434/api/tags`

### 3. Create `.env`

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Make sure to check:

- `NEO4J_PASSWORD` — at least 8 characters, Latin letters/digits/`_` only (no `$`, quotes, spaces).
  The password is applied to the downloaded database on first start.
- `MODEL` / `MODEL_EXTRACT` — the models you pulled into Ollama.
- `HF_TOKEN` — may be left empty for the public dataset.

The file must be encoded as **UTF-8 without BOM** with **LF** line endings
(if you edited it in Notepad and saved as CRLF, a `\r` will end up in the password).

### 4. Run

```bash
docker compose up -d --build
```

The first image build takes 5–10 minutes (CPU torch + dependencies), the first data download
takes another 1–5 minutes. Track progress: `docker compose logs -f storage-init`

### 5. Open

- Chat: <http://127.0.0.1:8000/ui_lc>
- Widget: <http://127.0.0.1:8000/widget>

The first request additionally downloads the embedding model (~2 GB) — this is expected and is
cached in the `hf_cache` volume.

---

## `.env` variables

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama address (replaced with `host.docker.internal` in compose) |
| `MODEL` | `qwen3:4b` | model for **all** roles: answers, NER, answer-grader |
| `MODEL_EXTRACT` / `MODEL_GRADER` | empty → inherits `MODEL` | separate model per role (each extra name = an extra copy in RAM) |
| `LLM_NUM_CTX` | `4096` | context window, **shared by all roles** — a different `num_ctx` per role forces Ollama to reload the model between steps |
| `LLM_NUM_PREDICT` / `EXTRACT_NUM_PREDICT` / `GRADER_NUM_PREDICT` | `1500` / `300` / `200` | max generated tokens per role; for the main answer this **includes** reasoning tokens |
| `LLM_THINK` | `1` | `1` makes thinking models (`qwen3`, `qwq`, `deepseek-r1`) reason in a separate field, so only the finished answer reaches the user. `0` does **not** disable reasoning for `qwen3` — the monologue stays in `content`. NER/grader always run with reasoning off in code |
| `OLLAMA_KEEP_ALIVE` | `30m` | how long the loaded model stays in RAM (`0` = unload immediately) |
| `LLM_MAX_CONCURRENT` | `1` | how many LLM **calls** may run at once (a slot is held for the whole stream of one call) |
| `LLM_REQUESTS_CONCURRENT` | `1` | how many **requests** (dialogues) are served at once as a whole: the steps of one question — NER → draft → grader → [web] → draft → grader — run back-to-back, so a foreign NER/grader cannot slip into the gaps. `0` disables it (only per-call serialization remains) |
| `QDRANT_URL` | `http://127.0.0.1:6333` | in compose → `http://qdrant:6333` |
| `QDRANT_COLLECTION` | `drugs` | collection name |
| `QDRANT_VERSION` | `v1.19.1` | Qdrant image tag; must match the data format on HF |
| `QDRANT_HTTP_PORT` / `QDRANT_GRPC_PORT` | `6333` / `6334` | published ports |
| `NEO4J_URI` | `bolt://127.0.0.1:7687` | in compose → `bolt://neo4j:7687` |
| `NEO4J_USER` / `NEO4J_PASSWORD` | `neo4j` / `neo4j_for_drugs` | Neo4j credentials |
| `NEO4J_VERSION` | `2026.09.0` | Neo4j image tag; must match the data format on HF |
| `NEO4J_HTTP_PORT` / `NEO4J_BOLT_PORT` | `7474` / `7687` | published ports |
| `NEO4J_HEAP_INITIAL` / `NEO4J_HEAP_MAX` / `NEO4J_PAGECACHE` | `512m` / `1G` / `512m` | Neo4j memory |
| `EMBED_MODEL_NAME` | `intfloat/multilingual-e5-large` | embedding model |
| `TOP_K_CHUNKS` | `3` | how many fragments to fetch from Qdrant |
| `MAX_GRAPH_EDGES` | `18` | hard cap on relations in the prompt; the real limit is the sum of `GRAPH_DEPTH1_EDGES`+`GRAPH_DEPTH2_EDGES`+`GRAPH_DEPTH3_EDGES` (12+4+2), larger values are clamped |
| `GRAPH_MIN_EDGES_PER_TYPE` | `1` | minimum relations per relation type on one depth; the depth quota is shared between the requested types (`INTERACTS_WITH`/`TREATS`/`CAUSES`/`CONTAINS`) so one type cannot take all slots |
| `HF_TOKEN` | empty | HF token (rate limit / private repository) |
| `HF_REPO_ID` | `OlegChausov/drug-llm-storage` | dataset with the databases |

---

## CPU-only / low-RAM tuning

Three models in RAM at once is the fastest way to make this project unusable on a
machine without a GPU, so the app is built around **one** model:

- **One model name = one copy in RAM.** NER, the answer and the answer-grader are
  three *requests*, not three models. Keep `MODEL_EXTRACT`/`MODEL_GRADER` empty so they
  inherit `MODEL`. Any extra model name adds its full weight to RSS and costs a
  disk reload every time the pipeline switches role.
- **One `num_ctx` for all roles** (`LLM_NUM_CTX`). Ollama keys the loaded runner on
  `num_ctx`: asking for `8192` in one step and `4096` in another makes it unload and
  reload the model between steps — tens of seconds per question on CPU.
- **KV-cache is the real memory cost.** For `qwen3:4b` it is ~150 KB per context
  token: `4096` ≈ 0.6 GB, `8192` ≈ 1.2 GB, `32768` ≈ 4.8 GB. Add the weights
  (~2.5 GB for q4_K_M) and you get ~3.1 GB for the whole LLM at `LLM_NUM_CTX=4096`.
- **Reasoning stays out of the answer** (`LLM_THINK=1`). For `qwen3`, `think=false`
  does not remove reasoning: Ollama leaves the monologue in `content`, and the user
  sees «Хм, пользователь спрашивает…». `think=true` moves it to a separate field and
  keeps `content` clean. NER/grader JSON calls still run with reasoning off, because
  there it only burns the token budget.
- **Calls are serialized** (`LLM_MAX_CONCURRENT=1`): parallel requests on CPU do not
  go faster, they just split the cores and multiply KV-cache slots.
- **Requests are serialized too** (`LLM_REQUESTS_CONCURRENT=1`). One question is
  3–5 LLM calls, and the call slot is released between them, so with two users their
  steps would interleave and any step could wait behind someone else's long
  generation — same total work, unpredictable latency. The request slot keeps the
  steps of one question contiguous (FIFO for the next client). Set it to `0` on a
  GPU if you prefer throughput over predictable latency; note that the text is
  streamed to the client *outside* the request slot, so a slow WebSocket never
  blocks the queue.

Tune the Ollama server itself as well (these are **environment variables of the
`ollama` process**, not of the app; on Windows use `setx` and restart Ollama):

```
setx OLLAMA_MAX_LOADED_MODELS 1
setx OLLAMA_NUM_PARALLEL 1
setx OLLAMA_CONTEXT_LENGTH 4096
setx OLLAMA_KEEP_ALIVE 30m
setx OLLAMA_NUM_THREADS 4          :: physical cores, keep some for the app
```

Check with `ollama ps` — the `SIZE` column shows what is actually resident.
Remember that the embedding model (`intfloat/multilingual-e5-large`, ~2.2 GB in
float32) lives **inside the FastAPI process** and competes with Ollama for the same
RAM; on 8 GB machines that is usually the tightest spot.

---

## Maintenance

### Re-download the databases from Hugging Face

```bash
docker compose down
docker compose run --rm storage-init   # or: delete storage/.ready and start again
docker compose up -d
```

`storage-init` skips the download when `storage/.ready` exists. Removing that file forces a full
re-download of `./storage` (local changes to the databases will be lost).

### Change the Neo4j password after the first start

```bash
docker compose exec neo4j cypher-shell -u neo4j -p 'old_password' \
  "ALTER CURRENT USER SET PASSWORD FROM 'old_password' TO 'new_password'"
```

Then update `NEO4J_PASSWORD` in `.env` and run `docker compose up -d app`.

### Logs

```bash
docker compose logs -f app
docker compose logs -f storage-init
docker compose logs -f neo4j
```

### Full shutdown

```bash
docker compose down          # data in ./storage is kept
docker volume rm drug_llm_hf_cache   # optional: remove the model cache
```

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `env file .env not found` | `.env` was not created — run `cp .env.example .env` |
| `NEO4J_PASSWORD must be set in .env` | password is empty/missing in `.env` |
| `storage-init` exited with an error | no internet or HF rate limit — set `HF_TOKEN`, then `docker compose run --rm storage-init` |
| `app` does not start, `qdrant` is unhealthy | check `docker compose logs qdrant`; the image version must match `QDRANT_VERSION` |
| `app` does not start, `neo4j` is unhealthy | wrong password or Neo4j version older than the data format — see `NEO4J_VERSION` |
| Empty answers, `Connection refused` to `11434` in logs | Ollama is not listening on `0.0.0.0` — see step 2 |
| `model not found` | `ollama pull` was not run for the model in `MODEL` / `MODEL_EXTRACT` |
| Slow first answer | the embedding model (~2 GB) is being downloaded into the `hf_cache` volume |
| Port already in use | change `QDRANT_HTTP_PORT`, `NEO4J_HTTP_PORT`, etc. in `.env` |

---

## Project structure

```
LLM_app/
  main.py          # FastAPI, router and static mounting
  routers/         # WebSocket and UI routers
  templates/       # HTML templates
  langgraph/       # #0 intake, #1/#2 rag, #3 context, #4/#9 generate,
                   # #5 grader, #7 web search, #10 stream
static/            # CSS/JS/logo
Dockerfile         # application image
docker-compose.yml # storage-init + qdrant + neo4j + app
requirements.txt   # Python dependencies
storage/           # databases (downloaded automatically, not tracked in git)
```

---

## Running without Docker (development)

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn LLM_app.main:app --reload --port 8000
```

Qdrant and Neo4j must be running (e.g. `docker compose up -d qdrant neo4j`), and
`QDRANT_URL` / `NEO4J_URI` in `.env` must point to `127.0.0.1`.
