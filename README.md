# Drug LLM 2.0 — RAG Assistant for Antidepressants

**English** | [Русский](README.ru.md)

A local LLM chat for questions about antidepressants. Answers are built from
**retrieved evidence**, not from the model's memory: vector fragments of drug
leaflets (**Qdrant**) plus a typed knowledge graph of drug–ingredient–effect
relations (**Neo4j**). If the retrieved context is not enough, the assistant
either says so or falls back to a web search with an explicit source block.

The LLM runs locally via **Ollama**. Any model supported by Ollama can be used;
the active model is selected by `MODEL` in `.env`, no code changes required.
By default all pipeline roles share one model, so Ollama keeps **one** copy in
RAM even on CPU-only machines.

> ⚠️ **Not a substitute for a doctor.** For severe depression or suicidal
> thoughts, contact emergency services. The assistant is designed to redirect
> to professional help and to avoid unsupported medical claims.

---

## What's new in 2.0

- **LangGraph instead of LangChain chains.** A turn is now an explicit state
  machine (`#0–#10`) with declared nodes and routes. `langchain-ollama`
  remains only as the Ollama client; orchestration is handled by LangGraph.
- **Tavily web search.** When the draft is incomplete, `#7` searches the web
  and `#9` builds an answer from the retrieved pages. Purchase questions are
  routed to a pharmacy search.
- **LLM-as-judge evaluation (LLM eval).** `#5` uses the LLM as a grader: it
  checks the draft against the same chunks the generator saw and returns
  `ok`, `incomplete`, or `hallucination`.
- **Dynamic RAG scenarios.** The route depends on the question and the
  verdict: vector + graph, graph-only, web fallback, or a safe refusal.
  There is no single fixed chain anymore.

---

## Features

- **Hybrid RAG** — vector search over leaflet chunks + graph traversal over
  typed relations (`TREATS`, `CAUSES`, `INTERACTS_WITH`, `CONTAINS`).
- **Grounded answers** — every answer is generated from retrieved chunks;
  the grader (`#5`) checks the draft for hallucinations and incomplete coverage.
- **Safe fallback** — if the draft is incomplete, the pipeline goes to web
  search (`#7`) and then to a web-grounded answer (`#9`). If nothing is found,
  the user gets an honest “no answer” message instead of an invention.
- **Purchase questions** — “where to buy” is routed to the web branch with a
  pharmacy query; addresses are checked against the retrieved web context.
- **Streaming UI** — the finished answer is sent to the browser in word-safe
  chunks, so the reply appears progressively even on CPU.
- **Local and private** — Ollama, Qdrant and Neo4j can run entirely on your
  machine; no user questions leave the host.
- **Docker bootstrap** — the graph and vector databases are downloaded
  automatically from Hugging Face on first start.

---

## Tech stack

| Layer | Technology | Role |
|---|---|---|
| LLM | [Ollama](https://ollama.com) | local model runtime |
| Orchestration | [LangGraph](https://langchain-ai.github.io/langgraph/) | the `#0–#10` turn graph |
| LLM client | `langchain-ollama` | prompts, JSON mode, streaming |
| Vector search | [Qdrant](https://qdrant.tech) | leaflet chunks and embeddings |
| Knowledge graph | [Neo4j](https://neo4j.com) | typed drug relations |
| Embeddings | `intfloat/multilingual-e5-large` | shared by indexing and queries |
| Backend | [FastAPI](https://fastapi.tiangolo.com) | HTTP/WebSocket, UI, streaming |
| Frontend | Jinja2 + vanilla JS + `marked` | chat and embeddable widget |

Python 3.12 · Docker Compose · CPU-friendly by default.

---

## Architecture

One turn is a LangGraph state machine:

```mermaid
flowchart TD
    A["#0 intake"] --> B["#1 extract"]
    B -->|entities| C["#2 retrieve"]
    B -->|no entities| D["#3 context"]
    C --> D
    D --> E["#4 generate"]
    E --> F["#5 grade"]
    F -->|ok| G["#10 stream"]
    F -->|hallucination| H["#6 fixed reply"]
    H --> G
    F -->|incomplete| I["#7 web search"]
    I -->|no results| J["#8 no answer"]
    J --> G
    I -->|web context| K["#9 generate web"]
    K --> G
```

- `#1` extracts entities and relation types from the question.
- `#2` retrieves chunks from Qdrant and expands them through Neo4j.
- `#3` stores the turn in the dialogue context and freezes a snapshot.
- `#4` writes a draft from the retrieved chunks.
- `#5` grades the draft: `ok`, `hallucination`, or `incomplete`.
- `#7` searches the web when the draft is incomplete.
- `#9` writes the final answer from web context plus the draft.
- `#10` sends the finished text to the browser in chunks.

A visual version is in [`New circuit.drawio.xml`](New%20circuit.drawio.xml)
and [`assets/images/circuit.png`](assets/images/circuit.png). The textual
description is in [`New circuit langgraph.md`](New%20circuit%20langgraph.md).

---

## Interfaces

| Interface | URL | Purpose |
|---|---|---|
| Standalone chat | `http://127.0.0.1:8000/ui_lg` | full-page chat with dialogue memory |
| Widget | `http://127.0.0.1:8000/widget` | compact embeddable version |
| WebSocket | `ws://127.0.0.1:8000/ws_lg` | text protocol used by both UIs |

### Embed the widget

```html
<iframe src="http://YOUR_DOMAIN:8000/widget"
        style="position: fixed; right: 20px; bottom: 20px;
               width: 380px; height: 600px; border: none;
               border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.15);">
</iframe>
```

---

## Screenshots

### Full-page chat

![Chat: drug overview](assets/images/circuit.png)
![Chat: drug overview](assets/images/chat5.png)
![Chat: drug overview](assets/images/chat6.png)
![Chat: drug overview](assets/images/chat.png)
![Chat: depression and treatment](assets/images/chat2.png)
![Chat: where to buy](assets/images/chat4.png)
![Chat: safety and reviews](assets/images/chat5.png)
![Chat: web sources](assets/images/chat6.png)

### Embeddable widget

![Widget: sertraline](assets/images/chat1.png)
![Widget: alcohol interaction](assets/images/chat3.png)

### Knowledge graph

![Graph overview](assets/images/graph.png)
![Graph: psychiatric terms](assets/images/graph1.png)
![Graph: cluster](assets/images/graph3.png)
![Graph: Neo4j browser](assets/images/graph4.png)

### Vector search

![Vector clusters by drug](assets/images/vector.png)
![Vector clusters by section](assets/images/vector1.png)

---

## Requirements

- Docker Engine 24+ / Docker Desktop with Compose v2
- Ollama runs as the `ollama` service in Docker Compose (no host install needed)
- RAM: 8 GB minimum, 16 GB recommended
- Disk: ~6 GB (databases ~0.8 GB + Ollama models ~4 GB)
- Free ports: `8000`, `11434`, `6333`, `6334`, `7474`, `7687`

---

## Quick start

### 1. Clone

```bash
git clone https://github.com/OlegChausov/Drug_LLM_2.0.git
cd Drug_LLM_2.0
```

### 2. Create `.env`

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

At minimum, check:

- `NEO4J_PASSWORD` — at least 8 characters, Latin letters/digits/`_` only
  (no `$`, quotes or spaces).
- `MODEL` — a model you will pull into the Ollama container.
- `TAVILY_API_KEY` — optional; without it the web branch is disabled.
- `HF_TOKEN` — optional for the public dataset.

The file must be **UTF-8 without BOM** with **LF** line endings. If you edit it
in Notepad and save as CRLF, a `\r` can end up in the Neo4j password.

### 3. Start the stack

```bash
docker compose up -d
```

This starts `storage-init` (one-off database download), `qdrant`, `neo4j` and
`ollama`. The first storage download is ~740 MB and is skipped on later starts
while `storage/.ready` exists. The Ollama image is pulled on first start.

Track progress:

```bash
docker compose logs -f storage-init
```

### 4. Pull the model into Ollama

The model is not baked into the image; download it once into the
`ollama_models` volume:

```bash
docker compose exec ollama ollama pull qwen3:4b
docker compose exec ollama ollama list
```

If you changed `MODEL` in `.env`, pull that name instead.

### 5. Run the app on the host

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn LLM_app.main:app --host 127.0.0.1 --port 8000
```

The first request downloads the embedding model (~2 GB) into the Hugging Face
cache. This is expected.

### 6. Open

- Chat: <http://127.0.0.1:8000/ui_lg>
- Widget: <http://127.0.0.1:8000/widget>

### Full Docker mode

To run the FastAPI app in Docker as well:

```bash
docker compose --profile full up -d --build
```

The app container reaches Ollama by service name at `http://ollama:11434`
inside the Compose network; `docker-compose.yml` sets this automatically. Pull
the model with the same command from step 4.

---

## Configuration

The main variables are documented in `.env.example`. The most important ones:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama address; full Docker mode overrides it to `http://ollama:11434` |
| `OLLAMA_PORT` | `11434` | host port of the Ollama container |
| `OLLAMA_VERSION` | `latest` | Ollama image tag |
| `MODEL` | `qwen3:4b` | model for answers, NER and grading |
| `MODEL_EXTRACT` / `MODEL_GRADER` | empty → inherits `MODEL` | separate models per role; each extra name is an extra copy in RAM |
| `LLM_NUM_CTX` | `4096` | context window shared by all roles |
| `LLM_NUM_PREDICT` | `1500` | max generated tokens for the main answer |
| `EXTRACT_NUM_PREDICT` / `GRADER_NUM_PREDICT` | `300` / `200` | token limits for JSON roles |
| `LLM_THINK` | `1` | keep reasoning out of the visible answer for thinking models |
| `OLLAMA_KEEP_ALIVE` | `30m` | how long the model stays in RAM |
| `LLM_MAX_CONCURRENT` | `1` | how many LLM calls may run at once |
| `LLM_REQUESTS_CONCURRENT` | `1` | how many whole requests are served at once |
| `QDRANT_URL` / `QDRANT_COLLECTION` | `http://127.0.0.1:6333` / `drugs` | vector database |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | `bolt://127.0.0.1:7687` / `neo4j` / — | graph database |
| `EMBED_MODEL_NAME` | `intfloat/multilingual-e5-large` | embedding model |
| `TOP_K_CHUNKS` | `3` | vector fragments per question |
| `MAX_GRAPH_EDGES` | `18` | cap on graph relations in the prompt |
| `TAVILY_API_KEY` | empty | web search for the fallback branch |
| `HF_REPO_ID` | `OlegChausov/drug-llm-storage` | dataset with the databases |
| `DEEP_SEEK_API_KEY` | empty | ETL only; not needed at runtime |

---

## CPU-only / low-RAM tuning

The app is built around **one model**:

- **One model name = one copy in RAM.** NER, the answer and the grader are
  three requests, not three models. Keep `MODEL_EXTRACT`/`MODEL_GRADER` empty
  so they inherit `MODEL`.
- **One `num_ctx` for all roles.** Ollama keys the loaded runner on `num_ctx`;
  mixing `4096` and `8192` forces a reload between steps.
- **KV-cache is the real memory cost.** For `qwen3:4b` it is ~150 KB per
  context token: `4096` ≈ 0.6 GB, `8192` ≈ 1.2 GB.
- **Reasoning stays out of the answer** (`LLM_THINK=1`). For `qwen3`,
  `think=false` does not remove reasoning: the monologue stays in `content`.
- **Calls and requests are serialized** (`LLM_MAX_CONCURRENT=1`,
  `LLM_REQUESTS_CONCURRENT=1`) so two users do not fight for CPU cores and
  KV-cache slots.

Tune the Ollama container through `.env` (Compose passes these variables to the
`ollama` service), then recreate it:

```text
OLLAMA_MAX_LOADED_MODELS=1
OLLAMA_NUM_PARALLEL=1
OLLAMA_CONTEXT_LENGTH=4096
OLLAMA_KEEP_ALIVE=30m
```

```bash
docker compose up -d ollama
```

`OLLAMA_NUM_THREADS` is not set by default: Ollama detects the CPU itself. To
pin it, add `OLLAMA_NUM_THREADS` under the `ollama` service environment in
`docker-compose.yml`.

Check with `docker compose exec ollama ollama ps`. The embedding model lives
**inside the FastAPI process** and competes with Ollama for RAM; on 8 GB
machines that is usually the tightest spot.

For very low RAM, use `qwen3:1.7b`:

```bash
docker compose exec ollama ollama pull qwen3:1.7b
# .env
MODEL=qwen3:1.7b
```

Quality drops, but the pipeline still works.

---

## Data

The ready-to-use Qdrant collection and Neo4j database are published as a
Hugging Face dataset:

<https://huggingface.co/datasets/OlegChausov/drug-llm-storage>

`storage-init` downloads them into `./storage`. The folder is not tracked in
git. To force a re-download, remove `storage/.ready` and run:

```bash
docker compose down
docker compose run --rm storage-init
docker compose up -d
```

### ETL

The graph-building pipeline (`Data_making/`) is **local-only** and is not part
of this repository. It uses DeepSeek for entity/relation extraction and writes
`canonical_nodes.json` + `edges.json`, which are then loaded into Neo4j. The
runtime app does not import anything from `Data_making/`.

---

## Project structure

```text
LLM_app/
  main.py              # FastAPI app and static mounting
  config.py            # project paths and Jinja2 templates
  llm.py               # ChatOllama instances, concurrency slots
  routers/
    ui_lg.py           # /ui_lg and /widget
    ws_lg.py           # /ws_lg WebSocket: reader + worker
  templates/
    index_lg.html      # full-page chat
    widget.html        # embeddable widget
  langgraph/
    intake.py          # #0 question intake and 0.5 s merge window
    rag.py             # #1 extract_query, #2 retrieve
    context.py         # #3 dialogue journal
    generate.py        # #4 generate, #9 generate_web
    grader.py          # #5 grade
    web_search.py      # #7 Tavily search and formatting
    stream.py          # #10 word-safe chunking
    graph.py           # LangGraph nodes and routes
    turn.py            # run_turn: graph + commit + reply
    message.py         # Chunk / UserMessage / AssistantMessage
static/                # CSS, JS, logo
assets/images/         # screenshots and the architecture image
Dockerfile
docker-compose.yml     # storage-init + qdrant + neo4j + ollama (+ app under "full")
requirements.txt
```

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `env file .env not found` | run `cp .env.example .env` |
| `NEO4J_PASSWORD must be set in .env` | password is empty/missing |
| `storage-init` exited with an error | no internet or HF rate limit — set `HF_TOKEN`, then `docker compose run --rm storage-init` |
| `app` cannot start, `neo4j` unhealthy | wrong password or an older Neo4j image than the data format — check `NEO4J_VERSION` |
| `Connection refused` to `11434` | the `ollama` container is not running, or the port is taken by a host Ollama — check `docker compose ps` and `docker compose logs ollama`; change `OLLAMA_PORT` if needed |
| `model not found` | the model was not pulled into the container — see step 4 (`docker compose exec ollama ollama pull $MODEL`) |
| Slow first answer | the embedding model (~2 GB) is being downloaded |
| Port already in use | change `OLLAMA_PORT`, `QDRANT_HTTP_PORT`, `NEO4J_HTTP_PORT`, etc. in `.env` |
| Web answers without a pharmacy list | the page did not contain a list; the assistant returns a source link instead of inventing addresses |

---

## License

Code is released under the [MIT License](LICENSE).

Drug leaflet texts and the published database snapshot may have their own
terms; check the Hugging Face dataset card before redistributing them.
