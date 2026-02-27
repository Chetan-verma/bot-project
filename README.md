# AI Chatbot

An AI chatbot built with LangGraph, Groq, and FAISS. Has a FastAPI backend and Streamlit frontend.

It can search a knowledge base (RAG) and do math. Conversations persist across restarts via SQLite, and it uses a hybrid memory strategy (sliding window + running summary) so the context doesn't blow up.

## What it does

- **RAG search** — retrieves relevant chunks from your documents via FAISS
- **Calculator** — safe math evaluation (trig, logs, constants, etc.)
- **Session management** — create, resume, delete chat sessions
- **Hybrid memory** — keeps last 6 messages + summarizes older ones
- **Retry logic** — exponential backoff on LLM calls, tools, and API requests
- **Execution traces** — see which nodes fired and tools used per response
- **Docker + CI/CD** — Dockerfile, Compose, and GitHub Actions pipeline

## Architecture

### System overview

```
┌─────────────────────┐            ┌─────────────────────────────────────┐
│                     │            │                                     │
│   Streamlit UI      │   HTTP     │         FastAPI Backend             │
│   localhost:8501    │──────────> │         localhost:8000               │
│                     │            │                                     │
│  ┌───────────────┐  │            │  POST /chat ──────┐                 │
│  │ Chat window   │  │            │  POST /session     │                 │
│  │ Session list  │  │            │  GET  /sessions    │                 │
│  │ Trace viewer  │  │            │  DELETE /session   │                 │
│  └───────────────┘  │            │                    ▼                 │
│                     │            │  ┌─────────────────────────────┐    │
└─────────────────────┘            │  │   LangGraph Orchestrator    │    │
                                   │  │                             │    │
                                   │  │   state: messages + summary │    │
                                   │  └──────────────┬──────────────┘    │
                                   │                 │                   │
                                   │    ┌────────────┼────────────┐      │
                                   │    │            │            │      │
                                   │    ▼            ▼            ▼      │
                                   │ ┌──────┐  ┌─────────┐  ┌────────┐  │
                                   │ │ Groq │  │  FAISS  │  │  Calc  │  │
                                   │ │ LLM  │  │  RAG    │  │  Tool  │  │
                                   │ └──────┘  └─────────┘  └────────┘  │
                                   │                                     │
                                   │  ┌──────────────────────────────┐   │
                                   │  │  SQLite (chat_history.db)    │   │
                                   │  │  sessions | checkpoints |    │   │
                                   │  │  writes                     │   │
                                   │  └──────────────────────────────┘   │
                                   └─────────────────────────────────────┘
```

### Graph flow

```
                    ┌──────────────────────────────────────┐
                    │                                      │
                    ▼                                      │
START ──> [ agent ] ──> has tool calls? ──yes──> [ tools ] ┘
              │
              ├── msgs > 10? ──yes──> [ summarize ] ──> END
              │
              └── otherwise ──> END
```

### Hybrid memory strategy

```
 Messages in state:
 ┌────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┐
 │ m1 │ m2 │ m3 │ m4 │ m5 │ m6 │ m7 │ m8 │ m9 │ m10│ m11│ m12│  12 msgs (> threshold of 10)
 └────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┘
   ▲                                        ▲
   │         evicted → summarized           │     kept (window = 6)
   └────────────────────────────────────────┘

 After summarize node runs:
 ┌──────────────────────┐  ┌────┬────┬────┬────┬────┬────┐
 │ summary: "user asked │  │ m7 │ m8 │ m9 │ m10│ m11│ m12│
 │ about X, bot replied │  └────┴────┴────┴────┴────┴────┘
 │ with Y..."           │     sliding window (last 6)
 └──────────────────────┘
```

When history is short (< 10 msgs), no summarization happens — no wasted LLM call.

## Project structure

```
├── agent/orchestrator.py    # langgraph chatbot logic
├── app.py                   # fastapi endpoints
├── streamlit_app.py         # frontend
├── database/sql_lit.py      # sqlite + session metadata
├── llm/groq.py              # groq wrapper
├── tools/
│   ├── calculator.py        # math eval
│   └── rag.py               # faiss retriever
├── state/state.py           # langgraph state schema
├── Instructions/prompt.py   # system prompt
├── FAISS_RAG/               # index + pipeline
├── dataset/                 # source docs for RAG
├── tests/test_unit.py       # unit tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .github/workflows/ci-cd.yml
```

## Getting started

### Prerequisites

- Python 3.11+
- A Groq API key — get one free at [console.groq.com/keys](https://console.groq.com/keys)

### Setup

```bash
git clone https://github.com/Chetan-verma/bot-project.git
cd bot-project

python -m venv venv
venv\Scripts\activate        # windows
# source venv/bin/activate   # mac/linux

pip install -r requirements.txt
```

Create a `.env` file:

```
GROQ_API_KEY=your_key_here
```

### Build the FAISS index (first time)

Put your PDFs/text files in `dataset/`, then:

```bash
python FAISS_RAG/rag_pipeline.py
```

### Run

```bash
# terminal 1 — api
python app.py

# terminal 2 — frontend
streamlit run streamlit_app.py
```

Open http://localhost:8501

## Docker

```bash
# with compose (recommended)
docker-compose up --build

# or standalone
docker build -t ai-chatbot .
docker run -p 8000:8000 -p 8501:8501 -e GROQ_API_KEY=your_key ai-chatbot
```

- API: http://localhost:8000
- Frontend: http://localhost:8501
- Swagger docs: http://localhost:8000/docs

## API endpoints

| Method | Path | What it does |
|--------|------|-------------|
| GET | `/health` | Health check |
| POST | `/session/create` | New session |
| GET | `/session/{id}` | Session history |
| DELETE | `/session/{id}` | Delete session |
| GET | `/sessions` | List all sessions |
| POST | `/chat` | Send message |

### Example (PowerShell)

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/chat" -Method POST -ContentType "application/json" -Body '{"session_id": "test", "message": "What is attention?"}'
```

Or just use the Swagger UI at http://localhost:8000/docs

## Tests

```bash
pytest tests/test_unit.py -v
```

Covers calculator, RAG cleaning, database CRUD, retry logic, orchestrator routing, API endpoints, state schema, and prompt template.

## Config

| What | Where | Default |
|------|-------|---------|
| Groq API key | `.env` | — |
| Sliding window size | `orchestrator.py` | 6 |
| Summarize threshold | `orchestrator.py` | 10 |
| RAG chunks returned | `rag.py` | 5 |
| LLM model | `groq.py` | llama-3.1-8b-instant |

## CI/CD

GitHub Actions pipeline on push to main/develop:

```
Lint → Test → Build → Push to Docker Hub (main only)
```

Needs these secrets in the repo settings: `DOCKER_USERNAME`, `DOCKER_PASSWORD`

## Tech stack

- [LangGraph](https://github.com/langchain-ai/langgraph) — graph-based orchestration
- [Groq](https://groq.com/) — fast LLM inference
- [FAISS](https://github.com/facebookresearch/faiss) — vector search
- [FastAPI](https://fastapi.tiangolo.com/) — backend
- [Streamlit](https://streamlit.io/) — frontend
