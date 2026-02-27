# 🤖 AI Chatbot — LangGraph + FastAPI + Streamlit

A production-ready AI chatbot powered by **LangGraph**, **Groq LLM**, and **RAG** (Retrieval-Augmented Generation). Features a FastAPI backend, Streamlit frontend, hybrid memory management, and full CI/CD pipeline.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🧠 **LangGraph Orchestrator** | Multi-node graph with agent → tools → summarize flow |
| 🔍 **RAG Search** | FAISS-based vector search over your documents |
| 🧮 **Calculator Tool** | Safe math evaluation with trig, logs, and constants |
| 💬 **Session Management** | Create, resume, and delete persistent chat sessions |
| 📝 **Hybrid Memory** | Sliding window + running summary keeps context bounded |
| 🔄 **Retry Logic** | Exponential backoff on LLM calls, tools, and API requests |
| 📊 **Execution Traces** | See which nodes fired and tools used for each response |
| 🐳 **Docker Ready** | Dockerfile + Docker Compose for one-command deployment |
| 🚀 **CI/CD Pipeline** | GitHub Actions: lint → test → build → push |

---

## 🏗️ Architecture

```
┌────────────────────┐         ┌─────────────────────────┐
│   Streamlit UI     │  HTTP   │     FastAPI Backend      │
│   (port 8501)      │────────▶│     (port 8000)          │
│                    │         │                          │
│  • Chat interface  │         │  POST /chat              │
│  • Session sidebar │         │  POST /session/create    │
│  • Execution trace │         │  GET  /session/{id}      │
│  • Refresh/Delete  │         │  DELETE /session/{id}    │
└────────────────────┘         │  GET  /sessions          │
                               └──────────┬──────────────┘
                                          │
                               ┌──────────▼──────────────┐
                               │   LangGraph Orchestrator │
                               │                          │
                               │  START → agent ──┬─▶ tools (loop)
                               │                  ├─▶ summarize → END
                               │                  └─▶ END
                               └──────────┬──────────────┘
                                          │
                          ┌───────────────┼───────────────┐
                          │               │               │
                    ┌─────▼─────┐   ┌─────▼─────┐  ┌─────▼─────┐
                    │  Groq LLM │   │ RAG/FAISS  │  │ Calculator│
                    │  (Llama)  │   │ (search)   │  │ (math)    │
                    └───────────┘   └───────────┘  └───────────┘
```

### Hybrid Memory Strategy

```
Messages 1-10:  Full messages kept → agent → END (no summary overhead)
Messages 11+:   Threshold exceeded → agent → summarize → END
                 • Evicts oldest messages into a running summary
                 • Keeps last 6 messages in sliding window
                 • LLM always sees: system prompt + summary + last 6 msgs
```

---

## 📁 Project Structure

```
├── agent/
│   └── orchestrator.py      # LangGraph chatbot orchestrator
├── app.py                   # FastAPI REST API
├── streamlit_app.py         # Streamlit frontend
├── database/
│   └── sql_lit.py           # SQLite checkpointer for sessions
├── FAISS_RAG/
│   ├── rag_pipeline.py      # Build FAISS index from documents
│   └── vectorstore/         # Pre-built FAISS index
├── Instructions/
│   └── prompt.py            # System prompt template
├── llm/
│   └── groq.py              # Groq LLM wrapper
├── state/
│   └── state.py             # LangGraph state definition
├── tools/
│   ├── calculator.py        # Math evaluator tool
│   └── rag.py               # RAG retriever tool
├── dataset/                 # Source documents for RAG
├── tests/
│   └── test_unit.py         # Unit tests (58 tests)
├── Dockerfile               # Multi-stage Docker build
├── docker-compose.yml       # Run API + Frontend together
├── requirements.txt         # Python dependencies
├── .github/workflows/
│   └── ci-cd.yml            # GitHub Actions CI/CD pipeline
└── .env                     # Environment variables (not committed)
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- [Groq API Key](https://console.groq.com/keys) (free tier available)

### 1. Clone & Install

```bash
git clone https://github.com/Chetan-verma/bot-project.git
cd ai-chatbot

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Build FAISS Index (first time only)

Place your PDF/text documents in the `dataset/` folder, then:

```bash
python FAISS_RAG/rag_pipeline.py
```

### 4. Run

```bash
# Terminal 1: Start the API
python app.py

# Terminal 2: Start the frontend
streamlit run streamlit_app.py
```

Then open **http://localhost:8501** in your browser.

---

## 🐳 Docker

### Using Docker Compose (recommended)

```bash
# Build and start both services
docker-compose up --build

# Run in background
docker-compose up -d --build
```

- **API**: http://localhost:8000
- **Frontend**: http://localhost:8501

### Using Docker directly

```bash
# Build
docker build -t ai-chatbot .

# Run
docker run -p 8000:8000 -p 8501:8501 \
  -e GROQ_API_KEY=your_key_here \
  ai-chatbot
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/test_unit.py -v

# Run a specific test class
pytest tests/test_unit.py::TestCalculator -v

# Run with coverage
pytest tests/test_unit.py -v --tb=short
```

### Test Coverage

| Module | Tests | What's tested |
|--------|-------|---------------|
| Calculator | 14 | Arithmetic, trig, errors, edge cases |
| RAG Cleaning | 12 | PDF artifact removal, email/URL stripping |
| Database | 7 | Session CRUD, unique IDs, delete |
| Retry Logic | 6 | Backoff timing, fail/succeed scenarios |
| Orchestrator | 4 | Routing: tools / summarize / end |
| FastAPI | 7 | All API endpoints |
| State & Prompt | 7 | Schema validation, prompt formatting |

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/session/create` | Create a new chat session |
| `GET` | `/session/{id}` | Get session history |
| `DELETE` | `/session/{id}` | Delete a session permanently |
| `GET` | `/sessions` | List all sessions with metadata |
| `POST` | `/chat` | Send a message, get AI response + trace |

### Example: Chat

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "my-session", "message": "What is attention?"}'
```

Response:
```json
{
  "session_id": "my-session",
  "ai_response": "Attention is a mechanism that...",
  "trace": [
    {"node": "agent", "tools_requested": ["rag_search"]},
    {"node": "tools", "tool_results": [{"tool": "rag_search", "result_preview": "..."}]},
    {"node": "agent", "has_response": true}
  ]
}
```

---

## ⚙️ Configuration

| Parameter | Location | Default | Description |
|-----------|----------|---------|-------------|
| `GROQ_API_KEY` | `.env` | — | Groq API key (required) |
| `WINDOW_SIZE` | `orchestrator.py` | `6` | Sliding window: recent messages kept |
| `SUMMARIZE_THRESHOLD` | `orchestrator.py` | `10` | Trigger summarization after N messages |
| `k` | `rag.py` | `5` | Number of RAG chunks to retrieve |
| `model_name` | `groq.py` | `llama-3.1-8b-instant` | Groq model to use |

---

## 🔄 CI/CD Pipeline

Runs on every push to `main`/`develop` and PRs to `main`:

```
🔍 Lint  →  🧪 Test  →  🐳 Build  →  🚀 Push (main only)
```

### Required GitHub Secrets

| Secret | Purpose |
|--------|---------|
| `DOCKER_USERNAME` | Docker Hub username |
| `DOCKER_PASSWORD` | Docker Hub access token |

---

## 📄 License

This project is for educational and personal use.

---

## 🙏 Acknowledgments

- [LangGraph](https://github.com/langchain-ai/langgraph) — Graph-based LLM orchestration
- [Groq](https://groq.com/) — Ultra-fast LLM inference
- [FAISS](https://github.com/facebookresearch/faiss) — Efficient similarity search
- [Streamlit](https://streamlit.io/) — Rapid UI for ML apps
- [FastAPI](https://fastapi.tiangolo.com/) — Modern Python web framework
