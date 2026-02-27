"""
FastAPI backend for the chatbot.

Endpoints:
  POST   /session/create       - new session
  GET    /session/{id}         - session history
  GET    /session/{id}/stats   - token usage & traces
  DELETE /session/{id}         - delete session
  GET    /sessions             - list all sessions
  POST   /chat                 - send message
  GET    /health               - health check
"""

import sys
import uuid
import logging
from pathlib import Path
from contextlib import asynccontextmanager

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent.orchestrator import ChatOrchestrator
from database.sql_lit import get_all_session_ids, delete_session_by_id, get_db_instance

log = logging.getLogger(__name__)


# -- request/response models --

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    session_id: str
    ai_response: str
    trace: list[dict] = []
    token_usage: list[dict] = []
    duration_ms: int = 0

class SessionResponse(BaseModel):
    session_id: str
    message: str

class HistoryMessage(BaseModel):
    role: str
    content: str

class SessionHistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryMessage]
    summary: str

class SessionInfo(BaseModel):
    session_id: str
    title: str
    message_count: int
    summary: str
    created_at: str = ""
    updated_at: str = ""

class ListSessionsResponse(BaseModel):
    sessions: list[SessionInfo]

class TokenStats(BaseModel):
    total_input: int = 0
    total_output: int = 0
    total_tokens: int = 0
    llm_calls: int = 0

class TraceEntry(BaseModel):
    id: int
    session_id: str
    timestamp: str
    user_message: str
    ai_response: str
    trace_data: list[dict] = []
    duration_ms: int = 0

class SessionStatsResponse(BaseModel):
    session_id: str
    token_stats: TokenStats
    recent_traces: list[TraceEntry] = []


# -- app setup --

bot: ChatOrchestrator | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global bot
    log.info("starting up...")
    try:
        bot = ChatOrchestrator()
        log.info("orchestrator ready")
    except Exception as e:
        log.error("startup failed: %s", e)
        raise
    yield
    log.info("shutting down")

app = FastAPI(
    title="AI Chatbot API",
    description="LangGraph chatbot with RAG and Calculator",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)


# -- endpoints --

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/sessions", response_model=ListSessionsResponse)
async def list_sessions():
    try:
        db = get_db_instance()
        data = db.list_sessions()
        sessions = [
            SessionInfo(
                session_id=s["session_id"],
                title=s.get("title", "New Chat"),
                message_count=s.get("message_count", 0),
                summary=s.get("summary", ""),
                created_at=s.get("created_at", ""),
                updated_at=s.get("updated_at", ""),
            )
            for s in data
        ]

        # fallback for old DBs without sessions table
        if not sessions:
            for sid in get_all_session_ids():
                history = bot.get_history(sid)
                title = "New Chat"
                for msg in history:
                    if msg.type == "human" and msg.content:
                        title = msg.content[:50] + ("…" if len(msg.content) > 50 else "")
                        break
                count = sum(1 for m in history if m.type in ("human", "ai") and m.content)
                sessions.append(SessionInfo(
                    session_id=sid, title=title, message_count=count, summary="",
                ))

        return ListSessionsResponse(sessions=sessions)
    except Exception as e:
        log.error("list_sessions: %s", e)
        raise HTTPException(500, detail=str(e))


@app.post("/session/create", response_model=SessionResponse)
async def create_session():
    try:
        sid = str(uuid.uuid4())
        get_db_instance().create_session(sid)
        return SessionResponse(session_id=sid, message=f"Session '{sid}' created.")
    except Exception as e:
        log.error("create_session: %s", e)
        raise HTTPException(500, detail=str(e))


@app.get("/session/{session_id}", response_model=SessionHistoryResponse)
async def get_session(session_id: str):
    try:
        history = bot.get_history(session_id)
        messages = [
            HistoryMessage(role=msg.type, content=msg.content)
            for msg in history if msg.content
        ]

        # grab summary from langgraph state
        state = bot._app.get_state({"configurable": {"thread_id": session_id}})
        summary = ""
        if state and state.values:
            summary = state.values.get("summary", "") or ""

        return SessionHistoryResponse(
            session_id=session_id, messages=messages, summary=summary,
        )
    except Exception as e:
        log.error("get_session '%s': %s", session_id, e)
        raise HTTPException(500, detail=str(e))


@app.delete("/session/{session_id}", response_model=SessionResponse)
async def delete_session(session_id: str):
    try:
        if not bot.get_history(session_id):
            raise HTTPException(404, detail=f"Session '{session_id}' not found.")

        if not delete_session_by_id(session_id):
            raise HTTPException(500, detail="Delete failed.")

        return SessionResponse(session_id=session_id, message=f"Session '{session_id}' deleted.")
    except HTTPException:
        raise  # don't wrap HTTPExceptions again
    except Exception as e:
        log.error("delete_session '%s': %s", session_id, e)
        raise HTTPException(500, detail=str(e))


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if not request.message.strip():
        raise HTTPException(400, detail="Message cannot be empty.")

    try:
        result = bot.chat_with_trace(
            message=request.message,
            thread_id=request.session_id,
        )

        # update session metadata
        db = get_db_instance()
        session = db.get_session(request.session_id)
        if not session:
            db.create_session(request.session_id, title=request.message[:50])
        else:
            updates = {"message_count": (session.get("message_count", 0) or 0) + 2}
            if session.get("title") in ("New Chat", ""):
                updates["title"] = request.message[:50] + ("…" if len(request.message) > 50 else "")
            db.update_session(request.session_id, **updates)

        # persist token usage
        for tu in result.get("token_usage", []):
            db.insert_token_usage(
                session_id=request.session_id,
                input_tokens=tu.get("input_tokens", 0),
                output_tokens=tu.get("output_tokens", 0),
                total_tokens=tu.get("total_tokens", 0),
                model=tu.get("model", ""),
                node=tu.get("node", "agent"),
            )

        # persist execution trace
        db.insert_trace(
            session_id=request.session_id,
            user_message=request.message,
            ai_response=result["response"],
            trace_data=result["trace"],
            duration_ms=result.get("duration_ms", 0),
        )

        return ChatResponse(
            session_id=request.session_id,
            ai_response=result["response"],
            trace=result["trace"],
            token_usage=result.get("token_usage", []),
            duration_ms=result.get("duration_ms", 0),
        )
    except Exception as e:
        log.error("chat error for '%s': %s", request.session_id, e)
        raise HTTPException(500, detail=str(e))


@app.get("/session/{session_id}/stats", response_model=SessionStatsResponse)
async def get_session_stats(session_id: str):
    """Get token usage stats and recent traces for a session."""
    try:
        db = get_db_instance()
        token_stats = db.get_session_token_stats(session_id)
        traces = db.get_session_traces(session_id, limit=20)

        return SessionStatsResponse(
            session_id=session_id,
            token_stats=TokenStats(**token_stats),
            recent_traces=[
                TraceEntry(
                    id=t["id"],
                    session_id=t["session_id"],
                    timestamp=t["timestamp"],
                    user_message=t.get("user_message", ""),
                    ai_response=t.get("ai_response", "")[:200],
                    trace_data=t.get("trace_data", []),
                    duration_ms=t.get("duration_ms", 0),
                )
                for t in traces
            ],
        )
    except Exception as e:
        log.error("get_session_stats '%s': %s", session_id, e)
        raise HTTPException(500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
