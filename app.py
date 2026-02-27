"""
FastAPI app — REST API for the LangGraph chatbot.

Endpoints:
  POST   /session/create          → create a new session
  GET    /session/{session_id}    → get session history
  DELETE /session/{session_id}    → delete a session
  POST   /chat                    → send a message and get AI response

Run:
  uvicorn app:app --reload
"""

import sys
import uuid
from pathlib import Path
from contextlib import asynccontextmanager

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent.orchestrator import ChatOrchestrator
from database.sql_lit import get_all_session_ids, delete_session_by_id, get_db_instance


# ─────────────────────────────────────────────────────────
#  Request / Response models
# ─────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    session_id: str
    ai_response: str
    trace: list[dict] = []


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


# ─────────────────────────────────────────────────────────
#  App lifespan — initialise orchestrator once on startup
# ─────────────────────────────────────────────────────────
bot: ChatOrchestrator | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise the orchestrator on startup."""
    global bot
    print("🔧  Initialising ChatOrchestrator …")
    bot = ChatOrchestrator()
    print("✅  ChatOrchestrator ready.")
    yield
    print("👋  Shutting down.")


# ─────────────────────────────────────────────────────────
#  FastAPI app
# ─────────────────────────────────────────────────────────
app = FastAPI(
    title="AI Chatbot API",
    description="LangGraph chatbot with RAG and Calculator tools",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────
#  Endpoints
# ─────────────────────────────────────────────────────────

# 0. List all existing sessions with metadata
@app.get("/sessions", response_model=ListSessionsResponse)
async def list_sessions():
    """Return all sessions with title, message count, and summary."""
    db = get_db_instance()
    sessions_data = db.list_sessions()

    sessions = []
    for s in sessions_data:
        sessions.append(SessionInfo(
            session_id=s["session_id"],
            title=s.get("title", "New Chat"),
            message_count=s.get("message_count", 0),
            summary=s.get("summary", ""),
            created_at=s.get("created_at", ""),
            updated_at=s.get("updated_at", ""),
        ))

    # Fallback: if sessions table is empty, try checkpoints
    if not sessions:
        ids = get_all_session_ids()
        for sid in ids:
            history = bot.get_history(sid)
            title = "New Chat"
            for msg in history:
                if msg.type == "human" and msg.content:
                    title = msg.content[:50] + ("…" if len(msg.content) > 50 else "")
                    break
            msg_count = sum(1 for m in history if m.type in ("human", "ai") and m.content)
            sessions.append(SessionInfo(
                session_id=sid,
                title=title,
                message_count=msg_count,
                summary="",
            ))

    return ListSessionsResponse(sessions=sessions)


# 1. Create a new session
@app.post("/session/create", response_model=SessionResponse)
async def create_session():
    """Create a new chat session and return its ID."""
    session_id = str(uuid.uuid4())
    # Register in the sessions metadata table
    db = get_db_instance()
    db.create_session(session_id)
    return SessionResponse(
        session_id=session_id,
        message=f"Session '{session_id}' created.",
    )


# 2. Get session history
@app.get("/session/{session_id}", response_model=SessionHistoryResponse)
async def get_session(session_id: str):
    """Retrieve the chat history for a session."""
    history = bot.get_history(session_id)

    messages = []
    for msg in history:
        if msg.content:  # skip empty tool-call messages
            messages.append(HistoryMessage(
                role=msg.type,  # "human", "ai", "tool"
                content=msg.content,
            ))

    # Get summary from state
    config = {"configurable": {"thread_id": session_id}}
    state = bot._app.get_state(config)
    summary = ""
    if state and state.values:
        summary = state.values.get("summary", "")

    return SessionHistoryResponse(
        session_id=session_id,
        messages=messages,
        summary=summary or "",
    )


# 3. Delete a session
@app.delete("/session/{session_id}", response_model=SessionResponse)
async def delete_session(session_id: str):
    """Delete a session's history from the database."""
    # Check if session exists
    history = bot.get_history(session_id)
    if not history:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    # Actually delete from the database
    deleted = delete_session_by_id(session_id)
    if not deleted:
        raise HTTPException(status_code=500, detail="Failed to delete session from database.")

    return SessionResponse(
        session_id=session_id,
        message=f"Session '{session_id}' deleted.",
    )


# 4. Chat — send message, get AI response
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Send a message to the chatbot and get the AI response."""
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    result = bot.chat_with_trace(
        message=request.message,
        thread_id=request.session_id,
    )

    # Update session metadata
    db = get_db_instance()
    session = db.get_session(request.session_id)
    if not session:
        # Auto-create if session wasn't formally created
        db.create_session(request.session_id, title=request.message[:50])
    else:
        # Update title if first message, and always update message count
        updates = {"message_count": (session.get("message_count", 0) or 0) + 2}  # +2 for human + ai
        if session.get("title") in ("New Chat", ""):
            updates["title"] = request.message[:50] + ("…" if len(request.message) > 50 else "")
        db.update_session(request.session_id, **updates)

    return ChatResponse(
        session_id=request.session_id,
        ai_response=result["response"],
        trace=result["trace"],
    )


# ─────────────────────────────────────────────────────────
#  Health check
# ─────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
