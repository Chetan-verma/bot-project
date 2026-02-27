"""
Streamlit Chat UI — frontend for the LangGraph chatbot API.

Run:
  1. Start the API:    python app.py
  2. Start Streamlit:  streamlit run streamlit_app.py
"""

import os
import streamlit as st
import requests

API_BASE = os.environ.get("API_BASE", "http://localhost:8000")


# ─────────────────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="wide",
)

# ─────────────────────────────────────────────────────────
#  Custom CSS
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    * { font-family: 'Inter', sans-serif; }

    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    }

    /* ── Header ─────────────────────── */
    .main-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(90deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
    }
    .session-badge {
        background: rgba(102, 126, 234, 0.15);
        border: 1px solid rgba(102, 126, 234, 0.3);
        border-radius: 8px;
        padding: 0.5rem 1rem;
        color: #a0aec0;
        font-size: 0.8rem;
        font-family: monospace;
    }

    /* ── Sidebar styling ────────────── */
    .sidebar-title {
        background: linear-gradient(90deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 1.3rem;
        margin-bottom: 0.5rem;
        letter-spacing: -0.02em;
    }

    /* Session card */
    .session-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        transition: all 0.2s ease;
        cursor: pointer;
    }
    .session-card:hover {
        background: rgba(102, 126, 234, 0.12);
        border-color: rgba(102, 126, 234, 0.3);
        transform: translateY(-1px);
    }
    .session-card.active {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.2), rgba(118, 75, 162, 0.15));
        border-color: rgba(102, 126, 234, 0.5);
        box-shadow: 0 0 20px rgba(102, 126, 234, 0.1);
    }
    .session-card-title {
        color: #e2e8f0;
        font-weight: 600;
        font-size: 0.9rem;
        margin-bottom: 0.3rem;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .session-card-meta {
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .session-card-count {
        background: rgba(102, 126, 234, 0.2);
        color: #667eea;
        font-size: 0.7rem;
        font-weight: 600;
        padding: 0.15rem 0.5rem;
        border-radius: 20px;
    }
    .session-card-id {
        color: #4a5568;
        font-size: 0.65rem;
        font-family: monospace;
    }

    /* Summary box */
    .summary-box {
        background: rgba(102, 126, 234, 0.08);
        border: 1px solid rgba(102, 126, 234, 0.2);
        border-radius: 10px;
        padding: 0.8rem;
        margin-top: 0.5rem;
    }
    .summary-label {
        color: #667eea;
        font-weight: 700;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.3rem;
    }
    .summary-text {
        color: #a0aec0;
        font-size: 0.8rem;
        line-height: 1.4;
    }

    /* No sessions placeholder */
    .no-sessions {
        text-align: center;
        padding: 2rem 1rem;
        color: #4a5568;
    }
    .no-sessions-icon {
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    .no-sessions-text {
        font-size: 0.85rem;
        color: #718096;
    }

    /* Chat messages */
    div[data-testid="stChatMessage"] {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        margin-bottom: 0.5rem;
    }

    /* Section labels */
    .section-label {
        color: #718096;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.5rem;
        padding-left: 0.2rem;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
#  Helper functions
# ─────────────────────────────────────────────────────────
import time as _time


def _api_retry(fn, *, max_retries: int = 3, base_delay: float = 1.0):
    """Retry an API call with exponential backoff."""
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                _time.sleep(base_delay * (2 ** (attempt - 1)))
    raise last_err


def api_create_session() -> str | None:
    try:
        def _call():
            resp = requests.post(f"{API_BASE}/session/create", timeout=10)
            resp.raise_for_status()
            return resp.json()["session_id"]
        return _api_retry(_call)
    except Exception as e:
        st.error(f"Failed to create session: {e}")
        return None


def api_chat(session_id: str, message: str) -> dict:
    """Send a chat message and return {ai_response, trace}."""
    try:
        def _call():
            resp = requests.post(f"{API_BASE}/chat", json={
                "session_id": session_id,
                "message": message,
            }, timeout=60)
            resp.raise_for_status()
            return resp.json()
        data = _api_retry(_call)
        return {
            "ai_response": data.get("ai_response", ""),
            "trace": data.get("trace", []),
        }
    except Exception as e:
        return {"ai_response": f"Error: {e}", "trace": []}


def api_get_history(session_id: str) -> dict:
    try:
        def _call():
            resp = requests.get(f"{API_BASE}/session/{session_id}", timeout=10)
            resp.raise_for_status()
            return resp.json()
        return _api_retry(_call)
    except Exception:
        return {"messages": [], "summary": ""}


def api_delete_session(session_id: str) -> bool:
    try:
        def _call():
            resp = requests.delete(f"{API_BASE}/session/{session_id}", timeout=10)
            resp.raise_for_status()
            return True
        return _api_retry(_call)
    except Exception:
        return False


def api_list_sessions() -> list[dict]:
    """Fetch all existing sessions with metadata from the API."""
    try:
        def _call():
            resp = requests.get(f"{API_BASE}/sessions", timeout=15)
            resp.raise_for_status()
            return resp.json().get("sessions", [])
        return _api_retry(_call)
    except Exception as e:
        st.sidebar.warning(f"⚠️ Could not load sessions: {e}")
        return []



def _load_sessions_from_api():
    """Load sessions from the API into session state. Returns True on success."""
    existing = api_list_sessions()
    if existing:
        st.session_state.sessions = [s["session_id"] for s in existing]
        st.session_state.session_map = {
            s["session_id"]: {
                "title": s.get("title", "New Chat"),
                "message_count": s.get("message_count", 0),
                "summary": s.get("summary", ""),
            }
            for s in existing
        }
        return True
    return False


# ─────────────────────────────────────────────────────────
#  Session state init
# ─────────────────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "sessions" not in st.session_state:
    st.session_state.sessions = []
if "session_map" not in st.session_state:
    st.session_state.session_map = {}

# Load existing sessions from the database on first run
# Only mark as loaded if we actually got data (so it retries on failure)
if "sessions_loaded" not in st.session_state:
    if _load_sessions_from_api():
        st.session_state.sessions_loaded = True


def _get_session_title(sid: str) -> str:
    """Get a display-friendly title for a session."""
    info = st.session_state.session_map.get(sid)
    if info and info.get("title") and info["title"] != "New Chat":
        return info["title"]
    return "💬 New Chat"


def _get_session_count(sid: str) -> int:
    info = st.session_state.session_map.get(sid)
    return info.get("message_count", 0) if info else 0


def _get_session_summary(sid: str) -> str:
    info = st.session_state.session_map.get(sid)
    return info.get("summary", "") if info else ""


# ─────────────────────────────────────────────────────────
#  Sidebar — session management
# ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="sidebar-title">🤖 AI Chatbot</p>', unsafe_allow_html=True)

    # Top row: New Chat + Refresh
    btn_col1, btn_col2 = st.columns([3, 1])
    with btn_col1:
        if st.button("✨  New Chat", use_container_width=True, type="primary"):
            sid = api_create_session()
            if sid:
                st.session_state.session_id = sid
                st.session_state.messages = []
                if sid not in st.session_state.sessions:
                    st.session_state.sessions.append(sid)
                st.session_state.session_map[sid] = {
                    "title": "💬 New Chat",
                    "message_count": 0,
                    "summary": "",
                }
                st.rerun()
    with btn_col2:
        if st.button("🔄", use_container_width=True, help="Refresh session list from database"):
            _load_sessions_from_api()
            st.session_state.sessions_loaded = True
            st.rerun()

    st.markdown("")

    # Session list
    if st.session_state.sessions:
        st.markdown('<p class="section-label">💬 Chat History</p>', unsafe_allow_html=True)

        for sid in st.session_state.sessions:
            title = _get_session_title(sid)
            count = _get_session_count(sid)
            is_active = sid == st.session_state.session_id
            indicator = "🟢 " if is_active else "💬 "

            # Single row: clickable title button + delete button
            col1, col2 = st.columns([5, 1])
            with col1:
                btn_label = f"{indicator}{title}  ({count})"
                if st.button(btn_label, key=f"switch_{sid}", use_container_width=True):
                    st.session_state.session_id = sid
                    # Load history from API
                    data = api_get_history(sid)
                    st.session_state.messages = [
                        {"role": m["role"], "content": m["content"]}
                        for m in data.get("messages", [])
                        if m["role"] in ("human", "ai")
                    ]
                    # Update session map with fresh data
                    st.session_state.session_map[sid] = {
                        "title": _get_session_title(sid),
                        "message_count": len(st.session_state.messages),
                        "summary": data.get("summary", ""),
                    }
                    st.rerun()
            with col2:
                if st.button("🗑️", key=f"del_{sid}"):
                    api_delete_session(sid)
                    st.session_state.sessions.remove(sid)
                    st.session_state.session_map.pop(sid, None)
                    if st.session_state.session_id == sid:
                        st.session_state.session_id = None
                        st.session_state.messages = []
                    st.rerun()

    else:
        st.markdown("""
        <div class="no-sessions">
            <div class="no-sessions-icon">🗨️</div>
            <div class="no-sessions-text">
                No chats yet.<br>Click <strong>New Chat</strong> to start!
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Show summary if available for active session
    if st.session_state.session_id:
        summary = _get_session_summary(st.session_state.session_id)
        if not summary:
            # Fetch fresh summary from API
            data = api_get_history(st.session_state.session_id)
            summary = data.get("summary", "")
        if summary:
            st.markdown(f"""
            <div class="summary-box">
                <div class="summary-label">📝 Summary</div>
                <div class="summary-text">{summary}</div>
            </div>
            """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
#  Main chat area
# ─────────────────────────────────────────────────────────
st.markdown('<h1 class="main-header">🤖 AI Chatbot</h1>', unsafe_allow_html=True)

if st.session_state.session_id:
    # Show current session title
    title = _get_session_title(st.session_state.session_id)
    st.markdown(
        f'<div class="session-badge">💬 {title} &nbsp;•&nbsp; <span style="opacity:0.5">{st.session_state.session_id[:8]}</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown("")

    # Display chat messages
    for msg in st.session_state.messages:
        role = "user" if msg["role"] == "human" else "assistant"
        with st.chat_message(role):
            st.markdown(msg["content"])

    # Chat input
    if prompt := st.chat_input("Type your message…"):
        # Show user message
        st.session_state.messages.append({"role": "human", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get AI response + trace
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                result = api_chat(st.session_state.session_id, prompt)
            response = result["ai_response"]
            trace = result["trace"]
            st.markdown(response)

            # Show execution trace in expander
            if trace:
                with st.expander("🔍 Execution Trace", expanded=False):
                    for i, step in enumerate(trace):
                        node = step.get("node", "unknown")
                        if node == "agent":
                            if step.get("tools_requested"):
                                tools = ", ".join(step["tools_requested"])
                                st.markdown(f"**{i+1}. 🧠 Agent** → requested tools: `{tools}`")
                            elif step.get("has_response"):
                                st.markdown(f"**{i+1}. 🧠 Agent** → generated final response")
                            else:
                                st.markdown(f"**{i+1}. 🧠 Agent**")
                        elif node == "tools":
                            tool_results = step.get("tool_results", [])
                            for tr in tool_results:
                                st.markdown(f"**{i+1}. 🔧 Tool: `{tr['tool']}`** → {tr['result_preview'][:80]}…")
                        elif node == "summarize":
                            st.markdown(f"**{i+1}. 📝 Summarize** → trimmed old messages")
                        elif node == "error":
                            st.markdown(f"**{i+1}. ❌ Error** → {step.get('detail', '')}")

        st.session_state.messages.append({"role": "ai", "content": response})

        # Update session title if this is the first message
        sid = st.session_state.session_id
        info = st.session_state.session_map.get(sid, {})
        if info.get("title") in ("💬 New Chat", "New Chat", "") or info.get("message_count", 0) == 0:
            st.session_state.session_map[sid] = {
                "title": prompt[:50] + ("…" if len(prompt) > 50 else ""),
                "message_count": len(st.session_state.messages),
                "summary": info.get("summary", ""),
            }
        else:
            st.session_state.session_map[sid]["message_count"] = len(st.session_state.messages)

else:
    # No session active — welcome screen
    st.markdown("")
    st.markdown("")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style="text-align: center; padding: 3rem;
             background: rgba(255,255,255,0.03);
             border: 1px solid rgba(255,255,255,0.08);
             border-radius: 16px;">
            <p style="font-size: 3rem; margin-bottom: 1rem;">💬</p>
            <p style="color: #e2e8f0; font-size: 1.2rem; font-weight: 600; margin-bottom: 0.5rem;">
                Welcome to AI Chatbot
            </p>
            <p style="color: #a0aec0; font-size: 0.95rem;">
                Click <strong>✨ New Chat</strong> in the sidebar to start chatting,<br>
                or select a previous conversation.
            </p>
        </div>
        """, unsafe_allow_html=True)
