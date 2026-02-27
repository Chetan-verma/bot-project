"""
Streamlit frontend for the chatbot API.

Run:
  1. python app.py          (start the API)
  2. streamlit run streamlit_app.py
"""

import os
import time
import logging

import streamlit as st
import requests

log = logging.getLogger(__name__)
API = os.environ.get("API_BASE", "http://localhost:8000")


# -- page setup --

st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    * { font-family: 'Inter', sans-serif; }
    .stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }

    .main-header {
        text-align: center; padding: 1rem 0;
        background: linear-gradient(90deg, #667eea, #764ba2);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        font-size: 2.5rem; font-weight: 800;
    }
    .session-badge {
        background: rgba(102,126,234,0.15); border: 1px solid rgba(102,126,234,0.3);
        border-radius: 8px; padding: 0.5rem 1rem;
        color: #a0aec0; font-size: 0.8rem; font-family: monospace;
    }
    .sidebar-title {
        background: linear-gradient(90deg, #667eea, #764ba2);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        font-weight: 800; font-size: 1.3rem; margin-bottom: 0.5rem;
    }
    .session-card {
        background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px; padding: 0.75rem 1rem; margin-bottom: 0.5rem;
        transition: all 0.2s;
    }
    .session-card:hover {
        background: rgba(102,126,234,0.12); border-color: rgba(102,126,234,0.3);
        transform: translateY(-1px);
    }
    .session-card.active {
        background: linear-gradient(135deg, rgba(102,126,234,0.2), rgba(118,75,162,0.15));
        border-color: rgba(102,126,234,0.5);
    }
    .session-card-title { color: #e2e8f0; font-weight: 600; font-size: 0.9rem;
        overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .session-card-count {
        background: rgba(102,126,234,0.2); color: #667eea;
        font-size: 0.7rem; font-weight: 600; padding: 0.15rem 0.5rem; border-radius: 20px;
    }
    .summary-box {
        background: rgba(102,126,234,0.08); border: 1px solid rgba(102,126,234,0.2);
        border-radius: 10px; padding: 0.8rem; margin-top: 0.5rem;
    }
    .summary-label { color: #667eea; font-weight: 700; font-size: 0.75rem;
        text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.3rem; }
    .summary-text { color: #a0aec0; font-size: 0.8rem; line-height: 1.4; }
    .no-sessions { text-align: center; padding: 2rem 1rem; color: #4a5568; }
    .no-sessions-icon { font-size: 2.5rem; margin-bottom: 0.5rem; }
    .no-sessions-text { font-size: 0.85rem; color: #718096; }
    .section-label { color: #718096; font-size: 0.7rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.5rem; }
    div[data-testid="stChatMessage"] {
        background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px; margin-bottom: 0.5rem;
    }
    .token-stats {
        display: inline-flex; gap: 0.75rem; align-items: center; flex-wrap: wrap;
        background: rgba(102,126,234,0.08); border: 1px solid rgba(102,126,234,0.18);
        border-radius: 8px; padding: 0.35rem 0.8rem; margin-top: 0.25rem;
        font-size: 0.72rem; color: #a0aec0;
    }
    .token-stats span { font-weight: 600; color: #667eea; }
</style>
""", unsafe_allow_html=True)


# -- api helpers --

def _retry(fn, retries=3, delay=1.0):
    """Retry with exponential backoff."""
    err = None
    for i in range(1, retries + 1):
        try:
            return fn()
        except Exception as e:
            err = e
            if i < retries:
                time.sleep(delay * (2 ** (i - 1)))
    raise err


def api_create_session():
    try:
        resp = _retry(lambda: requests.post(f"{API}/session/create", timeout=10))
        return resp.json()["session_id"]
    except Exception as e:
        log.error("create session failed: %s", e)
        st.error(f"Failed to create session: {e}")
        return None


def api_chat(session_id, message):
    try:
        def call():
            r = requests.post(f"{API}/chat",
                              json={"session_id": session_id, "message": message}, timeout=60)
            r.raise_for_status()
            return r.json()
        data = _retry(call)
        return {
            "ai_response": data.get("ai_response", ""),
            "trace": data.get("trace", []),
            "token_usage": data.get("token_usage", []),
            "duration_ms": data.get("duration_ms", 0),
        }
    except Exception as e:
        log.error("chat failed: %s", e)
        return {"ai_response": f"Error: {e}", "trace": [], "token_usage": [], "duration_ms": 0}


def api_get_history(session_id):
    try:
        return _retry(lambda: requests.get(f"{API}/session/{session_id}", timeout=10).json())
    except Exception as e:
        log.error("get history failed: %s", e)
        return {"messages": [], "summary": ""}


def api_delete_session(session_id):
    try:
        _retry(lambda: requests.delete(f"{API}/session/{session_id}", timeout=10))
        return True
    except Exception as e:
        log.error("delete failed: %s", e)
        return False


def api_list_sessions():
    try:
        return _retry(lambda: requests.get(f"{API}/sessions", timeout=15).json().get("sessions", []))
    except Exception as e:
        log.error("list sessions failed: %s", e)
        st.sidebar.warning(f"Could not load sessions: {e}")
        return []


def _load_sessions():
    """Pull sessions from API into streamlit state."""
    existing = api_list_sessions()
    if not existing:
        return False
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


# -- helpers for session info --

def _title(sid):
    info = st.session_state.session_map.get(sid)
    if info and info.get("title") and info["title"] != "New Chat":
        return info["title"]
    return "💬 New Chat"

def _count(sid):
    info = st.session_state.session_map.get(sid)
    return info.get("message_count", 0) if info else 0

def _summary(sid):
    info = st.session_state.session_map.get(sid)
    return info.get("summary", "") if info else ""


# -- init state --

if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "sessions" not in st.session_state:
    st.session_state.sessions = []
if "session_map" not in st.session_state:
    st.session_state.session_map = {}
if "loaded" not in st.session_state:
    if _load_sessions():
        st.session_state.loaded = True


# -- sidebar --

with st.sidebar:
    st.markdown('<p class="sidebar-title">🤖 AI Chatbot</p>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 1])
    with col1:
        if st.button("✨  New Chat", use_container_width=True, type="primary"):
            sid = api_create_session()
            if sid:
                st.session_state.session_id = sid
                st.session_state.messages = []
                if sid not in st.session_state.sessions:
                    st.session_state.sessions.append(sid)
                st.session_state.session_map[sid] = {"title": "💬 New Chat", "message_count": 0, "summary": ""}
                st.rerun()
    with col2:
        if st.button("🔄", use_container_width=True, help="Refresh"):
            _load_sessions()
            st.session_state.loaded = True
            st.rerun()

    st.markdown("")

    if st.session_state.sessions:
        st.markdown('<p class="section-label">💬 Chat History</p>', unsafe_allow_html=True)

        for sid in st.session_state.sessions:
            t = _title(sid)
            c = _count(sid)
            active = sid == st.session_state.session_id
            dot = "🟢 " if active else "💬 "

            c1, c2 = st.columns([5, 1])
            with c1:
                if st.button(f"{dot}{t}  ({c})", key=f"sw_{sid}", use_container_width=True):
                    st.session_state.session_id = sid
                    data = api_get_history(sid)
                    st.session_state.messages = [
                        {"role": m["role"], "content": m["content"]}
                        for m in data.get("messages", [])
                        if m["role"] in ("human", "ai")
                    ]
                    st.session_state.session_map[sid] = {
                        "title": _title(sid),
                        "message_count": len(st.session_state.messages),
                        "summary": data.get("summary", ""),
                    }
                    st.rerun()
            with c2:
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
            <div class="no-sessions-text">No chats yet.<br>Click <strong>New Chat</strong> to start!</div>
        </div>
        """, unsafe_allow_html=True)

    # show summary for active session
    if st.session_state.session_id:
        s = _summary(st.session_state.session_id)
        if not s:
            data = api_get_history(st.session_state.session_id)
            s = data.get("summary", "")
        if s:
            st.markdown(f"""
            <div class="summary-box">
                <div class="summary-label">📝 Summary</div>
                <div class="summary-text">{s}</div>
            </div>
            """, unsafe_allow_html=True)


# -- main chat area --

st.markdown('<h1 class="main-header">🤖 AI Chatbot</h1>', unsafe_allow_html=True)

if st.session_state.session_id:
    t = _title(st.session_state.session_id)
    st.markdown(
        f'<div class="session-badge">💬 {t} &nbsp;•&nbsp; '
        f'<span style="opacity:0.5">{st.session_state.session_id[:8]}</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown("")

    for msg in st.session_state.messages:
        role = "user" if msg["role"] == "human" else "assistant"
        with st.chat_message(role):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Type your message…"):
        # show user msg
        st.session_state.messages.append({"role": "human", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # get response
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                result = api_chat(st.session_state.session_id, prompt)
            response = result["ai_response"]
            trace = result["trace"]
            st.markdown(response)

            if trace:
                with st.expander("🔍 Execution Trace", expanded=False):
                    for i, step in enumerate(trace):
                        n = step.get("node", "?")
                        if n == "agent":
                            if step.get("tools_requested"):
                                st.markdown(f"**{i+1}. 🧠 Agent** → tools: `{', '.join(step['tools_requested'])}`")
                            elif step.get("has_response"):
                                st.markdown(f"**{i+1}. 🧠 Agent** → final response")
                        elif n == "tools":
                            for tr in step.get("tool_results", []):
                                st.markdown(f"**{i+1}. 🔧 {tr['tool']}** → {tr['result_preview'][:80]}…")
                        elif n == "summarize":
                            st.markdown(f"**{i+1}. 📝 Summarize** → trimmed old messages")
                        elif n == "error":
                            st.markdown(f"**{i+1}. ❌ Error** → {step.get('detail', '')}")

            # show token usage stats
            token_usage = result.get("token_usage", [])
            duration_ms = result.get("duration_ms", 0)
            if token_usage:
                total_in = sum(t.get("input_tokens", 0) for t in token_usage)
                total_out = sum(t.get("output_tokens", 0) for t in token_usage)
                total_tok = sum(t.get("total_tokens", 0) for t in token_usage)
                model = token_usage[0].get("model", "") if token_usage else ""
                st.markdown(
                    f'<div class="token-stats">'
                    f'📊 <span>{total_tok}</span> tokens '
                    f'(⬅ {total_in} in · ➡ {total_out} out) '
                    f'&nbsp;•&nbsp; ⏱ <span>{duration_ms}ms</span>'
                    f'{f" &nbsp;•&nbsp; 🤖 {model}" if model else ""}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        st.session_state.messages.append({"role": "ai", "content": response})

        # update title on first message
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
    # welcome screen
    st.markdown("")
    _, center, _ = st.columns([1, 2, 1])
    with center:
        st.markdown("""
        <div style="text-align:center; padding:3rem;
             background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.08);
             border-radius:16px;">
            <p style="font-size:3rem; margin-bottom:1rem;">💬</p>
            <p style="color:#e2e8f0; font-size:1.2rem; font-weight:600; margin-bottom:0.5rem;">
                Welcome to AI Chatbot
            </p>
            <p style="color:#a0aec0; font-size:0.95rem;">
                Click <strong>✨ New Chat</strong> in the sidebar to start,<br>
                or select a previous conversation.
            </p>
        </div>
        """, unsafe_allow_html=True)
