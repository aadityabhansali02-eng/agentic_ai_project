
import os
import uuid
import streamlit as st
from agent import build_agent

st.set_page_config(
    page_title="PhysicsBot — Study Buddy",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Sora:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Sora', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #0d0d1a 0%, #0a1628 50%, #0d0d1a 100%);
        color: #e0e8ff;
    }

    .main-header {
        text-align: center;
        padding: 1.5rem 0 0.5rem 0;
        font-family: 'Space Mono', monospace;
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #60a5fa, #a78bfa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: -1px;
    }

    .sub-header {
        text-align: center;
        color: #94a3b8;
        font-size: 0.9rem;
        margin-bottom: 1.5rem;
        letter-spacing: 0.05em;
    }

    .chat-user {
        background: linear-gradient(135deg, #1e3a5f, #1a2744);
        border-left: 3px solid #60a5fa;
        padding: 12px 16px;
        border-radius: 0 12px 12px 12px;
        margin: 8px 0;
        color: #dbeafe;
        font-size: 0.95rem;
    }

    .chat-bot {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border-left: 3px solid #a78bfa;
        padding: 12px 16px;
        border-radius: 0 12px 12px 12px;
        margin: 8px 0;
        color: #e2e8f0;
        font-size: 0.95rem;
        line-height: 1.6;
    }

    .metric-pill {
        display: inline-block;
        background: rgba(167, 139, 250, 0.15);
        border: 1px solid rgba(167, 139, 250, 0.3);
        color: #a78bfa;
        padding: 3px 10px;
        border-radius: 20px;
        font-family: 'Space Mono', monospace;
        font-size: 0.72rem;
        margin-right: 6px;
    }

    .metric-pill.route {
        background: rgba(52, 211, 153, 0.15);
        border-color: rgba(52, 211, 153, 0.3);
        color: #34d399;
    }

    .metric-pill.source {
        background: rgba(96, 165, 250, 0.15);
        border-color: rgba(96, 165, 250, 0.3);
        color: #60a5fa;
    }

    .topic-tag {
        display: inline-block;
        background: rgba(96, 165, 250, 0.1);
        border: 1px solid rgba(96, 165, 250, 0.25);
        color: #93c5fd;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        margin: 2px;
    }

    .sidebar-section {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 10px;
        padding: 12px;
        margin-bottom: 12px;
    }

    div[data-testid="stChatInput"] {
        border-top: 1px solid rgba(96, 165, 250, 0.2);
    }

    .stButton > button {
        background: linear-gradient(135deg, #1e3a8a, #312e81);
        color: #bfdbfe;
        border: 1px solid rgba(96, 165, 250, 0.3);
        border-radius: 8px;
        font-family: 'Space Mono', monospace;
        font-size: 0.8rem;
        width: 100%;
        transition: all 0.2s;
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, #2563eb, #4c1d95);
        border-color: #60a5fa;
        color: #fff;
    }

    code, pre {
        font-family: 'Space Mono', monospace !important;
        background: rgba(30, 58, 95, 0.4) !important;
        color: #7dd3fc !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_agent():
    groq_key = os.environ.get("GROQ_API_KEY")
    if not groq_key:
        st.error("❌ GROQ_API_KEY environment variable not set.")
        return None
    
    compiled_app, llm, embedder, collection = build_agent(groq_key)
    return compiled_app

agent_app = get_agent()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "last_meta" not in st.session_state:
    st.session_state.last_meta = {}


with st.sidebar:
    st.markdown("### ⚛️ PhysicsBot")
    st.markdown("<p style='color:#94a3b8;font-size:0.8rem;'>Agentic AI Capstone | 2026</p>", unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("**📚 Knowledge Base Topics**")
    topics = [
        "Newton's Laws of Motion",
        "Work, Energy & Power",
        "Waves & SHM",
        "Thermodynamics",
        "Electrostatics",
        "Current Electricity",
        "Magnetism & EMI",
        "Optics",
        "Modern Physics",
        "Gravitation",
    ]
    for t in topics:
        st.markdown(f"<span class='topic-tag'>⚡ {t}</span>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("**🛠️ Agent Capabilities**")
    st.markdown("""
- 🧠 Remembers your name & context
- 🔍 Retrieves from curated KB (10 docs)
- 🔁 Self-reflection faithfulness check
- 📅 Real-time date/time tool
- 🛡️ Refuses to hallucinate formulas
    """)
    st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.last_meta:
        meta = st.session_state.last_meta
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        st.markdown("**📊 Last Response Metrics**")
        st.markdown(f"Route: `{meta.get('route', '—')}`")
        st.markdown(f"Faithfulness: `{meta.get('faithfulness', 0):.2f}`")
        sources = meta.get("sources", [])
        if sources:
            st.markdown(f"Sources: `{', '.join(sources[:2])}`")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    if st.button("🔄 New Conversation"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.last_meta = {}
        st.rerun()

    st.markdown(
        "<p style='color:#475569;font-size:0.72rem;text-align:center;margin-top:1rem;'>"
        "Thread: " + st.session_state.thread_id[:8] + "...</p>",
        unsafe_allow_html=True
    )


st.markdown('<div class="main-header">⚛️ PhysicsBot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Your 24/7 Physics Study Assistant — B.Tech Edition</div>', unsafe_allow_html=True)

# Display chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="chat-user">👤 <b>You:</b> {msg["content"]}</div>', unsafe_allow_html=True)
    else:
        content = msg["content"]
        meta_html = ""
        if msg.get("meta"):
            m = msg["meta"]
            meta_html = (
                f'<div style="margin-top:8px;">'
                f'<span class="metric-pill route">⇒ {m.get("route","—")}</span>'
                f'<span class="metric-pill">faith: {m.get("faithfulness",0):.2f}</span>'
            )
            for src in m.get("sources", [])[:2]:
                meta_html += f'<span class="metric-pill source">📎 {src}</span>'
            meta_html += "</div>"
        st.markdown(
            f'<div class="chat-bot">🤖 <b>PhysicsBot:</b><br><br>{content}{meta_html}</div>',
            unsafe_allow_html=True
        )

if not st.session_state.messages:
    st.markdown("#### 💡 Try asking:")
    cols = st.columns(3)
    suggestions = [
        "What is Newton's Second Law?",
        "Explain Faraday's Law of induction",
        "What is the photoelectric effect?",
        "Define escape velocity and give the formula",
        "What is today's date?",
        "Explain the Work-Energy Theorem",
    ]
    for i, sug in enumerate(suggestions):
        with cols[i % 3]:
            if st.button(sug, key=f"sug_{i}"):
                st.session_state._pending_question = sug
                st.rerun()


if hasattr(st.session_state, "_pending_question"):
    pending = st.session_state._pending_question
    del st.session_state._pending_question

    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    with st.spinner("🔍 Thinking..."):
        result = agent_app.invoke({"question": pending, "messages": []}, config=config)

    answer = result.get("answer", "Sorry, I couldn't generate an answer.")
    meta = {
        "route": result.get("route", "—"),
        "faithfulness": result.get("faithfulness", 0.0),
        "sources": result.get("sources", []),
    }

    st.session_state.messages.append({"role": "user", "content": pending})
    st.session_state.messages.append({"role": "assistant", "content": answer, "meta": meta})
    st.session_state.last_meta = meta
    st.rerun()


if question := st.chat_input("Ask a physics question..."):
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    with st.spinner("⚛️ Processing..."):
        result = agent_app.invoke({"question": question, "messages": []}, config=config)

    answer = result.get("answer", "Sorry, I couldn't generate an answer.")
    meta = {
        "route": result.get("route", "—"),
        "faithfulness": result.get("faithfulness", 0.0),
        "sources": result.get("sources", []),
    }

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": answer, "meta": meta})
    st.session_state.last_meta = meta
    st.rerun()
