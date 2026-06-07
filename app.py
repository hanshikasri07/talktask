"""
app.py
------
Streamlit entry point for the Voice-to-Workflow Multi-Agent Productivity Suite.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from typing import Optional

import streamlit as st

# ---------------------------------------------------------------------------
# Page configuration (MUST be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Voice-to-Workflow Suite",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Local module imports (after page config so Streamlit doesn't re-run)
# ---------------------------------------------------------------------------
from database import (
    LocalDB,
    delete_source,
    list_indexed_sources,
    query_context,
    upsert_pdf,
)
from utils import (
    build_prompt_context,
    format_json_output,
    parse_action_items,
    timestamp_label,
    transcribe_audio,
)

# agents imported lazily inside run_pipeline() to avoid hard crash when
# crewai is not installed yet (show a nicer error in the UI instead)


# ===========================================================================
# Constants & styling
# ===========================================================================

APP_VERSION = "1.0.0"
PRIMARY_COLOR = "#6C63FF"
ACCENT_COLOR  = "#00D4AA"

CUSTOM_CSS = f"""
<style>
/* ── Font import ─────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {{
    font-family: 'Space Grotesk', sans-serif;
}}

/* ── Root hero header ─────────────────────────────────────────────────── */
.hero-header {{
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    border-radius: 16px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}}
.hero-header::before {{
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle at 60% 40%, rgba(108,99,255,0.25) 0%, transparent 60%);
    pointer-events: none;
}}
.hero-title {{
    font-size: 2.2rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.5px;
}}
.hero-subtitle {{
    font-size: 1rem;
    color: rgba(255,255,255,0.65);
    margin: 0;
}}
.hero-badge {{
    display: inline-block;
    background: {ACCENT_COLOR};
    color: #000;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 1px;
    padding: 3px 10px;
    border-radius: 20px;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
}}

/* ── Pipeline step cards ──────────────────────────────────────────────── */
.step-card {{
    border: 1px solid rgba(108,99,255,0.3);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    background: rgba(108,99,255,0.05);
    margin-bottom: 1rem;
}}
.step-number {{
    font-size: 0.7rem;
    font-weight: 700;
    color: {PRIMARY_COLOR};
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}}
.step-title {{
    font-size: 1rem;
    font-weight: 600;
    color: #e0e0e0;
    margin: 0;
}}

/* ── Source badge ─────────────────────────────────────────────────────── */
.source-badge {{
    display: inline-block;
    background: rgba(0,212,170,0.15);
    border: 1px solid rgba(0,212,170,0.4);
    color: {ACCENT_COLOR};
    padding: 2px 10px;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 500;
    margin: 3px 4px 3px 0;
}}

/* ── JSON display ─────────────────────────────────────────────────────── */
.json-block {{
    background: #0d1117;
    border-radius: 10px;
    padding: 1.2rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #c9d1d9;
    overflow-x: auto;
    border: 1px solid rgba(255,255,255,0.08);
}}

/* ── Success pill ─────────────────────────────────────────────────────── */
.success-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(0,212,170,0.15);
    border: 1px solid {ACCENT_COLOR};
    color: {ACCENT_COLOR};
    padding: 6px 16px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 600;
}}

/* ── History item ─────────────────────────────────────────────────────── */
.hist-item {{
    padding: 8px 10px;
    border-left: 3px solid {PRIMARY_COLOR};
    margin-bottom: 8px;
    background: rgba(255,255,255,0.03);
    border-radius: 0 6px 6px 0;
    font-size: 0.82rem;
}}

/* ── Streamlit overrides ──────────────────────────────────────────────── */
div.stTabs [data-baseweb="tab"] {{
    font-weight: 600;
    font-size: 0.9rem;
}}
div.stButton > button {{
    border-radius: 8px;
    font-weight: 600;
    font-family: 'Space Grotesk', sans-serif;
}}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ===========================================================================
# Session state initialisation
# ===========================================================================

def _init_session_state() -> None:
    """Guarantee all expected session-state keys exist."""
    defaults = {
        "api_key":            "",
        "openai_model":       "llama-3.1-70b-versatile",
        "run_result":         None,   # WorkflowResult from last run
        "transcript":         "",     # Last resolved transcript
        "rag_passages":       [],     # Retrieved passages for last run
        "indexed_sources":    [],     # PDF source names in ChromaDB
        "run_history":        [],     # Lightweight list for sidebar
        "audio_bytes":        None,   # Raw bytes from audio recorder
        "input_mode":         "Type",
        "pipeline_running":   False,
        "last_run_id":        None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_session_state()

# Singleton DB instance (persists across reruns via session state)
if "db" not in st.session_state:
    st.session_state["db"] = LocalDB()
db: LocalDB = st.session_state["db"]


# ===========================================================================
# Helper functions
# ===========================================================================

def _refresh_indexed_sources() -> None:
    st.session_state.indexed_sources = list_indexed_sources()


def _validate_api_key() -> bool:
    key = st.session_state.api_key.strip()
    return (key.startswith("sk-")or key.startswith("gsk_")) and len(key) > 20


def _format_history_label(row: dict) -> str:
    ts    = row.get("timestamp", "")[:16]
    query = row.get("input_query", "")[:50]
    status = "✅" if row.get("status") == "success" else "❌"
    return f"{status} {ts} — {query}…"


# ===========================================================================
# Pipeline execution
# ===========================================================================

def run_pipeline(transcript: str) -> None:
    """
    Full pipeline:
      1. Query ChromaDB for RAG context.
      2. Run the CrewAI (or fallback) workflow.
      3. Save result to SQLite audit log.
      4. Store in session state.
    """
    api_key = st.session_state.api_key.strip()

    # -- Step 1: RAG retrieval --
    step1_ph = st.empty()
    step1_ph.info("🔍 **Step 1/3** – Retrieving relevant document context…")
    try:
        passages = query_context(transcript, api_key, top_k=3)
    except Exception as exc:
        passages = []
        st.warning(f"RAG retrieval skipped: {exc}")

    st.session_state.rag_passages = passages
    context_str = build_prompt_context(passages)
    step1_ph.success(f"✅ **Step 1/3** – Retrieved {len(passages)} passage(s) from indexed documents.")

    # -- Step 2: Agent pipeline --
    step2_ph = st.empty()
    step2_ph.info("🤖 **Step 2/3** – Launching multi-agent crew…")

    try:
        from agents import CREWAI_AVAILABLE, WorkflowCrew, run_openai_fallback

        if CREWAI_AVAILABLE:
            crew   = WorkflowCrew(api_key=api_key, model=st.session_state.openai_model)
            result = crew.run(transcript=transcript, context=context_str)
        else:
            st.warning("CrewAI not detected – running single-LLM fallback pipeline.")
            result = run_openai_fallback(
                transcript=transcript,
                context=context_str,
                api_key=api_key,
                model=st.session_state.openai_model,
            )
    except Exception as exc:
        step2_ph.error(f"Pipeline error: {exc}")
        st.session_state.pipeline_running = False
        return

    st.session_state.run_result = result

    if result.success:
        step2_ph.success("✅ **Step 2/3** – All agents completed successfully.")
    else:
        step2_ph.error(f"❌ **Step 2/3** – Agent error: {result.error_message}")

    # -- Step 3: Persist to SQLite --
    step3_ph = st.empty()
    step3_ph.info("💾 **Step 3/3** – Saving to audit log…")
    try:
        run_id = db.log_run(
            input_query  = transcript,
            agent_steps  = {
                "extraction": result.extraction_output[:500],
                "drafting":   result.drafting_output[:500],
            },
            output_data  = result.json_parsed or result.json_output,
            status       = "success" if result.success else "error",
        )
        st.session_state.last_run_id = run_id
        # Refresh sidebar history
        st.session_state.run_history = db.get_history(limit=15)
        step3_ph.success(f"✅ **Step 3/3** – Run #{run_id} saved to audit log.")
    except Exception as exc:
        step3_ph.warning(f"Audit log save failed: {exc}")

    st.session_state.pipeline_running = False


# ===========================================================================
# Sidebar
# ===========================================================================

def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        st.divider()

        # -- API Key --
        st.markdown("### 🔑 OpenAI API Key")
        api_key_input = st.text_input(
            "Enter your API key",
            value=st.session_state.api_key,
            type="password",
            placeholder="sk-…",
            key="api_key_input",
        )
        if api_key_input != st.session_state.api_key:
            st.session_state.api_key = api_key_input

        if st.session_state.api_key:
            if _validate_api_key():
                st.success("API key looks valid ✓", icon="🔐")
            else:
                st.error("Key format invalid (must start with 'sk-')")

        # -- Model selector --
        st.markdown("### 🧠 Model")
        model = st.selectbox(
            "Model Selection",
            options=["llama-3.1-70b-versatile", "llama3-8b-8192"],
            index=["llama-3.1-70b-versatile", "llama3-8b-8192"].index(
                st.session_state.openai_model
            ),
            key="model_select",
        )
        st.session_state.openai_model = model

        st.divider()

        # -- PDF Upload --
        st.markdown("### 📄 Knowledge Base (PDF)")
        uploaded_files = st.file_uploader(
            "Upload business documents",
            type=["pdf"],
            accept_multiple_files=True,
            help="PDFs are chunked, embedded, and stored in ChromaDB for RAG.",
        )
        if uploaded_files:
            if not _validate_api_key():
                st.warning("Enter a valid API key first.")
            else:
                for uf in uploaded_files:
                    with st.spinner(f"Indexing {uf.name}…"):
                        try:
                            tmp_path = Path(f"/tmp/{uf.name}")
                            tmp_path.write_bytes(uf.read())
                            chunks = upsert_pdf(
                                file_path   = tmp_path,
                                api_key     = st.session_state.api_key,
                                source_name = uf.name,
                            )
                            st.success(f"✅ {uf.name}: {chunks} chunks indexed")
                            _refresh_indexed_sources()
                        except Exception as exc:
                            st.error(f"Failed to index {uf.name}: {exc}")

        # Show indexed sources
        _refresh_indexed_sources()
        sources = st.session_state.indexed_sources
        if sources:
            st.markdown("**Indexed documents:**")
            for src in sources:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(
                        f'<span class="source-badge">📎 {src}</span>',
                        unsafe_allow_html=True,
                    )
                with col2:
                    if st.button("🗑", key=f"del_{src}", help=f"Remove {src}"):
                        n = delete_source(src)
                        st.success(f"Removed {n} chunks")
                        _refresh_indexed_sources()
                        st.rerun()
        else:
            st.caption("No documents indexed yet.")

        st.divider()

        # -- Run history --
        st.markdown("### 🕒 Execution History")
        history = db.get_history(limit=10)
        if history:
            for row in history:
                with st.expander(_format_history_label(row), expanded=False):
                    st.caption(f"Run ID: {row['id']} | Status: {row['status']}")
                    st.caption(f"Query: {row['input_query'][:120]}")
                    if row.get("output_data"):
                        try:
                            parsed = json.loads(row["output_data"])
                            st.json(parsed)
                        except Exception:
                            st.text(str(row["output_data"])[:300])
        else:
            st.caption("No runs yet.")

        st.divider()
        st.caption(f"Voice-to-Workflow Suite v{APP_VERSION}")


# ===========================================================================
# Main content
# ===========================================================================

def render_hero() -> None:
    st.markdown(
        """
        <div class="hero-header">
            <div class="hero-badge">Multi-Agent AI · CrewAI · RAG · Whisper</div>
            <h1 class="hero-title">🎙️ Voice-to-Workflow<br>Multi-Agent Productivity Suite</h1>
            <p class="hero-subtitle">
                Speak or type a business request → AI agents extract tasks, draft
                documents, and generate structured CRM payloads — automatically.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline_explainer() -> None:
    cols = st.columns(3)
    steps = [
        ("🔍", "1. Context Retrieval", "Matches your input against indexed PDF documents via semantic search."),
        ("🤖", "2. Agent Assembly Line", "Three specialised AI agents analyse, draft, and format your workflow."),
        ("📊", "3. Structured Output", "Action items, a drafted email/memo, and a CRM-ready JSON payload."),
    ]
    for col, (icon, title, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="step-card">
                    <div class="step-number">{icon} Step</div>
                    <p class="step-title">{title}</p>
                    <p style="font-size:0.82rem;color:#999;margin-top:0.4rem">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_input_section() -> Optional[str]:
    """
    Render the input UI and return the final transcript string, or None
    if the user hasn't provided valid input yet.
    """
    st.markdown("## 📥 Input")

    mode = st.radio(
        "Input mode",
        options=["Type Query", "Upload Audio File"],
        horizontal=True,
        key="input_mode_radio",
    )
    st.session_state.input_mode = mode

    transcript: Optional[str] = None

    if mode == "Type Query":
        typed = st.text_area(
            "Describe your business request",
            placeholder=(
                "e.g. Schedule a project kick-off meeting for next Monday with "
                "Sarah, Tom, and the design team. Prepare an agenda covering "
                "Q3 roadmap, resource allocation, and the new brand guidelines."
            ),
            height=140,
            key="typed_query",
        )
        if typed and typed.strip():
            transcript = typed.strip()

    else:  # Upload Audio File
        st.info(
            "Upload a WAV, MP3, M4A, or WebM audio file. "
            "It will be transcribed via OpenAI Whisper.",
            icon="🎤",
        )
        audio_file = st.file_uploader(
            "Choose audio file",
            type=["wav", "mp3", "m4a", "webm", "ogg"],
            key="audio_uploader",
        )
        if audio_file is not None:
            audio_bytes = audio_file.read()
            st.session_state.audio_bytes = audio_bytes
            st.audio(audio_bytes)

            if st.button("🎧 Transcribe Audio", use_container_width=False):
                if not _validate_api_key():
                    st.error("Enter a valid OpenAI API key in the sidebar first.")
                else:
                    with st.spinner("Transcribing via Whisper…"):
                        try:
                            text = transcribe_audio(audio_bytes, st.session_state.api_key)
                            st.session_state.transcript = text
                            st.success("Transcription complete!")
                        except Exception as exc:
                            st.error(f"Transcription failed: {exc}")

        if st.session_state.transcript:
            st.markdown("**Transcribed text:**")
            st.info(st.session_state.transcript)
            transcript = st.session_state.transcript

    return transcript


def render_launch_button(transcript: Optional[str]) -> bool:
    """Render the launch button; return True if clicked with valid inputs."""
    st.markdown("---")
    col1, col2, col3 = st.columns([2, 1, 2])
    with col2:
        clicked = st.button(
            "🚀 Launch Agents",
            use_container_width=True,
            type="primary",
            disabled=(not transcript or not _validate_api_key() or st.session_state.pipeline_running),
        )

    if not _validate_api_key():
        st.warning("⚠️ Add your OpenAI API key in the sidebar to continue.", icon="🔑")
    elif not transcript:
        st.caption("Provide a typed query or transcribed audio to proceed.")

    return bool(clicked and transcript and _validate_api_key())


def render_rag_context(passages: list[dict]) -> None:
    """Display the retrieved RAG passages in a collapsible expander."""
    with st.expander(
        f"🔍 Retrieved Document Context  ({len(passages)} passage{'s' if len(passages) != 1 else ''})",
        expanded=bool(passages),
    ):
        if not passages:
            st.caption("No passages retrieved. Upload PDFs in the sidebar to enable RAG.")
        for i, p in enumerate(passages, 1):
            score_pct = int(p.get("score", 0) * 100)
            source    = p.get("source", "unknown")
            text      = p.get("text", "")
            st.markdown(
                f'<span class="source-badge">📎 {source}</span>'
                f'<span class="source-badge" style="background:rgba(108,99,255,0.15);border-color:rgba(108,99,255,0.5);color:#a99aff;">relevance {score_pct}%</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"> {text[:400]}{'…' if len(text) > 400 else ''}")
            if i < len(passages):
                st.markdown("---")


def render_results(result) -> None:
    """Render the three-tab output panel from a WorkflowResult."""
    if not result:
        return

    st.markdown("## 📤 Agent Outputs")

    if not result.success:
        st.error(f"Pipeline failed: {result.error_message}")
        if result.raw_crew_output:
            with st.expander("Raw error output"):
                st.text(result.raw_crew_output)
        return

    tab1, tab2, tab3 = st.tabs([
        "📋 Action Items & Analysis",
        "✉️ Drafted Artifact",
        "🗄️ CRM / Database Payload",
    ])

    # ── Tab 1: Extraction output ─────────────────────────────────────────
    with tab1:
        st.markdown("### 🔎 Context Analyst – Extraction Report")
        if result.extraction_output:
            st.markdown(result.extraction_output)
            items = parse_action_items(result.extraction_output)
            if items:
                st.markdown("---")
                st.markdown("#### ✅ Quick Action Items")
                for item in items:
                    st.checkbox(item, value=False, disabled=True, key=f"ai_{item[:30]}")
        else:
            st.info("No extraction output captured.")

    # ── Tab 2: Drafted document ──────────────────────────────────────────
    with tab2:
        st.markdown("### ✍️ Document Architect – Drafted Artifact")
        if result.drafting_output:
            st.markdown(result.drafting_output)
            st.markdown("---")
            col1, col2 = st.columns([1, 4])
            with col1:
                # Streamlit doesn't support native clipboard; inject JS
                escaped = result.drafting_output.replace("`", r"\`")
                copy_js = f"""
                <script>
                function copyToClipboard() {{
                    navigator.clipboard.writeText(`{escaped}`).then(function() {{
                        document.getElementById('copy-btn').innerText = '✅ Copied!';
                        setTimeout(() => {{
                            document.getElementById('copy-btn').innerText = '📋 Copy Draft';
                        }}, 2000);
                    }});
                }}
                </script>
                <button id="copy-btn"
                    onclick="copyToClipboard()"
                    style="background:#6C63FF;color:#fff;border:none;
                           padding:8px 18px;border-radius:8px;
                           font-weight:600;cursor:pointer;font-size:0.9rem;">
                    📋 Copy Draft
                </button>
                """
                st.components.v1.html(copy_js, height=50)
        else:
            st.info("No drafted document captured.")

    # ── Tab 3: JSON / CRM payload ────────────────────────────────────────
    with tab3:
        st.markdown("### 🗃️ System Integrator – CRM JSON Payload")

        if result.json_parsed and "parse_error" not in result.json_parsed:
            # Clean structured JSON
            st.markdown(
                '<div class="success-pill">✅ Write to Database Simulation – SUCCESS</div>',
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)

            pretty = format_json_output(result.json_parsed)
            st.markdown(
                f'<div class="json-block"><pre>{pretty}</pre></div>',
                unsafe_allow_html=True,
            )
            st.download_button(
                label="⬇️ Download JSON Payload",
                data=pretty,
                file_name=f"workflow_payload_{int(time.time())}.json",
                mime="application/json",
            )

            # Render action items table if parseable
            action_items = result.json_parsed.get("action_items", [])
            if action_items:
                st.markdown("#### 📊 Action Items Table")
                st.dataframe(
                    action_items,
                    use_container_width=True,
                    hide_index=True,
                )
        else:
            # Fallback: raw text display
            if result.json_output:
                st.warning("JSON could not be fully parsed – showing raw output.")
                st.markdown(
                    f'<div class="json-block"><pre>{result.json_output[:3000]}</pre></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("No JSON output captured.")


# ===========================================================================
# App entrypoint
# ===========================================================================

def main() -> None:
    render_sidebar()
    render_hero()
    render_pipeline_explainer()
    st.markdown("---")

    transcript = render_input_section()

    if render_launch_button(transcript):
        st.session_state.transcript      = transcript
        st.session_state.pipeline_running = True
        st.session_state.run_result       = None
        st.session_state.rag_passages     = []

    # ── Execute pipeline (runs only when flag is set) ────────────────────
    if st.session_state.pipeline_running and st.session_state.transcript:
        st.markdown("---")
        st.markdown("## 🔄 Pipeline Execution")
        run_pipeline(st.session_state.transcript)
        st.rerun()

    # ── Display last result ──────────────────────────────────────────────
    if st.session_state.run_result is not None:
        st.markdown("---")
        # Show the transcript that was used
        with st.expander("📝 Input Transcript Used", expanded=False):
            st.info(st.session_state.transcript)

        render_rag_context(st.session_state.rag_passages)
        render_results(st.session_state.run_result)

        if st.session_state.last_run_id:
            st.markdown(
                f'<div class="success-pill">💾 Audit Log Entry #{st.session_state.last_run_id} saved</div>',
                unsafe_allow_html=True,
            )

    # ── Empty state ──────────────────────────────────────────────────────
    elif not st.session_state.pipeline_running:
        st.markdown("<br>", unsafe_allow_html=True)
        st.info(
            "👆 Enter a business request above and click **Launch Agents** to begin.",
            icon="🚀",
        )


if __name__ == "__main__":
    main()
