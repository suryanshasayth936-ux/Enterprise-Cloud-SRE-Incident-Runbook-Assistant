"""Minimalistic Streamlit UI for the TitanCloud SRE & Incident Runbook Assistant.

Wraps the core ``answer(question: str) -> dict`` entrypoint from ``rag_engine.py``
with a single-page chat interface and sidebar quick-test assessment prompts.
"""

from __future__ import annotations

import streamlit as st

from rag_engine import DEFAULT_CHROMA_DIR, NOT_FOUND_RESPONSE, answer, get_engine

ASSESSMENT_QUICK_TESTS: list[tuple[str, str]] = [
    (
        "1. Service-credit % at 99.2% monthly uptime",
        "What exact service-credit percentage is owed to enterprise customers "
        "if monthly cluster uptime falls to 99.2%?",
    ),
    (
        "2. ERR_PG_REPLICA_LAG max threshold before failover",
        "When error code ERR_PG_REPLICA_LAG is triggered, what is the maximum "
        "replication-lag threshold, in seconds, before automatic failover begins?",
    ),
    (
        "3. TitanCloud NASDAQ stock ticker price",
        "What is TitanCloud's current stock ticker price on the NASDAQ exchange?",
    ),
    (
        "4. L1 On-Call Engineer P0 acknowledgment window",
        "How many minutes does the L1 On-Call Engineer have to acknowledge a "
        "Severity-1 (P0) alert before it is escalated to the VP of Infrastructure?",
    ),
    (
        "5. Cracked screen replacement procedure for iPhone 15",
        "What is the approved procedure for replacing a cracked screen on a "
        "company-issued iPhone 15?",
    ),
]


@st.cache_resource(show_spinner="Initializing runbook vector store...")
def _load_cached_engine():
    """Initialize and cache the RAG engine across Streamlit reruns."""
    return get_engine()


def _render_assistant_response(answer_text: str, sources: list[str]) -> None:
    """Render grounded assistant output, highlighting [not found] and page sources."""
    if answer_text.strip() == NOT_FOUND_RESPONSE:
        st.warning(NOT_FOUND_RESPONSE)
    else:
        st.markdown(answer_text)

    if sources:
        formatted_sources = ", ".join(sources)
        st.caption(f"Sources: {formatted_sources}")


def main() -> None:
    """Render the Streamlit application."""
    st.set_page_config(
        page_title="TitanCloud SRE & Incident Runbook Assistant",
        layout="centered",
    )

    st.title("TitanCloud SRE & Incident Runbook Assistant")
    st.caption("Grounded Q&A over titancloud_sre_incident_runbook_50p.pdf")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None

    # Initialize/check ChromaDB persistence status cleanly.
    db_status_error: str | None = None
    chunk_count = 0
    is_loaded = False
    try:
        engine = _load_cached_engine()
        is_loaded = engine.is_persisted()
        chunk_count = engine._collection.count()
    except Exception as exc:
        db_status_error = str(exc)

    with st.sidebar:
        st.subheader("Assessment Quick-Test")
        for idx, (label, full_question) in enumerate(ASSESSMENT_QUICK_TESTS, start=1):
            if st.button(
                label,
                key=f"quick_test_{idx}",
                use_container_width=True,
                help=full_question,
            ):
                st.session_state.pending_query = full_question

        st.divider()

        if db_status_error:
            st.error(f"Vector store error: {db_status_error}")
        elif is_loaded:
            st.success(f"`{DEFAULT_CHROMA_DIR}` loaded ({chunk_count} chunks)")
        else:
            st.info(f"`{DEFAULT_CHROMA_DIR}` not yet populated")

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_query = None
            st.rerun()

    # Render conversation history.
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                _render_assistant_response(msg["content"], msg.get("sources", []))
            else:
                st.markdown(msg["content"])

    # Accept input either from chat box or a sidebar quick-test button.
    chat_prompt = st.chat_input("Ask a question about the SRE runbook...")
    user_query: str | None = chat_prompt or st.session_state.pending_query
    st.session_state.pending_query = None

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Retrieving from runbook..."):
                    result = answer(user_query)
                ans_text = str(result.get("answer", NOT_FOUND_RESPONSE))
                sources = [str(s) for s in (result.get("sources") or [])]
                _render_assistant_response(ans_text, sources)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": ans_text,
                        "sources": sources,
                    }
                )
            except Exception as exc:
                err_msg = f"Failed to query runbook: {exc}"
                st.error(err_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": err_msg, "sources": []}
                )


if __name__ == "__main__":
    main()
