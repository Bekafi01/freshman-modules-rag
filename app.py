import streamlit as st
import streamlit.components.v1 as components
from langchain_core.messages import AIMessage, HumanMessage

from src.rag import (
    answer_chain,
    expand_with_neighbors,
    format_docs,
    rephrase_chain,
    vectorstore,
)
from src.retrieval_pre import normalize_module_filter


def scroll_to_bottom() -> None:
    """Smoothly scrolls the page to the bottom of the chat container."""
    components.html(
        """
        <script>
            function autoScroll() {
                const main = window.parent.document.querySelector('.main')
                          || window.parent.document.querySelector('[data-testid="stAppViewContainer"]');
                if (main) {
                    main.scrollTo({ top: main.scrollHeight, behavior: 'smooth' });
                }
            }
            // Trigger immediately and once more after DOM rendering finishes
            autoScroll();
            setTimeout(autoScroll, 200);
        </script>
        """,
        height=0,
    )


def _format_source_header(passage: dict[str, object]) -> str:
    module = passage.get("module", "Textbook")
    page_start = passage.get("page_start", passage.get("page", "Unknown"))
    page_end = passage.get("page_end", page_start)
    page_label = (
        f"Page {page_start}"
        if page_end in (None, page_start)
        else f"Pages {page_start}-{page_end}"
    )
    section = str(passage.get("section_path") or "").strip()
    parts = [str(module)]
    if section:
        parts.append(section)
    parts.append(page_label)

    score_details: list[str] = []
    rrf_score = passage.get("rrf_score")
    if isinstance(rrf_score, (int, float)):
        score_details.append(f"RRF: {rrf_score:.4f}")
    dense_score = passage.get("dense_score")
    if isinstance(dense_score, (int, float)):
        score_details.append(f"Dense: {dense_score:.3f}")
    if passage.get("is_expanded"):
        score_details.append("Neighbor")

    header = f"**[{' | '.join(parts)}]**"
    if score_details:
        return f"{header} ({', '.join(score_details)})"
    return header


# 1. Page Configuration & Custom CSS
st.set_page_config(
    page_title="Freshman RAG Tutor",
    page_icon="🎓",
    layout="centered",
)

# Subtle styling improvements
st.markdown(
    """
<style>
    .stChatMessage { border-radius: 12px; }
    .source-box {
        background-color: #f8f9fa;
        border-left: 4px solid #4a90e2;
        padding: 10px 14px;
        margin-bottom: 8px;
        border-radius: 4px;
        font-size: 0.9em;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.title("🎓 Freshman Modules RAG Tutor")
st.caption("Grounded academic assistant for Ethiopian university freshman textbooks.")

# 2. Sidebar Controls
with st.sidebar:
    st.header("⚙️ Settings")

    selected_module = st.selectbox(
        "Focus on specific module:",
        options=["All Modules", "History", "Physics", "Logic", "Emerging Technologies"],
        index=0,
    )

    top_k = st.slider("Passages to retrieve (k):", min_value=1, max_value=5, value=3)

    chunk_count = vectorstore.count()
    st.metric("Total Chunks in Database", f"{chunk_count:,}")

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

# 3. Dynamic Retriever Configuration
search_kwargs: dict[str, object] = {"k": top_k}
if selected_module != "All Modules":
    canonical_module = normalize_module_filter(selected_module)
    if canonical_module is not None:
        search_kwargs["filter"] = {"module": canonical_module}

retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)

# 4. Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


def render_confidence_badge(confidence: str) -> str:
    conf = confidence.lower()
    if conf == "high":
        return "🟢 :green-background[High Confidence]"
    if conf == "medium":
        return "🟡 :orange-background[Medium Confidence]"
    return "🔴 :red-background[Low Confidence]"


# 5. Display Conversation History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("metadata"):
            meta = msg["metadata"]
            st.caption(
                f"📖 **{meta['module']}** | Pages: {meta['pages']} | "
                f"{render_confidence_badge(meta['confidence'])}"
            )
            if msg.get("sources"):
                with st.expander("🔍 View Retrieved Sources"):
                    for passage in msg["sources"]:
                        st.markdown(_format_source_header(passage))
                        st.info(passage["text"])

# 6. Starter Prompts (Shown only when conversation is empty)
prompt_to_submit = None
if not st.session_state.messages:
    st.markdown("##### 💡 Try asking:")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📜 When was the Solomonic dynasty restored?", use_container_width=True):
            prompt_to_submit = "When was the Solomonic dynasty restored?"
        if st.button("🧠 What makes an argument deductive vs inductive?", use_container_width=True):
            prompt_to_submit = "What makes an argument deductive vs inductive?"
    with col2:
        if st.button("⚡ What equations calculate Archimedes buoyant force?", use_container_width=True):
            prompt_to_submit = (
                "What equations are used to calculate Archimedes' principle buoyant force?"
            )
        if st.button(
            "🤖 What are the core drivers of the 4th Industrial Revolution?",
            use_container_width=True,
        ):
            prompt_to_submit = "What are the core drivers of the 4th Industrial Revolution?"

# 7. User Input Handling
user_query = st.chat_input("Ask a question from History, Physics, Logic, or Emerging Tech...")
active_prompt = prompt_to_submit or user_query

if active_prompt:
    st.session_state.messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching textbooks and reasoning..."):
            try:
                if st.session_state.chat_history:
                    rephrased = rephrase_chain.invoke(
                        {
                            "chat_history": st.session_state.chat_history,
                            "question": active_prompt,
                        }
                    )
                    search_query = str(rephrased).strip()
                    st.caption(f"🔎 *Searching database for: '{search_query}'*")
                else:
                    search_query = active_prompt

                raw_docs = retriever.invoke(search_query)
                docs = expand_with_neighbors(raw_docs, vectorstore, forward_steps=2)
                context = format_docs(docs)

                sources_data = [
                    {
                        "module": d.metadata.get("module", "Textbook"),
                        "section_path": d.metadata.get("section_path", ""),
                        "page": d.metadata.get("page_number", "Unknown"),
                        "page_start": d.metadata.get("page_start", d.metadata.get("page_number")),
                        "page_end": d.metadata.get("page_end", d.metadata.get("page_number")),
                        "rrf_score": d.metadata.get("rrf_score"),
                        "dense_score": d.metadata.get("dense_score"),
                        "is_expanded": bool(d.metadata.get("is_expanded", False)),
                        "text": str(d.metadata.get("display_content") or d.page_content).strip(),
                    }
                    for d in docs
                ]

                response = answer_chain.invoke(
                    {
                        "context": context,
                        "chat_history": st.session_state.chat_history,
                        "question": active_prompt,
                    }
                )

                st.markdown(response.answer)
                st.caption(
                    f"📖 **{response.module}** | Pages: {response.page_numbers} | "
                    f"{render_confidence_badge(response.confidence)}"
                )

                with st.expander("🔍 View Retrieved Sources"):
                    for passage in sources_data:
                        st.markdown(_format_source_header(passage))
                        st.info(passage["text"])

                scroll_to_bottom()

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.answer,
                        "metadata": {
                            "module": response.module,
                            "pages": response.page_numbers,
                            "confidence": response.confidence,
                        },
                        "sources": sources_data,
                    }
                )

                st.session_state.chat_history.append(HumanMessage(content=active_prompt))
                st.session_state.chat_history.append(AIMessage(content=response.answer))

                if st.session_state.messages:
                    scroll_to_bottom()

            except Exception as exc:
                st.error(f"Error generating response: {exc}")
