
from pathlib import Path

import streamlit as st

from techdoc_ai.llm.local_llm import get_llm
from techdoc_ai.retrieval.embedding_model import EmbeddingModel
from techdoc_ai.retrieval.vector_store import FaissVectorStore
from techdoc_ai.retrieval.bm25_retriever import BM25Retriever
from techdoc_ai.retrieval.rrf_fusion import ReciprocalRankFusion
from techdoc_ai.retrieval.structured_constraint_matcher import (
    StructuredConstraintMatcher,
)
from techdoc_ai.retrieval.hybrid_retrieval_pipeline import (
    HybridRetrievalPipeline,
)
from techdoc_ai.rag.rag_pipeline import RAGPipeline
from techdoc_ai.workflows.conversation_memory import ConversationMemory
from techdoc_ai.workflows.conversational_rag import ConversationalRAG
from techdoc_ai.workflows.conversational_graph import ConversationalGraph


# --------------------------------------------------
# 1. Application configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
FAISS_DIRECTORY = PROJECT_ROOT / "data" / "processed" / "faiss_index"

st.set_page_config(
    page_title="TechDoc AI",
    page_icon="📘",
    layout="wide",
)

st.title("📘 TechDoc AI")
st.caption(
    "Bilingual Industrial Document Intelligence Assistant"
)


# --------------------------------------------------
# 2. Initialize the RAG system once
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading TechDoc AI models and indexes...")
def initialize_system():

    # Load multilingual embedding model.
    embedding_model = EmbeddingModel(device="cpu")

    # Load the existing FAISS index.
    vector_store = FaissVectorStore(embedding_model)
    vector_store.load_local(FAISS_DIRECTORY)

    # Build BM25 from the already-loaded documents.
    bm25_retriever = BM25Retriever()
    bm25_retriever.build(vector_store.documents)

    # Initialize hybrid retrieval.
    fusion = ReciprocalRankFusion(k=60)
    constraint_matcher = StructuredConstraintMatcher()

    hybrid_retrieval = HybridRetrievalPipeline(
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
        fusion=fusion,
        constraint_matcher=constraint_matcher,
    )

    # Initialize the existing RAG pipeline.
    rag_pipeline = RAGPipeline(
        retrieval_pipeline=hybrid_retrieval,
    )

    # Initialize conversation memory and local query rewriting.
    memory = ConversationMemory(max_messages=10)

    conversational_rag = ConversationalRAG(
        rag_pipeline=rag_pipeline,
        memory=memory,
    )

    # Initialize LangGraph orchestration.
    conversation_graph = ConversationalGraph(
        conversational_rag=conversational_rag,
    )

    return conversation_graph


# --------------------------------------------------
# 3. Load the system
# --------------------------------------------------

try:
    graph = initialize_system()

except Exception as error:
    st.error("Failed to initialize TechDoc AI.")
    st.exception(error)
    st.stop()


# --------------------------------------------------
# 4. Session state
# --------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = graph.create_session()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "top_k" not in st.session_state:
    st.session_state.top_k = 10


# --------------------------------------------------
# 5. Sidebar
# --------------------------------------------------

with st.sidebar:

    st.header("Settings")

    st.caption("Local AI · Qwen 2.5 · Multilingual E5")

    st.session_state.top_k = st.slider(
        "Retrieval top-k",
        min_value=3,
        max_value=20,
        value=st.session_state.top_k,
    )

    st.divider()

    if st.button("＋ New Chat", use_container_width=True):

        st.session_state.session_id = graph.create_session()
        st.session_state.messages = []

        st.rerun()

    st.divider()

    st.subheader("About")

    st.write(
        """
        TechDoc AI helps users retrieve and understand
        technical information from industrial manuals.

        **Capabilities**
        - Arabic and English questions
        - Structured technical lookup
        - Document question answering
        - Evidence-grounded responses
        - Page-level source references
        - Conversational follow-ups
        """
    )

    st.caption("All LLM inference runs locally.")


# --------------------------------------------------
# 6. Display source references
# --------------------------------------------------

def display_sources(sources):

    if not sources:
        return

    with st.expander(f"📚 Sources ({len(sources)})"):

        for index, source in enumerate(sources, start=1):

            document = source.get("document", "Unknown document")
            page = source.get("page", "Unknown page")
            table = source.get("table")
            row = source.get("row")

            st.markdown(f"**{index}. {document}**")
            st.write(f"Page: {page}")

            if table is not None:
                st.write(f"Table: {table}")

            if row is not None:
                st.write(f"Row: {row}")

            if index < len(sources):
                st.divider()


# --------------------------------------------------
# 7. Display conversation history
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            display_sources(message.get("sources", []))

            status = message.get("status")

            if status == "success":
                st.caption("✓ Evidence-backed response")

            elif status == "abstained":
                st.caption("⚠ Insufficient evidence")

            elif status == "validation_failed":
                st.caption("⚠ Answer failed evidence validation")


# --------------------------------------------------
# 8. Chat input and RAG execution
# --------------------------------------------------

user_query = st.chat_input(
    "Ask a technical question in Arabic or English..."
)

if user_query:

    # Display and store the user's question.
    st.session_state.messages.append({
        "role": "user",
        "content": user_query,
    })

    with st.chat_message("user"):
        st.markdown(user_query)

    # Execute the existing LangGraph workflow.
    with st.chat_message("assistant"):

        with st.spinner("Searching technical documents..."):

            try:

                response = graph.run(
                    query=user_query,
                    session_id=st.session_state.session_id,
                    top_k=st.session_state.top_k,
                )

                answer = response.get(
                    "answer",
                    "No answer was generated.",
                )

                sources = response.get("sources", [])
                status = response.get("status", "unknown")

                st.markdown(answer)

                display_sources(sources)

                if status == "success":
                    st.caption("✓ Evidence-backed response")

                elif status == "abstained":
                    st.caption("⚠ Insufficient evidence")

                elif status == "validation_failed":
                    st.caption("⚠ Answer failed evidence validation")

                # Save the response for subsequent Streamlit reruns.
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "status": status,
                })

            except Exception as error:

                error_message = (
                    "An error occurred while processing your question."
                )

                st.error(error_message)
                st.exception(error)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": [],
                    "status": "error",
                })
