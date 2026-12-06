import logging
from pathlib import Path
from typing import Any

from chromadb.errors import ChromaError
import gradio as gr
from httpx import HTTPError
from ollama import ResponseError
from pypdf.errors import PdfReadError, PdfStreamError

from llm import LLMConfig, initialize_model
from rag.retriever import RetrieverQA, pdf_retriever
from rag.vector import get_embedding

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_PROMPT = (
    "Answer the question based only on the following context. "
    "If the answer is not in the context, say you do not know.\n\n"
    "Context:\n{context}\n\nQuestion: {input}"
)

_INDEXING_ERRORS = (
    ChromaError,
    HTTPError,
    ImportError,
    OSError,
    PdfReadError,
    PdfStreamError,
    ResponseError,
    RuntimeError,
    ValueError,
)
_QUESTION_ANSWER_ERRORS = (ChromaError, HTTPError, OSError, ResponseError, RuntimeError, ValueError)


def _release_state(state: dict[str, Any] | None) -> None:
    if not isinstance(state, dict) or state.get("_released"):
        return
    state["_released"] = True
    vector_store = state.get("vector_store")
    if vector_store is not None:
        try:
            vector_store.delete_collection()
        except (ChromaError, OSError, RuntimeError):
            logger.exception("Failed to release vector store collection")


def index_document(
    file_path: str | None,
    session_state: dict[str, Any] | None,
    llm: Any,
    embedding_factory: Any = None,
) -> tuple[dict[str, Any] | None, str]:
    """Embed a selected PDF and keep its QA chain in the current Gradio session."""
    _release_state(session_state)
    if not file_path:
        return None, "Select a PDF file to build its retriever."

    document_path = Path(file_path)
    if document_path.suffix.lower() != ".pdf" or not document_path.is_file():
        return None, "Select a readable PDF file."

    document_retriever = None
    vector_store = None
    indexing_succeeded = False
    try:
        embedding = (embedding_factory or get_embedding)(DEFAULT_EMBEDDING_MODEL, truncate_dim=None)
        document_retriever = pdf_retriever(str(document_path), embedding, persist_directory=None)
        vector_store = document_retriever.vectorstore
        qa = RetrieverQA(document_retriever, llm, prompt_template=DEFAULT_PROMPT)
        state = {
            "source": str(document_path.resolve()),
            "qa": qa,
            "vector_store": vector_store,
            "_released": False,
        }
        indexing_succeeded = True
        return state, f"Indexed {document_path.name}. You can ask questions about this PDF."
    except _INDEXING_ERRORS as exc:
        logger.exception("Failed to index PDF %s", document_path)
        return None, f"Unable to index PDF: {exc}"
    finally:
        if vector_store is not None and not indexing_succeeded:
            _release_state({"vector_store": vector_store})


def answer_question(
    file_path: str | None,
    question: str,
    prompt_template: str,
    session_state: dict[str, Any] | None,
) -> str:
    """Answer only from the PDF currently indexed in this session."""
    if not file_path:
        return "Select a PDF file before asking a question."
    if not question or not question.strip():
        return "Enter a question."
    if not session_state or not session_state.get("qa"):
        return "Select a PDF and wait for indexing to complete before asking a question."
    if str(Path(file_path).resolve()) != session_state.get("source"):
        return "The selected PDF is not indexed yet. Wait for indexing to complete before asking."

    try:
        return session_state["qa"].answer_question(question.strip(), prompt_template)
    except _QUESTION_ANSWER_ERRORS as exc:
        logger.exception("Failed to answer question for PDF %s", file_path)
        return f"Unable to answer question: {exc}"


def create_interface(llm: Any) -> gr.Blocks:
    with gr.Blocks(title="RAG Chatbot") as app:
        gr.Markdown(
            "# RAG Chatbot\n"
            "Upload a PDF to create a local retriever, edit the prompt, and ask questions "
            "using the document as context."
        )
        session_state = gr.State(value=None, delete_callback=_release_state)
        document = gr.File(
            label="Select PDF File",
            file_count="single",
            file_types=[".pdf"],
            type="filepath",
        )
        index_status = gr.Textbox(label="Document status", interactive=False)
        prompt = gr.Textbox(label="Prompt template", value=DEFAULT_PROMPT, lines=6)
        question = gr.Textbox(label="Input Query", lines=2, placeholder="Type your question here...")
        ask = gr.Button("Ask")
        answer = gr.Textbox(label="Output", lines=5, interactive=False)

        def index_selected_pdf(file_path: str | None, state: dict[str, Any] | None):
            return index_document(file_path, state, llm)

        document.change(
            fn=index_selected_pdf,
            inputs=[document, session_state],
            outputs=[session_state, index_status],
        )
        ask.click(
            fn=answer_question,
            inputs=[document, question, prompt, session_state],
            outputs=answer,
        )
    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    llm = initialize_model(LLMConfig(model_id="qwen3:4b", temperature=0.0, num_predict=500))
    app = create_interface(llm)
    app.launch(server_name="127.0.0.1", server_port=7860)
