import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

import gradio as gr
import numpy as np
from httpx import HTTPError
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda
from ollama import ResponseError
from pypdf.errors import PdfReadError

from rag import _release_state, answer_question, create_interface, index_document
from rag.retriever import RetrieverQA, pdf_retriever
from rag.vector import get_embedding, vector_database


class FakeSentenceTransformer:
    def __init__(self, model_name: str, **kwargs) -> None:
        self.model_name = model_name
        self.kwargs = kwargs
        self.dimension = kwargs.get("truncate_dim") or 4

    def encode(self, texts: list[str], **kwargs) -> np.ndarray:
        return np.ones((len(texts), self.dimension), dtype=float)


class HuggingFaceEmbeddingTests(unittest.TestCase):
    def test_default_and_explicit_truncation_use_supported_model_kwargs(self) -> None:
        with patch("sentence_transformers.SentenceTransformer", FakeSentenceTransformer):
            default_embedding = get_embedding("offline-test-model")
            truncated_embedding = get_embedding("offline-test-model", truncate_dim=2)

        self.assertNotIn("truncate_dim", default_embedding._client.kwargs)
        self.assertEqual(truncated_embedding._client.kwargs["truncate_dim"], 2)
        self.assertEqual(len(default_embedding.embed_documents(["document"])[0]), 4)
        self.assertEqual(len(truncated_embedding.embed_documents(["document"])[0]), 2)
        self.assertEqual(len(truncated_embedding.embed_query("query")), 2)

    def test_pdf_indexing_uses_default_embedding_without_validation_error(self) -> None:
        with (
            patch("sentence_transformers.SentenceTransformer", FakeSentenceTransformer),
            patch("rag.Path.is_file", return_value=True),
            patch(
                "rag.retriever.pdf_loader",
                return_value=[Document(page_content="The policy is to wear red on Friday.")],
            ),
        ):
            state, status = index_document("/tmp/synthetic.pdf", None, object())

        self.assertIn("Indexed", status)
        self.assertIsNotNone(state)
        self.addCleanup(state["vector_store"].delete_collection)
        self.assertEqual(
            state["vector_store"].similarity_search("policy", k=1)[0].page_content,
            "The policy is to wear red on Friday.",
        )


class DeterministicEmbeddings(Embeddings):
    words = ("red", "blue", "green")

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float(lowered.count(word)) for word in self.words] + [0.1]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class VectorStoreTests(unittest.TestCase):
    def test_collections_for_different_documents_are_isolated(self) -> None:
        embeddings = DeterministicEmbeddings()
        red_store = vector_database(
            [Document(page_content="red document")], embeddings, persist_directory=None
        )
        blue_store = vector_database(
            [Document(page_content="blue document")], embeddings, persist_directory=None
        )
        self.addCleanup(red_store.delete_collection)
        self.addCleanup(blue_store.delete_collection)

        self.assertNotEqual(red_store._collection.name, blue_store._collection.name)
        self.assertEqual(red_store.similarity_search("red", k=1)[0].page_content, "red document")
        self.assertEqual(blue_store.similarity_search("blue", k=1)[0].page_content, "blue document")


class RetrieverQATests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = vector_database(
            [Document(page_content="The policy is to wear red on Friday.")],
            DeterministicEmbeddings(),
            persist_directory=None,
        )
        self.addCleanup(self.store.delete_collection)
        self.qa = RetrieverQA(
            self.store.as_retriever(),
            RunnableLambda(lambda prompt: prompt.to_string()),
        )

    def test_custom_prompt_receives_context_and_question(self) -> None:
        answer = self.qa.answer_question(
            "What color is required?", "Reply briefly. Context: {context}\nQuestion: {input}"
        )

        self.assertIn("Reply briefly", answer)
        self.assertIn("wear red on Friday", answer)
        self.assertIn("What color is required?", answer)

    def test_prompt_must_include_context_and_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "context.*input"):
            self.qa.answer_question("Question", "Only answer: {input}")

    def test_pdf_without_readable_text_is_rejected(self) -> None:
        with patch("rag.retriever.pdf_loader", return_value=[]):
            with self.assertRaisesRegex(ValueError, "no readable text"):
                pdf_retriever("empty.pdf", DeterministicEmbeddings(), persist_directory=None)


class InterfaceCallbackTests(unittest.TestCase):
    def test_indexing_replaces_and_releases_previous_collection(self) -> None:
        old_store = Mock()
        new_store = Mock()
        new_retriever = SimpleNamespace(vectorstore=new_store)
        old_state = {"source": "/tmp/old.pdf", "vector_store": old_store, "qa": object()}

        with (
            patch("rag.Path.is_file", return_value=True),
            patch("rag.get_embedding", return_value=object()),
            patch("rag.pdf_retriever", return_value=new_retriever) as pdf_retriever,
            patch("rag.RetrieverQA", return_value=object()),
        ):
            state, status = index_document("/tmp/new.pdf", old_state, object())

        old_store.delete_collection.assert_called_once_with()
        self.assertEqual(state["source"], str(Path("/tmp/new.pdf").resolve()))
        self.assertIs(state["vector_store"], new_store)
        self.assertIn("Indexed", status)
        pdf_retriever.assert_called_once_with("/tmp/new.pdf", ANY, persist_directory=None)

    def test_interface_registers_index_and_question_callbacks(self) -> None:
        app = create_interface(object())

        self.assertIsInstance(app, gr.Blocks)
        self.assertEqual(len(app.config["dependencies"]), 2)
        labels = {
            component.get("props", {}).get("label")
            for component in app.config["components"]
        }
        self.assertTrue({"Select PDF File", "Prompt template", "Input Query", "Output"}.issubset(labels))

    def test_failed_indexing_releases_previous_collection(self) -> None:
        old_store = Mock()
        old_state = {"source": "/tmp/old.pdf", "vector_store": old_store}

        with self.assertLogs("rag", level="ERROR") as captured_logs:
            with (
                patch("rag.Path.is_file", return_value=True),
                patch("rag.get_embedding", return_value=object()),
                patch("rag.pdf_retriever", side_effect=ValueError("unreadable PDF")),
            ):
                state, status = index_document("/tmp/broken.pdf", old_state, object())

        old_store.delete_collection.assert_called_once_with()
        self.assertIsNone(state)
        self.assertIn("unreadable PDF", status)
        self.assertIn("Failed to index PDF", captured_logs.output[0])
        self.assertIn("unreadable PDF", captured_logs.output[0])

    def test_malformed_pdf_is_reported_as_an_indexing_failure(self) -> None:
        with (
            patch("rag.Path.is_file", return_value=True),
            patch("rag.get_embedding", return_value=object()),
            patch("rag.pdf_retriever", side_effect=PdfReadError("malformed PDF")),
        ):
            state, status = index_document("/tmp/malformed.pdf", None, object())

        self.assertIsNone(state)
        self.assertIn("malformed PDF", status)

    def test_unexpected_indexing_error_propagates_and_releases_collection(self) -> None:
        vector_store = Mock()
        document_retriever = SimpleNamespace(vectorstore=vector_store)

        with (
            patch("rag.Path.is_file", return_value=True),
            patch("rag.get_embedding", return_value=object()),
            patch("rag.pdf_retriever", return_value=document_retriever),
            patch("rag.RetrieverQA", side_effect=TypeError("programming error")),
        ):
            with self.assertRaisesRegex(TypeError, "programming error"):
                index_document("/tmp/broken.pdf", None, object())

        vector_store.delete_collection.assert_called_once_with()

    def test_answer_rejects_a_pdf_different_from_the_indexed_one(self) -> None:
        qa = Mock()
        state = {"source": str(Path("/tmp/indexed.pdf").resolve()), "qa": qa}

        result = answer_question("/tmp/other.pdf", "Question", "{context} {input}", state)

        self.assertIn("not indexed", result)
        qa.answer_question.assert_not_called()

    def test_answer_failure_is_logged_and_reported(self) -> None:
        qa = Mock()
        qa.answer_question.side_effect = RuntimeError("inference failed")
        file_path = "/tmp/indexed.pdf"
        state = {"source": str(Path(file_path).resolve()), "qa": qa}

        with self.assertLogs("rag", level="ERROR") as captured_logs:
            result = answer_question(file_path, "Question", "{context} {input}", state)

        self.assertIn("Unable to answer question: inference failed", result)
        self.assertIn("Failed to answer question", captured_logs.output[0])
        self.assertIn("inference failed", captured_logs.output[0])

    def test_ollama_response_error_is_reported(self) -> None:
        qa = Mock()
        qa.answer_question.side_effect = ResponseError("model is unavailable")
        file_path = "/tmp/indexed.pdf"
        state = {"source": str(Path(file_path).resolve()), "qa": qa}

        result = answer_question(file_path, "Question", "{context} {input}", state)

        self.assertIn("Unable to answer question: model is unavailable", result)

    def test_network_error_is_reported(self) -> None:
        qa = Mock()
        qa.answer_question.side_effect = HTTPError("network unavailable")
        file_path = "/tmp/indexed.pdf"
        state = {"source": str(Path(file_path).resolve()), "qa": qa}

        result = answer_question(file_path, "Question", "{context} {input}", state)

        self.assertIn("Unable to answer question: network unavailable", result)

    def test_unexpected_question_error_propagates(self) -> None:
        qa = Mock()
        qa.answer_question.side_effect = TypeError("programming error")
        file_path = "/tmp/indexed.pdf"
        state = {"source": str(Path(file_path).resolve()), "qa": qa}

        with self.assertRaisesRegex(TypeError, "programming error"):
            answer_question(file_path, "Question", "{context} {input}", state)

    def test_collection_release_failure_is_logged(self) -> None:
        vector_store = Mock()
        vector_store.delete_collection.side_effect = RuntimeError("cleanup failed")

        with self.assertLogs("rag", level="ERROR") as captured_logs:
            _release_state({"vector_store": vector_store})

        vector_store.delete_collection.assert_called_once_with()
        self.assertIn("Failed to release vector store collection", captured_logs.output[0])
        self.assertIn("cleanup failed", captured_logs.output[0])

    def test_missing_document_and_unindexed_file_are_reported(self) -> None:
        state, status = index_document(None, None, object())
        self.assertIsNone(state)
        self.assertIn("PDF", status)
        self.assertIn("PDF", answer_question(None, "A question", "{context} {input}", None))


if __name__ == "__main__":
    unittest.main()