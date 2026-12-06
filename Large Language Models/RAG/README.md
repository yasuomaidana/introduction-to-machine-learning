# Local RAG with LangChain and Ollama

This project builds a local retrieval-augmented generation (RAG) workflow for asking questions about private text documents. It uses LangChain, Chroma, a Hugging Face sentence-transformer for local embeddings, and Ollama for local chat inference. The dependency versions are resolved and recorded in `uv.lock`.

## Requirements

- Python 3.14
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) installed and running

## Install the project

From the project root, sync the locked environment:

```bash
uv sync --python 3.14
```

Register the environment as a Jupyter kernel if your editor does not automatically offer `.venv` as a notebook interpreter:

```bash
uv run python -m ipykernel install --user --name rag-local --display-name "Python (RAG local)"
```

In PyCharm or another notebook editor, open `Summarize private documents using RAG LangChain and LLMs (Local).ipynb` and select the project's `.venv` interpreter or the `Python (RAG local)` kernel.

## Start Ollama and download the chat model

Start the Ollama application, or run `ollama serve` in a separate terminal, then download the notebook's default model once:

```bash
ollama pull llama3.2
```

The notebook connects to Ollama on the local machine and requires no API key, project ID, or hosted inference account. To use another model, pull it with Ollama and update the notebook's `model_id` value.

## Run the PDF RAG app

Start the local Ollama service and pull the app's default chat model:

```bash
ollama pull qwen3:4b
uv run rag
```

Open `http://127.0.0.1:7860`, upload a PDF, and wait for its local embeddings and retriever to finish building. The app keeps the indexed retriever in your browser session, releases its temporary Chroma collection when replaced or when the session is discarded, and rejects questions for a PDF that has not finished indexing. Enter questions and edit the prompt template as needed; custom prompts must include both `{context}` and `{input}`. The default embedding model is `sentence-transformers/all-MiniLM-L6-v2` and is downloaded/cached locally on first use.

The interface binds to `127.0.0.1` and does not create a public Gradio share link. Document content is embedded locally and sent only to the local Ollama service for answer generation. Keep the local machine and browser session private because answers can contain document content.

## Run the notebook

Run the notebook cells from top to bottom. On the first run, `sentence-transformers/all-MiniLM-L6-v2` is downloaded from Hugging Face and cached locally; embeddings are then computed on the CPU. Chroma uses an in-memory local collection for the current notebook session.

The notebook downloads the public `companyPolicies.txt` sample only if that file does not already exist. To use a private text document, change `document_path` in the loading cell to its local path, for example:

```python
document_path = Path("/path/to/your/private-document.txt")
```

The complete document is not printed in notebook output. Its text is processed for embeddings on your machine and is included only in prompts sent to your local Ollama process; it is not sent to LangChain or IBM-hosted services. Keep the notebook output private as well, since answers and retrieved snippets can contain document content.

The IBM SDK dependencies are retained for compatibility with the original package request, but the local notebook does not import them or contact watsonx. The interactive chat cell is disabled by default so **Run All** will not wait for input; set `RUN_INTERACTIVE_CHAT = True` only when you want to start it.