from uuid import uuid4

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding(name: str, *, truncate_dim: int | None = None) -> HuggingFaceEmbeddings:
    """
    Get an instance of the HuggingFaceEmbeddings class.

    Args:
        name (str): The name of the model to use for embeddings.
        truncate_dim (int | None): Optional dimension for truncating embeddings.
    Returns:
        HuggingFaceEmbeddings: An instance of the HuggingFaceEmbeddings class.
    """
    # embed_params = {
    #     EmbedTextParamsMetaNames.TRUNCATE_INPUT_TOKENS: 3,
    #     EmbedTextParamsMetaNames.RETURN_OPTIONS: {"input_text": True},
    # }
    model_kwargs = {"truncate_dim": truncate_dim} if truncate_dim is not None else {}
    return HuggingFaceEmbeddings(model_name=name, model_kwargs=model_kwargs)


def vector_database(chunks: list[Document], embedding: Embeddings, *,
                    persist_directory: str | None) -> Chroma:
    """
    Create a vector database from the given chunks and persist it to the specified directory.

    Args:
        chunks (list[Document]): A list of Document objects representing the chunks.
        embedding (HuggingFaceEmbeddings): An instance of the HuggingFaceEmbeddings class.
        persist_directory (str | None): The directory where the vector database will be persisted. None means no persistence.

    Returns:
        Chroma: The created vector database.
    """
    return Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=persist_directory,
        collection_name=f"rag-{uuid4().hex}",
    )
