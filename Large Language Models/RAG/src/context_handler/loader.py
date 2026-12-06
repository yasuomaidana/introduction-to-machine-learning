from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter



def pdf_loader(file_path: str) -> list[Document]:
    """
    Load a PDF document from the specified file path.

    Args:
        file_path (str): The path to the PDF document file.

    Returns:
        List[Document]: A list of Document objects representing the loaded PDF document.
    """

    loader = PyPDFLoader(file_path)
    return loader.load()

def text_splitter(documents: list[Document])-> list[Document]:
    """
    Split the provided documents into smaller chunks.

    Args:
        documents (List[Document]): A list of Document objects to be split.

    Returns:
        List[Document]: A list of Document objects representing the split chunks.
    """

    recursive_text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    return recursive_text_splitter.split_documents(documents) # chunks

