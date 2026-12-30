from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def load_documents(data_directory: str = "data"):
    """Load PDF and TXT documents from a directory."""
    data_path = Path(data_directory)
    documents = []

    for file_path in data_path.iterdir():
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file_path))
            loaded_documents = loader.load()
        elif file_path.suffix.lower() == ".txt":
            loader = TextLoader(str(file_path), encoding="utf-8")
            loaded_documents = loader.load()
        else:
            continue

        for document in loaded_documents:
            document.metadata["source"] = file_path.name

        documents.extend(loaded_documents)

    return documents


def split_documents(documents):
    """Split documents into chunks of 500 characters with 100 characters overlap."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return text_splitter.split_documents(documents)


def load_and_split_documents(data_directory: str = "data"):
    """Load PDF/TXT files and return their text chunks."""
    documents = load_documents(data_directory)
    return split_documents(documents)
