from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


CHROMA_DIRECTORY = "chroma_db"
COLLECTION_NAME = "knowledge_documents"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def create_embeddings():
    """Create the HuggingFace embedding model used for document vectors."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def create_vector_store(
    chunks,
    persist_directory: str = CHROMA_DIRECTORY,
):
    """Embed document chunks and store them in a persistent Chroma database."""
    embeddings = create_embeddings()

    if not chunks:
        raise ValueError("No document chunks were provided.")

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=persist_directory,
    )


def load_vector_store(persist_directory: str = CHROMA_DIRECTORY):
    """Open an existing persistent Chroma vector store."""
    embeddings = create_embeddings()

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )


def update_vector_store(
    chunks,
    persist_directory: str = CHROMA_DIRECTORY,
):
    """Replace stored chunks for ingested sources with their latest versions."""
    if not chunks:
        raise ValueError("No document chunks were provided.")

    vector_store = load_vector_store(persist_directory)
    existing_metadata = vector_store.get(include=["metadatas"])["metadatas"]
    existing_sources = {
        metadata["source"]
        for metadata in existing_metadata
        if metadata and "source" in metadata
    }
    new_sources = {
        chunk.metadata["source"]
        for chunk in chunks
        if "source" in chunk.metadata
    }

    if any("source" not in chunk.metadata for chunk in chunks):
        raise ValueError("Every document chunk must include source metadata.")

    for source in existing_sources | new_sources:
        vector_store.delete(where={"source": source})

    vector_store.add_documents(chunks)
    return vector_store


def load_stored_documents(vector_store):
    """Load persisted chunks as LangChain Documents for BM25 search."""
    stored_data = vector_store.get(include=["documents", "metadatas"])
    contents = stored_data["documents"]
    metadatas = stored_data["metadatas"]

    return [
        Document(page_content=content, metadata=metadata or {})
        for content, metadata in zip(contents, metadatas)
    ]
