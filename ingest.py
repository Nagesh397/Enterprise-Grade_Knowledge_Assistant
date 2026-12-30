from pathlib import Path

from src.document_loader import load_and_split_documents
from src.vector_store import update_vector_store


def main():
    data_directory = Path("data")
    if not data_directory.is_dir():
        raise FileNotFoundError("The data/ directory was not found.")

    chunks = load_and_split_documents(str(data_directory))
    if not chunks:
        raise ValueError("No PDF or TXT documents were found in data/.")

    update_vector_store(chunks)
    print(f"Ingested {len(chunks)} chunks from {data_directory}.")


if __name__ == "__main__":
    main()
