# Enterprise-Grade Knowledge Assistant

This project is a simple Retrieval-Augmented Generation (RAG) assistant that answers questions from locally stored PDF or TXT documents.

## Technology

- Python
- uv
- LangChain
- ChromaDB
- HuggingFace Sentence Transformers
- rank-bm25
- Groq with `ChatGroq`
- python-dotenv

## Project Structure

```text
data/                    Local PDF and TXT documents
src/document_loader.py   Document loading and text chunking
src/vector_store.py      HuggingFace embeddings and persistent ChromaDB
src/hybrid_retriever.py  BM25, vector, RRF, and source filtering
ingest.py                Document ingestion and vector-store updates
main.py                  Interactive question answering and retrieval
chroma_db/               Persistent vector database
```

## Setup

From the project directory:

```powershell
uv sync
```

Create or update `.env` with a Groq API key:

```text
GROQ_API_KEY=your_groq_api_key
```

Place 2–3 PDF or TXT documents in `data/`. The project currently includes:

- `python_basics.txt`
- `machine_learning.txt`
- `rag_architecture.txt`

## Ingest Documents

Run ingestion after adding or changing files in `data/`:

```powershell
uv run python ingest.py
```

The ingestion command loads and chunks the documents, then replaces the stored chunks for each source filename. It also removes stored chunks for source files that are no longer in `data/`. Re-running it is safe and does not append duplicate chunks.

## Ask Questions

```powershell
uv run python main.py
```

Enter a question when prompted. This command reads the existing ChromaDB store, retrieves relevant context using hybrid search, and sends the context and question to Groq. Run ingestion first if the store has not been populated.

## How It Works

The PDF and TXT files are loaded with LangChain and split using `RecursiveCharacterTextSplitter` with a chunk size of 500 characters and overlap of 100 characters. Each chunk preserves the source filename in its metadata.

The separate ingestion command uses HuggingFace embeddings to store chunks in persistent ChromaDB storage. The question-answering command reads the stored chunks for BM25 keyword search and uses Chroma for vector similarity search. Reciprocal Rank Fusion (RRF) explicitly combines both rankings. Retrieval can also be filtered by source filename.

The Groq model generates answers only from the retrieved document context.

## Demonstration Questions and Answers

**Question:** What data types are basic in Python?

**Answer:** Integers, floats, strings, lists, tuples, and dictionaries.

**Question:** What is the difference between classification and regression?

**Answer:** Classification assigns inputs to categories, whereas regression predicts continuous values.

**Question:** How does retrieval-augmented generation combine retrieval and generation?

**Answer:** RAG retrieves relevant document chunks using methods such as BM25, vector similarity, or hybrid RRF search, then provides that context and the user's question to a language model for a grounded answer.

## Chunking Details and Observations

- We use LangChain's `RecursiveCharacterTextSplitter` from `langchain-text-splitters`.
- PDFs and TXT files are loaded with `PyPDFLoader` and `TextLoader`, respectively.
- Chunk size is 500 characters; overlap is 100 characters (these settings count characters, not tokens).
- The splitter prefers natural boundaries like paragraphs, lines, and spaces before splitting at characters.
- Overlap repeats text between adjacent chunks to help preserve context at chunk boundaries.
- This chunk size aims to keep passages focused without discarding too much context.
- Very small chunks may lose context; very large chunks may include unrelated text.
- Our three sample TXT documents produce six chunks.
- BM25 and Chroma vector search retrieve these chunks; RRF combines their rankings.
- Each chunk keeps its source filename in metadata for document-level filtering.