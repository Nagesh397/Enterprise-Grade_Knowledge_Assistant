# Project: Enterprise-Grade Knowledge Assistant

## Objective

Build a simple Retrieval-Augmented Generation (RAG) assistant that answers questions using information from 2–3 locally stored PDF or TXT documents.

Follow only the requirements of the assignment. Do not introduce unnecessary features or additional architecture.

## Technology Stack

- Python
- uv for dependency management
- LangChain for document loading and text splitting
- ChromaDB for vector storage
- HuggingFace Sentence Transformers for embeddings
- rank-bm25 for keyword retrieval
- Groq API for answer generation
- LangChain Groq integration for communicating with Groq
- python-dotenv for loading the API key

## Project Structure

```text
enterprise-knowledge-assistant/
├── .github/
│   └── copilot-instructions.md
├── data/
│   ├── python_basics.txt
│   ├── machine_learning.txt
│   └── rag_architecture.txt
├── src/
│   ├── document_loader.py
│   ├── vector_store.py
│   └── hybrid_retriever.py
├── chroma_db/
├── .env
├── .gitignore
├── main.py
└── pyproject.toml
```

## Implementation Requirements

### 1. Collect Documents

- Use 2 or 3 small PDF or TXT documents.
- Store the documents inside the data directory.
- Use documents containing information that can be queried.

### 2. Load and Split Documents

Implement in document_loader.py.

- Load PDF and TXT documents using LangChain document loaders.
- Split documents into smaller chunks using RecursiveCharacterTextSplitter.
- Use an initial chunk size of 500 characters.
- Use an initial chunk overlap of 100 characters.
- Preserve source filename in document metadata.

### 3. Store Documents in Chroma

Implement in vector_store.py.

- Generate embeddings using HuggingFace Sentence Transformers.
- Store document chunks and embeddings in ChromaDB.
- Use persistent local storage.
- Preserve source filename metadata.

### 4. Hybrid Retrieval

Implement in hybrid_retriever.py.

Combine two retrieval methods:

**BM25 Keyword Search**
- Use rank-bm25.
- Search document chunks using keyword relevance.
- Return relevant chunks.

**Vector Search**
- Use ChromaDB similarity search.
- Search using semantic similarity.
- Return relevant chunks.

**Hybrid Search**
- Combine the BM25 and vector search results.
- Use Reciprocal Rank Fusion (RRF) to combine rankings.
- Return the most relevant chunks.

Implement the RRF logic explicitly in Python.

### 5. Metadata Filtering

Implement one metadata filter using the source filename.

Example:

Filter search results to retrieve chunks only from python_basics.txt.

Apply the filter to both BM25 and vector retrieval.

### 6. Question Answering

Implement the question-answering flow in main.py.

- Accept a question from the user.
- Retrieve relevant chunks using hybrid retrieval.
- Pass the retrieved context and question to Groq.
- Generate an answer based on the retrieved document content.
- Do not invent information that is not present in the retrieved context.

Use LangChain ChatGroq for Groq API integration.

Read the API key from the .env file.

### 7. Demonstration

Run the application and ask three questions based on the collected documents.

Verify that the generated answers are supported by the document contents.

### 8. Assignment Deliverables

The final submission must contain:

1. Two or three PDF/TXT documents.
2. Code for document loading and chunking.
3. Code for storing chunks in ChromaDB.
4. BM25 keyword retrieval implementation.
5. Vector retrieval implementation.
6. Hybrid retrieval implementation using RRF.
7. One metadata filter based on source filename.
8. Three questions and their answers.
9. A 3–4 line note explaining the chosen chunk size and observations.
10. Screenshots of the relevant code and all three question-answer results.

## Implementation Guidelines

- Keep the code simple and understandable.
- Use the specified libraries.
- Avoid unnecessary modules and abstractions.
- Do not add unrelated features.
- Implement the assignment requirements incrementally.
- Explain the purpose of each implementation before proceeding to the next step.