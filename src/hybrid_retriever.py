from rank_bm25 import BM25Okapi


def _filter_by_source(documents, source=None):
    """Return documents matching the optional source filename."""
    if source is None:
        return documents

    return [
        document
        for document in documents
        if document.metadata.get("source") == source
    ]


def bm25_search(documents, query, k=5, source=None):
    """Find relevant document chunks using BM25 keyword search."""
    filtered_documents = _filter_by_source(documents, source)

    if not filtered_documents:
        return []

    tokenized_documents = [
        document.page_content.lower().split()
        for document in filtered_documents
    ]
    tokenized_query = query.lower().split()

    bm25 = BM25Okapi(tokenized_documents)
    scores = bm25.get_scores(tokenized_query)

    ranked_indexes = sorted(
        range(len(filtered_documents)),
        key=lambda index: scores[index],
        reverse=True,
    )

    return [
        filtered_documents[index]
        for index in ranked_indexes[:k]
    ]


def vector_search(vector_store, query, k=5, source=None):
    """Find relevant document chunks using Chroma similarity search."""
    search_filter = None if source is None else {"source": source}

    return vector_store.similarity_search(
        query,
        k=k,
        filter=search_filter,
    )


def reciprocal_rank_fusion(result_lists, rrf_k=60):
    """Combine ranked document lists using Reciprocal Rank Fusion."""
    scores = {}
    documents_by_content = {}

    for results in result_lists:
        for rank, document in enumerate(results, start=1):
            document_key = document.page_content
            documents_by_content[document_key] = document
            scores[document_key] = scores.get(document_key, 0.0) + (
                1.0 / (rrf_k + rank)
            )

    ranked_keys = sorted(
        scores,
        key=lambda document_key: scores[document_key],
        reverse=True,
    )

    return [
        documents_by_content[document_key]
        for document_key in ranked_keys
    ]


def hybrid_search(
    documents,
    vector_store,
    query,
    k=5,
    rrf_k=60,
    source=None,
):
    """Combine BM25 and vector search results using RRF."""
    bm25_results = bm25_search(documents, query, k=k, source=source)
    vector_results = vector_search(vector_store, query, k=k, source=source)

    fused_results = reciprocal_rank_fusion(
        [bm25_results, vector_results],
        rrf_k=rrf_k,
    )

    return fused_results[:k]
