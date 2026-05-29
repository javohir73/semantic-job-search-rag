from src.retriever import JobRetriever


def test_ml_query_ranks_ml_job_high():
    results = JobRetriever().search("python machine learning model evaluation", top_k=1)
    assert results[0].id == "ml-intern-01"


def test_nlp_query_ranks_nlp_job_high():
    results = JobRetriever().search("semantic search embeddings rag documents", top_k=1)
    assert results[0].id == "nlp-intern-02"
