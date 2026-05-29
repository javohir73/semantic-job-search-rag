# Semantic Job Search RAG

Lightweight NLP project that ranks internship/job descriptions against a candidate profile using semantic similarity.

It avoids paid APIs so the project is easy to run, but the structure mirrors a real retrieval-augmented generation workflow:

- Document loading
- Text normalization
- Vectorization
- Semantic ranking
- FastAPI search endpoint
- Tests for retrieval quality

## Tech Stack

- Python
- scikit-learn TF-IDF vectors
- FastAPI
- pytest

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
uvicorn src.api:app --reload
```

Example API call:

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "python machine learning internship with NLP and data pipelines", "top_k": 3}'
```

## Why This Project Matters

Many AI products are retrieval systems first. This repo shows the fundamentals behind search, ranking, and RAG-style context selection without hiding everything behind a black-box API.
