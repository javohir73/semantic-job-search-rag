from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.retriever import JobRetriever

app = FastAPI(title="Semantic Job Search API")
retriever = JobRetriever()


class SearchRequest(BaseModel):
    query: str = Field(min_length=3)
    top_k: int = Field(default=3, ge=1, le=10)


@app.post("/search")
def search(request: SearchRequest):
    return {"results": [result.__dict__ for result in retriever.search(request.query, request.top_k)]}
