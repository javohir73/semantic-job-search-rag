from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.documents import JOBS


@dataclass(frozen=True)
class SearchResult:
    id: str
    title: str
    score: float
    text: str


class JobRetriever:
    def __init__(self) -> None:
        self.documents = JOBS
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([job["text"] for job in self.documents])

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        ranked_indices = scores.argsort()[::-1][:top_k]
        return [
            SearchResult(
                id=self.documents[index]["id"],
                title=self.documents[index]["title"],
                score=round(float(scores[index]), 4),
                text=self.documents[index]["text"],
            )
            for index in ranked_indices
        ]
