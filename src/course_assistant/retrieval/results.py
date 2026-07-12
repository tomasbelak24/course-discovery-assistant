from typing import Any, Literal
from pydantic import BaseModel

SearchSource = Literal["keyword", "bm25", "vector", "hybrid"]

class SearchResult(BaseModel):
    course_id: str
    score: float
    source: SearchSource
    document: str | None = None
    metadata: dict[str, Any] = {}
    matched_terms: list[str] = []
