from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from course_assistant.config import DEFAULT_TOP_K
from course_assistant.domain.models import LlmProvider, RagAnswer, SearchMode
from course_assistant.generation.answer import answer_course_query


app = FastAPI(
    title="Course Assistant API",
    version="0.1.0",
    description="API for natural-language university course recommendations.",
)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(
        default=DEFAULT_TOP_K,
        ge=1,
        le=10,
        description="Maximum number of relevant courses to keep after retrieval and pruning.",
    )
    search_mode: SearchMode = SearchMode.HYBRID
    llm_provider: LlmProvider | None = None
    rewrite_enabled: bool = False
    rerank_enabled: bool = False
    answer_generation_enabled: bool = True


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=RagAnswer)
def ask(request: AskRequest) -> RagAnswer:
    try:
        return answer_course_query(
            request.query,
            top_k=request.top_k,
            search_mode=request.search_mode,
            llm_provider=request.llm_provider,
            rewrite_enabled=request.rewrite_enabled,
            rerank_enabled=request.rerank_enabled,
            answer_generation_enabled=request.answer_generation_enabled,
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to answer course query.",
        ) from error
