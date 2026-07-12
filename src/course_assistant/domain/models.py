from enum import Enum

from pydantic import BaseModel


class RecommendedSemester(BaseModel):
    program_code: str | None = None
    program_name: str | None = None
    semester: str | None = None
    raw_text: str


class Teacher(BaseModel):
    name: str
    role: str | None = None
    profile_url: str | None = None


class GradeDistribution(BaseModel):
    a: float | None = None
    b: float | None = None
    c: float | None = None
    d: float | None = None
    e: float | None = None
    fx: float | None = None
    total_count: int | None = None


class Course(BaseModel):
    course_id: str
    code: str
    title: str
    source_url: str

    university: str | None = None
    faculty: str | None = None
    academic_year: str | None = None

    credits: int | None = None
    study_level: str | None = None
    recommended_semesters: list[RecommendedSemester] = []
    teaching_methods: str | None = None

    prerequisites: str | None = None
    content_prerequisites: str | None = None

    completion_conditions: str | None = None
    continuous_assessment: str | None = None
    exam_assessment: str | None = None
    assessment_weight: str | None = None
    grading_scale: str | None = None
    grade_distribution: GradeDistribution | None = None

    learning_outcomes: str | None = None
    syllabus: str | None = None
    literature: list[str] = []
    required_languages: list[str] = []
    notes: str | None = None

    teachers: list[Teacher] = []

    last_updated: str | None = None
    scraped_at: str | None = None

    def search_text(self) -> str:
        parts = [
            self.title,
            #self.code,
            self.faculty,
            self.study_level,
            self.prerequisites,
            self.content_prerequisites,
            self.learning_outcomes,
            self.syllabus,
            #" ".join(self.literature),
            #" ".join(self.required_languages),
        ]
        return "\n".join(part for part in parts if part)


class RagAnswerStatus(str, Enum):
    ANSWERED = "answered"
    NO_QUERY = "no_query"
    NO_RESULTS = "no_results"
    LOW_CONFIDENCE = "low_confidence"
    LLM_ERROR = "llm_error"
    RESULTS_ONLY = "results_only"


class LlmProvider(str, Enum):
    OPENROUTER = "openrouter"
    OLLAMA = "ollama"


class RelevanceLabel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    IRRELEVANT = "irrelevant"


class RagSource(BaseModel):
    course_id: str
    code: str | None = None
    title: str | None = None
    faculty: str | None = None
    credits: int | None = None
    study_level: str | None = None
    source_url: str | None = None
    score: float
    relevance_label: RelevanceLabel | None = None


class RagAnswer(BaseModel):
    query: str
    answer: str
    sources: list[RagSource]
    model_used: str | None = None
    status: RagAnswerStatus


class SearchMode(str, Enum):
    VECTOR = "vector"
    BM25 = "bm25"
    HYBRID = "hybrid"
