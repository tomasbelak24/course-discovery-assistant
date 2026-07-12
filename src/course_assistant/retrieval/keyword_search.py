import re
import unicodedata
from pydantic import BaseModel

from course_assistant.domain.models import Course
from course_assistant.domain.documents import course_metadata
from course_assistant.retrieval.results import SearchResult



STOPWORDS = {
    "a",
    "aj",
    "alebo",
    "sa",
    "si",
    "som",
    "chcem",
    "chcel",
    "chcela",
    "naucit",
    "zaujima",
    "ma",
    "nieco",
    "predmet",
    "predmety",
    "kurz",
    "kurzy",
    "o",
    "na",
    "v",
    "s",
}


def normalize_text(text: str) -> str:
    text_lower = text.casefold() # to lowercase
    decomposed = unicodedata.normalize('NFKD', text_lower) # decompose unicode characters
    
    without_diacritics = "".join(
        char for char in decomposed
        if not unicodedata.combining(char)
    )
    alphanumeric = re.sub(r"[^a-zA-Z0-9\s]", " ", without_diacritics)
    collapsed = re.sub(r"\s+", " ", alphanumeric).strip()
    return collapsed


def tokenize(text: str) -> list[str]:
    normalized_text = normalize_text(text)
    words = normalized_text.split()
    filtered_words = [word for word in words if word not in STOPWORDS]
    # TODO:
    # 4. remove very short tokens unless they are important terms like ai/sql/ux
    return filtered_words


def terms_match(query_term: str, course_term: str) -> bool:
    # exact match
    if query_term == course_term:
        return True
    
    # prefix match for longer words
    if len(query_term) > 3 and query_term[:4] == course_term[:4]:
        return True
    
    return False


def score_course(query: str, course: Course) -> SearchResult:
    # tokenize query
    tokens = tokenize(query)
    # compare query tokens against selected fields
    matched_terms = []
    course_text = course.search_text()
    course_tokens = tokenize(course_text)
    matched_terms = [token for token in tokens if any(terms_match(token, course_token) for course_token in course_tokens)]
    # TODO:
    # add weighted scores
    score = len(matched_terms) / len(tokens) if tokens else 0.0
    return SearchResult(course_id=course.course_id, score=score, matched_terms=matched_terms, source="keyword")


def keyword_search(
    query: str,
    courses: list[Course],
    top_k: int = 5,
) -> list[SearchResult]:
    
    scored_courses: list[SearchResult] = []
    for course in courses:
        scored_courses.append(score_course(query, course))
    
    scored_courses = [result for result in scored_courses if result.score > 0] # remove zero-score results
    
    # return first k
    scored_courses.sort(key=lambda x: x.score, reverse=True)
    return scored_courses[:top_k]


if __name__ == "__main__":
    from course_assistant.ingestion.io import load_courses_jsonl

    courses = load_courses_jsonl("C:\\Users\\tomin\\OneDrive\\Desktop\\biznis\\course-assistant\\system\\data\\processed\\courses.jsonl")

    courses_by_id = {course.course_id: course for course in courses}
    results = keyword_search(
        query="DÃ¡ta v digitÃ¡lnom marketingu",
        courses=courses,
        top_k=5,
    )

    for result in results:
        course = courses_by_id.get(result.course_id)
        if course:
            print(course.course_id, course.title)
        print(result.score, result.course_id)
        print("Matched:", result.matched_terms)
        print(course.source_url)
        print()

