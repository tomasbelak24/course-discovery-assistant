from course_assistant.pipeline.answer_query import answer_query


if __name__ == "__main__":
    query = "strojove ucenie"
    answer = answer_query(query, top_k=5)

    print(answer.answer)
    print()
    print("Sources:")
    for source in answer.sources:
        print(f"- {source.code} | {source.title} | score={source.score:.3f}")
