import json

from retriever import hybrid_search, keyword_search, semantic_search

QUESTIONS = {
    "Q1 Exact-match": "What is Form F1.3 used for?",
    "Q2 Conceptual / paraphrased": "I need to be away from classes for ten days because of a medical issue. Who should I apply to and what supporting information is needed?",
    "Q3 Mixed": "If I receive an FA grade because my attendance is below 75 percent, which form is used to register for the course again and who approves it?",
    "Q4 Standard factual": "What time must students be inside their hostel every day?"
}

SEARCH_FUNCTIONS = {
    "keyword": keyword_search,
    "semantic": semantic_search,
    "hybrid": hybrid_search
}

if __name__ == "__main__":
    results = {}
    for question_id, question in QUESTIONS.items():
        results[question_id] = {"question": question, "methods": {}}
        for method_name, search_function in SEARCH_FUNCTIONS.items():
            results[question_id]["methods"][method_name] = search_function(question, k=3)
    print(json.dumps(results, indent=2, ensure_ascii=False))
