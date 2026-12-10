from .core import build_index, answer, fit_context, get_chunks

ANSWERABLE = [
    "How many casual leaves per year?",
    "How many earned annual leave days are provided?",
    "How many sick leaves are provided?",
    "How many days can earned leave be carried forward?",
    "How many days per week can eligible employees work from home?",
    "When must expense claims be submitted?"
]

UNANSWERABLE = [
    "Who won the football world cup?",
    "What is the company office address?",
    "What is the CEO's date of birth?",
    "Which mobile phone should I buy?"
]

if __name__ == "__main__":

    print("\n========== INDEXING TEST ==========")
    print("First run:", build_index())
    print("Second run:", build_index())

    chunks = get_chunks()

    print("\n========== CONTEXT BUDGET TEST ==========")
    for k in [2, 5, 10]:
        selected = fit_context(chunks[:k], 180)
        print(f"k={k}: {len(selected)} chunks fit within 180 tokens")

    print("\n========== ANSWERABLE QUESTIONS ==========")
    for question in ANSWERABLE:
        result = answer(question, k=4)
        print("\nQ:", question)
        print("A:", result["answer"])
        print("Sources:", result["sources"])

    print("\n========== UNANSWERABLE QUESTIONS ==========")
    for question in UNANSWERABLE:
        result = answer(question, k=4)
        print("\nQ:", question)
        print("A:", result["answer"])

    print("\n========== TASK 1 COMPLETED ==========")
