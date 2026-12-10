import time

from .core import (
    get_chunks,
    bm25_search,
    vector_search,
    hybrid_search,
    rrf,
    rerank,
    keyword_score,
    generate_answer
)

QUESTIONS = [
    ("casual leaves per year", "leave_policy.md", "Exact"),
    ("earned leave carry forward", "annual_leave_policy.md", "Exact"),
    ("sick leave medical certificate", "sick_leave_policy.md", "Exact"),
    ("expense claims 30 days", "expense_policy.md", "Exact"),
    ("domestic flights economy class", "travel_policy.md", "Exact"),
    ("multi factor authentication", "security_policy.md", "Exact"),

    ("How many days can eligible employees work remotely?", "work_from_home_policy.md", "Meaning"),
    ("When must home workers remain reachable?", "work_from_home_policy.md", "Meaning"),
    ("What approval is needed before a business trip?", "travel_policy.md", "Meaning"),
    ("How long do employees have to submit repayment claims?", "expense_policy.md", "Meaning"),
    ("Where should staff report a possible security breach?", "security_policy.md", "Meaning"),
    ("Who should receive a conflict of interest disclosure?", "conduct_policy.md", "Meaning")
]


def find_rank(target, results):
    for rank, chunk in enumerate(results, 1):
        if chunk["source"] == target:
            return rank
    return None


def hit_at_3(target, results):
    return int(any(
        chunk["source"] == target
        for chunk in results[:3]
    ))


if __name__ == "__main__":

    chunks = get_chunks()

    print("\n========== CORPUS ==========")
    print("Total chunks:", len(chunks))
    print("Documents:", len(set(c["source"] for c in chunks)))

    methods = {
        "BM25": [],
        "Vector": [],
        "Hybrid": [],
        "Hybrid + Reranker": []
    }

    print("\n========== HIT@3 COMPARISON ==========")

    for question, target, category in QUESTIONS:

        bm25 = bm25_search(question, chunks, 50)

        vector, _ = vector_search(question, chunks, 50)

        hybrid = hybrid_search(question, chunks, 50)

        reranked = rerank(question, hybrid, 5)

        methods["BM25"].append(hit_at_3(target, bm25))
        methods["Vector"].append(hit_at_3(target, vector))
        methods["Hybrid"].append(hit_at_3(target, hybrid))
        methods["Hybrid + Reranker"].append(hit_at_3(target, reranked))

        print(
            category,
            "|",
            question,
            "| Target:",
            target
        )

    for name, values in methods.items():
        score = sum(values) / len(QUESTIONS)
        print(f"{name}: {sum(values)}/12 = {score:.2f}")

    print("\n========== RERANKING RANK COMPARISON ==========")

    for question, target, category in QUESTIONS[:10]:

        candidates = hybrid_search(question, chunks, 50)

        before = find_rank(target, candidates)

        reranked = rerank(question, candidates, 5)

        after = find_rank(target, reranked)

        print(
            "Question:", question,
            "| Before:", before,
            "| After:", after
        )

    print("\n========== QUERY REWRITING + RRF ==========")

    query = "How many casual leaves per year?"

    alternatives = [
        query,
        "What is the yearly casual leave entitlement?",
        "How many casual absence days does an employee receive annually?"
    ]

    start = time.perf_counter()

    rankings = [
        hybrid_search(q, chunks, 50)
        for q in alternatives
    ]

    merged = rrf(rankings, k=60)

    elapsed = (time.perf_counter() - start) * 1000

    print("Original query:", query)
    print("Alternative queries:", alternatives)
    print("Rewritten query Hit@3:",
          hit_at_3("leave_policy.md", merged))
    print("Query rewriting latency:", round(elapsed, 2), "ms")

    print("\n========== METADATA FILTERING ==========")

    question = "casual leave entitlement"

    before_filter = hybrid_search(question, chunks, 50)

    after_filter = hybrid_search(
        question,
        chunks,
        50,
        department="HR",
        year=2025
    )

    old_files = sorted(set(
        c["source"] for c in before_filter
    ))

    new_files = sorted(set(
        c["source"] for c in after_filter
    ))

    print("Documents before filtering:", old_files)
    print("Documents after filtering:", new_files)

    print(
        "Outdated 2022 policy removed:",
        "legacy_leave_policy.md" not in new_files
    )

    print("\nFiltered policy answer:")
    print(generate_answer(question, after_filter[:1]))

    print("\n========== TASK 2 COMPLETED ==========")
