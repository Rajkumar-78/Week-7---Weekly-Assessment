import csv
import json

from .config import ROOT
from .core import (
    get_chunks,
    answer,
    vector_search,
    generate_answer
)


def load_golden():
    path = ROOT / "data" / "golden.jsonl"

    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def main():
    chunks = get_chunks()
    questions = load_golden()

    output = ROOT / "results"
    output.mkdir(exist_ok=True)

    rows = []
    failures = []

    expected_total = 0
    before_hits = 0
    after_hits = 0
    before_abstain = 0
    after_abstain = 0
    unanswerable_total = 0

    for item in questions:
        question = item["question"]
        expected_sources = item["source"]

        # Baseline: vector-only retrieval
        before_chunks, _ = vector_search(
            question, chunks, 4
        )

        before_text = (
            generate_answer(question, before_chunks)
            if before_chunks
            else "I don't have information on that"
        )

        # Improved pipeline: hybrid retrieval and fallback
        after = answer(question, k=4)

        before_sources = {
            c["source"] for c in before_chunks
        }

        after_sources = {
            c["source"] for c in after["retrieved"]
        }

        if expected_sources:
            expected_total += len(expected_sources)

            before_hits += sum(
                source in before_sources
                for source in expected_sources
            )

            after_hits += sum(
                source in after_sources
                for source in expected_sources
            )

            if not set(expected_sources).issubset(before_sources):
                failure_type = "retrieval failure"
            elif "I don't have information" in after["answer"]:
                failure_type = "generation failure"
            elif not set(expected_sources).issubset(after_sources):
                failure_type = "retrieval failure"
            else:
                failure_type = "no obvious failure"
        else:
            unanswerable_total += 1

            if "I don't have information" in before_text:
                before_abstain += 1

            if "I don't have information" in after["answer"]:
                after_abstain += 1

            failure_type = (
                "no obvious failure"
                if "I don't have information" in after["answer"]
                else "generation failure"
            )

        if failure_type != "no obvious failure":
            failures.append({
                "question": question,
                "failure_type": failure_type,
                "expected_sources": ";".join(expected_sources),
                "retrieved_sources": ";".join(sorted(after_sources)),
                "fix_applied": (
                    "Hybrid BM25 and vector RRF, current-year metadata "
                    "filter and stricter relevance fallback"
                )
            })

        rows.append({
            "category": item["category"],
            "question": question,
            "expected_answer": item["answer"],
            "before_answer": before_text,
            "after_answer": after["answer"],
            "expected_sources": ";".join(expected_sources),
            "retrieved_sources": ";".join(sorted(after_sources)),
            "failure_type": failure_type
        })

        print("\nQuestion:", question)
        print("Expected sources:", expected_sources)
        print("Before:", before_text)
        print("After:", after["answer"])
        print("Failure type:", failure_type)

    with (output / "golden_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

    if failures:
        with (output / "failure_analysis.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=failures[0].keys()
            )
            writer.writeheader()
            writer.writerows(failures[:3])

    before_recall = before_hits / expected_total if expected_total else 0
    after_recall = after_hits / expected_total if expected_total else 0

    before_refusal = (
        before_abstain / unanswerable_total
        if unanswerable_total else 0
    )

    after_refusal = (
        after_abstain / unanswerable_total
        if unanswerable_total else 0
    )

    metrics = [
        {
            "metric": "Expected source recall",
            "before_vector": round(before_recall, 3),
            "after_hybrid": round(after_recall, 3)
        },
        {
            "metric": "Unanswerable refusal accuracy",
            "before_vector": round(before_refusal, 3),
            "after_hybrid": round(after_refusal, 3)
        }
    ]

    with (output / "before_after_retrieval.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=metrics[0].keys()
        )
        writer.writeheader()
        writer.writerows(metrics)

    summary = f"""
# Business Summary – Policy Q&A Assistant

The assistant was assessed using {len(questions)} golden questions:
8 simple questions, 4 multi-document questions and 3 unanswerable questions.

The baseline uses vector retrieval. The improved pipeline combines BM25 keyword
search and vector search using Reciprocal Rank Fusion. It also applies current-year
metadata filtering and a relevance fallback to reduce unsupported answers.

Expected source recall changed from {before_recall:.2f} to {after_recall:.2f}.
Unanswerable refusal accuracy changed from {before_refusal:.2f} to {after_refusal:.2f}.

The results are saved in golden_results.csv and before_after_retrieval.csv.
The three weakest cases, when present, are listed in failure_analysis.csv.

These are retrieval and refusal measurements, not RAGAS scores. RAGAS must be
run separately to measure faithfulness, answer relevancy, context precision
and context recall. The business objective is to help employees find policy
information faster, verify answers through citations and avoid unsupported
answers when the required information is unavailable.
"""

    (output / "business_summary.md").write_text(
        summary, encoding="utf-8"
    )

    print("\n========== TASK 4 RESULTS ==========")
    print("Golden questions:", len(questions))
    print("Source recall before:", round(before_recall, 3))
    print("Source recall after:", round(after_recall, 3))
    print("Refusal accuracy before:", round(before_refusal, 3))
    print("Refusal accuracy after:", round(after_refusal, 3))
    print("Failure cases:", len(failures))
    print("\nSaved results:")
    print("golden_results.csv")
    print("failure_analysis.csv")
    print("before_after_retrieval.csv")
    print("business_summary.md")


if __name__ == "__main__":
    main()
