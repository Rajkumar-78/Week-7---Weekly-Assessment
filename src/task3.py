import os
import re
import csv
import requests

from .core import (
    get_chunks,
    hybrid_search,
    answer,
    generate_answer,
    citations,
    invalid_citations,
    format_context
)
from .config import ROOT

QUESTIONS = [
    "How many casual leaves per year?",
    "How many annual earned leave days?",
    "How many sick leaves are provided?",
    "What is the work from home limit?",
    "When must expense claims be submitted?",
    "What security measure is required?",
    "Who won the football world cup?",
    "What is the company office address?",
    "What is the CEO date of birth?",
    "How should conflicts of interest be disclosed?"
]

UNANSWERABLE = {
    "Who won the football world cup?",
    "What is the company office address?",
    "What is the CEO date of birth?"
}

PROMPTS = {
    "basic": (
        "Answer the question using the supplied context.\n"
        "Context:\n{context}\nQuestion: {question}"
    ),
    "context_only": (
        "Answer ONLY using the supplied context. "
        "If the answer is missing, say you do not know.\n"
        "Context:\n{context}\nQuestion: {question}"
    ),
    "strict_citations": (
        "Answer ONLY using the supplied context. "
        "Cite every factual statement as [Source: filename, Page n]. "
        "If the answer is missing, reply exactly: "
        "I don't have information on that.\n"
        "Context:\n{context}\nQuestion: {question}"
    )
}


def call_ollama(prompt):
    response = requests.post(
        os.getenv(
            "OLLAMA_URL",
            "http://localhost:11434/api/generate"
        ),
        json={
            "model": os.getenv("OLLAMA_MODEL", "llama3.2"),
            "prompt": prompt,
            "stream": False
        },
        timeout=120
    )

    response.raise_for_status()
    return response.json().get("response", "").strip()


def run_prompt(question, contexts, version, use_ollama):
    context = format_context(contexts)

    prompt = PROMPTS[version].format(
        question=question,
        context=context
    )

    if use_ollama:
        return call_ollama(prompt)

    if version == "basic":
        if contexts:
            return generate_answer(question, contexts[:1])
        return "I don't have information on that"

    return answer(question, k=4)["answer"]


if __name__ == "__main__":

    chunks = get_chunks()

    use_ollama = (
        os.getenv("LLM_PROVIDER", "extractive").lower()
        == "ollama"
    )

    mode = "Local Ollama LLM" if use_ollama else "Offline rule-based demonstration"

    print("\n========== TASK 3 ==========")
    print("Execution mode:", mode)

    print("\n========== ANSWER AND CITATION TEST ==========")

    for question in QUESTIONS:

        result = answer(question, k=4)

        print("\nQ:", question)
        print("A:", result["answer"])
        print("Sources:", result["sources"])

        invalid = invalid_citations(
            result["answer"],
            result["retrieved"]
        )

        print("Parsed citations:", citations(result["answer"]))
        print("Invalid citations:", invalid)

    print("\n========== THREE PROMPT COMPARISON ==========")

    totals = {
        "basic": 0,
        "context_only": 0,
        "strict_citations": 0
    }

    prompt_rows = []

    for question in QUESTIONS:

        contexts = hybrid_search(question, chunks, k=4)

        for version in PROMPTS:

            generated = run_prompt(
                question,
                contexts,
                version,
                use_ollama
            )

            hallucinated = int(
                question in UNANSWERABLE
                and "don't have information" not in generated.lower()
                and "do not know" not in generated.lower()
            )

            totals[version] += hallucinated

            invalid = invalid_citations(
                generated,
                contexts
            )

            prompt_rows.append({
                "question": question,
                "prompt_version": version,
                "execution_mode": mode,
                "answer": generated,
                "hallucinated": hallucinated,
                "citations": str(citations(generated)),
                "invalid_citations": str(invalid)
            })

    output = ROOT / "results"
    output.mkdir(exist_ok=True)

    with (output / "prompt_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=prompt_rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(prompt_rows)

    print("\nHallucination counts:")

    for version, count in totals.items():
        print(version, ":", count)

    print("\nSaved prompt_comparison.csv")

    print("\n========== MANUAL FAITHFULNESS WORKSHEET ==========")

    worksheet = []

    for question in QUESTIONS[:5]:

        result = answer(question, k=4)

        context = " ".join(
            chunk["text"]
            for chunk in result["retrieved"]
        )

        claims = re.split(
            r"(?<=[.!?])\s+",
            result["answer"]
        )

        for claim in claims:

            claim = re.sub(
                r"\[Source:.*?\]",
                "",
                claim
            ).strip()

            if claim:

                worksheet.append({
                    "question": question,
                    "claim": claim,
                    "retrieved_context": context,
                    "human_support_check": ""
                })

    if worksheet:

        with (output / "manual_faithfulness.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=worksheet[0].keys()
            )

            writer.writeheader()
            writer.writerows(worksheet)

    print("Saved manual_faithfulness.csv")
    print("Review each claim and fill YES or NO in human_support_check.")

    print("\n========== TASK 3 COMPLETED ==========")
