import csv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_ollama import ChatOllama, OllamaEmbeddings

from .task4 import load_golden
from .core import (
    get_chunks,
    answer,
    vector_search,
    generate_answer
)
from .config import ROOT


def main():

    print("Connecting to local Ollama...")

    llm = LangchainLLMWrapper(
        ChatOllama(
            model="llama3.2",
            temperature=0
        )
    )

    embeddings = LangchainEmbeddingsWrapper(
        OllamaEmbeddings(
            model="nomic-embed-text"
        )
    )

    chunks = get_chunks()
    golden = load_golden()

    before_data = []
    after_data = []

    for item in golden:

        question = item["question"]

        # Baseline: vector retrieval
        before_chunks, _ = vector_search(
            question, chunks, 4
        )

        before_answer = (
            generate_answer(question, before_chunks)
            if before_chunks
            else "I don't have information on that"
        )

        # Improved pipeline
        improved = answer(question, k=4)

        before_data.append({
            "user_input": question,
            "response": before_answer,
            "retrieved_contexts": [
                c["text"] for c in before_chunks
            ] or ["No relevant context retrieved."],
            "reference": item["answer"]
        })

        after_data.append({
            "user_input": question,
            "response": improved["answer"],
            "retrieved_contexts": [
                c["text"] for c in improved["retrieved"]
            ] or ["No relevant context retrieved."],
            "reference": item["answer"]
        })

    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    ]

    output = ROOT / "results"
    output.mkdir(exist_ok=True)

    results = {}

    for name, samples in [
        ("before_vector", before_data),
        ("after_hybrid", after_data)
    ]:

        print("\nRunning RAGAS:", name)

        dataset = Dataset.from_list(samples)

        evaluation = evaluate(
            dataset,
            metrics=metrics,
            llm=llm,
            embeddings=embeddings
        )

        frame = evaluation.to_pandas()

        frame.to_csv(
            output / f"ragas_{name}_details.csv",
            index=False
        )

        results[name] = {}

        for metric in [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall"
        ]:
            if metric in frame.columns:
                values = frame[metric].dropna()
                results[name][metric] = (
                    round(float(values.mean()), 4)
                    if len(values) else None
                )

    with (output / "ragas_before_after.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Metric",
            "Before",
            "After"
        ])

        for metric in [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall"
        ]:
            writer.writerow([
                metric,
                results["before_vector"].get(metric),
                results["after_hybrid"].get(metric)
            ])

    print("\n========== RAGAS BEFORE / AFTER ==========")

    for metric in [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall"
    ]:
        print(
            metric,
            "| Before:",
            results["before_vector"].get(metric),
            "| After:",
            results["after_hybrid"].get(metric)
        )

    print("\nSaved results/ragas_before_after.csv")


if __name__ == "__main__":
    main()
