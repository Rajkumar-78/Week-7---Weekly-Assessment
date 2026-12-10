"""Optional RAGAS evaluation. Requires an OpenAI-compatible evaluator API key."""
import os, json
from pathlib import Path
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from .task4 import load_golden
from .core import answer
from .config import ROOT

def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY for the RAGAS judge. The core RAG pipeline itself does not need this key.")
    questions=load_golden()
    samples=[]
    for item in questions:
        result=answer(item["question"])
        samples.append({
            "user_input":item["question"],
            "response":result["answer"],
            "retrieved_contexts":[x["text"] for x in result["retrieved"]] or ["No relevant context retrieved."],
            "reference":item["answer"]
        })
    dataset=Dataset.from_list(samples)
    result=evaluate(dataset,metrics=[faithfulness,answer_relevancy,context_precision,context_recall],
                    llm=ChatOpenAI(model="gpt-4o-mini"),embeddings=OpenAIEmbeddings())
    out=ROOT/"results"; out.mkdir(exist_ok=True)
    (out/"ragas_scores.json").write_text(json.dumps(result.to_pandas().mean(numeric_only=True).to_dict(),indent=2))
    print(result)
    print("Saved aggregate scores to results/ragas_scores.json")

if __name__=="__main__": main()
