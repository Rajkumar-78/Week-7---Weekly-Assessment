"""Compare three grounding prompt styles using a local Ollama model."""
import os, csv, requests
from pathlib import Path
from .task3 import QUESTIONS
from .core import hybrid_search,format_context
from .config import ROOT
from .core import get_chunks

PROMPTS = {
"basic":"Answer the question: {question}\nContext:\n{context}",
"context_only":"Answer ONLY using the context. If absent, say you do not know.\nContext:\n{context}\nQuestion: {question}",
"strict_citations":"Answer ONLY using context. Cite every fact as [Source: filename, Page n]. If unsupported, say 'I don't have information on that'.\nContext:\n{context}\nQuestion: {question}"
}
def call_ollama(prompt):
    response=requests.post(os.getenv("OLLAMA_URL","http://localhost:11434/api/generate"),
        json={"model":os.getenv("OLLAMA_MODEL","llama3.2"),"prompt":prompt,"stream":False},timeout=90)
    response.raise_for_status()
    return response.json().get("response","").strip()

if __name__=="__main__":
    if os.getenv("LLM_PROVIDER","extractive").lower()!="ollama":
        raise SystemExit("Set LLM_PROVIDER=ollama in .env to run the prompt comparison with a local model.")
    chunks=get_chunks(); rows=[]
    for q in QUESTIONS:
        retrieved=hybrid_search(q,chunks,4); context=format_context(retrieved)
        for version,template in PROMPTS.items():
            text=call_ollama(template.format(question=q,context=context))
            unanswerable=("world cup" in q.lower() or "office address" in q.lower() or "ceo" in q.lower())
            hallucinated=int(unanswerable and "don't have" not in text.lower() and "do not know" not in text.lower())
            rows.append({"question":q,"prompt":version,"answer":text,"hallucinated":hallucinated})
    out=ROOT/"results"; out.mkdir(exist_ok=True)
    with (out/"prompt_comparison.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    for version in PROMPTS:
        print(version, "hallucinated:",sum(r["hallucinated"] for r in rows if r["prompt"]==version))
