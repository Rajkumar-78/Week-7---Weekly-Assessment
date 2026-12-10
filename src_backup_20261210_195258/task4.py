import json, csv
from pathlib import Path
from .core import answer
from .config import ROOT
def load_golden():
    return [json.loads(x) for x in (ROOT/"data"/"golden.jsonl").read_text().splitlines() if x.strip()]
if __name__=="__main__":
    rows=[]
    for item in load_golden():
        result=answer(item["question"])
        rows.append({"question":item["question"],"expected":item["answer"],"actual":result["answer"],
                     "source":item["source"],"retrieved_sources":";".join(x["source"] for x in result["sources"])})
    out=ROOT/"results"; out.mkdir(exist_ok=True)
    with (out/"golden_results.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    print("Evaluated",len(rows),"golden questions. Results saved to results/golden_results.csv")
    print("For RAGAS, configure an evaluator LLM and embeddings, then run the optional evaluation described in README.")
