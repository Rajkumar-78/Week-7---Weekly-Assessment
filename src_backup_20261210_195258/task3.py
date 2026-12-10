from .core import get_chunks,hybrid_search,generate_answer,invalid_citations,format_context
QUESTIONS=["How many casual leaves per year?","How many annual leave days?","How many sick leaves?","What is the WFH limit?","When are expenses due?","What is the security requirement?","Who won the world cup?","What is the office address?","What is the CEO birthday?","How should conflicts be disclosed?"]
if __name__=="__main__":
    chunks=get_chunks()
    for q in QUESTIONS:
        retrieved=hybrid_search(q,chunks,4)
        a=generate_answer(q,retrieved)
        bad=invalid_citations(a,retrieved)
        print(f"Q: {q}\nA: {a}\nInvalid citations: {bad}\n")
    print("Manual faithfulness worksheet: split each of 5 answers into claims and mark each claim supported / unsupported by its cited source.")
    print("Prompt comparison: run these same 10 questions with basic, context-only, and context-only+citation+abstention prompts; record hallucinations in results/prompt_comparison.csv.")
