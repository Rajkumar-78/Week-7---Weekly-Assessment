import json, time
from .core import get_chunks,tokenize,bm25_search,vector_search,rrf,hybrid_search,rewrite_queries,rerank
def hit(question,ranking):
    expected={"casual leaves":"leave_policy.md","earned leave":"annual_leave_policy.md","sick leaves":"sick_leave_policy.md",
              "work from home":"work_from_home_policy.md","expense claims":"expense_policy.md","security incident":"security_policy.md"}
    target=next((v for k,v in expected.items() if k in question.lower()),None)
    return int(target is not None and any(c["source"]==target for c in ranking[:3]))
if __name__=="__main__":
    chunks=get_chunks()
    questions=["casual leaves policy","earned leave carry forward","sick leaves per year","work from home days","expense claims deadline","security incident reporting",
               "annual earned leave allowance","remote working weekly allowance","medical proof for absence","claim submission time limit","multi factor login requirement","declare personal conflict"]
    totals={"BM25":0,"Vector":0,"Hybrid":0,"Hybrid+rerank":0}
    for q in questions:
        b=bm25_search(q,chunks,3); v,_=vector_search(q,chunks,3); h=hybrid_search(q,chunks,50)
        rr=rerank(q,h,5)
        for name,rank in [("BM25",b),("Vector",v),("Hybrid",h),("Hybrid+rerank",rr)]:
            totals[name]+=hit(q,rank)
    print("Hit@3 / 12 (reranker top-5 shown):")
    for name,value in totals.items(): print(name,round(value/len(questions),2))
    q="How many casual leaves per year?"
    merged=[]
    start=time.perf_counter()
    for variant in rewrite_queries(q): merged.append(hybrid_search(variant,chunks,50))
    rewritten=rrf(merged)[:3]
    print("Query rewriting hit@3:",hit(q,rewritten),"latency_ms:",round((time.perf_counter()-start)*1000,2))
    print("Metadata filter HR year>=2025:",[c["source"] for c in hybrid_search("leave entitlement",chunks,20,department="HR",year=2025)])
