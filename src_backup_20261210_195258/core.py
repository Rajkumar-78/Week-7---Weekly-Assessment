import hashlib, json, re, time
from pathlib import Path
from collections import defaultdict
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .config import DATA_DIR, INDEX_PATH, STORAGE_DIR, EMBEDDING_MODEL, SCORE_THRESHOLD

def stable_id(source, page, chunk_text):
    raw = f"{source}|{page}|{chunk_text}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]

def load_documents(folder=DATA_DIR):
    rows = []
    for path in sorted(Path(folder).glob("*")):
        if path.suffix.lower() not in {".md", ".txt", ".pdf", ".docx", ".csv"}:
            continue
        text = ""
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            for page_no, page in enumerate(reader.pages, 1):
                rows.append((path.name, page_no, page.extract_text() or "", {}))
            continue
        elif path.suffix.lower() == ".docx":
            from docx import Document
            text = "\n".join(p.text for p in Document(path).paragraphs)
        elif path.suffix.lower() == ".csv":
            import pandas as pd
            df = pd.read_csv(path).fillna("")
            text = "\n".join(" | ".join(f"{k}: {v}" for k,v in row.items()) for row in df.to_dict("records"))
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
        meta = {}
        for key in ("Department", "Year"):
            m = re.search(rf"^{key}:\s*(.+)$", text, re.I | re.M)
            if m: meta[key.lower()] = m.group(1).strip()
        chunks = [x.strip() for x in re.split(r"\n\s*\n", text) if x.strip()]
        for chunk in chunks:
            rows.append((path.name, 1, chunk, meta))
    return rows

def embed_texts(texts):
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMBEDDING_MODEL)
        return model.encode(texts, normalize_embeddings=True).tolist(), "sentence-transformer"
    except Exception:
        vectorizer = TfidfVectorizer()
        matrix = vectorizer.fit_transform(texts).toarray()
        return matrix.tolist(), "tfidf-fallback"

def build_index():
    STORAGE_DIR.mkdir(exist_ok=True)
    old = json.loads(INDEX_PATH.read_text()) if INDEX_PATH.exists() else {}
    docs = load_documents()
    new_chunks = []
    for source, page, text, meta in docs:
        digest = hashlib.sha256(text.encode()).hexdigest()
        new_chunks.append({"id":stable_id(source,page,text),"text":text,"source":source,
                           "page":page,"department":meta.get("department","General"),
                           "year":int(meta.get("year",2025)) if str(meta.get("year",2025)).isdigit() else 2025,
                           "hash":digest})
    old_by_id = {c["id"]:c for c in old.get("chunks",[])}
    unchanged = sum(1 for c in new_chunks if c["id"] in old_by_id and old_by_id[c["id"]]["hash"] == c["hash"])
    texts = [c["text"] for c in new_chunks]
    vectors, backend = embed_texts(texts) if texts else ([], "none")
    for c,v in zip(new_chunks,vectors): c["vector"] = v
    payload = {"chunks":new_chunks,"embedding_backend":backend}
    INDEX_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"files":len(set(c["source"] for c in new_chunks)),"chunks":len(new_chunks),
            "unchanged":unchanged,"reindexed":len(new_chunks)-unchanged,"backend":backend}

def get_chunks():
    if not INDEX_PATH.exists(): build_index()
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))["chunks"]

def cosine(a,b):
    a=np.array(a,dtype=float); b=np.array(b,dtype=float)
    if not len(a) or not len(b): return 0.0
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/denom) if denom else 0.0

def vector_search(question, chunks, k=4):
    qv,_=embed_texts([question])
    ranked=sorted(chunks,key=lambda c:cosine(qv[0],c["vector"]),reverse=True)
    return ranked[:k], [(c,cosine(qv[0],c["vector"])) for c in ranked[:k]]

def tokenize(s): return re.findall(r"\b\w+\b",s.lower())

def bm25_search(question,chunks,k=4):
    if not chunks: return []
    model=BM25Okapi([tokenize(c["text"]) for c in chunks])
    scores=model.get_scores(tokenize(question))
    return [chunks[i] for i in np.argsort(scores)[::-1][:k]]

def rrf(rankings,k=60):
    scores=defaultdict(float); objects={}
    for ranking in rankings:
        for rank,item in enumerate(ranking,1):
            scores[item["id"]]+=1/(k+rank); objects[item["id"]]=item
    return sorted(objects.values(),key=lambda x:scores[x["id"]],reverse=True)

def hybrid_search(question,chunks,k=50,department=None,year=None):
    candidates=chunks
    if department: candidates=[c for c in candidates if c["department"].lower()==department.lower()]
    if year: candidates=[c for c in candidates if c["year"]>=int(year)]
    v,_=vector_search(question,candidates,min(k,len(candidates)))
    b=bm25_search(question,candidates,min(k,len(candidates)))
    return rrf([b,v])[:k]

def rewrite_queries(q):
    return [q, f"What does company policy say about {q}?", f"Find the rule or requirement related to: {q}"]

def fit_context(chunks,budget):
    selected=[]; used=0
    for c in chunks:
        cost=max(1,len(c["text"].split()))
        if used+cost<=budget:
            selected.append(c); used+=cost
    return selected

def format_context(chunks):
    return "\n\n".join(f'[Source: {c["source"]}, Page {c["page"]}]\n{c["text"]}' for c in chunks)

def generate_answer(question,chunks):
    context=format_context(chunks)
    template=("Answer ONLY using the context below. Cite each factual statement as "
              "[Source: filename, Page n]. If the answer is not in the context, say "
              "'I don't have information on that'.\n\nCONTEXT:\n"+context+"\n\nQUESTION:\n"+question)
    import os
    if os.getenv("LLM_PROVIDER","extractive").lower()=="ollama":
        import requests
        from .config import ROOT
        url=os.getenv("OLLAMA_URL","http://localhost:11434/api/generate")
        model=os.getenv("OLLAMA_MODEL","llama3.2")
        response=requests.post(url,json={"model":model,"prompt":template,"stream":False},timeout=90)
        response.raise_for_status()
        return response.json().get("response","").strip()
    qterms=set(tokenize(question))
    ranked=sorted(chunks,key=lambda c:len(qterms & set(tokenize(c["text"]))),reverse=True)
    if not ranked or not any(qterms & set(tokenize(c["text"])) for c in ranked):
        return "I don't have information on that"
    best=ranked[0]
    return f'{best["text"]} [Source: {best["source"]}, Page {best["page"]}]'

def answer(question,k=4,budget=180,threshold=None):
    chunks=get_chunks()
    retrieved,scores=vector_search(question,chunks,k)
    if not scores or max(score for _,score in scores)<(SCORE_THRESHOLD if threshold is None else threshold):
        return {"answer":"I don't have information on that","sources":[],"retrieved":[]}
    context_chunks=fit_context(retrieved,budget)
    result=generate_answer(question,context_chunks)
    return {"answer":result,"sources":[{"source":c["source"],"page":c["page"]} for c in context_chunks],
            "retrieved":context_chunks}

def citations(answer_text):
    return re.findall(r"\[Source:\s*([^,\]]+),\s*Page\s*(\d+)\]",answer_text)

def invalid_citations(answer_text,chunks):
    valid={(c["source"],str(c["page"])) for c in chunks}
    return [x for x in citations(answer_text) if x not in valid]

def rerank(question,candidates,top_n=5):
    try:
        from sentence_transformers import CrossEncoder
        from .config import RERANKER_MODEL
        model=CrossEncoder(RERANKER_MODEL)
        pairs=[[question,c["text"]] for c in candidates]
        scores=model.predict(pairs)
        return [c for _,c in sorted(zip(scores,candidates),key=lambda x:x[0],reverse=True)[:top_n]]
    except Exception:
        return candidates[:top_n]
