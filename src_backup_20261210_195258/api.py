from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from .core import answer
from .config import API_KEY
app=FastAPI(title="Company Policy Q&A Assistant")
class AskRequest(BaseModel):
    question:str
    k:int=4
@app.post("/ask")
def ask(body:AskRequest,x_api_key:str=Header(default="")):
    if x_api_key!=API_KEY: raise HTTPException(status_code=401,detail="Invalid or missing API key")
    result=answer(body.question,k=body.k)
    if not result["sources"]: raise HTTPException(status_code=404,detail="No relevant policy information found")
    return {"answer":result["answer"],"sources":result["sources"]}
