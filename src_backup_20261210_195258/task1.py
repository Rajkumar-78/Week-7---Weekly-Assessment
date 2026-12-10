from .core import build_index,answer,fit_context,get_chunks
if __name__=="__main__":
    print("INDEX:",build_index())
    for k in (2,5,10):
        result=answer("How many casual leaves per year?",k=k)
        print(f"k={k}: {result['answer']}")
    for q in ["How many casual leaves per year?","Who won the world cup?"]:
        print("Q:",q,"->",answer(q)["answer"])
    print("Context budget test:",len(fit_context(get_chunks(),40)),"chunks within 40-word budget")
