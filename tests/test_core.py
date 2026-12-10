from src.core import stable_id,fit_context,citations,invalid_citations,rrf
def test_stable_id():
    assert stable_id("a.pdf",1,"hello")==stable_id("a.pdf",1,"hello")
def test_context_budget():
    chunks=[{"text":"one two three"},{"text":"four five six"}]
    assert len(fit_context(chunks,3))==1
def test_citations():
    text="A fact [Source: leave.pdf, Page 1]"
    assert citations(text)==[("leave.pdf","1")]
def test_invalid_citation():
    assert invalid_citations("Fact [Source: fake.pdf, Page 9]",[])==[("fake.pdf","9")]
def test_rrf():
    a={"id":"a","text":"A"}; b={"id":"b","text":"B"}
    assert rrf([[a,b],[a]])[0]["id"]=="a"
