
# Business Summary – Policy Q&A Assistant

The assistant was assessed using 15 golden questions:
8 simple questions, 4 multi-document questions and 3 unanswerable questions.

The baseline uses vector retrieval. The improved pipeline combines BM25 keyword
search and vector search using Reciprocal Rank Fusion. It also applies current-year
metadata filtering and a relevance fallback to reduce unsupported answers.

Expected source recall changed from 1.00 to 0.81.
Unanswerable refusal accuracy changed from 0.00 to 1.00.

The results are saved in golden_results.csv and before_after_retrieval.csv.
The three weakest cases, when present, are listed in failure_analysis.csv.

These are retrieval and refusal measurements, not RAGAS scores. RAGAS must be
run separately to measure faithfulness, answer relevancy, context precision
and context recall. The business objective is to help employees find policy
information faster, verify answers through citations and avoid unsupported
answers when the required information is unavailable.
