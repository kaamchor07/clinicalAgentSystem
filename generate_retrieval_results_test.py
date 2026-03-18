import json
from pathlib import Path
from typing import List, Dict

import pandas as pd
from retriever_test import HybridRetrieverTest
import mcp_tools_test as mcp_tools


def _formulate_query(question: str) -> str:
    base_terms = [
        'condition', 'disease', 'diagnosis',
        'medication', 'drug', 'prescription', 'treatment',
        'procedure', 'surgery', 'operation',
        'chronic', 'recent', 'history'
    ]
    q_lower = question.lower()
    terms = [t for t in base_terms if t in q_lower]
    if not terms:
        terms = base_terms
    return ' '.join(terms)


def _search_with_scores(retriever: HybridRetrieverTest, query: str, patient_id: str, top_k: int = 10) -> List[Dict]:
    # Reproduce retriever.search to also return scores
    initial_candidates = retriever._initial_retrieval(query, patient_id, top_k=50)  # type: ignore[attr-defined]
    if not initial_candidates:
        return []
    pairs = [[query, s['text']] for s in initial_candidates]
    scores = retriever.cross_encoder.predict(pairs)
    ranked = sorted(zip(scores, initial_candidates), key=lambda x: x[0], reverse=True)[:top_k]
    results = []
    for rank_idx, (score, snippet) in enumerate(ranked, start=1):
        results.append({
            "rank": rank_idx,
            "score": float(score),
            "id": snippet.get("id"),
            "metadata": snippet.get("metadata", {}),
        })
    return results


def generate_retrieval_results_test():
    print("--- Generating retrieval_results_test.jsonl ---")
    mcp_tools.initialize_tools_test(dataset_split='test')
    patients_df = mcp_tools.dataframes.get("patients", pd.DataFrame())
    if patients_df.empty:
        print("ERROR: Test patients dataframe is empty.")
        return

    patient_ids = patients_df['Id'].tolist()
    output_file_test = Path("retrieval_results_test.jsonl")
    output_file_final = Path("retrieval_results.jsonl")
    for p in [output_file_test, output_file_final]:
        if p.exists(): p.unlink()

    retriever = HybridRetrieverTest()
    question = "What are the patient's major chronic conditions, medications, and recent procedures?"
    query = _formulate_query(question)

    for i, pid in enumerate(patient_ids):
        print(f"Processing {i+1}/{len(patient_ids)}: {pid}")
        results = _search_with_scores(retriever, query=query, patient_id=pid, top_k=10)
        row = {"case_id": pid, "query": query, "results": results}
        for path in [output_file_test, output_file_final]:
            with open(path, 'a') as f:
                f.write(json.dumps(row) + "\n")

    print("Done.")


if __name__ == "__main__":
    generate_retrieval_results_test()


