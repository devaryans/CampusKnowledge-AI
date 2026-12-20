from app.retrieval import HybridRetriever

def retrieval_hit_rate(retriever: HybridRetriever, cases: list[dict], k: int = 5) -> dict:
    """Hit rate against manually labelled relevant source filenames."""
    if not cases:
        return {"hit_rate": 0.0, "evaluated": 0, "hits": 0}
    hits = 0
    for case in cases:
        results = retriever.search(case["question"], top_k=k, use_reranker=False)
        found = {r["metadata"].get("source") for r in results}
        if found.intersection(set(case.get("relevant_sources", []))):
            hits += 1
    return {"hit_rate": hits / len(cases), "evaluated": len(cases), "hits": hits}
