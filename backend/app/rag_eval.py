from __future__ import annotations

import json
import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import KNOWLEDGE_CORPUS_DIR, RAG_RESULTS_DIR
from .rag_service import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    LocalEmbeddingBackend,
    LocalRagVectorStore,
    load_curated_corpus_manifest,
)

EVAL_QUERIES_PATH = KNOWLEDGE_CORPUS_DIR / "eval_queries.json"
EVAL_JSON_PATH = RAG_RESULTS_DIR / "stage6_retrieval_eval.json"
EVAL_REPORT_PATH = RAG_RESULTS_DIR / "stage6_retrieval_report.md"


def load_eval_queries() -> List[Dict[str, Any]]:
    if not EVAL_QUERIES_PATH.exists():
        raise FileNotFoundError(f"Evaluation query dataset not found at {EVAL_QUERIES_PATH}")
    return json.loads(EVAL_QUERIES_PATH.read_text(encoding="utf-8"))


def _is_chunk_relevant(chunk: Dict[str, Any], expected_sources: List[str], relevance_terms: List[str]) -> bool:
    source_id = chunk.get("sourceId") or (chunk.get("source") or {}).get("sourceId")
    if source_id not in expected_sources:
        return False
    if not relevance_terms:
        return True
    text_lower = str(chunk.get("text", "")).lower()
    section_lower = str(
        chunk.get("sectionTitle") or (chunk.get("metadata") or {}).get("sectionTitle") or ""
    ).lower()
    combined = f"{section_lower} {text_lower}"
    return any(term.lower() in combined for term in relevance_terms)


def _dcg_at_k(relevances: List[int], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            total += 1.0 / math.log2(idx + 1)
    return total


def _compute_query_metrics(
    retrieved_results: List[Dict[str, Any]],
    total_relevant_in_corpus: int,
    expected_sources: List[str],
    relevance_terms: List[str],
    ks: List[int] = [1, 3, 5],
) -> Dict[str, Any]:
    rels = [
        1 if _is_chunk_relevant(item, expected_sources, relevance_terms) else 0
        for item in retrieved_results
    ]
    first_rel_rank: Optional[int] = None
    for idx, rel in enumerate(rels, start=1):
        if rel == 1:
            first_rel_rank = idx
            break
    mrr = (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0

    per_k: Dict[str, Dict[str, float]] = {}
    for k in ks:
        top_rels = rels[:k]
        hits = sum(top_rels)
        precision = hits / float(k)
        recall = (hits / float(total_relevant_in_corpus)) if total_relevant_in_corpus > 0 else 0.0
        hit_rate = 1.0 if hits > 0 else 0.0
        dcg = _dcg_at_k(rels, k)
        ideal_count = min(k, total_relevant_in_corpus)
        idcg = _dcg_at_k([1] * ideal_count, k) if ideal_count > 0 else 0.0
        ndcg = (dcg / idcg) if idcg > 0 else 0.0
        per_k[f"@{k}"] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "hitRate": round(hit_rate, 4),
            "ndcg": round(ndcg, 4),
        }

    return {
        "mrr": round(mrr, 4),
        "firstRelevantRank": first_rel_rank,
        "metricsByK": per_k,
        "retrievedChunkSummary": [
            {
                "rank": item["rank"],
                "chunkId": item["chunkId"],
                "sourceId": item["source"]["sourceId"],
                "sectionTitle": item["metadata"]["sectionTitle"],
                "relevanceScore": item["relevanceScore"],
                "relevant": bool(rels[idx]),
            }
            for idx, item in enumerate(retrieved_results[:5])
        ],
    }


def _aggregate_metrics(query_records: List[Dict[str, Any]], ks: List[int] = [1, 3, 5]) -> Dict[str, Any]:
    n = max(1, len(query_records))
    summary: Dict[str, Any] = {
        "numQueries": len(query_records),
        "mrr": round(sum(r["mrr"] for r in query_records) / n, 4),
    }
    for k in ks:
        key = f"@{k}"
        summary[f"precision{key}"] = round(sum(r["metricsByK"][key]["precision"] for r in query_records) / n, 4)
        summary[f"recall{key}"] = round(sum(r["metricsByK"][key]["recall"] for r in query_records) / n, 4)
        summary[f"hitRate{key}"] = round(sum(r["metricsByK"][key]["hitRate"] for r in query_records) / n, 4)
        summary[f"ndcg{key}"] = round(sum(r["metricsByK"][key]["ndcg"] for r in query_records) / n, 4)
    return summary


def build_curated_eval_store(
    index_dir: Optional[Path] = None,
    embedding_backend: Optional[LocalEmbeddingBackend] = None,
) -> LocalRagVectorStore:
    manifest = load_curated_corpus_manifest()
    if not manifest:
        raise FileNotFoundError(f"Curated corpus manifest missing in {KNOWLEDGE_CORPUS_DIR}")
    store = LocalRagVectorStore(index_dir=index_dir, embedding_backend=embedding_backend)
    for entry in manifest:
        fpath = KNOWLEDGE_CORPUS_DIR / entry["filename"]
        raw = fpath.read_bytes()
        source_meta = {
            "sourceId": entry["slug"],
            "title": entry["title"],
            "organizationOrAuthor": entry["organizationOrAuthor"],
            "url": entry["url"],
            "publicationType": entry["publicationType"],
            "topics": entry["topics"],
            "licenseInfo": entry["licenseInfo"],
            "reliabilityTier": entry["reliabilityTier"],
            "retrievalDate": entry["retrievalDate"],
            "version": "1.0",
        }
        store.ingest_source_bytes(
            source_meta=source_meta,
            raw_bytes=raw,
            filename=entry["filename"],
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
            reject_duplicate_hash=False,
        )
    return store


def run_retrieval_evaluation(
    store: Optional[LocalRagVectorStore] = None,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate keyword (TF-IDF), semantic vector (FAISS), and hybrid (RRF) retrieval
    on the curated MedlinePlus evaluation dataset.
    """
    temp_ctx = None
    try:
        if store is None:
            temp_ctx = tempfile.TemporaryDirectory(prefix="nirnay_rag_eval_")
            store = build_curated_eval_store(index_dir=Path(temp_ctx.name))

        queries = load_eval_queries()
        all_chunks = list(store._chunks_by_id.values())  # noqa: SLF001
        methods = ["keyword", "vector", "hybrid"]
        ks = [1, 3, 5]

        method_summaries: Dict[str, Any] = {}
        per_query_details: List[Dict[str, Any]] = []

        for q in queries:
            expected_sources = q["expectedSourceIds"]
            rel_terms = q.get("relevanceTerms", [])
            relevant_chunks = [
                ch for ch in all_chunks if _is_chunk_relevant(ch, expected_sources, rel_terms)
            ]
            per_query_entry: Dict[str, Any] = {
                "queryId": q["queryId"],
                "query": q["query"],
                "category": q.get("category", "general"),
                "expectedSourceIds": expected_sources,
                "totalRelevantChunksInCorpus": len(relevant_chunks),
                "methods": {},
            }
            for method in methods:
                ret = store.retrieve(query=q["query"], top_k=10, mode=method)
                qm = _compute_query_metrics(
                    ret["results"],
                    total_relevant_in_corpus=len(relevant_chunks),
                    expected_sources=expected_sources,
                    relevance_terms=rel_terms,
                    ks=ks,
                )
                per_query_entry["methods"][method] = qm
            per_query_details.append(per_query_entry)

        for method in methods:
            records = [entry["methods"][method] for entry in per_query_details]
            method_summaries[method] = _aggregate_metrics(records, ks=ks)

        payload = {
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "embeddingModel": store.embedder.model_name,
            "chunkConfig": {
                "chunkSize": DEFAULT_CHUNK_SIZE,
                "chunkOverlap": DEFAULT_CHUNK_OVERLAP,
            },
            "corpusStats": {
                "totalSources": len(store._source_to_ids),  # noqa: SLF001
                "totalChunks": len(store._chunks_by_id),  # noqa: SLF001
                "numEvalQueries": len(queries),
            },
            "metricDefinitions": {
                "relevanceCriterion": "Chunk belongs to expected authoritative MedlinePlus document AND matches focused passage terms.",
                "precisionAtK": "Fraction of top-K retrieved chunks that are relevant.",
                "recallAtK": "Fraction of all relevant corpus chunks recovered in top-K.",
                "hitRateAtK": "Fraction of queries with at least one relevant chunk in top-K.",
                "mrr": "Mean reciprocal rank of the first relevant chunk (rank 1..10).",
                "ndcgAtK": "Normalized discounted cumulative gain at cutoff K using binary relevance.",
            },
            "comparison": method_summaries,
            "perQueryResults": per_query_details,
        }

        if save_artifacts:
            RAG_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            EVAL_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            EVAL_REPORT_PATH.write_text(render_eval_markdown(payload), encoding="utf-8")

        return payload
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def render_eval_markdown(payload: Dict[str, Any]) -> str:
    comp = payload["comparison"]
    stats = payload["corpusStats"]
    lines = [
        "# Stage 6 Retrieval Evaluation Report",
        "",
        f"- **Generated:** {payload['generatedAt']}",
        f"- **Embedding Model:** `{payload['embeddingModel']}`",
        f"- **Indexed Corpus:** {stats['totalSources']} curated public-domain MedlinePlus sources, {stats['totalChunks']} chunks",
        f"- **Evaluation Queries:** {stats['numEvalQueries']}",
        f"- **Chunk Configuration:** size={payload['chunkConfig']['chunkSize']} chars, overlap={payload['chunkConfig']['chunkOverlap']} chars",
        "",
        "## Method Comparison",
        "",
        "| Method | MRR | Precision@1 | Precision@3 | Precision@5 | Recall@3 | Recall@5 | Hit Rate@1 | Hit Rate@3 | Hit Rate@5 | nDCG@5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {
        "keyword": "Keyword Baseline (TF-IDF)",
        "vector": f"Semantic FAISS ({payload['embeddingModel']})",
        "hybrid": "Hybrid (RRF: FAISS + TF-IDF)",
    }
    for key in ["keyword", "vector", "hybrid"]:
        m = comp[key]
        lines.append(
            f"| {labels[key]} | {m['mrr']:.4f} | {m['precision@1']:.4f} | {m['precision@3']:.4f} | "
            f"{m['precision@5']:.4f} | {m['recall@3']:.4f} | {m['recall@5']:.4f} | "
            f"{m['hitRate@1']:.4f} | {m['hitRate@3']:.4f} | {m['hitRate@5']:.4f} | {m['ndcg@5']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Relevance Definition",
            "",
            payload["metricDefinitions"]["relevanceCriterion"],
            "",
            "## Per-Query Breakdown (MRR & Hit@1)",
            "",
            "| Query ID | Category | Relevant Chunks | Keyword MRR | Vector MRR | Hybrid MRR |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for pq in payload["perQueryResults"]:
        lines.append(
            f"| `{pq['queryId']}` | {pq['category']} | {pq['totalRelevantChunksInCorpus']} | "
            f"{pq['methods']['keyword']['mrr']:.4f} | {pq['methods']['vector']['mrr']:.4f} | {pq['methods']['hybrid']['mrr']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    result = run_retrieval_evaluation(save_artifacts=True)
    print(json.dumps(result["comparison"], indent=2))
