from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.rag_eval import run_retrieval_evaluation
from app.rag_service import (
    LocalRagVectorStore,
    extract_segments_from_bytes,
    get_rag_store,
)


def _make_sample_pdf_bytes(pages: List[str]) -> bytes:
    doc = pymupdf.open()
    for page_text in pages:
        page = doc.new_page()
        page.insert_text((50, 72), page_text)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_extract_segments_supports_pdf_txt_html_and_rejects_invalid(tmp_path: Path):
    # 1. Text / Markdown extraction
    txt_bytes = (
        "# Hemoglobin Reference\n"
        "Hemoglobin carries oxygen in red blood cells throughout the human body. "
        "Low hemoglobin levels may accompany microcytic or normocytic anemia.\n"
    ).encode("utf-8")
    segments, fmt = extract_segments_from_bytes(txt_bytes, "hgb.md")
    assert fmt == "text"
    assert segments[0]["sectionTitle"] == "Hemoglobin Reference"
    assert "oxygen" in segments[0]["text"]

    # 2. HTML extraction strips scripts and navigation boilerplate
    html_bytes = b"""
    <html><body>
      <nav><a href="/">Navigation Menu</a></nav>
      <script>console.log('ignored');</script>
      <article>
        <h2>Platelet Function</h2>
        <p>To use the sharing features on this page, please enable JavaScript.</p>
        <p>Platelets are tiny cell fragments in your blood that help form clots to stop bleeding.</p>
      </article>
    </body></html>
    """
    html_segs, html_fmt = extract_segments_from_bytes(html_bytes, "platelets.html")
    assert html_fmt == "html"
    assert len(html_segs) == 1
    assert html_segs[0]["sectionTitle"] == "Platelet Function"
    assert "enable JavaScript" not in html_segs[0]["text"]
    assert "clots" in html_segs[0]["text"]

    # 3. Multi-page PDF preserves pageNumber
    pdf_bytes = _make_sample_pdf_bytes(
        [
            "Hemoglobin Overview\nHemoglobin is an iron-containing protein in red blood cells.",
            "White Blood Count\nWhite blood cells defend the body against bacteria and viruses.",
        ]
    )
    pdf_segs, pdf_fmt = extract_segments_from_bytes(pdf_bytes, "hematology.pdf")
    assert pdf_fmt == "pdf"
    assert {s["pageNumber"] for s in pdf_segs} == {1, 2}

    # 4. Empty or unsupported format rejected cleanly
    with pytest.raises(ValueError):
        extract_segments_from_bytes(b"", "empty.txt")
    with pytest.raises(ValueError):
        extract_segments_from_bytes(b"binarydata", "unknown.bin")


def test_faiss_persistence_duplicate_detection_rebuild_and_delete(tmp_path: Path):
    index_dir = tmp_path / "rag_idx"
    store = LocalRagVectorStore(index_dir=index_dir)

    # Empty index returns graceful empty response & validates short queries
    empty_res = store.retrieve("hemoglobin anemia", top_k=5)
    assert empty_res["indexEmpty"] is True
    assert empty_res["results"] == []

    with pytest.raises(ValueError):
        store.retrieve("a", top_k=5)

    # Ingest curated PDF
    pdf_bytes = _make_sample_pdf_bytes(
        [
            "Hemoglobin Clinical Reference\n"
            "Hemoglobin carries oxygen from the lungs to tissues. Low hemoglobin can be caused by iron deficiency anemia or blood loss.",
            "Platelet Reference\n"
            "Platelets are tiny blood cell fragments that clump together to form clots and prevent excessive bleeding.",
        ]
    )
    meta_a = {
        "sourceId": "src_pdf_1",
        "title": "Hematology Reference PDF",
        "organizationOrAuthor": "Academic Corpus",
        "url": "https://medlineplus.gov/lab-tests/hemoglobin-test/",
        "publicationType": "reference_manual",
        "topics": ["Hemoglobin", "Platelets"],
        "licenseInfo": "Public Domain",
        "version": "1.0",
    }
    ing = store.ingest_source_bytes(meta_a, pdf_bytes, "hematology.pdf", chunk_size=260, chunk_overlap=40)
    assert ing["status"] == "indexed"
    assert ing["chunkCount"] >= 2
    assert store.check_integrity()["ok"] is True

    # Duplicate content rejection across a different sourceId
    meta_dup = {**meta_a, "sourceId": "src_pdf_dup", "title": "Duplicate Upload"}
    with pytest.raises(ValueError, match="Duplicate knowledge content"):
        store.ingest_source_bytes(meta_dup, pdf_bytes, "dup.pdf", reject_duplicate_hash=True)

    # Ingest a second distinct source
    txt_b = (
        "# Mean Corpuscular Volume\n"
        "MCV measures the average size of red blood cells. Microcytic cells are smaller than normal, "
        "often linked to iron deficiency or thalassemia, while macrocytic cells suggest vitamin B12 deficiency."
    ).encode("utf-8")
    meta_b = {
        "sourceId": "src_mcv_2",
        "title": "MCV Laboratory Guide",
        "organizationOrAuthor": "MedlinePlus",
        "url": "https://medlineplus.gov/lab-tests/mcv-mean-corpuscular-volume/",
        "publicationType": "reference_manual",
        "topics": ["MCV", "Anemia"],
    }
    store.ingest_source_bytes(meta_b, txt_b, "mcv.txt")

    # Persistence across restart (brand-new store loading from disk)
    reloaded = LocalRagVectorStore(index_dir=index_dir, embedding_backend=store.embedder)
    assert reloaded.get_status()["totalSources"] == 2
    assert reloaded.check_integrity()["ok"] is True

    # Ranked semantic & hybrid retrieval
    vec_res = reloaded.retrieve("microcytic smaller red blood cells iron deficiency", top_k=3, mode="vector")
    assert len(vec_res["results"]) >= 1
    assert vec_res["results"][0]["source"]["sourceId"] == "src_mcv_2"
    assert vec_res["scoreType"] == "cosine_similarity"
    assert "not clinical accuracy" in vec_res["scoreExplanation"].lower()

    hyb_res = reloaded.retrieve("clots stop bleeding platelets", top_k=2, mode="hybrid")
    assert hyb_res["results"][0]["source"]["sourceId"] == "src_pdf_1"
    assert hyb_res["results"][0]["scoreBreakdown"]["vectorCosine"] is not None

    # Rebuild after removing FAISS file on disk recovers cleanly from metadata chunks
    (index_dir / "faiss.index").unlink()
    rehydrated = LocalRagVectorStore(index_dir=index_dir, embedding_backend=store.embedder)
    assert rehydrated.check_integrity()["ok"] is True
    assert rehydrated.get_status()["totalSources"] == 2

    # Source deletion cleans up chunks & vectors cleanly
    del_res = rehydrated.remove_source("src_mcv_2")
    assert del_res["removedChunks"] >= 1
    assert rehydrated.get_source_chunks("src_mcv_2") == []
    assert rehydrated.check_integrity()["ok"] is True
    after_del = rehydrated.retrieve("mean corpuscular volume thalassemia", top_k=5, mode="vector")
    assert all(r["source"]["sourceId"] != "src_mcv_2" for r in after_del["results"])


def test_rag_fastapi_endpoints_roundtrip(tmp_path: Path, monkeypatch):
    # Isolate FastAPI global RAG store directory to pytest tmp_path
    import app.rag_service as rag_mod

    isolated_store = LocalRagVectorStore(index_dir=tmp_path / "api_rag_index")
    monkeypatch.setattr(rag_mod, "_DEFAULT_STORE", isolated_store)
    monkeypatch.setattr("app.main.get_rag_store", lambda: isolated_store)

    client = TestClient(app)
    st = client.get("/rag/status")
    assert st.status_code == 200
    assert st.json()["status"] == "empty"

    # Ingest via multipart /rag/ingest
    meta = {
        "sourceId": "api_src_wbc",
        "title": "White Blood Cell Guide",
        "organizationOrAuthor": "MedlinePlus",
        "url": "https://medlineplus.gov/lab-tests/white-blood-count-wbc/",
        "topics": ["WBC"],
    }
    resp = client.post(
        "/rag/ingest",
        files={"file": ("wbc.txt", b"White blood cells help fight infection and inflammation. High WBC counts are termed leukocytosis.", "text/plain")},
        data={"source_meta": json.dumps(meta)},
    )
    assert resp.status_code == 200
    assert resp.json()["chunkCount"] >= 1

    chunks_resp = client.get("/rag/chunks/api_src_wbc")
    assert chunks_resp.status_code == 200
    assert chunks_resp.json()["chunkCount"] >= 1

    ret_resp = client.post("/rag/retrieve", json={"query": "leukocytosis infection fighting blood cells", "top_k": 3, "mode": "vector"})
    assert ret_resp.status_code == 200
    assert ret_resp.json()["results"][0]["source"]["sourceId"] == "api_src_wbc"

    # top_k out of bounds validation
    bad_topk = client.post("/rag/retrieve", json={"query": "white blood cells", "top_k": 99})
    assert bad_topk.status_code == 422

    # Delete
    del_resp = client.delete("/rag/sources/api_src_wbc")
    assert del_resp.status_code == 200
    assert del_resp.json()["totalRemainingChunks"] == 0


def test_curated_retrieval_evaluation_metrics():
    eval_res = run_retrieval_evaluation(save_artifacts=False)
    comp = eval_res["comparison"]
    assert set(comp.keys()) == {"keyword", "vector", "hybrid"}
    for mode in ("keyword", "vector", "hybrid"):
        assert 0.0 <= comp[mode]["mrr"] <= 1.0
        assert 0.0 <= comp[mode]["precision@1"] <= 1.0
        assert 0.0 <= comp[mode]["recall@5"] <= 1.0
        assert 0.0 <= comp[mode]["hitRate@3"] <= 1.0
        assert 0.0 <= comp[mode]["ndcg@5"] <= 1.0
    assert comp["vector"]["mrr"] >= comp["keyword"]["mrr"]
