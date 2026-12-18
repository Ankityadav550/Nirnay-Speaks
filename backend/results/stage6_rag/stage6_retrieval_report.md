# Stage 6 Retrieval Evaluation Report

- **Generated:** 2026-11-29T13:14:42.802104+00:00
- **Embedding Model:** `BAAI/bge-small-en-v1.5`
- **Indexed Corpus:** 6 curated public-domain MedlinePlus sources, 160 chunks
- **Evaluation Queries:** 12
- **Chunk Configuration:** size=550 chars, overlap=90 chars

## Method Comparison

| Method | MRR | Precision@1 | Precision@3 | Precision@5 | Recall@3 | Recall@5 | Hit Rate@1 | Hit Rate@3 | Hit Rate@5 | nDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Keyword Baseline (TF-IDF) | 0.8472 | 0.7500 | 0.5278 | 0.4667 | 0.0936 | 0.1384 | 0.7500 | 0.9167 | 0.9167 | 0.5299 |
| Semantic FAISS (BAAI/bge-small-en-v1.5) | 1.0000 | 1.0000 | 0.7222 | 0.5833 | 0.1236 | 0.1722 | 1.0000 | 1.0000 | 1.0000 | 0.6712 |
| Hybrid (RRF: FAISS + TF-IDF) | 0.9167 | 0.8333 | 0.6667 | 0.6167 | 0.1238 | 0.1809 | 0.8333 | 1.0000 | 1.0000 | 0.6633 |

## Relevance Definition

Chunk belongs to expected authoritative MedlinePlus document AND matches focused passage terms.

## Per-Query Breakdown (MRR & Hit@1)

| Query ID | Category | Relevant Chunks | Keyword MRR | Vector MRR | Hybrid MRR |
| --- | --- | ---: | ---: | ---: | ---: |
| `q01_cbc_overview` | panel_overview | 18 | 1.0000 | 1.0000 | 0.5000 |
| `q02_hgb_oxygen_protein` | semantic_synonym | 19 | 0.5000 | 1.0000 | 1.0000 |
| `q03_hgb_high_causes` | abnormal_high_context | 7 | 1.0000 | 1.0000 | 1.0000 |
| `q04_hgb_low_anemia` | abnormal_low_context | 10 | 0.1667 | 1.0000 | 0.5000 |
| `q05_wbc_infection_response` | semantic_synonym | 27 | 1.0000 | 1.0000 | 1.0000 |
| `q06_wbc_low_leukopenia` | abnormal_low_context | 15 | 1.0000 | 1.0000 | 1.0000 |
| `q07_platelets_clotting_fragments` | semantic_synonym | 32 | 1.0000 | 1.0000 | 1.0000 |
| `q08_platelets_low_thrombocytopenia` | abnormal_low_context | 23 | 0.5000 | 1.0000 | 1.0000 |
| `q09_rbc_high_dehydration` | semantic_synonym | 23 | 1.0000 | 1.0000 | 1.0000 |
| `q10_rbc_fatigue_anemia` | abnormal_low_context | 23 | 1.0000 | 1.0000 | 1.0000 |
| `q11_mcv_microcytic` | differential_context | 20 | 1.0000 | 1.0000 | 1.0000 |
| `q12_mcv_macrocytic` | differential_context | 16 | 1.0000 | 1.0000 | 1.0000 |
