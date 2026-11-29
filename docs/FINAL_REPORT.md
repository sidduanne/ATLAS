# ATLAS final project report

**Multimodal document retrieval and active learning**\
ALPAI term project · 29 November 2026\
Anne Siddartha, Nishant, Anish Raj, and Manish

## Summary

ATLAS retrieves passages and figures from technical documents, cites each result by file and page, and prioritizes uncertain items for human review. The final build indexes **111 openly licensed papers** in a reproducible corpus, repairs transparent-image preprocessing, and adds caption-guided diagram crops and caption-assisted figure ranking. On the provisional image audit, pooled Recall@5 rose from **0.324 to 0.624**. In the index experiment, HNSW searched **7,500 passages** with **0.960 Recall@5** relative to exact vector search.

The annotation conclusions remain provisional. The database used for these measurements initially contained six draft queries with 37 unjudged candidates and zero human review labels. It later hosted the 20 draft queries from this audit for independent review. The report's retrieval audit used assistant judgments, and its active-learning pilot used controlled labels. The repository also contains the interim [24-query snapshot](../experiments/datasets/claude_judged_queries.json) and [102-label dataset](../experiments/datasets/claude_labels_passage.json), both disclosed as assistant-generated.

## System and corpus

The FastAPI backend retains original files, extracts PDF passages and figures, and makes uploaded-image text searchable through Tesseract OCR. Frozen MiniLM passage embeddings and CLIP image and query embeddings are stored in PostgreSQL with pgvector. The React workspace supports keyword, semantic, and hybrid text search, two figure rankings, and conversational search refinement. It also lets reviewers correct labels and maintains an audit history. Logistic regression uses cached embeddings to score entropy and margin.

The new corpus contains **8,302 passages and 3,477 figure crops** from ACL and EMNLP 2024 papers. The manifest records each article URL, its CC BY 4.0 license, and the downloaded PDF's SHA-256. The complete workspace has 209 document records, 14,766 passages, and 5,762 figures, including earlier local material. Only the new licensed subset was used in the scale benchmark. The retrieval pilot uses the full workspace. The license policy covers ACL materials, and third-party inclusions can have their own terms. [ACL Anthology copyright policy](https://aclanthology.org/faq/copyright/)

Transparent uploads now composite onto white before OCR, previewing, and CLIP encoding, while retaining the original alpha channel in the source. The existing PNG sources needed zero retroactive repairs. Caption-guided PDF extraction combines nearby panels and labels. A backfill added **949** crops across retained PDFs, and a subsequent dry run found zero additional crops. Figure fusion combines CLIP cosine-distance ranking and English full-text caption ranking using weighted reciprocal rank.

## Retrieval quality

The audit reviewed **190 query–candidate pairs** across 10 text and 10 figure queries, pooling the top five results of the applicable methods before and after crop backfill. A positive passage had to give substantive evidence for the question. A positive figure had to visibly show the requested content. Every current method/query request succeeded. Recall is relative to the pooled judgments, and queries with no positives in the pool receive zero recall.

| Method | Precision@5 | Pooled Recall@5 | MRR@5 | NDCG@5 |
| --- | ---: | ---: | ---: | ---: |
| Keyword | 0.260 | 0.340 | 0.392 | 0.331 |
| MiniLM semantic | 0.480 | 0.622 | 0.733 | 0.615 |
| Hybrid text | 0.560 | 0.713 | 0.833 | 0.719 |
| CLIP before crop backfill | 0.220 | 0.324 | 0.353 | 0.301 |
| CLIP after crop backfill | 0.280 | 0.438 | 0.383 | 0.404 |
| CLIP + captions after backfill | 0.300 | 0.624 | 0.545 | 0.553 |

The complete SimCLR training diagram reached the top five after backfill. Caption fusion moved it to rank one and surfaced an illustration of join-aware table retrieval that CLIP alone missed. The exact CLIP pretraining and MoCo architecture queries still lacked a sufficiently complete result in the top five. Duplicate or near-duplicate crops can occupy several ranks. The small query set, one assistant reviewer, and pooled ground truth limit generalization.

## Label efficiency

The controlled pilot built **144 labels** from 36 licensed papers. Each paper contributed a body passage, an exact duplicate, a word-deleted version, and a bibliography passage. Nine source papers supplied 36 held-out examples. The remaining 27 supplied a 108-item acquisition pool. Random, entropy, and margin selection shared one starting label per class for each of 10 seeds. All three strategies used the same cumulative label budgets and fixed test set.

| Labels reviewed | Random macro F1 | Entropy macro F1 | Margin macro F1 |
| ---: | ---: | ---: | ---: |
| 8 | 0.348 ± 0.100 | 0.358 ± 0.076 | 0.369 ± 0.106 |
| 16 | 0.427 ± 0.120 | 0.494 ± 0.063 | 0.479 ± 0.070 |
| 32 | 0.576 ± 0.044 | 0.566 ± 0.043 | 0.578 ± 0.024 |
| 64 | 0.648 ± 0.039 | 0.665 ± 0.038 | 0.616 ± 0.024 |
| 96 | 0.635 ± 0.021 | 0.569 ± 0.023 | 0.564 ± 0.014 |

Values are mean ± standard deviation across seeds. Entropy had the highest mean at 16 and 64 labels. Random led at 96 labels. These curves provide no consistent evidence of a label-efficiency benefit. The pilot covers four constructed classes and excludes out-of-domain examples. An exact copy and its source share the same embedding, so the classifier cannot tell which item is redundant from that embedding alone. Human labels across sources and anomaly types are still required for the proposed real-data comparison.

## Exact versus HNSW

The benchmark used actual embeddings from the new corpus and confirmed both plans with `EXPLAIN`. Each size and mode measured 150 warm queries across 10 prompts and 15 repeats on an ARM64 macOS client and PostgreSQL 17.11 with pgvector 0.8.7. HNSW used `ef_search=100`. Times include database execution and result transfer. They exclude query encoding and index construction.

| Passages | Exact median / p95 | HNSW median / p95 | HNSW Recall@5 |
| ---: | ---: | ---: | ---: |
| 500 | 0.47 / 1.60 ms | 0.46 / 1.27 ms | 1.000 |
| 2,000 | 0.70 / 1.48 ms | 0.61 / 0.88 ms | 0.980 |
| 5,000 | 1.33 / 2.38 ms | 0.88 / 1.32 ms | 0.920 |
| 7,500 | 4.81 / 5.42 ms | 1.28 / 2.14 ms | 0.960 |

At 7,500 passages, HNSW cut median query latency by about 3.76×. Its exact-neighbor agreement varied with corpus size. The measurements reflect one local warm workload and do not establish end-to-end or production latency.

## Verification and reproduction

Backend integration tests cover transparent RGBA and palette PNGs, multi-panel extraction, figure rank fusion, and judgment verification. All 26 tests passed, as did the production frontend build and Compose configuration checks. Some older PDFs generated recoverable color-space or graphics-state warnings during crop extraction, and some figure previews retain cut-off or unrelated content.

The [repository README](../README.md) gives the corpus and experiment commands. The measurement inputs are the [pinned corpus](../experiments/datasets/final_corpus.json) and the [provisional judgments and archived baseline ranks](../experiments/datasets/final_pilot_judgments.json). The runs wrote the retrieval, controlled active-learning, and index reports under `experiments/results/` in the measured workspace. Its database needs independent judgments on the staged queries and at least 100 human anomaly labels before those two experiments can be reported as human-verified.
