# PDF-Papers AI Agent — Hybrid Retrieval + GraphRAG

An AI agent that answers questions over a corpus of ~300 scientific PDFs with **grounded, cited answers** (including page ranges). It combines lexical + dense retrieval, a Neo4j knowledge graph for graph-guided reasoning, a small fine-tuned language model, and basic defenses against prompt-injection / retrieval-poisoning.

## Features

- **Hybrid retrieval** — lexical BM25 fused with dense embeddings for robust recall.
- **GraphRAG** — a Neo4j knowledge graph (Papers, Authors, Topics, Venues, optionally Citations) guides subgraph selection and answer reasoning.
- **Grounded answers** — every answer carries citations with source document and page ranges.
- **Tool-using agent** — a ReAct/LangGraph-style planner orchestrates `vector_search`, `cypher_query`, `mongo_lookup`, and `read_pdf_page_range`.
- **Fine-tuned model** — a small PEFT/QLoRA-tuned 1–3B model integrated into the answer pipeline (stretch).
- **Safety mitigations** — source pinning, provenance filtering, and deny-listing of risky tool calls.

## Tech Stack

| Concern            | Choice                                            |
| ------------------ | ------------------------------------------------- |
| Language           | Python 3.11+                                       |
| API                | FastAPI                                            |
| Metadata store     | MongoDB (chunk/doc metadata, provenance)           |
| Vector store       | Qdrant (chunk embeddings)                           |
| Graph store        | Neo4j                                              |
| Embeddings         | sentence-transformers (`bge-small-en`)        |
| Lexical retrieval  | BM25 (`rank_bm25`)                                  |
| Fine-tuning        | PEFT/QLoRA on a 1–3B base model                    |
| Evaluation         | RAGAS-style faithfulness/relevance, Recall@k, NDCG@k, latency p95 |
| Orchestration      | Docker Compose                                     |

## Repository Structure

```
.
├── ingest/       # PDF -> text -> chunks -> embeddings, metadata + graph loading
├── retrieval/    # BM25, dense search, hybrid fusion, reranking
├── graphrag/     # Cypher subgraph selection, expansion, blending with vector results
├── agent/        # Tool-using planner (ReAct/LangGraph-style), tool implementations
├── tuning/       # PEFT/QLoRA fine-tuning scripts + tuning card
├── safety/       # Prompt-injection / retrieval-poisoning mitigations
├── eval/         # Gold Q/A set, faithfulness/relevance/latency scoring, ablation scripts
├── api/          # FastAPI app: /ask, /ingest, /feedback, /stats
├── data/         # PDF corpus + CSV metadata
├── docker-compose.yml
├── .env.example
└── README.md
```

## API Endpoints

| Endpoint    | Description                                     |
| ----------- | ----------------------------------------------- |
| `POST /ask`     | Ask a question; returns a cited answer with page ranges. |
| `POST /ingest`  | Ingest / re-index PDFs.                          |
| `POST /feedback`| Submit feedback on an answer.                    |
| `GET  /stats`   | Corpus and index statistics.                    |

## Dataset

- ~300 open-access PDFs from arXiv within `cs.AI`
- Metadata CSV: `paper_id, title, authors, year, pdf_path/url`.
- **Only open-access sources** are used; licenses are noted here.

## Evaluation & Targets

Non-binding baseline targets:

- **Retrieval:** Recall@5 ≥ 0.60 on the gold set; p95 latency ≤ 2s (CPU-only).
- **Answering:** Faithfulness ≥ 0.8, Answer-relevance ≥ 0.8 (RAGAS-style).
- **Fine-tuning:** +3–5 pts in relevance/faithfulness, or equal quality at lower latency/tokens.

Evaluation includes a **vector-only vs. graph-guided vs. hybrid** ablation.