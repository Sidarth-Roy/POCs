# GenAI Interview Prep — Complete POC Roadmap

**Role:** GenAI Agentic Developer · Noida Sector 60 · F2F
**Interview:** Saturday, 20 June 2026

---

## Complete POC Ladder

### Phase 1 — RAG Pipeline (Part 1A)

| # | POC | Concept it proves | Interview question it answers |
|---|-----|-------------------|-------------------------------|
| 1 | `poc1_embeddings` ✅ | Text → vector → cosine similarity | "What is an embedding?" / "Why semantic search?" |
| 2 | `poc2_chunking` | Fixed-size, recursive, overlap, metadata tagging | "Walk me through chunking strategies and tradeoffs" |
| 3 | `poc3_hybrid_search` | Dense (vector) + sparse (BM25) + Reciprocal Rank Fusion | "What is hybrid search and why?" (explicitly in JD) |
| 4 | `poc4_reranking` | Bi-encoder retrieve → cross-encoder rerank | "Why add a reranker on top of similarity search?" |
| 5 | `poc5_query_transform` | Multi-query, HyDE, query rewriting | "What is query transformation?" |
| 6 | `poc6_grounding` | Prompt assembly, answer-only-from-context, citations | "How do you reduce hallucinations?" |
| 7 | `poc7_naive_rag_full` | End-to-end pipeline: chunk→embed→retrieve→rerank→ground→generate | "Design a document Q&A assistant" (whiteboard answer) |

---

### Phase 2 — Vector Databases (Part 1B)

| # | POC | Concept it proves | Interview question it answers |
|---|-----|-------------------|-------------------------------|
| 8 | `poc8_faiss` | Flat index vs IVF vs HNSW, recall/latency tradeoff | "What is FAISS and when do you use it?" |
| 9 | `poc9_pgvector` | `vector` type, `<=>` cosine operator, IVFFlat vs HNSW index, metadata filter | "How does pgvector work?" / "FAISS vs pgvector vs Pinecone" |
| 10 | `poc10_chroma` | Managed local store, persistence, collection + metadata filter | "What is Chroma?" / lightweight alternative |

---

### Phase 3 — Evaluation & Hallucination Control (Part 1C)

| # | POC | Concept it proves | Interview question it answers |
|---|-----|-------------------|-------------------------------|
| 11 | `poc11_rag_eval` | Faithfulness, answer relevance, context precision (RAGAS metrics) | "How do you evaluate a RAG system before shipping?" |
| 12 | `poc12_llm_as_judge` | Using a model to score outputs, scoring rubric, limits | "What is LLM-as-judge?" |
| 13 | `poc13_prompt_injection` | Direct vs indirect injection, input sanitization, instruction/data separation | "What is prompt injection and how do you defend against it?" |

---

### Phase 4 — Agentic RAG & Agents (Part 2D)

| # | POC | Concept it proves | Interview question it answers |
|---|-----|-------------------|-------------------------------|
| 14 | `poc14_tool_calling` | Function/tool calling schema, model emits structured JSON call | "What is tool calling vs function calling?" |
| 15 | `poc15_react_agent` | ReAct loop: reason → act (tool) → observe → repeat | "What is a ReAct agent?" |
| 16 | `poc16_agentic_rag` | Agent decides whether/when/what to retrieve, can re-query | "Naive RAG vs Agentic RAG — what's the difference?" |
| 17 | `poc17_multi_agent` | Supervisor + worker agents, task decomposition, hierarchical coordination | "Single vs multi-agent — when is multi-agent worth it?" |

---

### Phase 5 — Python Production Patterns (Part 4)

| # | POC | Concept it proves | Interview question it answers |
|---|-----|-------------------|-------------------------------|
| 18 | `poc18_async_retry` | `async/await`, `asyncio`, exponential backoff on LLM calls | "Write an async function that calls an LLM API with retry" |
| 19 | `poc19_pydantic_llm` | Pydantic models, structured LLM output, validation + fallback | "Parse and validate an LLM JSON response" |

---

## POC → Checklist Mapping

```
POC 1-2      →  Part 1A: embeddings, chunking
POC 3-5      →  Part 1A: hybrid, reranking, query transform
POC 6-7      →  Part 1A: grounding + full pipeline
POC 8-10     →  Part 1B: all vector DB questions
POC 11-13    →  Part 1C: eval, hallucination, injection
POC 14-17    →  Part 2D: tool calling, ReAct, agentic RAG, multi-agent
POC 18-19    →  Part 4:  Python coding round
```

---

## 3-Day Schedule

| Day | POCs | Focus |
|-----|------|-------|
| Wed (tonight) | 2, 3, 4 | Chunking, hybrid search, reranking — highest gap ROI |
| Thu | 5, 6, 7, 8, 9, 10 | Grounding, full pipeline, all vector DBs |
| Fri | 11–19 | Eval, agents, Python patterns + mock interview |
| Sat (interview day) | — | Light skim Part 1 summary + project narratives only |

---

## Status Tracker

| POC | Status |
|-----|--------|
| poc1_embeddings | ✅ Done |
| poc2_chunking | ✅ Done |
| poc3_hybrid_search | ✅ Done |
| poc4_reranking | ✅ Done |
| poc5_query_transform | ✅ Done |
| poc6_grounding | ✅ Done |
| poc7_naive_rag_full | ✅ Done |
| poc8_faiss | ✅ Done |
| poc9_pgvector | ✅ Done |
| poc10_chroma | ✅ Done |
| poc11_rag_eval | ✅ Done |
| poc12_llm_as_judge | ✅ Done |
| poc13_prompt_injection | ✅ Done |
| poc14_tool_calling | ✅ Done |
| poc15_react_agent | ✅ Done |
| poc16_agentic_rag | ✅ Done |
| poc17_multi_agent | ✅ Done |
| poc18_async_retry | ✅ Done |
| poc19_pydantic_llm | ✅ Done |
