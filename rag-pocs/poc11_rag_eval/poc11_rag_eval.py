"""
POC 11 -- RAG Evaluation: Faithfulness, Relevance, Context Precision & Recall
==============================================================================
Goal: Measure RAG quality with the four RAGAS metrics so you can DIAGNOSE
      whether a bad answer is the retriever's fault or the generator's fault.

Mental model before we touch any code:
  RAG has TWO failure points:
    1. RETRIEVER  -- pulled the wrong chunks (context is bad)
    2. GENERATOR  -- hallucinated or drifted from context (answer is bad)

  Four metrics, each catches a different failure:
  +---------------------+-----------+----------------------------------------------+
  | Metric              | Measures  | What it catches                              |
  +---------------------+-----------+----------------------------------------------+
  | Faithfulness        | Generator | Answer claims NOT supported by context        |
  | Answer Relevancy    | Generator | Answer doesn't address the question asked     |
  | Context Precision   | Retriever | Too much noise in retrieved chunks            |
  | Context Recall      | Retriever | Missed the chunk that has the real answer     |
  +---------------------+-----------+----------------------------------------------+

  The RAGAS paper (2023) popularized this 2x2 framework. In production you'd
  use the ragas library, but here we implement each metric from scratch so
  you can explain the internals in an interview.

How each metric is computed:
  - Faithfulness:       LLM-as-judge (llama3.2 decides if every claim is grounded)
  - Answer Relevancy:   Embedding cosine(question, answer) -- semantic match
  - Context Precision:  Fraction of retrieved chunks relevant to the question
  - Context Recall:     Max cosine(ground_truth, any_chunk) -- did we fetch the key fact?

Powered by: Ollama (llama3.2 for LLM judge, nomic-embed-text for embeddings)

Run:
    ollama pull llama3.2
    ollama pull nomic-embed-text
    python poc11_rag_eval.py
"""

import sys, json, re
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")

import numpy as np
from ollama_utils import ollama_generate, ollama_embed, ollama_embed_batch, cosine_similarity


# ==============================================================================
# TEST CASES -- each one triggers a different failure mode
# ==============================================================================
# A real eval suite would have hundreds of these. We use 5 hand-crafted cases
# that demonstrate the diagnostic power of each metric.
#
# Structure per case:
#   question     -- what the user asked
#   contexts     -- what the retriever returned (simulating the vector search)
#   answer       -- what the LLM generated
#   ground_truth -- the ideal correct answer (for recall measurement)

TEST_CASES = [
    # CASE 1: Everything works -- faithful, relevant, precise, recalled
    {
        "id": "GOOD",
        "question": "What is the checked baggage allowance for economy class?",
        "contexts": [
            "Checked baggage allowance is 15 kg for economy class and 25 kg for business class.",
            "Excess baggage is charged at INR 500 per kg for domestic flights.",
        ],
        "answer": "Economy class passengers are allowed 15 kg of checked baggage. "
                  "Excess baggage costs INR 500 per kg on domestic flights.",
        "ground_truth": "Economy class passengers are permitted 15 kg of checked baggage.",
    },

    # CASE 2: Generator hallucinated -- added facts not in context
    # Faithfulness should tank. Relevancy stays OK (answer addresses the question).
    {
        "id": "HALLUCINATED",
        "question": "What is the checked baggage allowance for economy class?",
        "contexts": [
            "Checked baggage allowance is 15 kg for economy class and 25 kg for business class.",
        ],
        "answer": "Economy gets 15 kg. Premium economy passengers get 20 kg, and they also "
                  "receive priority baggage handling with complimentary wrapping service.",
        "ground_truth": "Economy class passengers are permitted 15 kg of checked baggage.",
    },

    # CASE 3: Retriever fetched irrelevant chunks -- the answer is correct only
    # because the LLM got lucky (or used training data). Context Precision should tank.
    {
        "id": "IRRELEVANT_CONTEXT",
        "question": "Can I cancel my flight and get a refund?",
        "contexts": [
            "Online check-in opens 48 hours before departure.",
            "Pets are allowed in the cabin if they weigh under 8 kg.",
            "Passengers may cancel and receive a full refund within 24 hours of booking.",
        ],
        "answer": "Yes, you can cancel and get a full refund within 24 hours of booking.",
        "ground_truth": "You can cancel your booking and receive a full refund within 24 hours of purchase.",
    },

    # CASE 4: Retriever missed the key context entirely.
    # Context Recall should tank -- no chunk matches the ground truth.
    {
        "id": "MISSED_CONTEXT",
        "question": "What compensation do I get for a 5-hour flight delay?",
        "contexts": [
            "Each passenger may carry one cabin bag not exceeding 7 kg.",
            "Liquids must be in containers of 100 ml or less in a transparent zip-lock bag.",
        ],
        "answer": "I don't have enough information about delay compensation in the provided context.",
        "ground_truth": "If a flight is delayed by more than 4 hours, passengers may request "
                        "compensation or rebooking. Meal vouchers are provided for delays over 2 hours.",
    },

    # CASE 5: Generator gave a flat-out wrong answer.
    # Faithfulness tanks (claims contradict context). Relevancy may still be OK
    # (it addresses the right topic). This shows why you need BOTH metrics.
    {
        "id": "WRONG_ANSWER",
        "question": "How long do I have to file a lost baggage claim?",
        "contexts": [
            "Lost baggage claims must be filed within 4 hours of arrival for domestic flights.",
        ],
        "answer": "You have 24 hours to file a lost baggage claim after your flight lands. "
                  "International passengers get 48 hours.",
        "ground_truth": "Lost baggage claims must be filed within 4 hours of arrival for domestic flights.",
    },
]


# ==============================================================================
# METRIC 1: FAITHFULNESS via LLM Judge
# ==============================================================================
# What it measures:
#   "Is every factual claim in the answer supported by the retrieved context?"
#
# How RAGAS does it (simplified):
#   1. Extract individual claims from the answer
#   2. For each claim, ask: "Is this supported by the context?"
#   3. Faithfulness = (supported claims) / (total claims)
#
# We use llama3.2 as the judge. This is the same approach RAGAS uses with GPT-4,
# but locally. The quality is lower but the concept is identical.
#
# In production: Use GPT-4 or Claude as judge for higher accuracy.
#                RAGAS uses claim decomposition + per-claim verification.
#
# Faithfulness catches: hallucination, fabricated details, added opinions.

def compute_faithfulness(answer: str, contexts: list[str]) -> dict:
    """
    LLM-as-judge faithfulness scorer.
    Sends context + answer to llama3.2, asks it to score claim support.
    Returns {"score": 0.0-1.0, "reasoning": "..."}.
    """
    context_block = "\n".join(f"  - {c}" for c in contexts)

    prompt = f"""You are a strict factual evaluator. Your job is to check FAITHFULNESS.

TASK: Determine what fraction of claims in the ANSWER are supported by the CONTEXT.

CONTEXT (this is ALL the information available):
{context_block}

ANSWER (check every claim in this):
{answer}

SCORING:
- Identify each distinct factual claim in the answer.
- For each claim, check if it is DIRECTLY supported by the context.
- Faithfulness = (number of supported claims) / (total number of claims)
- If the answer says "I don't have enough information", score 1.0 (honest refusal).

Respond in ONLY this JSON format, nothing else:
{{"score": <0.0 to 1.0>, "supported": <count>, "total": <count>, "reasoning": "<one sentence>"}}"""

    raw = ollama_generate(prompt, temperature=0.0)

    # Parse JSON from LLM response (LLM may add preamble text)
    try:
        start = raw.index("{")
        end = raw.rindex("}") + 1
        result = json.loads(raw[start:end])
        # Ensure score is a float
        result["score"] = float(result.get("score", 0))
        return result
    except (ValueError, json.JSONDecodeError, TypeError):
        return {"score": "PARSE_ERROR", "reasoning": raw[:150]}


# ==============================================================================
# METRIC 2: ANSWER RELEVANCY via Embedding Similarity
# ==============================================================================
# What it measures:
#   "Does the answer actually address the question that was asked?"
#
# How RAGAS does it:
#   1. Use the LLM to generate N hypothetical questions from the answer
#   2. Embed those generated questions + the original question
#   3. Average cosine similarity between original and generated questions
#
# Our simplified approach:
#   cosine_similarity(embed(question), embed(answer))
#   High score = answer is semantically about the same topic as the question.
#
# Answer Relevancy catches: topic drift, off-topic responses, generic filler.
#
# Example:
#   Q: "What is the baggage allowance?"
#   A: "The weather in Delhi is hot."  -> LOW relevancy
#   A: "Economy class gets 15 kg."     -> HIGH relevancy

def compute_answer_relevance(question: str, answer: str) -> dict:
    """
    Embedding-based answer relevancy.
    Embeds both question and answer, returns cosine similarity.
    """
    q_vec = ollama_embed(question)
    a_vec = ollama_embed(answer)
    score = cosine_similarity(q_vec, a_vec)
    return {"score": round(score, 4)}


# ==============================================================================
# METRIC 3: CONTEXT PRECISION
# ==============================================================================
# What it measures:
#   "What fraction of retrieved chunks are actually relevant to the question?"
#
# Why it matters:
#   If your retriever returns 10 chunks but only 2 are relevant, you're stuffing
#   the LLM context with noise. This increases hallucination risk and wastes tokens.
#
# How RAGAS does it:
#   Uses LLM to label each chunk as relevant/irrelevant, then computes precision.
#
# Our approach (faster, no LLM calls):
#   Embed the question and each chunk. If cosine(question, chunk) > threshold,
#   the chunk is "relevant". Precision = relevant_chunks / total_chunks.
#
# Context Precision catches: retriever returning noise, poor chunking strategy,
#   embedding model mismatch.
#
# In production: tune the threshold per domain. 0.5 is a reasonable starting point
#   for nomic-embed-text. Higher = stricter. Run on a labeled dev set to calibrate.

PRECISION_THRESHOLD = 0.5   # chunks below this similarity are considered noise

def compute_context_precision(question: str, contexts: list[str]) -> dict:
    """
    Embedding-based context precision.
    Measures what fraction of retrieved chunks are relevant to the question.
    """
    q_vec = ollama_embed(question)
    c_vecs = ollama_embed_batch(contexts)

    details = []
    relevant_count = 0
    for ctx_text, c_vec in zip(contexts, c_vecs):
        sim = cosine_similarity(q_vec, c_vec)
        is_relevant = sim > PRECISION_THRESHOLD
        if is_relevant:
            relevant_count += 1
        details.append({
            "text": ctx_text[:60] + "..." if len(ctx_text) > 60 else ctx_text,
            "similarity": round(sim, 4),
            "relevant": is_relevant,
        })

    precision = relevant_count / len(contexts) if contexts else 0.0
    return {"score": round(precision, 4), "relevant": relevant_count, "total": len(contexts), "details": details}


# ==============================================================================
# METRIC 4: CONTEXT RECALL
# ==============================================================================
# What it measures:
#   "Did the retriever fetch the chunk that contains the actual answer?"
#
# Why it matters:
#   Even a perfect generator can't answer correctly if the right context was
#   never retrieved. Low recall = retriever needs fixing (better embeddings,
#   more chunks, hybrid search, query expansion).
#
# How RAGAS does it:
#   Uses LLM to check if each sentence of the ground_truth is attributable
#   to at least one retrieved chunk.
#
# Our approach (embedding-based, no LLM):
#   Embed the ground truth and each chunk. The max similarity between ground_truth
#   and any chunk tells us how well the retriever captured the key information.
#   High max_sim = the right chunk was retrieved. Low = it was missed.
#
# Context Recall catches: retriever missing relevant documents, too-low top_k,
#   query-document vocabulary mismatch.

def compute_context_recall(ground_truth: str, contexts: list[str]) -> dict:
    """
    Embedding-based context recall.
    Measures whether any retrieved chunk contains the ground truth information.
    """
    gt_vec = ollama_embed(ground_truth)
    c_vecs = ollama_embed_batch(contexts)

    similarities = [cosine_similarity(gt_vec, c_vec) for c_vec in c_vecs]
    max_sim = max(similarities) if similarities else 0.0
    best_idx = int(np.argmax(similarities)) if similarities else -1

    return {
        "score": round(max_sim, 4),
        "best_chunk_idx": best_idx,
        "all_similarities": [round(s, 4) for s in similarities],
    }


# ==============================================================================
# RUN ALL EVALUATIONS
# ==============================================================================

print("=" * 80)
print("POC 11 -- RAG EVALUATION: FOUR RAGAS METRICS (Ollama-Powered)")
print("=" * 80)
print("""
  Models: llama3.2 (faithfulness judge) + nomic-embed-text (embedding metrics)
  Metrics: Faithfulness | Answer Relevancy | Context Precision | Context Recall
""")

# Store results for the summary table
all_results = []

for case in TEST_CASES:
    print(f"\n{'=' * 80}")
    print(f"  CASE: {case['id']}")
    print(f"  Question:     {case['question']}")
    print(f"  Answer:       {case['answer'][:80]}...")
    print(f"  Ground Truth: {case['ground_truth'][:80]}...")
    print(f"  Contexts:     {len(case['contexts'])} chunks")

    # Compute all four metrics
    faith = compute_faithfulness(case["answer"], case["contexts"])
    relev = compute_answer_relevance(case["question"], case["answer"])
    prec = compute_context_precision(case["question"], case["contexts"])
    recall = compute_context_recall(case["ground_truth"], case["contexts"])

    # Display results
    print(f"\n  METRIC 1 -- Faithfulness (LLM judge):  {faith.get('score', '?')}")
    if "supported" in faith:
        print(f"    Claims: {faith.get('supported', '?')}/{faith.get('total', '?')} supported")
    print(f"    Reasoning: {faith.get('reasoning', 'N/A')}")

    print(f"\n  METRIC 2 -- Answer Relevancy (embed):  {relev['score']}")

    print(f"\n  METRIC 3 -- Context Precision (embed): {prec['score']}")
    print(f"    Relevant chunks: {prec['relevant']}/{prec['total']}")
    for d in prec["details"]:
        tag = "RELEVANT" if d["relevant"] else "NOISE   "
        print(f"    [{tag}] sim={d['similarity']}  {d['text']}")

    print(f"\n  METRIC 4 -- Context Recall (embed):    {recall['score']}")
    print(f"    Best chunk index: {recall['best_chunk_idx']}")
    print(f"    All similarities: {recall['all_similarities']}")

    all_results.append({
        "id": case["id"],
        "faithfulness": faith.get("score", "?"),
        "relevancy": relev["score"],
        "precision": prec["score"],
        "recall": recall["score"],
    })


# ==============================================================================
# SUMMARY TABLE
# ==============================================================================

print(f"\n\n{'=' * 80}")
print("EVALUATION SUMMARY")
print("=" * 80)
print(f"\n  {'Case':<20} {'Faith':>8} {'Relev':>8} {'Precis':>8} {'Recall':>8}")
print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

for r in all_results:
    f_str = f"{r['faithfulness']:.2f}" if isinstance(r["faithfulness"], float) else str(r["faithfulness"])
    print(f"  {r['id']:<20} {f_str:>8} {r['relevancy']:>8.4f} {r['precision']:>8.4f} {r['recall']:>8.4f}")


# ==============================================================================
# DIAGNOSIS FRAMEWORK -- what to fix when a metric is low
# ==============================================================================

print(f"\n\n{'=' * 80}")
print("DIAGNOSIS FRAMEWORK -- Which Metric Low -> What To Fix")
print("=" * 80)
print("""
  +---------------------+--------------------+--------------------------------------------+
  | Metric Low          | Component Broken   | What To Fix                                |
  +---------------------+--------------------+--------------------------------------------+
  | Faithfulness        | Generator          | Tighten system prompt: "answer ONLY from   |
  |                     |                    | context". Lower temperature. Add citation   |
  |                     |                    | requirement. Use a stronger model.          |
  +---------------------+--------------------+--------------------------------------------+
  | Answer Relevancy    | Generator          | Improve prompt to stay on-topic. Check if   |
  |                     |                    | context is so noisy the LLM gets confused.  |
  |                     |                    | Add "if unsure, say I don't know."          |
  +---------------------+--------------------+--------------------------------------------+
  | Context Precision   | Retriever          | Improve chunking (smaller, focused chunks). |
  |                     |                    | Add reranking (POC 4). Filter by metadata.  |
  |                     |                    | Reduce top_k to avoid noise.                |
  +---------------------+--------------------+--------------------------------------------+
  | Context Recall      | Retriever          | Increase top_k. Use hybrid search (POC 3).  |
  |                     |                    | Improve embeddings. Add query expansion     |
  |                     |                    | (POC 5). Check if document was ingested.    |
  +---------------------+--------------------+--------------------------------------------+

  READING THE PATTERN:
    - Faithfulness LOW + Recall HIGH = Generator hallucinating despite good context
    - Faithfulness HIGH + Recall LOW  = Generator honest ("I don't know") but retriever failed
    - Precision LOW + Recall HIGH     = Retriever found it but with too much noise
    - Precision HIGH + Recall LOW     = Retriever returned clean but wrong chunks
""")


# ==============================================================================
# KEY TAKEAWAYS -- what to say in the interview
# ==============================================================================

print("=" * 80)
print("KEY TAKEAWAYS -- what to say in the interview")
print("=" * 80)
print("""
  1. RAG evaluation needs FOUR metrics, not one -- each catches a different failure.
  2. Faithfulness + Relevancy measure the GENERATOR (answer quality).
  3. Context Precision + Recall measure the RETRIEVER (chunk quality).
  4. Faithfulness requires an LLM judge (semantic, not lexical).
     Embedding similarity works for the other three.
  5. Low faithfulness -> tighten grounding. Low recall -> fix retrieval.
     This 2x2 diagnosis is the core of RAG debugging.
  6. In production, use the RAGAS library with GPT-4/Claude as judge.
     This POC implements the same logic from scratch for understanding.
  7. Evaluate on a diverse test set (50+ cases) before touching production prompts.

  One-liner for the interview:
    "I evaluate RAG with four RAGAS metrics: faithfulness and relevancy judge the
     generator, context precision and recall judge the retriever. When a metric
     drops, the diagnosis table tells me exactly which component to fix."
""")
