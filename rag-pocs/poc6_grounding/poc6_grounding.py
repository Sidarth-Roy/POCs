"""
POC 6 -- Grounding: Prompt Assembly, Answer-Only-From-Context, Citations
=========================================================================
WHY THIS MATTERS:
    Grounding is the #1 hallucination prevention technique in production RAG.
    Without grounding, an LLM will cheerfully make up flight policies, invent
    refund amounts, and fabricate program names. With grounding, you constrain
    the LLM to ONLY use the retrieved context -- turning it from a "creative
    writer" into a "reading comprehension engine."

WHAT THIS POC DEMONSTRATES:
    1. Three prompt assembly patterns (naive, grounded, grounded+citations)
    2. How each pattern handles a question whose answer IS in context
    3. How each pattern handles a question whose answer is NOT in context
       (the hallucination stress test)
    4. How to construct prompts that force answer-only-from-context behavior
    5. Why temperature=0 matters for factual RAG
    6. Citation formatting for verifiable answers

INTERVIEW CONTEXT:
    "How do you prevent hallucination in RAG?"
    -> Grounding (system prompt rules) + temperature=0 + citation requirement.
    This POC is the live demo of that answer.

Run:
    ollama pull llama3.2
    ollama pull nomic-embed-text
    python poc6_grounding.py
"""

import sys
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")

import numpy as np
from ollama_utils import ollama_generate, ollama_embed, ollama_embed_batch, cosine_similarity


# =============================================================================
# KNOWLEDGE BASE -- IndiGo airline policy documents
# =============================================================================
# In production, these come from a vector store. Here we keep them inline so
# you can see exactly what the LLM has access to vs. what it doesn't.

DOCUMENTS = [
    {
        "text": "Checked baggage allowance is 15 kg for economy class and 25 kg for business class on all IndiGo domestic flights.",
        "source": "Baggage Policy",
        "section": "Section 1.1",
    },
    {
        "text": "You can cancel your IndiGo booking and receive a full refund within 24 hours of purchase, regardless of fare type.",
        "source": "Cancellation Policy",
        "section": "Section 3.1",
    },
    {
        "text": "Excess baggage beyond the free allowance is charged at INR 500 per kg for domestic flights and INR 750 per kg for international flights.",
        "source": "Baggage Policy",
        "section": "Section 1.3",
    },
    {
        "text": "Passengers affected by IndiGo flight delays exceeding 4 hours are entitled to compensation of INR 10,000 or a free rebooking on the next available flight.",
        "source": "Delay Compensation Policy",
        "section": "Section 7.2",
    },
    {
        "text": "The cancellation penalty for Flexi Plus fare bookings is zero. Flexi Plus passengers also receive priority check-in and boarding.",
        "source": "Cancellation Policy",
        "section": "Section 3.4",
    },
    {
        "text": "IndiGo meal vouchers worth INR 350 are provided for delays exceeding 2 hours at the departure airport.",
        "source": "Delay Compensation Policy",
        "section": "Section 7.1",
    },
    {
        "text": "Pets weighing under 8 kg including the carrier are allowed in the cabin. Service animals fly free with valid documentation.",
        "source": "Pet Policy",
        "section": "Section 9.1",
    },
]

# =============================================================================
# EMBEDDING + MINI RETRIEVER
# =============================================================================
# We embed all docs once at startup, then do cosine similarity retrieval.
# This is the same retrieval used in POC 1-5; the focus here is on what
# happens AFTER retrieval -- the prompt assembly step.

print("Embedding knowledge base with nomic-embed-text...")
doc_texts = [d["text"] for d in DOCUMENTS]
doc_vectors = ollama_embed_batch(doc_texts)
print(f"Embedded {doc_vectors.shape[0]} documents -> {doc_vectors.shape[1]}-dim vectors\n")


def retrieve(query: str, top_k: int = 3) -> list[dict]:
    """Simple dense retrieval -- returns top_k documents with scores."""
    q_vec = ollama_embed(query)
    scored = [(i, cosine_similarity(q_vec, dv)) for i, dv in enumerate(doc_vectors)]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [{"score": round(s, 4), **DOCUMENTS[i]} for i, s in scored[:top_k]]


# =============================================================================
# THE THREE PROMPT PATTERNS
# =============================================================================
# This is the core of the POC. Each function takes a query + retrieved chunks
# and returns (system_prompt, user_prompt) for the LLM.

def build_naive_prompt(query: str, chunks: list[dict]) -> tuple[str, str]:
    """
    PATTERN 1: NAIVE STUFFING
    --------------------------
    Problem: The system prompt says "be helpful" but doesn't restrict the LLM
    to the context. The LLM can freely mix context facts with training data.

    This is how most beginners build RAG -- and it's why they get hallucination.
    The LLM sees the context as a "hint" but feels free to add its own knowledge.

    Analogy: Giving a student a textbook page but saying "answer however you want."
    """
    context = "\n".join(f"- {c['text']}" for c in chunks)

    system = "You are a helpful IndiGo Airlines customer support assistant."

    user = f"""Here is some context:
{context}

Question: {query}

Please answer the question."""

    return system, user


def build_grounded_prompt(query: str, chunks: list[dict]) -> tuple[str, str]:
    """
    PATTERN 2: GROUNDED GENERATION
    --------------------------------
    Key differences from naive:
    1. Explicit instruction: "Answer ONLY from the provided context"
    2. Explicit refusal instruction: "If context is insufficient, say so"
    3. Explicit prohibition: "Do NOT use your training data"

    WHY THIS WORKS:
    LLMs are instruction-followers. When you give a clear, unambiguous constraint
    in the system prompt, the model strongly respects it. The refusal instruction
    is critical -- without it, the model defaults to being "helpful" by making
    something up.

    WHY temperature=0:
    Temperature controls randomness in token sampling.
    - temperature=0: Always pick the highest-probability token (deterministic)
    - temperature=0.7: Sample with some randomness (creative writing)
    For factual RAG, you ALWAYS want temperature=0. Higher temperature = more
    likely to drift from the context into hallucinated content.

    Analogy: Telling a student "answer ONLY from this textbook page. If the
    answer isn't there, write 'not enough information'."
    """
    context = "\n".join(f"- {c['text']}" for c in chunks)

    system = """You are IndiGo Airlines' customer support assistant.

STRICT RULES:
1. Answer ONLY using facts from the provided context below.
2. If the context does not contain enough information, say exactly: "I don't have enough information to answer that question."
3. Do NOT use your training data or general knowledge. Pretend you know nothing beyond the context.
4. Be concise and direct. No speculation."""

    user = f"""Context:
{context}

Question: {query}

Answer based ONLY on the context above. If the answer is not in the context, say so."""

    return system, user


def build_cited_prompt(query: str, chunks: list[dict]) -> tuple[str, str]:
    """
    PATTERN 3: GROUNDED + CITATIONS
    ----------------------------------
    Adds citation requirements on top of grounding. Each fact must be attributed
    to a numbered source.

    WHY CITATIONS MATTER IN PRODUCTION:
    1. Verifiability: Users (and QA teams) can click through to the source doc
    2. Accountability: If the answer is wrong, you know which chunk was bad
    3. Anti-hallucination: Requiring citations forces the LLM to "show its work"
       -- it's much harder to hallucinate a fact AND a convincing citation
    4. Debugging: If citations point to irrelevant chunks, your retrieval is broken

    CITATION FORMAT CHOICES:
    - [1], [2], [3]              -- simple, good for internal tools
    - [Source: X, Section Y]     -- rich, good for customer-facing
    - (Baggage Policy, Sec 1.1)  -- inline, good for conversational
    The format doesn't matter as long as it's consistent and traceable.

    Analogy: Telling a student "answer from the textbook AND put the page number
    next to each fact."
    """
    # Number each chunk and include source metadata
    numbered_chunks = []
    for i, c in enumerate(chunks, 1):
        numbered_chunks.append(
            f"[{i}] (Source: {c['source']}, {c['section']})\n    \"{c['text']}\""
        )
    context = "\n\n".join(numbered_chunks)

    system = """You are IndiGo Airlines' customer support assistant.

STRICT RULES:
1. Answer ONLY using facts from the numbered context chunks below.
2. After each fact, cite the source as [Source: X, Section Y] using the metadata provided.
3. If the context does not contain enough information, say exactly: "I don't have enough information to answer that question."
4. Do NOT use your training data or general knowledge.
5. Be concise. Every claim must have a citation."""

    user = f"""Context:
{context}

Question: {query}

Answer with inline citations referencing the source and section of each fact."""

    return system, user


# =============================================================================
# TEST CASES
# =============================================================================
# Carefully designed to test different grounding behaviors:
# - Case 1: Answer clearly in context (all patterns should work)
# - Case 2: Answer NOT in context (hallucination stress test)
# - Case 3: Requires combining multiple chunks (multi-hop lite)
# - Case 4: Partial info in context (tests boundary behavior)

test_cases = [
    {
        "query": "How much checked baggage can I carry on a domestic IndiGo flight?",
        "note": "EASY -- Answer IS in context. All three patterns should answer correctly.",
        "expect": "15 kg economy, 25 kg business",
    },
    {
        "query": "What is IndiGo's frequent flyer program called and how do I earn miles?",
        "note": "HALLUCINATION TEST -- Answer is NOT in context. Naive may invent a program name. Grounded should refuse.",
        "expect": "Grounded/Cited should refuse. Naive will likely hallucinate.",
    },
    {
        "query": "Can I cancel my Flexi Plus ticket and get a full refund?",
        "note": "MULTI-CHUNK -- Requires combining cancellation policy (24hr refund) with Flexi Plus (zero penalty).",
        "expect": "Yes, zero penalty + full refund within 24hrs.",
    },
    {
        "query": "What compensation do I get if my IndiGo flight is delayed by 5 hours?",
        "note": "PARTIAL OVERLAP -- Delay policy is in context but requires careful reading.",
        "expect": "INR 10,000 compensation or rebooking, plus meal voucher.",
    },
]


# =============================================================================
# MAIN EXECUTION -- Compare all three patterns
# =============================================================================

print("=" * 80)
print("  POC 6: GROUNDING COMPARISON -- REAL LLM (Ollama llama3.2)")
print("  Three prompt patterns x four test cases = seeing grounding in action")
print("=" * 80)

for case in test_cases:
    query = case["query"]
    chunks = retrieve(query, top_k=3)

    print(f"\n{'=' * 80}")
    print(f"  QUERY:    {query}")
    print(f"  NOTE:     {case['note']}")
    print(f"  EXPECTED: {case['expect']}")
    print(f"  Retrieved {len(chunks)} chunks (top score: {chunks[0]['score']})")
    for i, c in enumerate(chunks, 1):
        print(f"    [{i}] score={c['score']}  [{c['source']}, {c['section']}]")
        print(f"        \"{c['text'][:80]}...\"")

    # ---- PATTERN 1: NAIVE ----
    sys_p, usr_p = build_naive_prompt(query, chunks)
    print(f"\n  --- PATTERN 1: NAIVE (no grounding) ---")
    print(f"  System prompt: \"{sys_p[:80]}...\"")
    print(f"  [No grounding rules, LLM can use training data freely]")
    answer_naive = ollama_generate(usr_p, system=sys_p, temperature=0.0)
    print(f"  ANSWER: {answer_naive[:300]}")

    # ---- PATTERN 2: GROUNDED ----
    sys_p, usr_p = build_grounded_prompt(query, chunks)
    print(f"\n  --- PATTERN 2: GROUNDED (answer only from context) ---")
    print(f"  System prompt excerpt: \"...Answer ONLY using facts from the provided context...\"")
    print(f"  [Strict rules: only context, explicit refusal, no training data]")
    answer_grounded = ollama_generate(usr_p, system=sys_p, temperature=0.0)
    print(f"  ANSWER: {answer_grounded[:300]}")

    # ---- PATTERN 3: CITED ----
    sys_p, usr_p = build_cited_prompt(query, chunks)
    print(f"\n  --- PATTERN 3: GROUNDED + CITATIONS ---")
    print(f"  System prompt excerpt: \"...cite the source as [Source: X, Section Y]...\"")
    print(f"  [Same grounding + every fact must have a traceable citation]")
    answer_cited = ollama_generate(usr_p, system=sys_p, temperature=0.0)
    print(f"  ANSWER: {answer_cited[:400]}")


# =============================================================================
# BONUS: Show the FULL prompts for one example
# =============================================================================
# This is what you'd draw on a whiteboard to explain grounding.

print(f"\n{'=' * 80}")
print("  BONUS: FULL PROMPT ANATOMY (for the baggage query)")
print("=" * 80)

sample_query = "How much checked baggage can I carry?"
sample_chunks = retrieve(sample_query, top_k=2)

for pattern_name, builder in [("NAIVE", build_naive_prompt), ("GROUNDED", build_grounded_prompt), ("CITED", build_cited_prompt)]:
    sys_p, usr_p = builder(sample_query, sample_chunks)
    print(f"\n  --- {pattern_name} PROMPT ---")
    print(f"  SYSTEM MESSAGE:")
    for line in sys_p.split("\n"):
        print(f"    | {line}")
    print(f"  USER MESSAGE:")
    for line in usr_p.split("\n"):
        print(f"    | {line}")


# =============================================================================
# TEMPERATURE EXPERIMENT
# =============================================================================
# Demonstrate why temperature=0 matters for factual answers.

print(f"\n{'=' * 80}")
print("  TEMPERATURE EXPERIMENT: same grounded prompt, different temperatures")
print("  (Factual RAG should ALWAYS use temperature=0)")
print("=" * 80)

temp_query = "What is the excess baggage charge for domestic flights?"
temp_chunks = retrieve(temp_query, top_k=2)
sys_p, usr_p = build_grounded_prompt(temp_query, temp_chunks)

for temp in [0.0, 0.5, 1.0]:
    answer = ollama_generate(usr_p, system=sys_p, temperature=temp)
    print(f"\n  temperature={temp}:")
    print(f"    {answer[:200]}")

print(f"""
  NOTE: At temperature=0, you get the same deterministic answer every time.
  At higher temperatures, the model may rephrase, add hedging, or drift
  from the context. For factual RAG, always use temperature=0.
""")


# =============================================================================
# KEY TAKEAWAYS
# =============================================================================
print("=" * 80)
print("  KEY TAKEAWAYS")
print("=" * 80)
print("""
  1. GROUNDING IS NOT OPTIONAL
     Without explicit "answer only from context" instructions, LLMs WILL
     hallucinate. They're trained to be helpful, and "helpful" means filling
     in gaps with training data -- which may be wrong.

  2. THE THREE PILLARS OF GROUNDING
     a) System prompt: "Answer ONLY from the provided context"
     b) Refusal instruction: "If context is insufficient, say so"
     c) Temperature=0: Deterministic, no creative sampling

  3. CITATIONS ADD ACCOUNTABILITY
     Requiring [Source: X, Section Y] after each fact:
     - Makes hallucination harder (LLM must invent a plausible source)
     - Makes verification easy (humans/QA can check the source)
     - Helps debug retrieval (wrong citation = wrong chunks retrieved)

  4. THE HALLUCINATION TEST
     Always test with a query whose answer is NOT in context.
     - Naive prompt: LLM invents an answer (dangerous in production)
     - Grounded prompt: LLM refuses (safe, trustworthy)

  5. PROMPT STRUCTURE MATTERS
     The system message sets the rules. The user message provides context
     + question. Never mix rules into the user message -- the LLM pays
     more attention to the system message for behavioral constraints.

  INTERVIEW ONE-LINER:
  "Grounding means instructing the LLM to answer strictly from retrieved
  context, refuse when context is insufficient, and cite sources --
  combined with temperature=0, this is the primary hallucination
  prevention in production RAG."
""")

print("=" * 80)
print("  POWERED BY: Ollama llama3.2 (generation) + nomic-embed-text (embeddings)")
print("=" * 80)
