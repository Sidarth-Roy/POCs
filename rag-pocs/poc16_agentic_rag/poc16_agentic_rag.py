"""
POC 16 -- Agentic RAG: The Agent Decides Whether / When / What to Retrieve
===========================================================================
Goal: Understand why "retrieve everything always" is wrong, and how an LLM
      router makes retrieval INTELLIGENT.

Mental model before we touch any code:
  Naive RAG (POCs 1-9) is a fixed pipeline:
    user query -> ALWAYS retrieve top-k chunks -> stuff into prompt -> generate

  This breaks in several ways:
    - "Hi, how are you?" -> retrieves chunks about baggage (irrelevant noise)
    - "What is the meaning of life?" -> retrieves chunks, hallucinates an answer
    - "Is flight 6E-2142 delayed?" -> needs an API call, not document retrieval

  Agentic RAG adds a BRAIN before the retrieval step:
    user query -> LLM ROUTER -> decides the ROUTE:
      Route A: "no_retrieval"   -> greetings, thanks (just respond directly)
      Route B: "policy_search"  -> retrieve from knowledge base (classic RAG)
      Route C: "flight_status"  -> call a real-time API (not in docs at all)
      Route D: "refuse"         -> off-topic (don't retrieve, don't hallucinate)

  +-------------+                    +------------------+
  | User Query  | ---- LLM ------>  | Router Decision  |
  +-------------+    (routing)       +------------------+
                                           |
                      +--------------------+--------------------+
                      |            |                |            |
                      v            v                v            v
                 no_retrieval  policy_search   flight_status   refuse
                 (just chat)   (embed+search)  (API call)     (decline)
                      |            |                |            |
                      v            v                v            v
                  LLM answer   CRAG check       Format data   Polite
                               score < 0.45?    from API      decline
                               -> refuse!          |
                                   |               v
                                   v          LLM answer
                              LLM answer
                              (grounded)

  The CRAG (Corrective RAG) check is crucial: even when retrieval IS the right
  route, if the retrieved chunks score below a threshold, the agent REFUSES
  instead of hallucinating. This is the "quality gate" that prevents the worst
  RAG failure: confidently wrong answers from irrelevant chunks.

Naive RAG vs Agentic RAG comparison:
  +---------------------+---------------------------+-----------------------------+
  | Aspect              | Naive RAG                 | Agentic RAG                 |
  +---------------------+---------------------------+-----------------------------+
  | Retrieval trigger   | ALWAYS retrieves          | LLM decides IF to retrieve  |
  | Off-topic handling  | Retrieves + hallucinates  | Refuses cleanly             |
  | Greetings           | Retrieves noise           | Skips retrieval, chats      |
  | Real-time data      | Cannot handle (not in DB) | Routes to API call          |
  | Low-quality chunks  | Uses them anyway          | CRAG gate: refuse if poor   |
  | Latency (greetings) | Slow (embed + search)     | Fast (no retrieval needed)  |
  | Cost (greetings)    | Wastes embedding tokens   | Zero retrieval cost         |
  +---------------------+---------------------------+-----------------------------+

Powered by: Ollama llama3.2 (routing + generation) + nomic-embed-text (embeddings)

Run:
    ollama pull llama3.2
    ollama pull nomic-embed-text
    python poc16_agentic_rag.py
"""

import sys, json, re
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")

import numpy as np
from ollama_utils import (
    ollama_generate,
    ollama_embed,
    ollama_embed_batch,
    cosine_similarity,
)


# ──────────────────────────────────────────────────────────────────────────────
# PART 1 -- Knowledge Base + Embedding Index
# ──────────────────────────────────────────────────────────────────────────────
# This is the same vector index from earlier POCs. In production this would be
# Chroma, Pinecone, pgvector, or FAISS. The embedding math is identical.
#
# We embed all policy documents ONCE at startup (index time).
# At query time, we embed the query and compute cosine similarity.

POLICY_DOCS = [
    {"text": "Checked baggage allowance is 15 kg for economy and 25 kg for business class.",
     "source": "baggage_policy", "section": "allowance"},
    {"text": "Excess baggage is charged at INR 500 per kg for domestic flights and INR 750 for international.",
     "source": "baggage_policy", "section": "excess"},
    {"text": "You can cancel your booking and receive a full refund within 24 hours of purchase.",
     "source": "cancellation_policy", "section": "24h_rule"},
    {"text": "Flexi Plus fare bookings can be cancelled with zero penalty at any time before departure.",
     "source": "cancellation_policy", "section": "flexi_plus"},
    {"text": "Pets under 8 kg including carrier are allowed in the cabin. Service animals fly free with documentation.",
     "source": "pet_policy", "section": "cabin_pets"},
    {"text": "Flight delays over 2 hours qualify for a complimentary meal voucher at the airport.",
     "source": "delay_policy", "section": "2h_rule"},
    {"text": "Flight delays over 4 hours qualify for INR 5000 compensation or free rebooking on the next available flight.",
     "source": "delay_policy", "section": "4h_rule"},
    {"text": "Online check-in opens 48 hours before departure and closes 60 minutes prior to scheduled departure.",
     "source": "checkin_policy", "section": "timing"},
]

print("Embedding policy documents with nomic-embed-text...")
doc_texts = [d["text"] for d in POLICY_DOCS]
doc_vectors = ollama_embed_batch(doc_texts)    # shape: (8, 768)
print(f"Indexed {len(POLICY_DOCS)} documents. Embedding matrix: {doc_vectors.shape}\n")


# ──────────────────────────────────────────────────────────────────────────────
# PART 2 -- Retrieval Function (same as POC 1, the atom of RAG)
# ──────────────────────────────────────────────────────────────────────────────
# embed query -> cosine similarity against all doc vectors -> return top-k
# The key difference in Agentic RAG: this function is NOT always called.
# The router decides WHETHER to call it.

def search_policies(query: str, top_k: int = 2) -> list:
    """
    Semantic search over policy documents.
    Returns top-k results with scores for CRAG quality gating.
    """
    q_vec = ollama_embed(query)
    scores = [(i, cosine_similarity(q_vec, dv)) for i, dv in enumerate(doc_vectors)]
    scores.sort(key=lambda x: x[1], reverse=True)
    return [
        {
            "text": POLICY_DOCS[i]["text"],
            "source": POLICY_DOCS[i]["source"],
            "section": POLICY_DOCS[i]["section"],
            "score": round(s, 4),
        }
        for i, s in scores[:top_k]
    ]


# ──────────────────────────────────────────────────────────────────────────────
# PART 3 -- Flight Status API (real-time data, NOT in documents)
# ──────────────────────────────────────────────────────────────────────────────
# This proves why Agentic RAG matters: some queries need live data from an API,
# not static documents. Naive RAG would retrieve irrelevant chunks and hallucinate.

FLIGHT_STATUS_DB = {
    "6E-2142": {"flight": "6E-2142", "route": "DEL -> BOM", "status": "Delayed",
                "delay_minutes": 45, "gate": "B12", "departure": "07:15", "revised": "08:00"},
    "6E-1876": {"flight": "6E-1876", "route": "DEL -> BOM", "status": "On Time",
                "delay_minutes": 0, "gate": "A5", "departure": "09:15", "revised": "09:15"},
    "6E-3301": {"flight": "6E-3301", "route": "BLR -> HYD", "status": "On Time",
                "delay_minutes": 0, "gate": "C7", "departure": "14:00", "revised": "14:00"},
}

def check_flight_status(flight_number: str) -> dict:
    """Simulates real-time flight status API call."""
    return FLIGHT_STATUS_DB.get(flight_number, {"error": f"Flight {flight_number} not found"})


# ──────────────────────────────────────────────────────────────────────────────
# PART 4 -- LLM-Powered Router (the "brain" of Agentic RAG)
# ──────────────────────────────────────────────────────────────────────────────
# The router is an LLM call that classifies the query into a route.
# This replaces hardcoded if/else rules with semantic understanding.
#
# Why LLM routing instead of keyword rules?
#   - "Can Whiskers come along?" -> pet_policy (no keyword "pet" in query!)
#   - "Is 6E-2142 running late?" -> flight_status ("late" != "delayed")
#   - "Yo what's good" -> no_retrieval (slang greeting)
#   A keyword router would miss all of these. The LLM understands intent.
#
# The router also outputs a refined search_query for policy_search.
# "Can I get my money back?" -> search_query: "cancellation refund policy"
# This query rewriting improves retrieval quality significantly.

ROUTER_PROMPT = """You are a query router for IndiGo Airlines' support system.
Given a user query, decide the best processing route.

Available routes:
- "no_retrieval": greetings, thanks, small talk, or questions you can answer from general knowledge
- "policy_search": questions about airline policies (baggage, cancellation, delays, pets, check-in, fees)
- "flight_status": real-time flight status queries (user mentions a flight number like 6E-XXXX)
- "refuse": questions completely unrelated to airline services (cooking, sports, politics, etc.)

User query: {query}

Respond in ONLY this JSON format, nothing else:
{{"route": "<route_name>", "reason": "<one sentence why>", "search_query": "<refined query for policy_search, or empty string>"}}"""


def route_query(query: str) -> dict:
    """
    LLM-powered router: classifies user query into processing route.
    Returns: {"route": str, "reason": str, "search_query": str}
    """
    raw = ollama_generate(ROUTER_PROMPT.format(query=query), temperature=0.0)
    try:
        start = raw.index("{")
        end = raw.rindex("}") + 1
        return json.loads(raw[start:end])
    except (ValueError, json.JSONDecodeError):
        # Fallback to policy_search if router output is malformed
        return {"route": "policy_search", "reason": "Router JSON parse fallback", "search_query": query}


# ──────────────────────────────────────────────────────────────────────────────
# PART 5 -- CRAG (Corrective RAG) Quality Gate
# ──────────────────────────────────────────────────────────────────────────────
# Even when policy_search is the right route, the retrieved chunks might be
# irrelevant (low cosine similarity). CRAG checks the quality BEFORE generation:
#
#   if best_chunk_score < THRESHOLD:
#       -> REFUSE instead of generating from garbage context
#       -> "I don't have specific information about that."
#
#   if best_chunk_score >= THRESHOLD:
#       -> proceed with normal RAG generation
#
# This prevents the worst RAG failure: the model confidently generating an
# answer from irrelevant chunks. Users trust confident wrong answers more
# than they trust "I don't know" -- making this gate critical for trust.
#
# Threshold tuning:
#   0.40 = permissive (more answers, more risk of hallucination)
#   0.50 = moderate (good balance for production)
#   0.60 = strict (fewer answers, very low hallucination risk)
#
# In production you'd tune this on your eval set (POC 11/12).

CRAG_THRESHOLD = 0.45


# Generation prompt -- grounded answer from retrieved context
ANSWER_PROMPT = """You are IndiGo Airlines' customer support assistant.
Answer the user's question ONLY from the provided context.
If the context doesn't contain enough information, say so honestly.
Be concise and helpful.

Context:
{context}

Question: {query}

Answer:"""


# ──────────────────────────────────────────────────────────────────────────────
# PART 6 -- The Agentic RAG Pipeline
# ──────────────────────────────────────────────────────────────────────────────
# This orchestrates the full flow:
#   1. Router decides the route (LLM call #1)
#   2. Execute the route:
#      - no_retrieval: direct LLM response (LLM call #2)
#      - policy_search: embed + retrieve + CRAG check + generate (LLM call #2)
#      - flight_status: API call + format with LLM (LLM call #2)
#      - refuse: static decline (no LLM call)
#
# Notice: at most 2 LLM calls per query. Naive RAG also uses ~2 calls
# (embed + generate), but wastes the embedding call on greetings/off-topic.

def run_agentic_rag(query: str):
    """Full Agentic RAG pipeline: route -> execute -> answer."""
    print(f"\n  QUERY: {query}")

    # ── Step 1: LLM routes the query ──
    decision = route_query(query)
    route = decision.get("route", "policy_search")
    reason = decision.get("reason", "N/A")
    search_query = decision.get("search_query", "") or query

    print(f"  [ROUTER] route = {route}")
    print(f"  [ROUTER] reason = {reason}")

    # ── Step 2: Execute based on route ──

    if route == "no_retrieval":
        # Greetings, thanks, general chat -- no retrieval needed
        # This saves an embedding call + vector search (faster + cheaper)
        answer = ollama_generate(
            f"You are IndiGo Airlines' friendly assistant. Respond briefly and naturally to: {query}",
            temperature=0.3,
        )
        print(f"  [NO RETRIEVAL] Direct response (saved embedding + search cost)")
        print(f"  ANSWER: {answer[:250]}")

    elif route == "policy_search":
        # Classic RAG path, but with query rewriting + CRAG quality gate
        print(f"  [RETRIEVAL] Searching for: '{search_query}'")
        results = search_policies(search_query)

        for i, r in enumerate(results, 1):
            print(f"    [{i}] score={r['score']}  [{r['source']}/{r['section']}]")
            print(f"        {r['text'][:70]}...")

        # ── CRAG quality gate ──
        best_score = results[0]["score"] if results else 0.0
        if best_score < CRAG_THRESHOLD:
            print(f"  [CRAG] Best score {best_score} < threshold {CRAG_THRESHOLD}")
            print(f"  [CRAG] REFUSING to generate -- chunks are not relevant enough.")
            print(f"  ANSWER: I don't have specific information about that in my knowledge base. "
                  f"Please contact IndiGo support at 0124-6173838.")
        else:
            # Chunks are good -- generate grounded answer
            context = "\n".join(f"- {r['text']}" for r in results)
            answer = ollama_generate(
                ANSWER_PROMPT.format(context=context, query=query),
                temperature=0.0,
            )
            print(f"  [CRAG] Best score {best_score} >= threshold {CRAG_THRESHOLD} -- generating.")
            print(f"  ANSWER: {answer[:300]}")

    elif route == "flight_status":
        # Real-time data route -- NOT in documents, needs API call
        flight_match = re.search(r"6E-\d+", query)
        if flight_match:
            flight_num = flight_match.group()
            status = check_flight_status(flight_num)
            print(f"  [API CALL] check_flight_status('{flight_num}')")
            print(f"  [API RESULT] {json.dumps(status)}")

            if "error" in status:
                print(f"  ANSWER: {status['error']}")
            else:
                answer = ollama_generate(
                    f"You are IndiGo Airlines support. A passenger asked: \"{query}\"\n\n"
                    f"Flight status data: {json.dumps(status)}\n\n"
                    f"Give a brief, helpful status update.",
                    temperature=0.0,
                )
                print(f"  ANSWER: {answer[:300]}")
        else:
            print(f"  ANSWER: Please provide a flight number (e.g., 6E-2142) so I can check the status.")

    elif route == "refuse":
        # Off-topic -- decline politely without retrieving or generating
        # This is critical: naive RAG would retrieve irrelevant chunks and hallucinate
        print(f"  [REFUSE] Off-topic query. No retrieval, no generation.")
        print(f"  ANSWER: I'm an IndiGo Airlines assistant and can only help with "
              f"flight bookings, policies, and travel-related questions.")

    else:
        print(f"  [UNKNOWN ROUTE] '{route}' -- falling back to policy search")


# ──────────────────────────────────────────────────────────────────────────────
# PART 7 -- Run Test Queries
# ──────────────────────────────────────────────────────────────────────────────
# Each query tests a different route:
#   1. Greeting -> no_retrieval (should NOT waste an embedding call)
#   2. Policy question -> policy_search (classic RAG with CRAG gate)
#   3. Flight status -> flight_status (API call, not in documents)
#   4. Off-topic -> refuse (decline cleanly, no hallucination)
#   5. Pet question -> policy_search (tests query rewriting)

if __name__ == "__main__":
    print("=" * 78)
    print("POC 16 -- AGENTIC RAG: LLM ROUTES, RETRIEVES, AND QUALITY-GATES")
    print("The LLM decides WHETHER to retrieve, not just WHAT to retrieve.")
    print("=" * 78)

    queries = [
        "Hi, how are you doing today?",                       # -> no_retrieval
        "What is the baggage allowance for economy class?",    # -> policy_search (high score)
        "Is flight 6E-2142 on time?",                         # -> flight_status (API)
        "What is the capital of France?",                      # -> refuse (off-topic)
        "Can I bring my pet cat on an IndiGo flight?",         # -> policy_search (pet policy)
    ]

    for q in queries:
        print(f"\n{'=' * 78}")
        run_agentic_rag(q)

    # ──────────────────────────────────────────────────────────────────────────
    # PART 8 -- Advanced RAG Patterns (name-drop in interviews)
    # ──────────────────────────────────────────────────────────────────────────
    print(f"\n{'=' * 78}")
    print("ADVANCED RAG PATTERNS")
    print("=" * 78)
    print("""
  This POC implements Agentic RAG with CRAG. Here are related patterns:

  1. SELF-RAG (Self-Reflective RAG)
     The LLM generates an answer, then JUDGES its own output:
     "Is my answer faithful to the context? Did I hallucinate?"
     If it fails self-check, it retrieves more chunks and retries.
     Paper: Asai et al., 2023

  2. CRAG (Corrective RAG) -- implemented above
     After retrieval, score the chunks. If scores are low:
       - Try a web search as fallback
       - Or refuse instead of hallucinating
     Paper: Yan et al., 2024

  3. ADAPTIVE RAG
     Classifies query complexity FIRST:
       Simple -> direct LLM (no retrieval)
       Medium -> single retrieval + generate
       Complex -> multi-step retrieval (like ReAct, POC 15)
     Adapts the pipeline depth to query difficulty.

  4. MODULAR RAG
     Treats each RAG component as a swappable module:
       Retriever, Reranker, Generator, Router, Memory
     Mix and match modules for different use cases.
     This is what LangGraph enables with its graph-based architecture.
""")

    # ──────────────────────────────────────────────────────────────────────────
    # KEY TAKEAWAYS -- what to say in the interview
    # ──────────────────────────────────────────────────────────────────────────
    print("=" * 78)
    print("KEY TAKEAWAYS")
    print("=" * 78)
    print("""
  1. NAIVE RAG retrieves on every query. Agentic RAG uses an LLM router to
     decide WHETHER to retrieve, WHAT to search for, and WHICH data source
     to use (documents vs API vs direct response).

  2. The ROUTER is an LLM call that classifies the query into a route.
     It also rewrites the query for better retrieval ("Can I get money back?"
     -> "cancellation refund policy"). This alone improves recall 10-20%.

  3. CRAG (Corrective RAG) adds a QUALITY GATE after retrieval:
     if the best chunk's similarity score is below a threshold, REFUSE
     instead of generating from garbage context. This prevents the worst
     RAG failure: confidently wrong answers from irrelevant chunks.

  4. The REFUSE route is a feature, not a bug. "I don't know" is always
     better than a hallucinated answer. Users lose trust from one wrong
     answer more than from ten "I don't know" responses.

  5. For real-time data (flight status), you NEED a non-retrieval route.
     Documents are static snapshots. Live data requires API calls.
     Agentic RAG handles both under one unified routing framework.

  Interview one-liner:
    "I added an LLM router in front of retrieval so the agent decides the
     route -- greetings skip retrieval, policy questions go through CRAG-gated
     vector search, flight status hits a live API, and off-topic queries get
     a clean refusal instead of a hallucinated answer."
""")
