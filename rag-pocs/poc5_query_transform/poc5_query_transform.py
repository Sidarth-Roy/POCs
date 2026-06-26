"""
POC 5 -- Query Transformation Techniques for RAG
=================================================

WHY THIS POC EXISTS:
    In a naive RAG pipeline, the user's raw query is embedded and compared
    against document embeddings via cosine similarity. This works fine when
    the query is well-formed and specific, but REAL user queries are messy:

        - VAGUE:      "flight issues"           (too broad, matches everything weakly)
        - SYNONYMS:   "get my money back"        (user says "money back", docs say "refund")
        - CASUAL:     "guitar on plane"           (short slang vs. formal policy language)
        - COMPOUND:   "Can I bring food AND take my guitar?"  (two questions smashed together)

    Query Transformation sits BETWEEN the user and the retriever. An LLM
    rewrites/expands/splits the query BEFORE embedding, so the vector search
    sees a query that is closer to how the documents are actually written.

    Pipeline with query transform:
        User Query --> [LLM Transform] --> Transformed Query --> Embed --> Vector Search --> Docs --> LLM Answer

    Pipeline WITHOUT (naive):
        User Query --> Embed --> Vector Search --> Docs --> LLM Answer

COST TRADEOFF:
    Every technique below adds AT LEAST one extra LLM call before retrieval.
    In production with GPT-4 / Claude, that's real money and latency:
        - Query Rewriting:    +1 LLM call
        - Multi-Query:        +1 LLM call + N extra embedding calls + N extra retrievals
        - HyDE:               +1 LLM call + 1 extra embedding call
        - Decomposition:      +1 LLM call + N extra retrievals
    You don't use all four at once. Pick the one that matches your failure mode.

WHEN TO USE WHICH:
    | Failure Mode                        | Technique         | Why It Helps                              |
    |-------------------------------------|-------------------|-------------------------------------------|
    | User query is vague / too short     | Query Rewriting   | LLM expands intent into specific terms    |
    | Vocabulary mismatch / synonyms      | Multi-Query       | Multiple phrasings cover synonym space    |
    | Query style != document style       | HyDE              | Embed a doc-like text, not a question     |
    | User asks multiple things at once   | Decomposition     | Split into focused sub-queries            |

OLLAMA BACKEND:
    We use Ollama running locally:
        - Generation model: llama3.2 (3B params, ~2 GB) -- does all the rewriting/generation
        - Embedding model:  nomic-embed-text (137M params, 768-dim vectors)
    In production you'd swap llama3.2 for GPT-4 / Claude for higher quality transforms,
    but the TECHNIQUE is identical -- only the model endpoint changes.

Run:
    cd d:/AeroStream-Ops/rag-pocs/poc5_query_transform
    python poc5_query_transform.py

Prerequisites:
    ollama pull llama3.2
    ollama pull nomic-embed-text
"""

import sys
import numpy as np

# ---------------------------------------------------------------------------
# PATH SETUP: ollama_utils.py lives in the parent rag-pocs/ directory.
# We add it to sys.path so we can import shared Ollama helper functions.
# In a real project you'd use a proper package structure, but for POCs
# this keeps things simple -- one shared utility, many POC folders.
# ---------------------------------------------------------------------------
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")

from ollama_utils import ollama_generate, ollama_embed, ollama_embed_batch, cosine_similarity
# ollama_generate: sends a prompt to llama3.2 via Ollama and returns the text response.
# ollama_embed:    embeds a single string into a 768-dim vector via nomic-embed-text.
# ollama_embed_batch: embeds a list of strings in one call (more efficient).
# cosine_similarity: dot(a,b) / (||a|| * ||b||), the standard similarity metric for dense retrieval.


# ===========================================================================
# DOCUMENT CORPUS -- Airline FAQ snippets
# ===========================================================================
# In production this would be a vector database (Pinecone, Weaviate, Qdrant, pgvector).
# Here we keep 10 docs in memory to focus on the query transformation concepts.
# Notice the docs are written in FORMAL policy language -- this is the style mismatch
# that makes casual user queries retrieve poorly.
# ===========================================================================

DOCUMENTS = [
    "Checked baggage allowance is 15 kg for economy class and 25 kg for business class.",
    "You can cancel your booking and receive a full refund within 24 hours of purchase.",
    "Pets are allowed in the cabin if they are under 8 kg including the carrier.",
    "Online check-in opens 48 hours before departure and closes 60 minutes prior.",
    "Musical instruments may be carried in the cabin if they fit in the overhead bin.",
    "Lost baggage claims must be filed within 4 hours of arrival at the baggage desk.",
    "Passengers affected by flight delays exceeding 4 hours may request compensation.",
    "Food items are permitted in cabin baggage subject to security screening requirements.",
    "The cancellation penalty for Flexi Plus fare bookings is zero.",
    "Excess baggage is charged at INR 500 per kg for domestic flights.",
]

# ---------------------------------------------------------------------------
# EMBED ALL DOCUMENTS ONCE
# ---------------------------------------------------------------------------
# This is the "indexing" step. In production you'd do this offline and store
# vectors in a DB. Here we do it at startup. nomic-embed-text produces 768-dim
# vectors. The shape will be (10, 768).
# ---------------------------------------------------------------------------
print("=" * 78)
print("INDEXING: Embedding all 10 airline FAQ documents via nomic-embed-text...")
print("=" * 78)
doc_vecs = ollama_embed_batch(DOCUMENTS)
print(f"  Done. Document matrix shape: {doc_vecs.shape}  (10 docs x 768 dimensions)\n")


# ===========================================================================
# HELPER FUNCTIONS
# ===========================================================================

def retrieve(query: str, top_k: int = 3) -> list[dict]:
    """
    Core retrieval: embed the query, compute cosine similarity against all
    document vectors, return top-k results sorted by score.

    This is the simplest possible retriever -- no ANN index, no filtering,
    just brute-force cosine similarity. Fine for 10 docs; in production
    you'd use HNSW (via Qdrant/Pinecone) for sub-millisecond search over
    millions of vectors.
    """
    q_vec = ollama_embed(query)
    scored = []
    for i, dv in enumerate(doc_vecs):
        sim = cosine_similarity(q_vec, dv)
        scored.append((i, sim))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [{"rank": rank + 1, "score": round(s, 4), "text": DOCUMENTS[i]}
            for rank, (i, s) in enumerate(scored[:top_k])]


def print_results(results: list[dict], label: str = "") -> None:
    """Pretty-print retrieval results with scores."""
    if label:
        print(f"  {label}")
    for r in results:
        # Truncate long docs for readability
        text_preview = r["text"][:80] + ("..." if len(r["text"]) > 80 else "")
        print(f"    [{r['rank']}] score={r['score']:.4f}  {text_preview}")


def section_header(title: str) -> None:
    """Print a section divider."""
    print(f"\n{'=' * 78}")
    print(f"  {title}")
    print(f"{'=' * 78}")


# ===========================================================================
#
# TECHNIQUE 1: QUERY REWRITING
#
# ===========================================================================
#
# WHAT: The LLM takes a vague/short user query and rewrites it into a more
#       specific, search-friendly version BEFORE we embed and retrieve.
#
# WHY IT WORKS:
#       Embedding models map text into vector space. Vague queries like
#       "flight issues" land in a broad region of that space, weakly similar
#       to many documents but strongly similar to none. A rewritten query
#       like "flight delay compensation and refund policy" contains the
#       specific terms that push the embedding closer to the relevant docs.
#
# PRODUCTION PROMPT (what you'd send to GPT-4 / Claude):
#       "You are a search query optimizer for an airline customer support system.
#        Rewrite the following vague user query into a specific, detailed search
#        query that would match FAQ documents. Preserve the user's intent.
#        Return ONLY the rewritten query, nothing else.
#        User query: {query}"
#
# WHEN TO USE:
#       - User queries are consistently vague or too short (1-3 words)
#       - You see low retrieval scores across the board
#       - Your users are non-technical and don't know the right terminology
#
# COST: +1 LLM call before retrieval. Cheapest transform technique.
#
# ===========================================================================

section_header("TECHNIQUE 1: QUERY REWRITING")
print()
print("  PROBLEM: User types 'flight issues' -- too vague for vector search.")
print("  SOLUTION: LLM rewrites it into specific, search-friendly language.\n")

original_query = "flight issues"

# --- STEP 1: Retrieve with the RAW query (to show the problem) ---
print(f"  Original query: '{original_query}'")
raw_results = retrieve(original_query)
print_results(raw_results, label="BEFORE (raw query results):")

# --- STEP 2: LLM rewrites the query ---
# We use temperature=0.0 for deterministic output -- we want one clear rewrite,
# not creative variations (that's what Multi-Query is for).
rewrite_prompt = (
    "You are a search query optimizer for an airline customer support FAQ system. "
    "Rewrite the following vague user query into a specific, detailed search query "
    "that would match FAQ documents about airline policies. "
    "Preserve the user's intent but add relevant specific terms. "
    "Return ONLY the rewritten query, no explanation.\n\n"
    f"User query: {original_query}"
)

rewritten_query = ollama_generate(rewrite_prompt, temperature=0.0).strip().strip('"')

print(f"\n  Rewritten query: '{rewritten_query}'")

# --- STEP 3: Retrieve with the REWRITTEN query ---
rewritten_results = retrieve(rewritten_query)
print_results(rewritten_results, label="AFTER (rewritten query results):")

print("\n  OBSERVATION: The rewritten query contains specific airline terms (delay,")
print("  compensation, baggage, etc.) that push the embedding closer to relevant docs.")
print("  Compare the top scores BEFORE vs AFTER -- the rewritten query should have")
print("  higher similarity to the most relevant documents.")


# ===========================================================================
#
# TECHNIQUE 2: MULTI-QUERY EXPANSION
#
# ===========================================================================
#
# WHAT: The LLM generates N different phrasings of the same question.
#       We run retrieval for EACH variant, then UNION the results.
#
# WHY IT WORKS:
#       Different phrasings land in different regions of embedding space.
#       "Can I get my money back?" and "What is the refund policy?" are
#       semantically similar to humans, but their embeddings may differ
#       enough that one retrieves doc X while the other retrieves doc Y.
#       By searching with all variants, we cast a wider net.
#
#       Think of it as "query-time data augmentation" -- same idea as
#       augmenting training data, but applied to the query instead.
#
# PRODUCTION PROMPT:
#       "Generate 3 different phrasings of the following question.
#        Each phrasing should use different vocabulary and sentence structure
#        but preserve the original meaning. Return ONLY the 3 questions,
#        one per line, no numbering.
#        Original question: {query}"
#
# WHEN TO USE:
#       - Vocabulary mismatch is the main failure mode (users say "money back",
#         docs say "refund"; users say "cancel", docs say "cancellation penalty")
#       - Recall matters more than precision (you'd rather show 5 semi-relevant
#         docs than miss the 1 perfect doc)
#       - You're building a support chatbot where users phrase things many ways
#
# COST: +1 LLM call + N extra embed calls + N extra retrieval passes.
#       Most expensive technique in terms of latency. Consider caching.
#
# ===========================================================================

section_header("TECHNIQUE 2: MULTI-QUERY EXPANSION")
print()
print("  PROBLEM: 'Can I get my money back?' uses casual language.")
print("  The docs say 'refund' and 'cancellation penalty' -- vocabulary mismatch.")
print("  SOLUTION: LLM generates multiple phrasings to cover the synonym space.\n")

original_query = "Can I get my money back?"

# --- STEP 1: Show results with just the original query ---
print(f"  Original query: '{original_query}'")
raw_results = retrieve(original_query)
print_results(raw_results, label="BEFORE (single query results):")

# --- STEP 2: LLM generates variant phrasings ---
multiquery_prompt = (
    "Generate 3 different phrasings of the following question for searching an "
    "airline FAQ knowledge base. Each phrasing should use different vocabulary "
    "and sentence structure but preserve the original meaning. "
    "Return ONLY the 3 questions, one per line, no numbering or bullets.\n\n"
    f"Original question: {original_query}"
)

raw_variants = ollama_generate(multiquery_prompt, temperature=0.3)

# Parse the LLM output: split by newlines, strip numbering artifacts
variant_lines = [
    line.strip().lstrip("0123456789.-) ")
    for line in raw_variants.strip().split("\n")
    if line.strip() and len(line.strip()) > 5  # skip empty or trivially short lines
][:3]  # take at most 3 variants

# The full query set = original + variants
all_queries = [original_query] + variant_lines

print(f"\n  All queries to search with:")
for i, q in enumerate(all_queries):
    tag = "ORIGINAL" if i == 0 else f"VARIANT {i}"
    print(f"    [{tag}] '{q}'")

# --- STEP 3: Retrieve for EACH query, UNION the results ---
# The union step is critical: we deduplicate by document text so each doc
# appears at most once, keeping the highest score it received across all queries.
seen_texts = set()
union_results = []

for query_variant in all_queries:
    variant_hits = retrieve(query_variant, top_k=2)  # top-2 per variant
    for hit in variant_hits:
        if hit["text"] not in seen_texts:
            seen_texts.add(hit["text"])
            union_results.append(hit)

# Re-rank the union by score (highest first) and re-number ranks
union_results.sort(key=lambda x: x["score"], reverse=True)
for i, r in enumerate(union_results):
    r["rank"] = i + 1

print(f"\n  AFTER (union of {len(all_queries)} queries): {len(union_results)} unique docs retrieved")
print_results(union_results, label="Union results:")

print(f"\n  OBSERVATION: With 1 query we got 3 docs. With {len(all_queries)} queries we got")
print(f"  {len(union_results)} unique docs -- higher recall. The variants that used words like")
print("  'refund' or 'cancellation' likely pulled in docs the original missed.")


# ===========================================================================
#
# TECHNIQUE 3: HyDE (Hypothetical Document Embeddings)
#
# ===========================================================================
#
# WHAT: Instead of embedding the QUESTION, we ask the LLM to generate a
#       hypothetical ANSWER document, then embed THAT and search with it.
#
# WHY IT WORKS:
#       This is the most counterintuitive technique. The key insight is about
#       EMBEDDING SPACE GEOMETRY:
#
#       - Questions and documents live in different regions of embedding space.
#         "guitar on plane" (question-style) and "Musical instruments may be
#         carried in the cabin" (document-style) are semantically related but
#         stylistically different. Their embeddings may not be as close as
#         two document-style texts would be.
#
#       - If we generate a hypothetical document that LOOKS like what the
#         answer would look like, its embedding lands in the DOCUMENT region
#         of vector space, much closer to the actual documents.
#
#       - The hypothetical doc doesn't need to be CORRECT! It just needs to
#         be in the right style and use the right vocabulary. Even a hallucinated
#         answer will embed near the real documents about that topic.
#
#       In short: HyDE converts the problem from QUERY-to-DOC similarity
#       (cross-style) to DOC-to-DOC similarity (same-style), which embeddings
#       handle much better.
#
# PRODUCTION PROMPT:
#       "Write a short airline FAQ answer paragraph about: {query}
#        Write as if from an official airline policy document.
#        Use formal language. One paragraph only."
#
# WHEN TO USE:
#       - Your queries are casual/conversational but your docs are formal
#       - Query-to-doc similarity scores are consistently low even for
#         clearly relevant documents
#       - You're searching over technical/legal/medical documents where
#         the "language register" differs sharply from how users ask
#
# COST: +1 LLM call (to generate hypothetical doc) + 1 embed call.
#       Similar cost to Query Rewriting but works on a different failure mode.
#
# ACADEMIC REFERENCE:
#       Gao et al., 2022 -- "Precise Zero-Shot Dense Retrieval without
#       Relevance Labels" (the original HyDE paper)
#
# ===========================================================================

section_header("TECHNIQUE 3: HyDE (Hypothetical Document Embeddings)")
print()
print("  PROBLEM: 'guitar on plane' is casual short-hand.")
print("  The matching doc is formal: 'Musical instruments may be carried in the cabin...'")
print("  Query-style and doc-style text embed differently.")
print("  SOLUTION: Generate a hypothetical doc, embed THAT instead of the query.\n")

original_query = "guitar on plane"

# --- STEP 1: Show results with the raw query (query-to-doc similarity) ---
print(f"  Original query: '{original_query}'")
raw_results = retrieve(original_query)
print_results(raw_results, label="BEFORE (query-to-doc similarity):")

# --- STEP 2: LLM generates a hypothetical answer document ---
# The prompt asks for formal airline-policy-style text.
# The LLM might hallucinate details -- that's FINE for HyDE.
# We only care about the embedding being in the right neighborhood.
hyde_prompt = (
    "Write a short airline policy paragraph that answers this question: "
    f"{original_query}\n"
    "Write as if from an official airline policy document. Use formal language. "
    "One paragraph only, no headers or bullet points."
)

hyde_doc = ollama_generate(hyde_prompt, temperature=0.3).strip()

print(f"\n  Hypothetical document generated by LLM:")
# Print the hypothetical doc wrapped for readability
for i in range(0, len(hyde_doc), 75):
    prefix = "    " if i == 0 else "      "
    print(f"{prefix}'{hyde_doc[i:i+75]}'")

# --- STEP 3: Embed the HYPOTHETICAL DOC (not the query!) and search ---
# This is the core HyDE trick: we embed a document-style text and compare
# it against our document vectors. This is doc-to-doc similarity, which
# embedding models handle much better than query-to-doc.
hyde_vec = ollama_embed(hyde_doc)

# Manual retrieval using the HyDE vector (not going through retrieve() because
# we already have the vector and don't want to re-embed)
scored = []
for i, dv in enumerate(doc_vecs):
    sim = cosine_similarity(hyde_vec, dv)
    scored.append((i, sim))
scored.sort(key=lambda x: x[1], reverse=True)
hyde_results = [{"rank": rank + 1, "score": round(s, 4), "text": DOCUMENTS[i]}
                for rank, (i, s) in enumerate(scored[:3])]

print_results(hyde_results, label="\n  AFTER (doc-to-doc similarity via HyDE):")

print("\n  OBSERVATION: HyDE shifts the search from 'question vs document' to")
print("  'document vs document'. The hypothetical doc uses formal terms like")
print("  'musical instruments', 'cabin', 'overhead bin' -- same vocabulary as")
print("  the real FAQ. Even if the generated doc has wrong facts, its EMBEDDING")
print("  lands near the correct documents in vector space.")


# ===========================================================================
#
# TECHNIQUE 4: QUERY DECOMPOSITION
#
# ===========================================================================
#
# WHAT: The LLM splits a compound/multi-part question into independent
#       sub-questions. We retrieve separately for each sub-question.
#
# WHY IT WORKS:
#       When a user asks "Can I bring food AND take my guitar?", the embedding
#       of the full question is a BLEND of both topics. It lands somewhere
#       between the food docs and the instrument docs in vector space,
#       potentially not close enough to either. By decomposing into:
#           Q1: "Can I bring food on the plane?"
#           Q2: "Can I take my guitar on the plane?"
#       each sub-query embedding is focused on ONE topic and retrieves
#       the most relevant doc for that specific aspect.
#
# PRODUCTION PROMPT:
#       "The following user question contains multiple parts.
#        Decompose it into independent sub-questions that can each be
#        answered separately. Return ONLY the sub-questions, one per line.
#        User question: {query}"
#
# WHEN TO USE:
#       - Users frequently ask compound questions (especially in chat UIs)
#       - Your retriever returns mediocre results for long questions
#       - You need to answer EACH part of a multi-part question separately
#         (e.g., a customer service bot that must address all concerns)
#
# COST: +1 LLM call (decomposition) + N embed calls + N retrieval passes.
#       Often combined with a final LLM call to synthesize sub-answers
#       into one coherent response.
#
# RELATED TECHNIQUE:
#       "Chain-of-Thought Retrieval" (Least-to-Most prompting) -- a more
#       advanced version where sub-questions are answered in order, with
#       each answer feeding into the next retrieval. Useful for multi-hop
#       reasoning but adds even more latency.
#
# ===========================================================================

section_header("TECHNIQUE 4: QUERY DECOMPOSITION")
print()
print("  PROBLEM: 'Can I bring food on the plane, and can I also take my guitar?'")
print("  This is TWO questions mashed together. The embedding is a blend of both")
print("  topics, landing in no-man's-land between food docs and instrument docs.")
print("  SOLUTION: LLM decomposes into independent sub-questions, retrieve for each.\n")

compound_query = "Can I bring food on the plane, and can I also take my guitar?"

# --- STEP 1: Show results with the compound query ---
print(f"  Compound query: '{compound_query}'")
compound_results = retrieve(compound_query)
print_results(compound_results, label="BEFORE (compound query -- blended embedding):")

# --- STEP 2: LLM decomposes into sub-questions ---
decompose_prompt = (
    "The following user question contains multiple parts. "
    "Decompose it into independent sub-questions that can each be answered "
    "separately by searching an airline FAQ. "
    "Return ONLY the sub-questions, one per line, no numbering.\n\n"
    f"User question: {compound_query}"
)

raw_decomposition = ollama_generate(decompose_prompt, temperature=0.0)

# Parse sub-questions from LLM output
sub_questions = [
    line.strip().lstrip("0123456789.-) ")
    for line in raw_decomposition.strip().split("\n")
    if line.strip() and "?" in line  # only keep lines that look like questions
][:3]  # safety cap

print(f"\n  LLM decomposed into {len(sub_questions)} sub-questions:")
for i, sq in enumerate(sub_questions, 1):
    print(f"    Sub-Q {i}: '{sq}'")

# --- STEP 3: Retrieve for EACH sub-question independently ---
# Each sub-question gets its own focused retrieval. The results should
# be more relevant than what the compound query returned.
print()
for i, sq in enumerate(sub_questions, 1):
    sq_results = retrieve(sq, top_k=2)
    label_text = f"AFTER -- Sub-Q {i}: '{sq[:55]}{'...' if len(sq) > 55 else ''}':"
    print_results(sq_results, label=label_text)
    print()

print("  OBSERVATION: The compound query's embedding was pulled in two directions,")
print("  diluting relevance for both topics. Each sub-query is focused: Sub-Q 1")
print("  retrieves the food policy, Sub-Q 2 retrieves the instrument policy.")
print("  In production, you'd retrieve for each sub-Q, then pass all retrieved")
print("  docs to the LLM to synthesize a single coherent answer.")


# ===========================================================================
#
# KEY TAKEAWAYS
#
# ===========================================================================

section_header("KEY TAKEAWAYS")
print("""
  1. RAW USER QUERIES ARE NOISY. They're vague, use slang, mix topics,
     and don't match the formal language of your documents. Never assume
     the user's exact words are optimal for vector search.

  2. QUERY TRANSFORMATION IS A PRE-RETRIEVAL OPTIMIZATION. It sits between
     the user and the retriever, not between the retriever and the generator.
     It improves WHAT you retrieve, not how you generate the answer.

  3. PICK THE RIGHT TECHNIQUE FOR YOUR FAILURE MODE:
     - Low scores across the board?           --> Query Rewriting
     - Right topic, wrong vocabulary?          --> Multi-Query
     - Casual queries, formal docs?            --> HyDE
     - Multiple questions in one message?      --> Decomposition

  4. EVERY TECHNIQUE ADDS LLM CALLS (cost + latency).
     In production, measure whether the retrieval improvement justifies
     the cost. Often, Query Rewriting alone gives 80% of the benefit.

  5. THESE TECHNIQUES COMPOSE. You can rewrite + decompose, or decompose
     then multi-query each sub-question. But each composition multiplies
     cost, so be deliberate.

  6. HYDE IS THE MOST COUNTERINTUITIVE. You're embedding a potentially
     WRONG answer to find the RIGHT documents. It works because embedding
     similarity is about style and vocabulary, not factual correctness.

  7. ALL TECHNIQUES USED REAL LLM CALLS (llama3.2 via Ollama). In production
     you'd use GPT-4 / Claude for higher quality transforms -- the prompts
     and techniques are identical, only the endpoint changes.

  INTERVIEW ONE-LINER:
     "Query transformation rewrites the user's raw query using an LLM before
      embedding it, bridging the gap between how users ask and how documents
      are written -- the four main techniques are rewriting, multi-query,
      HyDE, and decomposition, each targeting a different failure mode."
""")

print("=" * 78)
print("  All 4 techniques powered by Ollama: llama3.2 (generation) + nomic-embed-text (embeddings)")
print("=" * 78)
