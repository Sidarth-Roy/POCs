"""
POC 2 -- Chunking Strategies + Naive RAG Core
=============================================
Goal: Understand WHY chunking matters, HOW different strategies work,
      and build the retrieve() function that is the heart of every RAG pipeline.

Concepts covered:
  1. Fixed-size chunking (simple, baseline)
  2. Recursive chunking (smarter -- respects natural boundaries)
  3. Overlap -- why it exists and what happens without it
  4. Metadata on chunks -- source, section (critical for citations)
  5. Full naive retrieve() -- chunk -> embed -> score -> top-k

Run:
    ollama pull nomic-embed-text
    python poc2_chunking.py
"""

import sys, re
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")
import numpy as np
from ollama_utils import ollama_embed, ollama_embed_batch, cosine_similarity


# ──────────────────────────────────────────────────────────────────────────────
# Our "document" -- a realistic airline policy section
# In production: this is what you'd get after PDF parsing / DOCAI extraction.
# ──────────────────────────────────────────────────────────────────────────────

DOCUMENT = """
IndiGo Baggage Policy

Section 1: Checked Baggage Allowance
Economy class passengers are permitted one piece of checked baggage weighing up to 15 kg.
Business class passengers are allowed up to 25 kg of checked baggage at no extra charge.
Excess baggage beyond the free allowance is charged at INR 500 per kg for domestic flights.
Passengers must ensure their baggage is properly tagged before dropping it at the check-in counter.

Section 2: Cabin Baggage Rules
Each passenger may carry one cabin bag not exceeding 7 kg and one personal item such as a laptop bag or handbag.
The cabin bag dimensions must not exceed 55 cm x 40 cm x 20 cm.
Liquids, aerosols, and gels must be in containers of 100 ml or less and placed in a transparent zip-lock bag.
Sharp objects, firearms, and flammable materials are strictly prohibited in cabin baggage.

Section 3: Special Items
Musical instruments may be carried in the cabin if they fit in the overhead bin and do not exceed the weight limit.
Sports equipment such as bicycles and golf bags must be checked in and will attract special handling fees.
Fragile items should be declared at check-in so they can be handled with extra care.

Section 4: Lost and Damaged Baggage
Passengers must report lost or damaged baggage to the IndiGo baggage desk immediately upon arrival.
A Property Irregularity Report must be filed within 4 hours of arrival for domestic flights.
IndiGo is not liable for damage to fragile items or items not properly packed.

Section 5: Baggage at Cancellation
If a flight is cancelled by the airline, baggage fees paid will be fully refunded.
In case of voluntary cancellation by the passenger, baggage fees are non-refundable.
When rebooking to a different fare class, the baggage allowance of the new fare applies.
"""


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 -- Fixed-size chunking
# ──────────────────────────────────────────────────────────────────────────────
# Split text every N characters, with overlap of O characters.
#
# OVERLAP exists because a sentence at the boundary of two chunks gets split.
# Without overlap, a query about that sentence scores poorly against both
# chunks -- neither has the full context. Overlap duplicates the boundary region
# so at least one chunk contains the complete sentence.
#
# TRADEOFF:
#   chunk_size too small -> each chunk lacks context ("15 kg" without knowing
#                           it's about economy class)
#   chunk_size too large -> one chunk covers many topics, diluting relevance
#                           score; also costs more tokens at generation time
#   overlap too large    -> lots of duplicate content, wastes context window

def fixed_size_chunk(text: str, chunk_size: int = 300, overlap: int = 50) -> list[dict]:
    """Split text into fixed-size character windows with overlap."""
    chunks = []
    start = 0
    chunk_index = 0

    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "source": "indigo_baggage_policy.txt",
                    "chunk_index": chunk_index,
                    "strategy": "fixed_size",
                    "start_char": start,
                    "end_char": end,
                }
            })
            chunk_index += 1

        start += chunk_size - overlap

    return chunks


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2 -- Recursive chunking (the production default)
# ──────────────────────────────────────────────────────────────────────────────
# Try to split on natural boundaries in order of preference:
#   \n\n (paragraph) -> \n (newline) -> ". " (sentence) -> " " (word)
#
# WHY this is better than fixed-size:
#   Fixed-size blindly cuts in the middle of sentences.
#   Recursive always tries the "highest" boundary first, so chunks align with
#   the document's natural structure. A chunk is far more likely to be a
#   complete thought rather than a sentence fragment.
#
# This is exactly what LangChain's RecursiveCharacterTextSplitter does.

def recursive_chunk(text: str, max_size: int = 400, overlap: int = 50) -> list[dict]:
    """Recursively split on natural boundaries: paragraphs -> sentences -> words."""
    separators = ["\n\n", "\n", ". ", " "]

    def split_text(text: str, separators: list[str]) -> list[str]:
        if not separators or len(text) <= max_size:
            return [text]
        sep = separators[0]
        parts = text.split(sep)
        chunks = []
        current = ""
        for part in parts:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= max_size:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())
                if len(part) > max_size:
                    chunks.extend(split_text(part, separators[1:]))
                    current = ""
                else:
                    current = part
        if current:
            chunks.append(current.strip())
        return [c for c in chunks if c]

    raw_chunks = split_text(text.strip(), separators)

    result = []
    for i, chunk_text in enumerate(raw_chunks):
        section_match = re.search(r"Section \d+: [^\n]+", chunk_text)
        section = section_match.group(0) if section_match else "unknown"

        result.append({
            "text": chunk_text,
            "metadata": {
                "source": "indigo_baggage_policy.txt",
                "chunk_index": i,
                "strategy": "recursive",
                "section": section,
            }
        })
    return result


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3 -- Compare strategies and show the difference
# ──────────────────────────────────────────────────────────────────────────────

fixed_chunks     = fixed_size_chunk(DOCUMENT)
recursive_chunks = recursive_chunk(DOCUMENT, max_size=500)

print("=" * 65)
print("STEP 3: CHUNKING COMPARISON")
print("=" * 65)
print(f"\nSame document chunked two ways:")
print(f"  Fixed-size (300 chars, 50 overlap) : {len(fixed_chunks)} chunks")
print(f"  Recursive  (500 max, 50 overlap)   : {len(recursive_chunks)} chunks")

print("\n--- Fixed-size chunk #3 (notice: cuts mid-sentence) ---")
print(fixed_chunks[2]["text"])
print(f"Metadata: {fixed_chunks[2]['metadata']}")

# Pick a recursive chunk that shows a complete section
best_rc = next((c for c in recursive_chunks if "Section" in c["text"] and len(c["text"]) > 100), recursive_chunks[1])
print(f"\n--- Recursive chunk (respects paragraph boundaries) ---")
print(best_rc["text"][:300])
print(f"Metadata: {best_rc['metadata']}")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 4 -- Build the naive RAG retrieve() with real embeddings
# ──────────────────────────────────────────────────────────────────────────────
# Combine chunking + embedding + cosine search = the complete RAG retrieval loop.
# This is what LangChain's VectorStoreRetriever does under the hood.

print(f"\n{'=' * 65}")
print("STEP 4: NAIVE RAG -- chunk -> embed -> retrieve")
print("=" * 65)

print("\nEmbedding recursive chunks...")
chunk_vecs = ollama_embed_batch([c["text"] for c in recursive_chunks])
print(f"Index ready: {chunk_vecs.shape[0]} chunks x {chunk_vecs.shape[1]} dims\n")


def retrieve(query: str, top_k: int = 2) -> list[dict]:
    """
    Core RAG retrieve():
      1. Embed the query
      2. Score against all chunk vectors
      3. Return top_k chunks with scores + metadata
    """
    q_vec = ollama_embed(query)
    scores = [(i, cosine_similarity(q_vec, cv)) for i, cv in enumerate(chunk_vecs)]
    scores.sort(key=lambda x: x[1], reverse=True)
    return [{"score": round(s, 4), "text": recursive_chunks[i]["text"],
             "metadata": recursive_chunks[i]["metadata"]}
            for i, s in scores[:top_k]]


# ──────────────────────────────────────────────────────────────────────────────
# STEP 5 -- Run queries and observe metadata in results
# ──────────────────────────────────────────────────────────────────────────────
# Notice: metadata tells you WHERE the answer came from.
# In production this powers citations ("Source: Section 4, page 2").

test_queries = [
    "How much does extra baggage cost on domestic flights?",
    "What do I do if my bag is lost?",
    "Can I bring my guitar on the plane?",
    "What happens to baggage fees if IndiGo cancels my flight?",
]

print("=" * 65)
print("STEP 5: RETRIEVAL WITH METADATA -- where did the answer come from?")
print("=" * 65)

for query in test_queries:
    print(f"\n  Query: '{query}'")
    results = retrieve(query, top_k=2)
    for i, r in enumerate(results, 1):
        section = r["metadata"].get("section", "unknown")
        print(f"    [{i}] score={r['score']}  [{section}]")
        print(f"         {r['text'][:120]}...")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 6 -- Demonstrate the overlap effect
# ──────────────────────────────────────────────────────────────────────────────
# Build two indexes: one WITH overlap, one WITHOUT.
# Query something at a chunk boundary and compare scores.

print(f"\n{'=' * 65}")
print("STEP 6: OVERLAP MATTERS -- boundary query comparison")
print("=" * 65)

# ──────────────────────────────────────────────────────────────────────────────
# To demonstrate overlap, we use a SYNTHETIC example with controlled text.
# Real documents are unpredictable, but this makes the concept crystal clear.
# ──────────────────────────────────────────────────────────────────────────────

boundary_text = "Excess baggage is charged at INR 500 per kg. Passengers must tag their bags before check-in."
# This text is 92 chars. With chunk_size=60 and no overlap, it WILL be split.

print(f"\n  Text to chunk (92 chars):")
print(f"    '{boundary_text}'")

no_ov   = fixed_size_chunk(boundary_text, chunk_size=60, overlap=0)
with_ov = fixed_size_chunk(boundary_text, chunk_size=60, overlap=25)

print(f"\n  WITHOUT overlap (chunk_size=60, overlap=0): {len(no_ov)} chunks")
for c in no_ov:
    print(f"    Chunk {c['metadata']['chunk_index']}: '{c['text']}'")

print(f"\n  WITH overlap (chunk_size=60, overlap=25): {len(with_ov)} chunks")
for c in with_ov:
    print(f"    Chunk {c['metadata']['chunk_index']}: '{c['text']}'")

# Now embed and search
no_ov_vecs   = ollama_embed_batch([c["text"] for c in no_ov])
with_ov_vecs = ollama_embed_batch([c["text"] for c in with_ov])

boundary_query = "What is the excess baggage charge per kilogram?"
q_vec = ollama_embed(boundary_query)

scores_no = [(i, cosine_similarity(q_vec, v)) for i, v in enumerate(no_ov_vecs)]
scores_no.sort(key=lambda x: x[1], reverse=True)

scores_with = [(i, cosine_similarity(q_vec, v)) for i, v in enumerate(with_ov_vecs)]
scores_with.sort(key=lambda x: x[1], reverse=True)

print(f"\n  Query: '{boundary_query}'")
print(f"\n  WITHOUT overlap scores:")
for i, s in scores_no:
    print(f"    Chunk {i}: score={round(s, 4)}  '{no_ov[i]['text'][:60]}'")
print(f"\n  WITH overlap scores:")
for i, s in scores_with:
    print(f"    Chunk {i}: score={round(s, 4)}  '{with_ov[i]['text'][:60]}'")

print("""
  KEY OBSERVATION:
  Without overlap, "INR 500 per kg" might land in one chunk while "Excess baggage
  is charged" lands in another -- neither chunk has the full sentence.
  With overlap, the boundary region is duplicated so at least one chunk has the
  complete sentence, giving the embedding better context to match against.

  In production with thousands of chunks, this effect is significant.
  ~10-15% overlap is the standard rule of thumb.
""")


print("=" * 65)
print("KEY TAKEAWAYS -- what to say in the interview")
print("=" * 65)
print("""
1. CHUNK SIZE tradeoff: too small = context lost per chunk; too big = relevance
   diluted across many topics + more tokens billed per LLM call.
   Typical starting point: 256-512 tokens, tune from there.

2. OVERLAP prevents boundary sentences being split across two chunks.
   ~10-15% of chunk size is a common rule of thumb.

3. RECURSIVE chunking is the production default -- tries paragraph -> sentence
   -> word boundaries in order. Chunks align with natural document structure.
   (LangChain's RecursiveCharacterTextSplitter does exactly this.)

4. METADATA on every chunk (source, section, page) enables:
     - Citations in the final answer ("Source: Section 4")
     - Metadata filtering at retrieval time ("only search Section 3")
     - Access control ("only return chunks this user is authorised to see")

Interview one-liner:
  "Chunk size is a precision-vs-context tradeoff. I default to recursive
   chunking with overlap so chunks align with document structure, and I
   always attach metadata for citations and filtered retrieval."
""")
