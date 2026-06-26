"""
POC 8 -- FAISS: Flat vs IVF vs HNSW Index Types
=================================================
FAISS (Facebook AI Similarity Search) is the gold-standard library for dense vector
similarity search. It provides multiple index types that trade off between:
    - Search accuracy (recall)
    - Search speed (latency)
    - Memory usage
    - Build time

This POC compares three fundamental index types using real airline embeddings
from Ollama's nomic-embed-text (768-dim), padded to 10,000 vectors:

    1. IndexFlatIP   -- Brute-force exact search, O(n) per query
    2. IndexIVFFlat  -- Cluster-based ANN, partitions vectors into Voronoi cells
    3. IndexHNSWFlat -- Graph-based ANN, navigable small-world graph

KEY CONCEPTS:
    ANN = Approximate Nearest Neighbor
        - Exact search checks EVERY vector (accurate but slow at scale).
        - ANN algorithms skip most vectors intelligently, trading a tiny recall
          drop for 10-1000x speedup. This is the core idea behind all vector DBs.

    Recall = what fraction of the TRUE top-k results does the ANN index return?
        - Flat always has recall=1.0 (it IS the ground truth)
        - IVF/HNSW recall depends on tuning parameters

    Product Quantization (PQ) -- not demoed here but important to know:
        - Compresses vectors from e.g. 768 floats (3 KB) to ~64 bytes
        - Enables billion-scale search in RAM
        - FAISS supports IndexIVFPQ, IndexHNSWPQ, etc.

Run:
    ollama pull nomic-embed-text
    python poc8_faiss.py

Prereqs: pip install faiss-cpu ollama numpy
"""

import sys, time, tempfile, os

# ---------------------------------------------------------------------------
# Path setup so we can import the shared Ollama utility module
# ---------------------------------------------------------------------------
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")

import numpy as np
import faiss
from ollama_utils import ollama_embed, ollama_embed_batch

# ============================================================================
# 1. DOCUMENT CORPUS -- 10 real IndiGo airline FAQ documents
# ============================================================================
# These are the "meaningful" vectors. We embed them with Ollama, then pad the
# dataset to 10,000 with normalized random noise to simulate a realistic scale.

REAL_DOCUMENTS = [
    "Checked baggage allowance is 15 kg for economy class passengers.",
    "You can cancel your booking and receive a full refund within 24 hours.",
    "Pets are allowed in the cabin if they weigh under 8 kg including carrier.",
    "Online check-in opens 48 hours before departure.",
    "Musical instruments may be carried in the cabin if they fit in the overhead bin.",
    "Lost baggage claims must be filed within 4 hours of arrival.",
    "Excess baggage is charged at INR 500 per kg for domestic flights.",
    "Flight delays over 4 hours qualify for compensation or rebooking.",
    "Flexi Plus fare bookings can be cancelled with zero penalty.",
    "Service animals are permitted in the cabin with valid documentation.",
]

print("=" * 78)
print("POC 8 -- FAISS: Flat vs IVF vs HNSW Index Types")
print("=" * 78)

# ---------------------------------------------------------------------------
# Embed the 10 real documents using Ollama nomic-embed-text (768 dimensions)
# ---------------------------------------------------------------------------
print("\n[STEP 1] Embedding 10 real airline documents with nomic-embed-text...")
real_vecs = ollama_embed_batch(REAL_DOCUMENTS).astype("float32")
DIM = real_vecs.shape[1]  # 768 for nomic-embed-text
print(f"  Embedding dimension: {DIM}")

# ---------------------------------------------------------------------------
# Pad to 10,000 vectors with random noise (simulates a larger corpus)
# ---------------------------------------------------------------------------
# WHY: FAISS index differences only become apparent at scale. With just 10
# vectors, every index type finishes in microseconds. At 10k+ we start to
# see the speed/recall tradeoffs that matter in production.
NUM_TOTAL = 10_000
np.random.seed(42)
noise_vecs = np.random.randn(NUM_TOTAL - len(REAL_DOCUMENTS), DIM).astype("float32")
# Normalize noise vectors to unit length (important for inner-product search)
noise_vecs = noise_vecs / np.linalg.norm(noise_vecs, axis=1, keepdims=True)

all_vecs = np.vstack([real_vecs, noise_vecs])
# Normalize ALL vectors so inner product = cosine similarity
all_vecs = all_vecs / np.linalg.norm(all_vecs, axis=1, keepdims=True)

print(f"  Dataset shape: {all_vecs.shape}")
print(f"  Composition: {len(REAL_DOCUMENTS)} real docs + {NUM_TOTAL - len(REAL_DOCUMENTS)} noise vectors")

# ---------------------------------------------------------------------------
# Embed the query
# ---------------------------------------------------------------------------
query = "Can I get a refund if I cancel?"
print(f"\n[STEP 2] Query: \"{query}\"")
q_vec = ollama_embed(query).astype("float32").reshape(1, -1)
q_vec = q_vec / np.linalg.norm(q_vec)  # normalize for cosine via inner product

NUM_RUNS = 50  # average over 50 runs for stable timing
TOP_K = 5

# ============================================================================
# 2. INDEX TYPE 1: FLAT (Brute-Force Exact Search)
# ============================================================================
# IndexFlatIP = Inner Product (cosine similarity when vectors are normalized)
#
# HOW IT WORKS:
#   - Computes similarity between query and EVERY vector in the index
#   - Time complexity: O(n * d) where n=num_vectors, d=dimension
#   - Always returns the TRUE nearest neighbors (recall = 1.0)
#
# WHEN TO USE:
#   - Small datasets (< 50k vectors)
#   - When you need exact results (ground truth, evaluation)
#   - As a baseline to measure ANN recall against
#
# TRADEOFFS:
#   + Perfect recall (always correct)
#   + No training step needed
#   + Simple to use
#   - Linear scan = slow at scale (1M+ vectors)
#   - No compression (full vectors in memory)

print(f"\n{'=' * 78}")
print("INDEX 1: IndexFlatIP (Brute-Force Exact Search)")
print("=" * 78)
print("  Algorithm:  Linear scan -- compares query to every vector")
print("  Complexity: O(n * d) per query")
print("  Recall:     Always 1.0 (this IS the ground truth)")
print("  Training:   None required")

flat_index = faiss.IndexFlatIP(DIM)
flat_index.add(all_vecs)
print(f"  Vectors:    {flat_index.ntotal:,}")

# Benchmark: average latency over NUM_RUNS queries
start = time.perf_counter()
for _ in range(NUM_RUNS):
    distances_flat, indices_flat = flat_index.search(q_vec, TOP_K)
flat_time_ms = (time.perf_counter() - start) / NUM_RUNS * 1000

print(f"  Avg time:   {flat_time_ms:.3f} ms (over {NUM_RUNS} runs)")
print(f"\n  Top-{TOP_K} results:")
for rank, (idx, score) in enumerate(zip(indices_flat[0], distances_flat[0]), 1):
    doc = REAL_DOCUMENTS[idx] if idx < len(REAL_DOCUMENTS) else "(noise vector)"
    print(f"    [{rank}] idx={idx:<5} score={score:.4f}  {doc[:65]}")

# Store Flat results as ground truth for recall computation
ground_truth = set(indices_flat[0])

# ============================================================================
# 3. INDEX TYPE 2: IVF (Inverted File Index -- Cluster-Based ANN)
# ============================================================================
# IndexIVFFlat = clusters vectors using k-means, then only searches nearby clusters
#
# HOW IT WORKS:
#   1. TRAINING: Run k-means to create `nlist` cluster centroids
#   2. ADDING:   Assign each vector to its nearest centroid
#   3. SEARCHING: Find `nprobe` closest centroids to query, only search those
#
# KEY PARAMETER -- nprobe:
#   - nprobe=1:     Search only the closest cluster (fastest, lowest recall)
#   - nprobe=nlist: Search ALL clusters (= brute force, highest recall)
#   - Sweet spot:   nprobe ~ sqrt(nlist) is a common heuristic
#
# WHEN TO USE:
#   - Medium datasets (100k - 10M vectors)
#   - When you need tunable speed/recall tradeoff
#   - When memory is not the bottleneck (stores full vectors)
#
# TRADEOFFS:
#   + Much faster than Flat at scale
#   + nprobe gives fine-grained control
#   + Easy to understand (just clustering)
#   - Requires training step (k-means)
#   - Cluster boundaries can miss nearby vectors (recall < 1.0)

print(f"\n{'=' * 78}")
print("INDEX 2: IndexIVFFlat (Cluster-Based Approximate Search)")
print("=" * 78)
print("  Algorithm:  K-means clustering + inverted file lookup")
print("  Key param:  nprobe = how many clusters to search (more = better recall, slower)")
print("  Training:   Required (k-means on the dataset)")

NLIST = 50  # number of clusters (Voronoi cells)
# The quantizer is a Flat index used to find the nearest cluster centroids
quantizer = faiss.IndexFlatIP(DIM)
ivf_index = faiss.IndexIVFFlat(quantizer, DIM, NLIST, faiss.METRIC_INNER_PRODUCT)

# TRAINING STEP: IVF needs to see the data to build clusters
# Rule of thumb: need at least 39 * nlist training vectors (FAISS requirement)
ivf_index.train(all_vecs)
ivf_index.add(all_vecs)
print(f"  Clusters:   {NLIST}")
print(f"  Vectors:    {ivf_index.ntotal:,}")

# Vary nprobe and observe recall vs latency tradeoff
print(f"\n  {'nprobe':>8}  {'Avg Time (ms)':>14}  {'Recall@5':>10}  Notes")
print(f"  {'-'*8}  {'-'*14}  {'-'*10}  {'-'*30}")

for nprobe in [1, 5, 10, 50]:
    ivf_index.nprobe = nprobe
    start = time.perf_counter()
    for _ in range(NUM_RUNS):
        distances_ivf, indices_ivf = ivf_index.search(q_vec, TOP_K)
    elapsed_ms = (time.perf_counter() - start) / NUM_RUNS * 1000

    # Recall = fraction of ground-truth results found by ANN
    recall = len(set(indices_ivf[0]) & ground_truth) / len(ground_truth)

    note = ""
    if nprobe == 1:
        note = "<-- fastest, may miss results"
    elif nprobe == NLIST:
        note = "<-- searches all clusters = exact"
    elif recall >= 1.0:
        note = "<-- full recall achieved"

    print(f"  {nprobe:>8}  {elapsed_ms:>14.3f}  {recall:>10.0%}  {note}")

print("\n  INSIGHT: nprobe is the single most important IVF tuning knob.")
print("  Start with nprobe=10, increase if recall is too low.")

# ============================================================================
# 4. INDEX TYPE 3: HNSW (Hierarchical Navigable Small World -- Graph-Based ANN)
# ============================================================================
# IndexHNSWFlat = builds a multi-layer proximity graph for fast greedy traversal
#
# HOW IT WORKS:
#   1. BUILD: Insert vectors one by one, connecting each to its M nearest
#      neighbors at each layer of a hierarchical graph
#   2. SEARCH: Start from an entry point at the top layer, greedily move
#      to closer neighbors, descend to lower layers for finer search
#
# KEY PARAMETERS:
#   - M:              Number of neighbors per node (higher = better recall, more memory)
#   - efConstruction: Search depth during index build (higher = better graph quality)
#   - efSearch:       Search depth during query (higher = better recall, slower)
#
# WHEN TO USE:
#   - The modern default for most vector search workloads
#   - Best recall/latency tradeoff of all FAISS index types
#   - Datasets up to ~10M vectors (memory permitting)
#
# TRADEOFFS:
#   + Best recall at any given latency budget
#   + No training step (online insertable)
#   + Used by Pinecone, Weaviate, Qdrant, pgvector internally
#   - Higher memory usage than IVF (stores graph edges)
#   - Slower build time than IVF
#   - Cannot remove vectors (append-only in FAISS)

print(f"\n{'=' * 78}")
print("INDEX 3: IndexHNSWFlat (Graph-Based Approximate Search)")
print("=" * 78)
print("  Algorithm:  Hierarchical navigable small-world graph")
print("  Key param:  efSearch = search beam width (more = better recall, slower)")
print("  Training:   None (graph built incrementally)")

M = 32               # neighbors per node in the graph
EF_CONSTRUCTION = 64  # construction-time search depth

hnsw_index = faiss.IndexHNSWFlat(DIM, M, faiss.METRIC_INNER_PRODUCT)
hnsw_index.hnsw.efConstruction = EF_CONSTRUCTION
hnsw_index.add(all_vecs)
print(f"  M (edges):  {M}")
print(f"  efConstruction: {EF_CONSTRUCTION}")
print(f"  Vectors:    {hnsw_index.ntotal:,}")

# Vary efSearch and observe recall vs latency tradeoff
print(f"\n  {'efSearch':>10}  {'Avg Time (ms)':>14}  {'Recall@5':>10}  Notes")
print(f"  {'-'*10}  {'-'*14}  {'-'*10}  {'-'*30}")

for ef_search in [8, 16, 32, 64]:
    hnsw_index.hnsw.efSearch = ef_search
    start = time.perf_counter()
    for _ in range(NUM_RUNS):
        distances_hnsw, indices_hnsw = hnsw_index.search(q_vec, TOP_K)
    elapsed_ms = (time.perf_counter() - start) / NUM_RUNS * 1000

    recall = len(set(indices_hnsw[0]) & ground_truth) / len(ground_truth)

    note = ""
    if ef_search == 8:
        note = "<-- minimum, may sacrifice recall"
    elif ef_search == 64:
        note = "<-- high quality, still fast"
    elif recall >= 1.0:
        note = "<-- full recall achieved"

    print(f"  {ef_search:>10}  {elapsed_ms:>14.3f}  {recall:>10.0%}  {note}")

print("\n  INSIGHT: HNSW typically achieves higher recall than IVF at the same latency.")
print("  efSearch >= 2 * top_k is a good starting point.")

# ============================================================================
# 5. PERSISTENCE: Save and Load FAISS Indexes
# ============================================================================
# FAISS manages its own persistence -- no external DB needed.
# faiss.write_index() serializes the entire index (vectors + structure) to a file.
# faiss.read_index() loads it back, ready to search immediately.
#
# This is how you'd deploy FAISS in production:
#   1. Build index offline (batch job)
#   2. write_index to disk or S3
#   3. read_index at serving time
#   4. Search in-memory

print(f"\n{'=' * 78}")
print("PERSISTENCE: Save and Load FAISS Indexes")
print("=" * 78)

with tempfile.TemporaryDirectory() as tmp_dir:
    # Save all three index types
    for name, index in [("flat", flat_index), ("ivf", ivf_index), ("hnsw", hnsw_index)]:
        filepath = os.path.join(tmp_dir, f"{name}.faiss")
        faiss.write_index(index, filepath)
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        print(f"  Saved {name:>4}.faiss  -->  {size_mb:.1f} MB")

    # Load demo: read back the Flat index and verify it works
    print("\n  Loading flat.faiss back from disk...")
    loaded_index = faiss.read_index(os.path.join(tmp_dir, "flat.faiss"))
    d_loaded, i_loaded = loaded_index.search(q_vec, TOP_K)
    match = set(i_loaded[0]) == ground_truth
    print(f"  Loaded index vectors: {loaded_index.ntotal:,}")
    print(f"  Results match original: {match}")

print("\n  NOTE: HNSW index is larger because it stores graph edges alongside vectors.")
print("  IVF stores cluster assignments. Flat stores only raw vectors.")

# ============================================================================
# 6. COMPARISON TABLE: FAISS vs pgvector vs Pinecone
# ============================================================================

print(f"\n{'=' * 78}")
print("COMPARISON: FAISS vs pgvector vs Pinecone -- When to Pick Each")
print("=" * 78)

comparison = """
  +------------------+------------------+------------------+------------------+
  | Feature          | FAISS            | pgvector         | Pinecone         |
  +------------------+------------------+------------------+------------------+
  | Type             | Library (C++)    | Postgres ext.    | Managed SaaS     |
  | Hosting          | Self-managed     | Self/cloud PG    | Fully managed    |
  | Index types      | Flat/IVF/HNSW/PQ | IVFFlat/HNSW    | Proprietary      |
  | Max scale        | Billions (w/ PQ) | ~10M practical   | Billions         |
  | Metadata filter  | None (DIY)       | SQL WHERE        | Built-in filter  |
  | CRUD             | Append-only*     | Full SQL CRUD    | Full CRUD API    |
  | Persistence      | write_index file | PostgreSQL WAL   | Cloud-managed    |
  | Latency (p99)    | <1ms in-memory   | 5-50ms (w/ idx)  | 10-50ms (API)    |
  | Cost             | Free (OSS)       | Free (OSS)       | Pay per query    |
  | Best for         | ML pipelines,    | Apps already on  | Production SaaS, |
  |                  | batch search,    | Postgres, need   | zero-ops, need   |
  |                  | research, speed  | SQL + vectors    | managed scaling  |
  +------------------+------------------+------------------+------------------+

  * FAISS IVF supports remove_ids() but HNSW is append-only.

  DECISION GUIDE:
    - "I need the fastest possible search"       --> FAISS (in-memory, no network)
    - "I already use PostgreSQL"                  --> pgvector (vectors next to data)
    - "I want zero infrastructure"                --> Pinecone (managed, but $$$)
    - "I need metadata filtering + vector search" --> pgvector or Pinecone
    - "I'm building a research prototype"         --> FAISS (most flexible)
"""
print(comparison)

# ============================================================================
# 7. KEY TAKEAWAYS
# ============================================================================

print("=" * 78)
print("KEY TAKEAWAYS")
print("=" * 78)
print("""
  1. FLAT is exact but O(n) -- use it as ground truth or for small datasets.

  2. IVF partitions vectors into clusters. nprobe controls how many clusters
     to search. More nprobe = better recall, slower speed.

  3. HNSW builds a navigable graph. efSearch controls search depth. Generally
     gives the best recall/latency tradeoff and is the modern default.

  4. ANN (Approximate Nearest Neighbor) is the fundamental idea: skip most
     vectors intelligently to go from O(n) to O(log n) search time.

  5. Recall vs Latency is THE core tradeoff in vector search. Every system
     (FAISS, pgvector, Pinecone) exposes knobs to slide along this curve.

  6. Product Quantization (PQ) compresses vectors for billion-scale search
     but is lossy -- use IndexIVFPQ when memory is the constraint.

  7. FAISS manages its own persistence via write_index/read_index -- no
     external database needed, but also no metadata filtering built in.

  INTERVIEW ONE-LINER:
    "FAISS is a C++ vector search library with three main index types: Flat
     for exact search, IVF for cluster-based ANN with tunable nprobe, and
     HNSW for graph-based ANN with the best recall/latency tradeoff."
""")

print("POWERED BY: Ollama nomic-embed-text (768-dim) + FAISS")
