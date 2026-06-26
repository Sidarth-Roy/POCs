"""
POC 10 -- Chroma: Lightweight Local Vector Store
==================================================
Chroma is the "SQLite of vector databases" -- zero config, runs in-process,
handles embedding automatically. It is designed for:

    - Prototyping and local development (pip install chromadb, done)
    - Small-to-medium datasets (up to ~1M documents)
    - Applications where simplicity > scale

Chroma's standout features:
    1. Auto-embedding: pass raw text, Chroma embeds it for you
    2. Built-in metadata filtering ($eq, $ne, $gt, $in, etc.)
    3. Full CRUD: add, query, update, delete
    4. Persistent or ephemeral storage (SQLite + hnswlib under the hood)
    5. Pluggable embedding functions (OpenAI, Ollama, HuggingFace, etc.)

This POC uses Ollama nomic-embed-text as the embedding backend via Chroma's
OllamaEmbeddingFunction -- no manual embedding code needed.

KEY CONCEPTS:
    Chroma = vector store + document store + metadata store in one package.
    Under the hood it uses:
        - SQLite for metadata and document text
        - hnswlib for the vector index (HNSW algorithm)
        - A pluggable embedding function for vectorization

    Limitations (why it's not production-scale):
        - Single-node only (no sharding, no replication)
        - All data in memory during queries (RAM-bound)
        - No access control or multi-tenancy
        - Limited to hnswlib (no IVF, no PQ)
        - Not battle-tested at >1M document scale

Run:
    ollama pull nomic-embed-text
    python poc10_chroma.py

Prereqs: pip install chromadb ollama
"""

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

# ============================================================================
# 1. CONFIGURE OLLAMA AS EMBEDDING BACKEND
# ============================================================================
# Chroma supports pluggable embedding functions. Instead of manually calling
# ollama_embed() and passing vectors, we tell Chroma to use Ollama directly.
# Chroma will call Ollama's /api/embeddings endpoint for every add() and query().
#
# This means: you pass raw text, Chroma handles embedding transparently.
# No numpy, no manual vector management.

print("=" * 78)
print("POC 10 -- Chroma: Lightweight Local Vector Store")
print("=" * 78)

print("\n[STEP 1] Configuring Ollama as Chroma's embedding backend...")
ollama_ef = OllamaEmbeddingFunction(
    model_name="nomic-embed-text",     # 768-dim embedding model
    url="http://localhost:11434/api/embeddings",  # Ollama's local API
)
print("  Embedding function: Ollama nomic-embed-text (768-dim)")
print("  Endpoint: http://localhost:11434/api/embeddings")

# ============================================================================
# 2. CREATE CLIENT AND COLLECTION
# ============================================================================
# chromadb.Client() = ephemeral (in-memory, lost on exit)
# chromadb.PersistentClient(path="./chroma_db") = persists to disk
#
# A "collection" in Chroma = a named group of documents with their embeddings
# and metadata. Similar to a "table" in SQL or an "index" in Elasticsearch.
#
# hnsw:space = "cosine" tells hnswlib to use cosine distance (default is L2).

print("\n[STEP 2] Creating Chroma client and collection...")
client = chromadb.Client()  # ephemeral for this demo

collection = client.create_collection(
    name="indigo_airline_faq",
    embedding_function=ollama_ef,
    metadata={"hnsw:space": "cosine"},  # distance metric for the HNSW index
)
print("  Client: ephemeral (in-memory)")
print("  Collection: 'indigo_airline_faq'")
print("  Distance metric: cosine")

# ============================================================================
# 3. ADD DOCUMENTS WITH METADATA
# ============================================================================
# Chroma's add() takes:
#   - documents: list of raw text strings (Chroma embeds them automatically!)
#   - metadatas: list of dicts (stored alongside vectors for filtering)
#   - ids: unique string IDs for each document (required)
#
# Notice: we do NOT pass embeddings. Chroma calls Ollama behind the scenes.
# This is the "zero config" experience -- just pass text and metadata.

documents = [
    "Checked baggage allowance is 15 kg for economy class and 25 kg for business class.",
    "Excess baggage is charged at INR 500 per kg for domestic flights.",
    "You can cancel your booking and receive a full refund within 24 hours.",
    "Flexi Plus fare bookings can be cancelled with zero penalty.",
    "Pets are allowed in the cabin if they weigh under 8 kg including carrier.",
    "Musical instruments may be carried in the cabin if they fit in the overhead bin.",
    "Lost baggage claims must be filed within 4 hours of arrival.",
    "Flight delays over 4 hours qualify for compensation or rebooking.",
    "Online check-in opens 48 hours before departure.",
    "Service animals are permitted in the cabin with valid documentation.",
]

metadatas = [
    {"doc_type": "baggage",      "priority": "high"},
    {"doc_type": "baggage",      "priority": "medium"},
    {"doc_type": "cancellation", "priority": "high"},
    {"doc_type": "cancellation", "priority": "medium"},
    {"doc_type": "special",      "priority": "medium"},
    {"doc_type": "special",      "priority": "low"},
    {"doc_type": "baggage",      "priority": "high"},
    {"doc_type": "delay",        "priority": "high"},
    {"doc_type": "checkin",      "priority": "medium"},
    {"doc_type": "special",      "priority": "medium"},
]

ids = [f"doc_{i}" for i in range(len(documents))]

print("\n[STEP 3] Adding 10 documents to collection...")
collection.add(
    documents=documents,
    metadatas=metadatas,
    ids=ids,
)
print(f"  Documents added: {collection.count()}")
print("  Chroma called Ollama to embed all 10 documents automatically.")

# ============================================================================
# 4. VECTOR SEARCH WITH query_texts
# ============================================================================
# Chroma's query() takes query_texts (raw text) and returns:
#   - ids: document IDs
#   - documents: original text
#   - metadatas: metadata dicts
#   - distances: distance scores (lower = more similar for cosine)
#
# Again: we pass RAW TEXT, not vectors. Chroma embeds the query via Ollama.

print(f"\n{'=' * 78}")
print("VECTOR SEARCH: query_texts (Chroma embeds the query for you)")
print("=" * 78)

search_queries = [
    "Can I get my money back if I cancel?",
    "What is the weight limit for checked luggage?",
    "Can I bring my dog on the plane?",
]

for query in search_queries:
    results = collection.query(query_texts=[query], n_results=3)
    print(f"\n  Query: \"{query}\"")
    for i in range(len(results["ids"][0])):
        # Chroma returns cosine DISTANCE; similarity = 1 - distance
        similarity = round(1 - results["distances"][0][i], 4)
        meta = results["metadatas"][0][i]
        doc_text = results["documents"][0][i]
        print(f"    [{i+1}] sim={similarity}  [{meta['doc_type']:>12}] {doc_text[:60]}...")

# ============================================================================
# 5. METADATA FILTERING WITH where PARAMETER
# ============================================================================
# Chroma supports rich metadata filtering using MongoDB-style operators:
#
#   $eq  -- equals (default when you pass a plain value)
#   $ne  -- not equals
#   $gt  -- greater than
#   $gte -- greater than or equal
#   $lt  -- less than
#   $lte -- less than or equal
#   $in  -- value in list
#   $nin -- value not in list
#
# Compound filters:
#   $and -- all conditions must match
#   $or  -- any condition must match
#
# This is similar to pgvector's WHERE clause but uses dict syntax instead of SQL.

print(f"\n{'=' * 78}")
print("METADATA FILTERING: where parameter (MongoDB-style operators)")
print("=" * 78)

filter_query = "What are the rules?"

# No filter
print(f"\n  Query: \"{filter_query}\" -- NO filter:")
r = collection.query(query_texts=[filter_query], n_results=3)
for i in range(len(r["ids"][0])):
    sim = round(1 - r["distances"][0][i], 4)
    meta = r["metadatas"][0][i]
    print(f"    [{i+1}] sim={sim}  [{meta['doc_type']:>12}] {r['documents'][0][i][:55]}...")

# Filter: doc_type == "baggage" ($eq)
print(f"\n  Query: \"{filter_query}\" -- WHERE doc_type = 'baggage' ($eq):")
r = collection.query(
    query_texts=[filter_query],
    n_results=3,
    where={"doc_type": {"$eq": "baggage"}},  # or just {"doc_type": "baggage"}
)
for i in range(len(r["ids"][0])):
    sim = round(1 - r["distances"][0][i], 4)
    meta = r["metadatas"][0][i]
    print(f"    [{i+1}] sim={sim}  [{meta['doc_type']:>12}] {r['documents'][0][i][:55]}...")

# Filter: doc_type in ["cancellation", "delay"] ($in)
print(f"\n  Query: \"{filter_query}\" -- WHERE doc_type IN ['cancellation','delay'] ($in):")
r = collection.query(
    query_texts=[filter_query],
    n_results=3,
    where={"doc_type": {"$in": ["cancellation", "delay"]}},
)
for i in range(len(r["ids"][0])):
    sim = round(1 - r["distances"][0][i], 4)
    meta = r["metadatas"][0][i]
    print(f"    [{i+1}] sim={sim}  [{meta['doc_type']:>12}] {r['documents'][0][i][:55]}...")

# Filter: priority == "high" ($eq)
print(f"\n  Query: \"{filter_query}\" -- WHERE priority = 'high':")
r = collection.query(
    query_texts=[filter_query],
    n_results=3,
    where={"priority": "high"},
)
for i in range(len(r["ids"][0])):
    sim = round(1 - r["distances"][0][i], 4)
    meta = r["metadatas"][0][i]
    print(f"    [{i+1}] sim={sim}  [{meta['doc_type']:>12}|{meta['priority']}] {r['documents'][0][i][:50]}...")

print("\n  INSIGHT: Metadata filtering narrows the search space BEFORE vector")
print("  comparison -- same concept as pgvector's WHERE clause.")

# ============================================================================
# 6. CRUD OPERATIONS: Update and Delete
# ============================================================================
# Chroma supports full CRUD unlike FAISS (which is append-only for HNSW):
#   - add()    -- insert new documents
#   - query()  -- search by similarity
#   - update() -- modify existing documents/metadata (by ID)
#   - delete() -- remove documents (by ID or filter)
#   - get()    -- retrieve by ID (no vector search)
#   - upsert() -- insert or update

print(f"\n{'=' * 78}")
print("CRUD OPERATIONS: Update and Delete")
print("=" * 78)

# --- GET: Retrieve a document by ID ---
print("\n  GET doc_0 (by ID, no vector search):")
got = collection.get(ids=["doc_0"])
print(f"    ID: {got['ids'][0]}")
print(f"    Content: \"{got['documents'][0][:65]}...\"")
print(f"    Metadata: {got['metadatas'][0]}")

# --- UPDATE: Modify a document's text and metadata ---
print("\n  UPDATE doc_0 (change content and metadata):")
collection.update(
    ids=["doc_0"],
    documents=["Checked baggage allowance is 15 kg for economy and 30 kg for business class on IndiGo."],
    metadatas=[{"doc_type": "baggage", "priority": "high", "updated": "true"}],
)
got = collection.get(ids=["doc_0"])
print(f"    Updated content: \"{got['documents'][0][:70]}...\"")
print(f"    Updated metadata: {got['metadatas'][0]}")
print(f"    Collection count: {collection.count()} (unchanged -- update, not insert)")

# --- DELETE: Remove a document by ID ---
print(f"\n  DELETE doc_9 (Service animals document):")
print(f"    Before delete: {collection.count()} documents")
collection.delete(ids=["doc_9"])
print(f"    After delete:  {collection.count()} documents")

# --- UPSERT: Insert or update ---
print(f"\n  UPSERT doc_9 (re-insert the deleted document):")
collection.upsert(
    ids=["doc_9"],
    documents=["Service animals are permitted in the cabin with valid documentation."],
    metadatas=[{"doc_type": "special", "priority": "medium"}],
)
print(f"    After upsert:  {collection.count()} documents (back to 10)")

# Verify search still works after CRUD operations
print(f"\n  Verify search after CRUD:")
r = collection.query(query_texts=["baggage weight limit"], n_results=2)
for i in range(len(r["ids"][0])):
    sim = round(1 - r["distances"][0][i], 4)
    print(f"    [{i+1}] sim={sim}  {r['documents'][0][i][:65]}...")

# ============================================================================
# 7. COMPARISON TABLE: Chroma vs FAISS vs pgvector vs Pinecone
# ============================================================================

print(f"\n{'=' * 78}")
print("COMPARISON: Chroma vs FAISS vs pgvector vs Pinecone")
print("=" * 78)

print("""
  +------------------+------------------+------------------+------------------+------------------+
  | Feature          | Chroma           | FAISS            | pgvector         | Pinecone         |
  +------------------+------------------+------------------+------------------+------------------+
  | Type             | Embedded DB      | C++ library      | Postgres ext.    | Managed SaaS     |
  | Setup            | pip install      | pip install      | Docker/install   | Sign up + API    |
  | Auto-embedding   | Yes (pluggable)  | No (bring vecs)  | No (bring vecs)  | No (bring vecs)  |
  | Metadata filter  | $eq/$in/etc.     | None (DIY)       | SQL WHERE        | Built-in filter  |
  | CRUD             | Full (add/upd/   | Append-only*     | Full SQL CRUD    | Full CRUD API    |
  |                  | del/upsert)      |                  |                  |                  |
  | Persistence      | SQLite on disk   | write_index file | PostgreSQL WAL   | Cloud-managed    |
  | Scale            | ~1M documents    | Billions (w/ PQ) | ~10M rows        | Billions         |
  | Index algorithm  | HNSW only        | Flat/IVF/HNSW/PQ | IVFFlat/HNSW    | Proprietary      |
  | SQL support      | No               | No               | Full SQL         | No               |
  | Multi-tenancy    | Collections      | None             | SQL schemas      | Namespaces       |
  | Best for         | Prototyping,     | ML pipelines,    | Apps on PG,      | Production SaaS, |
  |                  | local dev, MVPs  | raw speed        | SQL + vectors    | zero-ops scale   |
  +------------------+------------------+------------------+------------------+------------------+

  * FAISS IVF supports remove_ids() but HNSW is append-only.

  DECISION GUIDE:
    - "I need a vector DB in 5 minutes"        --> Chroma (pip install, done)
    - "I need the fastest raw search"           --> FAISS (in-memory, <1ms)
    - "I need vectors + relational data"        --> pgvector (SQL joins!)
    - "I need billion-scale, managed"           --> Pinecone ($$$)
    - "I'm building a prototype/hackathon"      --> Chroma (least friction)
    - "I need auto-embedding (no numpy)"        --> Chroma (pluggable EF)
""")

# ============================================================================
# 8. WHY "SQLite OF VECTOR DATABASES"?
# ============================================================================

print(f"{'=' * 78}")
print("WHY CHROMA IS THE 'SQLite OF VECTOR DATABASES'")
print("=" * 78)

print("""
  SQLite analogy:
    - SQLite = embedded relational DB (no server, just a file)
    - Chroma = embedded vector DB (no server, just pip install)

  Similarities:
    - Zero configuration (no Docker, no cloud, no API keys)
    - Runs in-process (same Python process as your app)
    - File-based persistence (SQLite + hnswlib under the hood)
    - Perfect for prototyping, testing, and small-scale production
    - Not designed for concurrent writes or horizontal scaling

  Chroma's unique value proposition:
    1. AUTO-EMBEDDING: Pass raw text, get vector search. No numpy.
    2. PLUGGABLE: Swap Ollama for OpenAI or HuggingFace in one line.
    3. METADATA: Rich filtering without writing SQL.
    4. CRUD: Update and delete documents (FAISS can't do this easily).

  When to STOP using Chroma and switch:
    - >1M documents --> Consider pgvector or Pinecone
    - Need SQL joins --> pgvector
    - Need sub-ms latency --> FAISS
    - Need multi-node / replication --> Pinecone, Weaviate, or Qdrant
    - Need access control --> pgvector (SQL GRANT, RLS)
""")

# ============================================================================
# 9. KEY TAKEAWAYS
# ============================================================================

print("=" * 78)
print("KEY TAKEAWAYS")
print("=" * 78)
print("""
  1. Chroma is a zero-config vector store: pip install chromadb, create a
     collection, add documents. Chroma handles embedding automatically.

  2. OllamaEmbeddingFunction plugs Ollama into Chroma as the embedding
     backend -- no manual ollama_embed() calls needed.

  3. Metadata filtering uses MongoDB-style operators ($eq, $in, $gt, etc.)
     in the where parameter. Same concept as pgvector WHERE but dict-based.

  4. Full CRUD support: add(), query(), update(), delete(), upsert(), get().
     This is a significant advantage over FAISS (append-only HNSW).

  5. Under the hood: SQLite (metadata/docs) + hnswlib (vector index).
     This is why it's the "SQLite of vector databases."

  6. Limitations: single-node only, RAM-bound, no replication, no SQL joins,
     not battle-tested beyond ~1M documents. Not for production at scale.

  7. Use Chroma for: prototypes, hackathons, local dev, tutorials, MVPs.
     Graduate to pgvector (if you use PG) or Pinecone (if you need scale).

  INTERVIEW ONE-LINER:
    "Chroma is a lightweight embedded vector store with auto-embedding,
     metadata filtering, and full CRUD -- the SQLite of vector databases,
     ideal for prototyping but not designed for production scale."
""")

print("POWERED BY: Chroma + Ollama nomic-embed-text (768-dim)")
