"""
POC 9 -- pgvector: Vectors Inside PostgreSQL
==============================================
pgvector turns PostgreSQL into a vector database. Its killer feature is that
vectors live NEXT TO your relational data -- same table, same transaction,
same SQL. This means:

    - Vector search + metadata filtering in ONE query (WHERE clause)
    - Access control via standard SQL (row-level security, roles)
    - ACID transactions for vector inserts/updates
    - No separate vector DB to operate, monitor, or pay for

This POC demonstrates:
    1. Setting up pgvector with vector(768) columns
    2. Inserting Ollama-embedded documents with metadata
    3. Vector similarity search using cosine distance (<=>)
    4. Combined metadata filtering + vector search (the real power)
    5. Index types: IVFFlat vs HNSW
    6. Distance operators: <=>, <->, <#>

KEY CONCEPTS:
    pgvector stores vectors as a native PostgreSQL type: vector(N).
    It supports three distance operators:
        <=> cosine distance   (1 - cosine_similarity) -- most common for text
        <-> L2 distance       (Euclidean) -- good for image embeddings
        <#> inner product     (negative, because PG sorts ASC) -- fast if normalized

    Indexing:
        - Without index: exact search (sequential scan), O(n)
        - IVFFlat: cluster-based ANN (same idea as FAISS IVF)
        - HNSW: graph-based ANN (same idea as FAISS HNSW, better recall)

Prereqs:
    docker run -d --name pgvector-poc \\
        -e POSTGRES_PASSWORD=poc123 \\
        -e POSTGRES_DB=ragpoc \\
        -p 5433:5432 \\
        pgvector/pgvector:pg16

    pip install psycopg2-binary ollama numpy

Run:
    ollama pull nomic-embed-text
    python poc9_pgvector.py
"""

import sys
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")

import psycopg2
from ollama_utils import ollama_embed, ollama_embed_batch

# ============================================================================
# 1. DOCUMENT CORPUS -- IndiGo airline policy documents with rich metadata
# ============================================================================
# Each document has metadata fields (source, section, doc_type) that we store
# alongside the vector. This is pgvector's superpower: relational + vector.

DOCUMENTS = [
    {"content": "Checked baggage allowance is 15 kg for economy and 25 kg for business class.",
     "source": "Baggage Policy", "section": "Section 1", "doc_type": "baggage"},
    {"content": "Excess baggage is charged at INR 500 per kg for domestic flights.",
     "source": "Baggage Policy", "section": "Section 1", "doc_type": "baggage"},
    {"content": "You can cancel your booking and receive a full refund within 24 hours.",
     "source": "Cancellation Policy", "section": "Section 3", "doc_type": "cancellation"},
    {"content": "Flexi Plus fare bookings can be cancelled with zero penalty.",
     "source": "Cancellation Policy", "section": "Section 3", "doc_type": "cancellation"},
    {"content": "Pets are allowed in the cabin if they weigh under 8 kg including carrier.",
     "source": "Pet Policy", "section": "Section 5", "doc_type": "special"},
    {"content": "Lost baggage claims must be filed within 4 hours of arrival.",
     "source": "Baggage Policy", "section": "Section 6", "doc_type": "baggage"},
    {"content": "Flight delays over 4 hours qualify for compensation or rebooking.",
     "source": "Delay Policy", "section": "Section 4", "doc_type": "delay"},
    {"content": "Online check-in opens 48 hours before departure.",
     "source": "Check-in Policy", "section": "Section 2", "doc_type": "checkin"},
    {"content": "Service animals are permitted in the cabin with valid documentation.",
     "source": "Pet Policy", "section": "Section 5", "doc_type": "special"},
    {"content": "Musical instruments may be carried in cabin if they fit in overhead bin.",
     "source": "Cabin Policy", "section": "Section 2", "doc_type": "special"},
]

print("=" * 78)
print("POC 9 -- pgvector: Vectors Inside PostgreSQL")
print("=" * 78)

# ============================================================================
# 2. CONNECT TO POSTGRESQL + ENABLE pgvector
# ============================================================================
# pgvector is a PostgreSQL extension. Once enabled, it adds the vector type
# and distance operators to standard SQL.

print("\n[STEP 1] Connecting to PostgreSQL (port 5433)...")
conn = psycopg2.connect(
    host="localhost",
    port=5433,
    dbname="ragpoc",
    user="postgres",
    password="poc123",
)
conn.autocommit = True
cur = conn.cursor()

# Enable the vector extension (idempotent -- safe to run multiple times)
cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
print("  pgvector extension enabled.")

# ============================================================================
# 3. CREATE TABLE WITH vector(768) COLUMN
# ============================================================================
# The vector(768) type stores a 768-dimensional float32 vector.
# 768 = nomic-embed-text dimension. Other models use different sizes:
#   - OpenAI text-embedding-3-small: 1536
#   - Cohere embed-v3: 1024
#   - nomic-embed-text: 768
#
# The metadata columns (source, section, doc_type) are standard SQL columns.
# THIS is the pgvector advantage: vectors and metadata in the same row.

print("\n[STEP 2] Creating table with vector(768) column...")
cur.execute("DROP TABLE IF EXISTS airline_docs;")
cur.execute("""
    CREATE TABLE airline_docs (
        id         SERIAL PRIMARY KEY,
        content    TEXT NOT NULL,
        source     TEXT,
        section    TEXT,
        doc_type   TEXT,
        embedding  vector(768)    -- pgvector column: 768-dim float vector
    );
""")
print("  Table 'airline_docs' created.")
print("  Schema: id | content | source | section | doc_type | embedding vector(768)")

# ============================================================================
# 4. EMBED AND INSERT DOCUMENTS
# ============================================================================
# We embed all documents in one batch call to Ollama, then insert each row
# with its embedding into PostgreSQL.

print("\n[STEP 3] Embedding documents with Ollama nomic-embed-text...")
texts = [d["content"] for d in DOCUMENTS]
vectors = ollama_embed_batch(texts)
print(f"  Embedded {vectors.shape[0]} documents, dimension={vectors.shape[1]}")

print("\n[STEP 4] Inserting documents with embeddings into PostgreSQL...")
for doc, vec in zip(DOCUMENTS, vectors):
    # pgvector expects vectors as string: '[0.1, 0.2, ...]'
    vec_str = "[" + ",".join(str(float(v)) for v in vec) + "]"
    cur.execute(
        """INSERT INTO airline_docs (content, source, section, doc_type, embedding)
           VALUES (%s, %s, %s, %s, %s)""",
        (doc["content"], doc["source"], doc["section"], doc["doc_type"], vec_str),
    )
print(f"  Inserted {len(DOCUMENTS)} documents.")

# ============================================================================
# 5. VECTOR SEARCH WITH SQL
# ============================================================================
# The <=> operator computes cosine distance between two vectors.
# ORDER BY embedding <=> query_vec sorts by similarity (ascending distance).
# We compute similarity as 1 - distance for display.
#
# This is a SEQUENTIAL SCAN (exact search) -- no index yet. For small tables
# (<100k rows) this is fine and gives perfect recall.

def vector_search(query_text, where_clause="", top_k=3):
    """Search airline_docs by embedding similarity, with optional SQL filter."""
    q_vec = ollama_embed(query_text)
    q_str = "[" + ",".join(str(float(v)) for v in q_vec) + "]"

    sql = f"""
        SELECT content, source, section, doc_type,
               1 - (embedding <=> %s::vector) AS similarity
        FROM airline_docs
        {where_clause}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """
    cur.execute(sql, (q_str, q_str, top_k))
    return [
        {"content": r[0], "source": r[1], "section": r[2],
         "doc_type": r[3], "similarity": round(r[4], 4)}
        for r in cur.fetchall()
    ]

print(f"\n{'=' * 78}")
print("VECTOR SEARCH: ORDER BY embedding <=> query_vec (cosine distance)")
print("=" * 78)

queries = [
    "Can I get my money back if I cancel?",
    "Can I bring my dog on the flight?",
    "What is the weight limit for checked luggage?",
]

for query in queries:
    print(f"\n  Query: \"{query}\"")
    results = vector_search(query)
    for i, r in enumerate(results, 1):
        print(f"    [{i}] sim={r['similarity']:.4f}  [{r['source']}] {r['content'][:60]}...")

# ============================================================================
# 6. METADATA FILTERING + VECTOR SEARCH (pgvector's Killer Feature)
# ============================================================================
# This is WHERE pgvector shines over FAISS:
#   - FAISS: you'd need to search first, then filter results in Python
#   - pgvector: WHERE clause filters BEFORE or DURING vector search
#
# Real-world use cases:
#   - "Show me baggage rules" --> WHERE doc_type = 'baggage' + vector search
#   - Multi-tenant SaaS: WHERE tenant_id = 'acme' (access control!)
#   - Time filtering: WHERE created_at > '2024-01-01' + vector search

print(f"\n{'=' * 78}")
print("METADATA FILTERING: WHERE clause + Vector Search (pgvector superpower)")
print("=" * 78)

filter_query = "What are the rules?"

print(f"\n  Query: \"{filter_query}\" -- NO filter (all doc types):")
results = vector_search(filter_query)
for i, r in enumerate(results, 1):
    print(f"    [{i}] sim={r['similarity']:.4f}  [{r['doc_type']:>12}] {r['content'][:55]}...")

print(f"\n  Query: \"{filter_query}\" -- WHERE doc_type = 'baggage':")
results = vector_search(filter_query, "WHERE doc_type = 'baggage'")
for i, r in enumerate(results, 1):
    print(f"    [{i}] sim={r['similarity']:.4f}  [{r['doc_type']:>12}] {r['content'][:55]}...")

print(f"\n  Query: \"{filter_query}\" -- WHERE doc_type = 'cancellation':")
results = vector_search(filter_query, "WHERE doc_type = 'cancellation'")
for i, r in enumerate(results, 1):
    print(f"    [{i}] sim={r['similarity']:.4f}  [{r['doc_type']:>12}] {r['content'][:55]}...")

print("\n  INSIGHT: Same query, completely different results based on SQL filter.")
print("  In FAISS, you'd have to post-filter and might lose your top-k.")

# ============================================================================
# 7. INDEX TYPES: IVFFlat vs HNSW
# ============================================================================
# Without an index, pgvector does sequential scan (exact but O(n)).
# For large tables, you create an approximate index:
#
# IVFFlat:
#   - Cluster-based (same concept as FAISS IVF)
#   - Requires: lists parameter (number of clusters)
#   - Good for: tables with 100k-1M rows
#   - Must build after data is loaded (uses existing data to create clusters)
#
# HNSW:
#   - Graph-based (same concept as FAISS HNSW)
#   - Requires: m (edges per node), ef_construction (build quality)
#   - Good for: best recall/latency, tables up to ~10M rows
#   - Higher memory usage than IVFFlat
#   - Can be built incrementally (inserts update the graph)
#
# Operator classes (must match your distance metric):
#   - vector_cosine_ops  for <=> (cosine distance) -- most common for text
#   - vector_l2_ops      for <-> (L2/Euclidean distance)
#   - vector_ip_ops      for <#> (inner product)

print(f"\n{'=' * 78}")
print("INDEX TYPES: IVFFlat vs HNSW")
print("=" * 78)

# IVFFlat index
print("\n  Creating IVFFlat index...")
cur.execute("DROP INDEX IF EXISTS idx_ivfflat_airline;")
cur.execute("""
    CREATE INDEX idx_ivfflat_airline
    ON airline_docs
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 4);
""")
# NOTE: lists = 4 because we only have 10 rows. In production:
#   - lists = sqrt(num_rows) for < 1M rows
#   - lists = num_rows / 1000 for > 1M rows
print("  IVFFlat index created (lists=4, vector_cosine_ops)")
print("  Query tuning: SET ivfflat.probes = 10; (like FAISS nprobe)")

# HNSW index
print("\n  Creating HNSW index...")
cur.execute("DROP INDEX IF EXISTS idx_hnsw_airline;")
cur.execute("""
    CREATE INDEX idx_hnsw_airline
    ON airline_docs
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
""")
print("  HNSW index created (m=16, ef_construction=64, vector_cosine_ops)")
print("  Query tuning: SET hnsw.ef_search = 100; (like FAISS efSearch)")

print("""
  INDEX COMPARISON:
  +------------------+------------------+------------------+
  | Feature          | IVFFlat          | HNSW             |
  +------------------+------------------+------------------+
  | Algorithm        | K-means clusters | Proximity graph  |
  | Build time       | Faster           | Slower           |
  | Query speed      | Fast             | Faster           |
  | Recall           | Good             | Better           |
  | Memory           | Lower            | Higher           |
  | Incremental add  | Rebuild needed   | Supports it      |
  | Tuning knob      | probes           | ef_search        |
  +------------------+------------------+------------------+

  RECOMMENDATION: Use HNSW unless you have memory constraints.
  pgvector 0.5+ made HNSW the default recommendation.""")

# ============================================================================
# 8. DISTANCE OPERATORS EXPLAINED
# ============================================================================

print(f"\n{'=' * 78}")
print("DISTANCE OPERATORS: Three Ways to Measure Similarity")
print("=" * 78)

print("""
  pgvector provides three distance operators:

  OPERATOR  NAME             FORMULA                    USE CASE
  --------  ---------------  -------------------------  ---------------------------
  <=>       Cosine distance  1 - cos(a, b)              Text embeddings (most common)
  <->       L2 distance      sqrt(sum((a-b)^2))         Image embeddings, spatial
  <#>       Inner product    -dot(a, b) (neg for ASC)   Normalized vectors (fastest)

  SQL EXAMPLES:
    -- Cosine (most common for text):
    SELECT * FROM docs ORDER BY embedding <=> query_vec LIMIT 5;

    -- L2 (Euclidean):
    SELECT * FROM docs ORDER BY embedding <-> query_vec LIMIT 5;

    -- Inner product (use with normalized vectors):
    SELECT * FROM docs ORDER BY embedding <#> query_vec LIMIT 5;

  NOTE: All operators return DISTANCE (smaller = more similar), so we
  ORDER BY ... ASC (which is the default). For similarity scores, compute:
    cosine_similarity = 1 - cosine_distance
""")

# Demonstrate all three operators on one query
print("  Demonstrating all three operators on: \"baggage weight limit\"")
demo_q = ollama_embed("baggage weight limit")
demo_str = "[" + ",".join(str(float(v)) for v in demo_q) + "]"

for op_name, op, score_fn in [
    ("Cosine (<=>)", "<=>", "1 - (embedding <=> %s::vector)"),
    ("L2     (<->)", "<->", "-(embedding <-> %s::vector)"),
    ("IP     (<#>)", "<#>", "-(embedding <#> %s::vector)"),
]:
    cur.execute(
        f"SELECT content, {score_fn} AS score FROM airline_docs "
        f"ORDER BY embedding {op} %s::vector LIMIT 1",
        (demo_str, demo_str),
    )
    row = cur.fetchone()
    print(f"    {op_name}: score={row[1]:.4f}  \"{row[0][:55]}...\"")

# ============================================================================
# 9. COMPARISON TABLE: pgvector vs FAISS vs Pinecone
# ============================================================================

print(f"\n{'=' * 78}")
print("COMPARISON: pgvector vs FAISS vs Pinecone -- When to Pick Each")
print("=" * 78)

print("""
  +--------------------+--------------------+--------------------+--------------------+
  | Feature            | pgvector           | FAISS              | Pinecone           |
  +--------------------+--------------------+--------------------+--------------------+
  | Type               | Postgres extension | C++ library        | Managed SaaS       |
  | SQL support        | Full SQL           | None               | None               |
  | Metadata filter    | WHERE clause       | DIY in Python      | Built-in filter    |
  | ACID transactions  | Yes (PostgreSQL)   | No                 | No                 |
  | Joins with tables  | Yes (relational!)  | No                 | No                 |
  | Access control     | SQL GRANT/RLS      | None               | API key + filter   |
  | Scale              | ~10M rows          | Billions (w/ PQ)   | Billions           |
  | Latency            | 5-50ms (indexed)   | <1ms (in-memory)   | 10-50ms (API)     |
  | Ops burden         | Manage PostgreSQL  | Embed in app       | Zero (managed)     |
  | Cost               | Free (OSS)         | Free (OSS)         | Pay per query      |
  +--------------------+--------------------+--------------------+--------------------+

  DECISION GUIDE:
    - "I already use PostgreSQL"                  --> pgvector (no new infra!)
    - "I need access control on vectors"          --> pgvector (SQL GRANT, RLS)
    - "I need metadata filtering + vector search" --> pgvector (WHERE + <=>)
    - "I need sub-millisecond latency"            --> FAISS (in-memory)
    - "I need billion-scale, zero ops"            --> Pinecone (managed)
    - "I'm building an MVP/prototype"             --> pgvector (simplest to deploy)

  pgvector's KILLER ADVANTAGE:
    Your vectors live in the SAME database as your users, orders, products.
    One query can JOIN vectors with relational data. No sync pipeline needed.
""")

# ============================================================================
# 10. KEY TAKEAWAYS
# ============================================================================

print("=" * 78)
print("KEY TAKEAWAYS")
print("=" * 78)
print("""
  1. pgvector adds vector(N) type + distance operators to standard PostgreSQL.
     No separate vector database needed.

  2. The <=> operator computes cosine distance. ORDER BY embedding <=> query_vec
     gives you vector search in one line of SQL.

  3. Metadata filtering via WHERE clause is pgvector's superpower. FAISS cannot
     do this natively -- you'd need post-filtering in Python.

  4. Two index types: IVFFlat (cluster-based, faster build) and HNSW
     (graph-based, better recall). Both use operator classes like vector_cosine_ops.

  5. Three distance operators: <=> (cosine), <-> (L2), <#> (inner product).
     Use cosine for text embeddings, L2 for images, IP for normalized vectors.

  6. pgvector is the best choice when you already use PostgreSQL and need
     vectors alongside relational data (users, orders, access control).

  7. Scale limit: ~10M rows with HNSW index. Beyond that, consider FAISS
     (with PQ) or Pinecone for billion-scale workloads.

  INTERVIEW ONE-LINER:
    "pgvector stores vectors as a native PostgreSQL type, enabling SQL-based
     vector search with WHERE-clause metadata filtering, ACID transactions,
     and HNSW/IVFFlat indexes -- all without a separate vector database."
""")

# Cleanup
cur.close()
conn.close()
print("POWERED BY: Ollama nomic-embed-text (768-dim) + pgvector + PostgreSQL")
