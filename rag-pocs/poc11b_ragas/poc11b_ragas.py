"""
POC 11b -- RAGAS: RAG Evaluation with the Real Framework + Ollama
=================================================================
Goal: Run the actual RAGAS library against Ollama locally. See the real
      metrics (faithfulness, relevancy, precision, recall) computed by
      the industry-standard evaluation framework.

RAGAS = Retrieval Augmented Generation Assessment
  - Standard open-source RAG eval framework (most cited in interviews)
  - Uses LLM-as-judge internally for faithfulness and relevancy
  - Four core metrics (same as POC 11, now computed by RAGAS properly)

Powered by: Ollama (llama3.2 as LLM judge, nomic-embed-text for embeddings)

Run:
    pip install ragas datasets langchain-ollama
    ollama pull llama3.2
    ollama pull nomic-embed-text
    python poc11b_ragas.py

NOTE: RAGAS on local CPU models is SLOW (~5-10 min for 3 samples).
      In production you'd use GPT-4/Claude for faster, higher-quality scoring.
"""

import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")

try:
    from langchain_ollama import ChatOllama, OllamaEmbeddings
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "langchain-ollama", "-q"])
    from langchain_ollama import ChatOllama, OllamaEmbeddings

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

# ──────────────────────────────────────────────────────────────────────────────
# Configure Ollama as the LLM + embeddings backend for RAGAS
# ──────────────────────────────────────────────────────────────────────────────
# In production you'd use:
#   llm = ChatOpenAI(model="gpt-4o")
#   embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
# Same evaluate() call, same metrics — just swap the backend.

llm = ChatOllama(model="llama3.2", temperature=0.0, num_predict=512)
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Increase timeout for slow CPU inference
os.environ["RAGAS_TIMEOUT"] = "300"

# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 -- Build evaluation dataset
# ──────────────────────────────────────────────────────────────────────────────
# RAGAS needs: question, answer, contexts, ground_truth
# Kept to 3 samples for CPU speed. Production: 50-100 samples.

eval_data = {
    "question": [
        # Case 1: Good answer from good context
        "What is the checked baggage allowance for economy class?",
        # Case 2: Answer has hallucination
        "What is the excess baggage charge for domestic flights?",
        # Case 3: Perfect end-to-end
        "Are pets allowed on IndiGo flights?",
    ],
    "answer": [
        "Economy class passengers are allowed 15 kg of checked baggage.",
        "Excess baggage is charged at INR 500 per kg. Premium passengers also get priority handling at the counter.",
        "Yes, pets under 8 kg are allowed in the cabin. Service animals are free with documentation.",
    ],
    "contexts": [
        ["Checked baggage allowance is 15 kg for economy class and 25 kg for business class."],
        ["Excess baggage beyond the free allowance is charged at INR 500 per kg for domestic flights."],
        ["Pets are allowed in the cabin if they weigh under 8 kg including the carrier.",
         "Service animals are permitted in the cabin at no extra charge with valid documentation."],
    ],
    "ground_truth": [
        "Economy class passengers are permitted 15 kg of checked baggage.",
        "Excess baggage is charged at INR 500 per kg for domestic flights.",
        "Pets under 8 kg are allowed in the cabin. Service animals are permitted free with documentation.",
    ],
}

dataset = Dataset.from_dict(eval_data)

print("=" * 75)
print("RAGAS EVALUATION -- POWERED BY OLLAMA (fully local)")
print("=" * 75)
print(f"  LLM: llama3.2 (for faithfulness, relevancy, recall)")
print(f"  Embeddings: nomic-embed-text (for answer relevancy)")
print(f"  Samples: {len(dataset)}")
print(f"\n  Running evaluation (5-10 min on CPU -- RAGAS makes ~15 LLM calls)...")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 2 -- Run RAGAS evaluation
# ──────────────────────────────────────────────────────────────────────────────

results = evaluate(
    dataset=dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    llm=llm,
    embeddings=embeddings,
    raise_exceptions=False,
)

# ──────────────────────────────────────────────────────────────────────────────
# STEP 3 -- Display results
# ──────────────────────────────────────────────────────────────────────────────

print(f"\n  AGGREGATE SCORES:")
df = results.to_pandas()
for col in df.columns:
    if col not in ["question", "answer", "contexts", "ground_truth"]:
        vals = df[col].dropna()
        if len(vals) > 0:
            try:
                avg = vals.astype(float).mean()
                print(f"    {col:25s}: {avg:.4f}")
            except (ValueError, TypeError):
                pass

print(f"\n  PER-SAMPLE SCORES:")
for i, row in df.iterrows():
    print(f"\n    Case {i+1}: {eval_data['question'][i][:50]}...")
    for col in df.columns:
        if col not in ["question", "answer", "contexts", "ground_truth"]:
            val = row[col]
            try:
                print(f"      {col:25s}: {float(val):.4f}")
            except (ValueError, TypeError):
                if val is not None:
                    print(f"      {col:25s}: {val}")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 4 -- Interpretation guide
# ──────────────────────────────────────────────────────────────────────────────

print(f"\n{'=' * 75}")
print("HOW TO INTERPRET RAGAS SCORES")
print("=" * 75)
print("""
  Case 1 (good answer): expect all metrics HIGH (~0.8+)
  Case 2 (hallucination): expect FAITHFULNESS LOW (LLM added "priority handling")
  Case 3 (perfect): expect all metrics HIGH (~0.9+)

  DIAGNOSIS:
    Faithfulness LOW      -> LLM hallucinating -> fix grounding prompt
    Answer Relevancy LOW  -> off-topic answer -> fix prompt / query rewrite
    Context Precision LOW -> noisy retrieval -> add reranking
    Context Recall LOW    -> missing chunks -> increase top-k / hybrid search
""")

print(f"{'=' * 75}")
print("KEY TAKEAWAYS")
print("=" * 75)
print("""
  1. RAGAS is the standard RAG eval framework. Name it first in interviews.
  2. Four metrics: faithfulness, answer_relevancy, context_precision, context_recall.
  3. Uses LLM-as-judge internally -- works with ANY LLM backend (OpenAI, Ollama, etc.)
  4. Eval dataset format: question, answer, contexts, ground_truth.
  5. In CI/CD: set threshold gates per metric, fail PR if any drops.
  6. Also know: DeepEval, TruLens, LangSmith evals.

  INTERVIEW ONE-LINER:
    "I use RAGAS for automated RAG evaluation -- four metrics scoring retrieval
     and generation separately. I run it in CI/CD with threshold gates so any
     change that degrades quality gets caught before deployment."
""")
print("POWERED BY: RAGAS + Ollama (llama3.2 + nomic-embed-text) -- fully local")
print("=" * 75)
