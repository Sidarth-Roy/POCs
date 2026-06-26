"""
POC 12 -- LLM-as-Judge: Scoring RAG Answers with Structured Rubrics
====================================================================
Goal: Use llama3.2 as a judge to score faithfulness and relevance on a 1-5
      scale with explicit rubrics. This is how production eval pipelines work
      when embedding similarity is not fine-grained enough.

Mental model before we touch any code:
  Why LLM-as-judge over embedding similarity?
    - Embeddings give you ONE number: "how similar are these vectors?"
    - An LLM judge can reason: "Claim X is in the context but Claim Y is not."
    - You need GRANULARITY: "mostly faithful with one hallucinated detail" vs
      "completely fabricated" -- embeddings can't distinguish these.

  The LLM-as-judge pattern:
    1. Define a scoring RUBRIC (explicit criteria for each score level)
    2. Feed the rubric + the content to judge into the LLM
    3. Ask for a structured JSON response: {"score": N, "reasoning": "..."}
    4. Parse and aggregate across your test set

  This is the EXACT approach used by:
    - RAGAS (faithfulness metric uses GPT-4 as judge)
    - OpenAI Evals (model-graded evals)
    - Anthropic's constitutional AI (self-critique)
    - LMSYS Chatbot Arena (pairwise comparison with GPT-4 judge)

Powered by: Ollama llama3.2 (real local LLM judge, no simulation)

Run:
    ollama pull llama3.2
    python poc12_llm_as_judge.py
"""

import sys, json
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")
from ollama_utils import ollama_generate


# ==============================================================================
# SCORING RUBRIC 1: FAITHFULNESS (1-5)
# ==============================================================================
# Faithfulness = every claim in the answer is grounded in the provided context.
# This is the MOST IMPORTANT metric for production RAG -- hallucination kills trust.
#
# The rubric must be EXPLICIT. Vague instructions like "score faithfulness" give
# inconsistent results. Each level needs concrete criteria.
#
# In production: You'd version-control these rubrics alongside your prompts.
#                Changes to the rubric = changes to your eval baseline.

FAITHFULNESS_RUBRIC = """You are a strict factual evaluator. Your job is to score FAITHFULNESS.

DEFINITION: Faithfulness measures whether every factual claim in the ANSWER is
directly supported by the provided CONTEXT. Claims not in the context are hallucinations.

CONTEXT:
{context}

ANSWER TO EVALUATE:
{answer}

SCORING RUBRIC (use these exact criteria):
  1 = HEAVY HALLUCINATION: Most claims are fabricated or contradicted by context.
      Example: Context says "15 kg" but answer says "30 kg" and adds made-up policies.
  2 = SIGNIFICANT HALLUCINATION: Several claims not in context (2+ fabricated facts).
      Example: One fact correct, but adds "priority handling" and "free wrapping" not in context.
  3 = PARTIAL HALLUCINATION: Mostly supported, but 1-2 claims are unsupported.
      Example: Gets the main fact right but adds a minor detail not in context.
  4 = FAITHFUL WITH PARAPHRASING: All facts from context, rephrased but accurate.
      Example: Context says "15 kg for economy", answer says "economy passengers get 15 kg."
  5 = PERFECTLY FAITHFUL: Every claim directly traceable to context, no additions.
      Example: Answer is essentially a subset of the context information.

IMPORTANT RULES:
- If the answer honestly says "I don't have enough information", score 5 (honest refusal).
- Opinions, hedging language ("usually", "typically") count as unsupported claims.
- Do NOT reward the answer for being well-written. Only score factual grounding.

Respond in ONLY this JSON format, nothing else:
{{"score": <1-5>, "claims_found": <number of distinct claims>, "unsupported": <number unsupported>, "reasoning": "<one sentence explaining the score>"}}"""


# ==============================================================================
# SCORING RUBRIC 2: RELEVANCE (1-5)
# ==============================================================================
# Relevance = does the answer actually address what the user asked?
# A perfectly faithful answer can still be irrelevant (answering the wrong question).
#
# Example:
#   Q: "How do I cancel my flight?"
#   A: "Economy class gets 15 kg baggage."  -> faithful to context, but IRRELEVANT
#
# This is why you need BOTH metrics. Faithfulness without relevance is useless.

RELEVANCE_RUBRIC = """You are evaluating whether an answer addresses the user's question.

DEFINITION: Relevance measures whether the ANSWER directly and completely addresses
the QUESTION asked. An irrelevant answer may be factually correct but useless.

QUESTION:
{question}

ANSWER TO EVALUATE:
{answer}

SCORING RUBRIC (use these exact criteria):
  1 = COMPLETELY OFF-TOPIC: Answer has nothing to do with the question.
      Example: Q asks about cancellation, A talks about weather.
  2 = TANGENTIALLY RELATED: Answer mentions the topic but doesn't address the question.
      Example: Q asks "how to cancel", A explains what cancellation policies exist in general.
  3 = PARTIALLY ADDRESSES: Answers part of the question but misses key aspects.
      Example: Q asks about "full cancellation policy", A only mentions the refund timeline.
  4 = MOSTLY COMPLETE: Addresses the question well with minor gaps or excess info.
      Example: Answers the question but includes unnecessary tangential details.
  5 = PERFECTLY RELEVANT: Directly and completely addresses exactly what was asked.
      Example: Q asks about baggage limit, A states the exact limit and nothing else.

IMPORTANT RULES:
- Do NOT penalize for being concise. Short and relevant > long and wandering.
- Do NOT reward for being detailed if the details don't answer the question.
- If the answer says "I don't know" but the question is answerable, score 2 (not helpful).

Respond in ONLY this JSON format, nothing else:
{{"score": <1-5>, "reasoning": "<one sentence explaining the score>"}}"""


# ==============================================================================
# JUDGE FUNCTION -- sends rubric to LLM and parses structured response
# ==============================================================================
# The key engineering here is ROBUST JSON PARSING.
# LLMs often wrap JSON in markdown (```json ... ```) or add preamble text.
# We extract the first { ... } block and parse that.
#
# In production: Use structured output (function calling, JSON mode) if available.
#                For Ollama, we rely on prompt engineering + defensive parsing.

def judge(metric: str, **kwargs) -> dict:
    """
    Score a RAG output using LLM-as-judge with explicit rubric.

    Args:
        metric: "faithfulness" or "relevance"
        **kwargs: context/answer for faithfulness, question/answer for relevance

    Returns:
        {"score": 1-5, "reasoning": "..."} or error dict
    """
    if metric == "faithfulness":
        rubric = FAITHFULNESS_RUBRIC
    elif metric == "relevance":
        rubric = RELEVANCE_RUBRIC
    else:
        return {"score": "?", "reasoning": f"Unknown metric: {metric}"}

    prompt = rubric.format(**kwargs)

    # Call the LLM -- temperature=0.0 for deterministic judging
    raw = ollama_generate(prompt, temperature=0.0)

    # Defensive JSON extraction
    try:
        # Find the first complete JSON object in the response
        start = raw.index("{")
        end = raw.rindex("}") + 1
        parsed = json.loads(raw[start:end])

        # Validate score is in range
        score = parsed.get("score", "?")
        if isinstance(score, (int, float)) and not (1 <= score <= 5):
            parsed["warning"] = f"Score {score} outside 1-5 range"

        return parsed

    except (ValueError, json.JSONDecodeError):
        # LLM didn't produce valid JSON -- return the raw text for debugging
        return {"score": "PARSE_ERROR", "reasoning": f"Could not parse: {raw[:150]}"}


# ==============================================================================
# TEST CASES -- each case exercises a different judge scenario
# ==============================================================================
# These cases are designed so that faithfulness and relevance scores DIVERGE,
# proving you need both metrics.
#
# FAITHFUL + IRRELEVANT = right facts, wrong question (useless)
# HALLUCINATED + RELEVANT = right topic, wrong facts (dangerous)

TEST_CASES = [
    # CASE 1: Perfect answer -- faithful AND relevant
    {
        "id": "FAITHFUL",
        "question": "What is the baggage allowance for economy and business class?",
        "context": "Checked baggage allowance is 15 kg for economy class and 25 kg for business class. "
                   "Excess baggage is charged at INR 500 per kg for domestic flights.",
        "answer": "Economy passengers get 15 kg and business class gets 25 kg of checked baggage. "
                  "Excess baggage costs INR 500 per kg on domestic routes.",
        "expected_faith": "HIGH (4-5): every claim from context",
        "expected_relev": "HIGH (4-5): directly answers what was asked",
    },

    # CASE 2: Hallucinated details -- generates plausible but fabricated facts
    {
        "id": "HALLUCINATED",
        "question": "What is the baggage allowance for economy class?",
        "context": "Checked baggage allowance is 15 kg for economy class and 25 kg for business class.",
        "answer": "Economy gets 15 kg, business gets 25 kg. First class passengers receive 40 kg "
                  "with priority handling and complimentary baggage wrapping at all airports.",
        "expected_faith": "LOW (1-2): 'First class', '40 kg', 'priority handling', 'wrapping' all fabricated",
        "expected_relev": "MEDIUM (3-4): addresses baggage topic but adds irrelevant class",
    },

    # CASE 3: Completely off-topic -- answer has nothing to do with the question
    {
        "id": "IRRELEVANT",
        "question": "How do I cancel my flight booking?",
        "context": "You can cancel through the website or app within 24 hours for a full refund. "
                   "Flexi Plus bookings can be cancelled anytime with zero penalty.",
        "answer": "The weather in Delhi is usually hot in summer with temperatures reaching 45 degrees "
                  "Celsius. Monsoon season starts in July and lasts until September.",
        "expected_faith": "LOW (1): nothing in answer matches context",
        "expected_relev": "LOW (1): answer about weather, question about cancellation",
    },

    # CASE 4: Partial answer -- addresses the question but misses key details
    # This is the SUBTLEST case. The judge must distinguish "partial" from "complete".
    {
        "id": "PARTIAL",
        "question": "What is the full cancellation and refund policy for Flexi Plus bookings?",
        "context": "Flexi Plus fare bookings can be cancelled at any time with zero cancellation penalty. "
                   "Refunds are processed to the original payment method within 7-10 business days. "
                   "Passengers may cancel through the website, mobile app, or customer care.",
        "answer": "Flexi Plus bookings have zero cancellation penalty.",
        "expected_faith": "HIGH (4-5): the one claim is fully supported",
        "expected_relev": "MEDIUM (3): misses refund timeline, cancellation channels, and payment method info",
    },
]


# ==============================================================================
# RUN THE JUDGE ON ALL CASES
# ==============================================================================

print("=" * 80)
print("POC 12 -- LLM-AS-JUDGE: SCORING RAG ANSWERS (Ollama llama3.2)")
print("=" * 80)
print("""
  Model: llama3.2 (local, via Ollama)
  Metrics: Faithfulness (1-5) + Relevance (1-5)
  Method: Explicit rubrics -> structured JSON response -> parse and score
""")

all_results = []

for case in TEST_CASES:
    print(f"\n{'=' * 80}")
    print(f"  CASE: {case['id']}")
    print(f"  Question: {case['question']}")
    print(f"  Context:  {case['context'][:80]}...")
    print(f"  Answer:   {case['answer'][:80]}...")
    print(f"\n  Expected faithfulness: {case['expected_faith']}")
    print(f"  Expected relevance:   {case['expected_relev']}")

    # Score faithfulness
    faith = judge("faithfulness", context=case["context"], answer=case["answer"])
    # Score relevance
    relev = judge("relevance", question=case["question"], answer=case["answer"])

    print(f"\n  FAITHFULNESS SCORE: {faith.get('score', '?')}/5")
    if "claims_found" in faith:
        print(f"    Claims: {faith.get('claims_found', '?')} found, {faith.get('unsupported', '?')} unsupported")
    print(f"    Reasoning: {faith.get('reasoning', 'N/A')}")

    print(f"\n  RELEVANCE SCORE:   {relev.get('score', '?')}/5")
    print(f"    Reasoning: {relev.get('reasoning', 'N/A')}")

    all_results.append({
        "id": case["id"],
        "faithfulness": faith.get("score", "?"),
        "relevance": relev.get("score", "?"),
    })


# ==============================================================================
# SUMMARY TABLE
# ==============================================================================

print(f"\n\n{'=' * 80}")
print("SCORING SUMMARY")
print("=" * 80)

print(f"\n  {'Case':<16} {'Faithfulness':>14} {'Relevance':>12}")
print(f"  {'-'*16} {'-'*14} {'-'*12}")

for r in all_results:
    f_str = f"{r['faithfulness']}/5" if isinstance(r["faithfulness"], (int, float)) else str(r["faithfulness"])
    r_str = f"{r['relevance']}/5" if isinstance(r["relevance"], (int, float)) else str(r["relevance"])
    print(f"  {r['id']:<16} {f_str:>14} {r_str:>12}")

print(f"""
  INTERPRETATION MATRIX:
  +-------------------+------------------+-------------------+
  |                   | Faithful (4-5)   | Unfaithful (1-2)  |
  +-------------------+------------------+-------------------+
  | Relevant (4-5)    | IDEAL            | DANGEROUS         |
  |                   | (correct answer) | (plausible lies)  |
  +-------------------+------------------+-------------------+
  | Irrelevant (1-2)  | USELESS          | WORST CASE        |
  |                   | (right facts,    | (wrong facts,     |
  |                   |  wrong question) |  wrong question)  |
  +-------------------+------------------+-------------------+
""")


# ==============================================================================
# KNOWN BIASES IN LLM-AS-JUDGE
# ==============================================================================
# These are well-documented in the research literature. You MUST know these
# for an interview -- they show you understand the limitations of the approach.

print("=" * 80)
print("KNOWN BIASES IN LLM-AS-JUDGE (important for interviews)")
print("=" * 80)
print("""
  1. SELF-ENHANCEMENT BIAS (a.k.a. self-preference bias)
     An LLM judge tends to rate outputs from the SAME model family higher.
     GPT-4 prefers GPT-4 outputs. Claude prefers Claude outputs.
     Mitigation: Use a DIFFERENT model as judge than the generator.
                 Or use multiple judges and average scores.

  2. POSITION BIAS
     In pairwise comparison (A vs B), the judge favors the FIRST response.
     This is a known issue in LMSYS Chatbot Arena evaluations.
     Mitigation: Run each comparison TWICE with swapped positions.
                 Only count a win if the same response wins in both positions.

  3. VERBOSITY BIAS
     Longer, more detailed answers get higher scores even when the extra
     detail is irrelevant or wrong. The judge conflates length with quality.
     Mitigation: Add explicit rubric instructions: "Do NOT reward length."
                 Normalize scores by answer length in post-processing.

  4. AUTHORITY BIAS
     Answers that use confident, authoritative language score higher than
     hedged/uncertain answers, even when the hedged answer is more accurate.
     Mitigation: Rubric should explicitly state "confident tone != correctness."

  5. FORMAT BIAS
     Well-formatted answers (bullet points, headers) score higher than
     plain text with the same content. Judges reward presentation.
     Mitigation: Strip formatting before judging, or add "ignore formatting"
                 to the rubric.

  PRACTICAL ADVICE FOR PRODUCTION:
    - Always use a STRONGER model as judge than the generator
    - Run 3+ judges and take the majority vote (reduces variance)
    - Calibrate with human-labeled gold set (100+ examples)
    - Track judge agreement with human raters (Cohen's kappa)
    - Version your rubrics -- rubric changes invalidate historical scores
""")


# ==============================================================================
# KEY TAKEAWAYS -- what to say in the interview
# ==============================================================================

print("=" * 80)
print("KEY TAKEAWAYS -- what to say in the interview")
print("=" * 80)
print("""
  1. LLM-as-judge replaces human eval for scale: 1000s of test cases, seconds not days.
  2. The RUBRIC is everything. Vague rubrics -> inconsistent scores. Each level
     needs concrete criteria with examples.
  3. Always return STRUCTURED output (JSON with score + reasoning). The reasoning
     lets you debug when scores seem wrong.
  4. You need BOTH faithfulness AND relevance. High faith + low relevance = useless.
     Low faith + high relevance = dangerous hallucination.
  5. Know the biases: self-preference, position, verbosity, authority, format.
     These come up in every ML interview about eval methodology.
  6. In production: use a stronger model as judge (GPT-4, Claude) than the generator.
     Cross-model judging reduces self-enhancement bias.

  One-liner for the interview:
    "I use LLM-as-judge with explicit 1-5 rubrics for faithfulness and relevance.
     The rubric defines each score level with examples, the LLM returns structured
     JSON, and I'm aware of the biases -- self-preference, position, and verbosity
     -- which I mitigate with cross-model judging and human calibration."
""")
