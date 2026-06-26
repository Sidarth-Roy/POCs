"""
POC 19 -- Pydantic Models for Structured LLM Output Validation
===============================================================
Goal: Understand WHY Pydantic is essential for LLM apps and HOW to enforce
      typed, validated, business-rule-checked output from any LLM.

Mental model before we touch any code:
  - LLMs return FREE-TEXT strings. Even when you ask for JSON, they might:
      * Add markdown backticks: ```json { ... } ```
      * Hallucinate extra fields: {"answer": "...", "mood": "happy"}
      * Use wrong types: {"confidence": "high"} instead of {"confidence": 0.9}
      * Violate business rules: {"status": "maybe"} when only "cancelled"/"pending" are valid
  - Pydantic is a Python library that defines a SCHEMA (what fields, what types, what rules)
    and VALIDATES the LLM output against it. If validation fails, you get a clear error
    message that you can send BACK to the LLM to fix its response.
  - This is the PRODUCTION pattern used by every serious LLM application:
      LLM generates JSON -> Pydantic validates -> on failure, retry with error message.

  WHY Pydantic specifically (not just json.loads)?
    - json.loads only checks syntax: is this valid JSON?
    - Pydantic checks SEMANTICS: is this the RIGHT structure with VALID values?
    - json.loads("{'confidence': 'high'}") -> valid JSON, but 'high' is not a float
    - Pydantic catches this and says: "confidence: value is not a valid float"
    - Pydantic also handles: missing fields, extra fields, nested objects, custom rules

  HOW it catches hallucinated fields:
    - By default, Pydantic's BaseModel only allows fields you defined.
    - If the LLM adds {"answer": "...", "mood": "happy"}, Pydantic ignores "mood"
      (or raises an error in strict mode). Your downstream code never sees hallucinated fields.

Powered by: Ollama (llama3.2 via ollama_utils for generation)

Run:
    ollama pull llama3.2
    python poc19_pydantic_llm.py
"""

import sys, json
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")

from typing import Optional
from pydantic import BaseModel, Field, field_validator, model_validator
from ollama_utils import ollama_generate


# ══════════════════════════════════════════════════════════════════════════════
# PATTERN 1: BASIC -- Parse LLM JSON into a Typed Model
# ══════════════════════════════════════════════════════════════════════════════
#
# The simplest case: define what fields you expect, what types they should be,
# and what constraints they must satisfy.
#
# Field(...) lets you add:
#   - ge/le/gt/lt: numeric bounds (ge=0.0, le=1.0 means 0 <= value <= 1)
#   - min_length/max_length: string/list length constraints
#   - description: documents the field (also sent to the LLM as part of the schema!)
#
# When we send the JSON schema to the LLM, it sees the field descriptions
# and constraints -- this helps it generate valid output on the first try.

class FlightAnswer(BaseModel):
    """Structured Q&A response from the LLM with confidence scoring."""
    answer: str = Field(description="The answer to the user's question")
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence score between 0 and 1"
    )
    sources: list[str] = Field(
        description="List of source documents used to generate the answer"
    )

# What Pydantic checks for FlightAnswer:
#   - answer: must be a string (not null, not int)
#   - confidence: must be a float, must be >= 0.0 AND <= 1.0
#     (catches "confidence": 1.5 or "confidence": -0.1 or "confidence": "high")
#   - sources: must be a list of strings (not a single string, not null)


# ══════════════════════════════════════════════════════════════════════════════
# PATTERN 2: NESTED -- Complex Structured Output with Sub-Models
# ══════════════════════════════════════════════════════════════════════════════
#
# Real-world LLM outputs are often NESTED: an itinerary has flight segments,
# a report has sections, a conversation has turns.
#
# Pydantic handles nesting naturally: define a model for the inner object,
# then use it as a field type in the outer model.
#
# This is powerful because validation cascades: if ANY segment has an invalid
# 2-letter airport code, the entire Itinerary validation fails with a clear error.

class FlightSegment(BaseModel):
    """A single flight leg within an itinerary."""
    flight_number: str = Field(description="Flight number like 6E-2142")
    origin: str = Field(
        min_length=3, max_length=3,
        description="3-letter IATA airport code for departure (e.g., DEL)"
    )
    destination: str = Field(
        min_length=3, max_length=3,
        description="3-letter IATA airport code for arrival (e.g., BOM)"
    )
    departure: str = Field(description="Departure time in HHMM format")
    fare_class: str = Field(description="Fare class: Economy, Business, etc.")


class Itinerary(BaseModel):
    """Complete travel itinerary with one or more flight segments."""
    passenger: str = Field(description="Passenger full name")
    pnr: str = Field(description="Booking reference (PNR)")
    segments: list[FlightSegment] = Field(
        min_length=1,
        description="List of flight segments (must have at least one)"
    )
    total_fare: float = Field(
        gt=0,
        description="Total fare amount in INR (must be positive)"
    )

# What Pydantic checks for Itinerary:
#   - segments: must be a non-empty list of FlightSegment objects
#   - Each segment: origin/destination must be exactly 3 characters
#   - total_fare: must be > 0 (gt=0 means strictly greater than)
#   - If the LLM generates "origin": "Delhi", Pydantic rejects it (not 3 chars)


# ══════════════════════════════════════════════════════════════════════════════
# PATTERN 3: CUSTOM VALIDATORS -- Business Rules Beyond Type Checking
# ══════════════════════════════════════════════════════════════════════════════
#
# Sometimes type checking isn't enough. You need BUSINESS LOGIC:
#   - "status must be one of {cancelled, pending, rejected}" (enum constraint)
#   - "if status is 'rejected', refund_amount must be 0" (cross-field logic)
#
# Pydantic provides two types of custom validators:
#
# @field_validator("field_name") -- validates a SINGLE field
#   - Runs after type checking
#   - Can transform the value (e.g., lowercase) or raise ValueError
#   - Great for enum checks, format validation, normalization
#
# @model_validator(mode="after") -- validates MULTIPLE fields together
#   - Runs after ALL individual field validators pass
#   - Has access to the entire model instance (self.field1, self.field2)
#   - Great for cross-field business rules

class CancellationResponse(BaseModel):
    """Response for a booking cancellation request with business rule validation."""
    pnr: str = Field(description="Booking reference")
    status: str = Field(description="Cancellation status: cancelled, pending, or rejected")
    refund_amount: float = Field(ge=0, description="Refund amount in INR (>= 0)")
    cancellation_fee: float = Field(ge=0, description="Cancellation fee in INR (>= 0)")
    reason: Optional[str] = Field(default=None, description="Reason for rejection (if rejected)")

    @field_validator("status")
    @classmethod
    def validate_status(cls, v: str) -> str:
        """
        ENUM VALIDATOR: Ensure status is one of the allowed values.

        WHY? LLMs love to hallucinate status values:
          - "status": "approved" (not in our system)
          - "status": "Cancelled" (wrong case)
          - "status": "cancel" (close but not right)

        This validator catches all of these and normalizes to lowercase.
        """
        allowed = {"cancelled", "pending", "rejected"}
        if v.lower() not in allowed:
            raise ValueError(f"Status must be one of {allowed}, got '{v}'")
        return v.lower()   # normalize to lowercase for consistency

    @model_validator(mode="after")
    def validate_business_rules(self) -> "CancellationResponse":
        """
        CROSS-FIELD VALIDATOR: Check business rules that span multiple fields.

        Rule: If status is "rejected", refund_amount must be 0.
        Why? A rejected cancellation means the booking was NOT cancelled,
        so there should be no refund. If the LLM says "rejected" with a
        refund of 5000, that's a logical contradiction we catch here.

        This is the kind of validation that json.loads() can NEVER do.
        Only a schema-aware validator like Pydantic can enforce cross-field logic.
        """
        if self.status == "rejected" and self.refund_amount > 0:
            raise ValueError(
                f"Business rule violated: status is 'rejected' but refund_amount is "
                f"{self.refund_amount}. Rejected cancellations cannot have a refund."
            )
        return self


# ══════════════════════════════════════════════════════════════════════════════
# PATTERN 4: RETRY -- On Validation Failure, Send Error Back to LLM
# ══════════════════════════════════════════════════════════════════════════════
#
# THE RETRY PATTERN (most important pattern in this POC):
#
#   Attempt 1: Send prompt + JSON schema -> LLM generates JSON -> Pydantic validates
#     -> If VALID: return the parsed model. Done!
#     -> If INVALID: capture the error message, go to Attempt 2.
#
#   Attempt 2: Send original prompt + "Your previous response had this error: ..."
#     -> LLM sees its mistake and generates corrected JSON
#     -> Pydantic validates again
#     -> Most models fix the error on attempt 2 (especially with clear error messages)
#
#   WHY this works:
#     - Pydantic error messages are SPECIFIC: "confidence: ensure this value is <= 1.0"
#     - The LLM can read this and understand exactly what to fix
#     - It's like a compiler error: the LLM "compiles" its output against the schema
#
#   In production, max_retries=2-3 is standard. Beyond that, the LLM probably
#   can't produce valid output for this schema, and you should log + fallback.

def generate_and_validate(
    prompt: str,
    model_class: type,
    max_retries: int = 2,
    skip_schema: bool = False,
) -> Optional[BaseModel]:
    """
    Generate JSON from LLM, validate with Pydantic, retry on failure.

    This is the CORE function of this POC. In production, every structured
    LLM call goes through a function like this.

    Args:
        prompt: The user prompt describing what to generate.
        model_class: The Pydantic model class to validate against.
        max_retries: How many times to retry on validation failure.
        skip_schema: If True, don't append the JSON schema (useful when the
                     prompt already contains an example).

    Returns:
        A validated Pydantic model instance, or None if all attempts fail.
    """
    # Convert the Pydantic model to a JSON schema.
    # This schema tells the LLM exactly what fields, types, and constraints to use.
    # For simple models this works great. For deeply nested models ($defs),
    # smaller LLMs get confused and echo the schema back -- in that case
    # we skip the schema and rely on an example in the prompt instead.
    schema = json.dumps(model_class.model_json_schema(), indent=2)

    if skip_schema:
        full_prompt = prompt
    else:
        full_prompt = f"""{prompt}

You MUST respond in ONLY valid JSON matching this schema:
{schema}

Respond with ONLY the JSON object, no other text."""

    for attempt in range(max_retries + 1):
        # Call the real LLM via Ollama (no simulation, no hardcoded responses)
        raw = ollama_generate(full_prompt, temperature=0.0)
        print(f"    Attempt {attempt+1} raw: {raw[:150].strip()}...")

        # Extract JSON from the LLM response.
        # LLMs sometimes add text before/after the JSON, so we find the outermost { }.
        # More robust production code would use a regex or a dedicated JSON extractor.
        try:
            start = raw.index("{")
            end = raw.rindex("}") + 1
            json_str = raw[start:end]

            # model_validate_json() does TWO things:
            # 1. Parses the JSON string (like json.loads)
            # 2. Validates against the Pydantic model (types, constraints, custom validators)
            # If either step fails, it raises a ValidationError with clear error messages.
            result = model_class.model_validate_json(json_str)
            print(f"    Attempt {attempt+1}: VALID")
            return result

        except Exception as e:
            error = str(e)[:200]
            print(f"    Attempt {attempt+1}: INVALID -- {error}")

            # THE RETRY TRICK: send the error message back to the LLM.
            # The LLM reads the Pydantic error and corrects its output.
            # This is why Pydantic's detailed error messages matter --
            # they serve as "compiler errors" for the LLM.
            if attempt < max_retries:
                full_prompt = f"""{prompt}

Your previous response had this validation error:
{error}

Fix the error and respond with ONLY the JSON object, no other text."""

    print(f"    All {max_retries + 1} attempts failed. Returning None.")
    return None


# ══════════════════════════════════════════════════════════════════════════════
# PATTERN 5: REFERENCE -- OpenAI Structured Output (response_format)
# ══════════════════════════════════════════════════════════════════════════════
#
# OpenAI (and Azure OpenAI) have a NATIVE structured output feature:
#   response_format=PydanticModel
# This tells the API to constrain the LLM's token generation to only produce
# valid JSON matching the schema. No retry needed -- it's guaranteed valid.
#
# We print this as a reference because:
#   1. It's the gold standard for structured output
#   2. Interviewers will ask about it
#   3. Ollama/open-source models don't support it yet, so we use the retry pattern
#
# The Pydantic models we defined above work with BOTH approaches --
# that's the power of defining your schema in Pydantic rather than raw JSON.

OPENAI_STRUCTURED_OUTPUT_REFERENCE = """
# ── OpenAI Structured Output (for reference -- not used in this POC) ──────
#
# from openai import OpenAI
# from pydantic import BaseModel
#
# class FlightAnswer(BaseModel):
#     answer: str
#     confidence: float
#     sources: list[str]
#
# client = OpenAI()
# response = client.beta.chat.completions.parse(
#     model="gpt-4o-mini",
#     messages=[{"role": "user", "content": "What is the baggage allowance?"}],
#     response_format=FlightAnswer,    # <-- THE KEY LINE
# )
#
# # response.choices[0].message.parsed is already a validated FlightAnswer instance!
# result = response.choices[0].message.parsed
# print(result.answer)       # string, guaranteed
# print(result.confidence)   # float, guaranteed 0-1
# print(result.sources)      # list[str], guaranteed
#
# WHY this is better than our retry approach:
#   - GUARANTEED valid JSON (constrained decoding at the token level)
#   - No retry needed (100% first-attempt success)
#   - Faster (no wasted tokens on invalid attempts)
#
# WHY we still need the retry approach:
#   - Not all models support structured output (Ollama, Claude, open-source)
#   - Not all APIs support response_format (older OpenAI models, local deployments)
#   - The retry pattern is UNIVERSAL -- works with any LLM that can generate text
"""


# ══════════════════════════════════════════════════════════════════════════════
# TEST CASES -- Real LLM JSON Generation + Pydantic Validation
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 75)
print("POC 19: PYDANTIC + REAL LLM OUTPUT (Ollama llama3.2)")
print("=" * 75)


# ──────────────────────────────────────────────────────────────────────────────
# TEST 1: FlightAnswer -- Basic typed model (Pattern 1)
# ──────────────────────────────────────────────────────────────────────────────
# The LLM must generate: {"answer": str, "confidence": float(0-1), "sources": [str]}
# Pydantic validates: types correct? confidence in range? sources is a list?

print(f"\n{'=' * 75}")
print("TEST 1: FlightAnswer -- Basic structured Q&A response")
print("=" * 75)
print("  Model: FlightAnswer(answer: str, confidence: float[0-1], sources: list[str])")
print("  What Pydantic checks: types, confidence range [0,1], sources is a list")
print()

result = generate_and_validate(
    'Answer this question as JSON: "What is the checked baggage allowance for economy class?" '
    'The answer is 15 kg per the baggage policy. '
    'Return JSON like: {"answer": "...", "confidence": 0.9, "sources": ["Baggage Policy"]}',
    FlightAnswer,
)
if result:
    print(f"\n  VALIDATED OUTPUT:")
    print(f"    answer:     {result.answer}")
    print(f"    confidence: {result.confidence}  (validated: 0.0 <= {result.confidence} <= 1.0)")
    print(f"    sources:    {result.sources}")
    print(f"    type check: answer={type(result.answer).__name__}, "
          f"confidence={type(result.confidence).__name__}, "
          f"sources={type(result.sources).__name__}")


# ──────────────────────────────────────────────────────────────────────────────
# TEST 2: CancellationResponse -- Custom validators (Pattern 3)
# ──────────────────────────────────────────────────────────────────────────────
# The LLM must generate a cancellation response.
# Pydantic validates:
#   - @field_validator: status must be one of {cancelled, pending, rejected}
#   - @model_validator: if status="rejected", refund_amount must be 0
# These are BUSINESS RULES that go beyond type checking.

print(f"\n{'=' * 75}")
print("TEST 2: CancellationResponse -- Custom validators + business rules")
print("=" * 75)
print("  Model: CancellationResponse(pnr, status, refund_amount, cancellation_fee, reason)")
print("  @field_validator: status must be in {cancelled, pending, rejected}")
print("  @model_validator: rejected + refund > 0 is INVALID (business rule)")
print()

result = generate_and_validate(
    'Generate this EXACT JSON for a cancellation: '
    '{"pnr": "R1X4AB", "status": "cancelled", "refund_amount": 4500, "cancellation_fee": 500, "reason": "voluntary"}',
    CancellationResponse,
)
if result:
    print(f"\n  VALIDATED OUTPUT:")
    print(f"    pnr:              {result.pnr}")
    print(f"    status:           {result.status}  (validated: in {{cancelled, pending, rejected}})")
    print(f"    refund_amount:    {result.refund_amount}")
    print(f"    cancellation_fee: {result.cancellation_fee}")
    print(f"    reason:           {result.reason}")


# ──────────────────────────────────────────────────────────────────────────────
# TEST 3: Itinerary -- Nested model with segments (Pattern 2)
# ──────────────────────────────────────────────────────────────────────────────
# The LLM must generate a complex nested structure: itinerary with flight segments.
# Pydantic validates:
#   - segments: non-empty list of FlightSegment objects
#   - Each segment: origin/destination must be exactly 3 characters (IATA code)
#   - total_fare: must be > 0
# Validation cascades through nested models.

print(f"\n{'=' * 75}")
print("TEST 3: Itinerary -- Nested model (FlightSegments)")
print("=" * 75)
print("  Model: Itinerary(passenger, pnr, segments: list[FlightSegment], total_fare)")
print("  Nested: FlightSegment(flight_number, origin[3], destination[3], departure, fare_class)")
print("  What Pydantic checks: nested validation, airport codes exactly 3 chars, fare > 0")
print()

# For complex nested models, small LLMs work better with an EXAMPLE than a raw schema.
# In production with GPT-4, the schema alone works. With smaller models, show an example.
itinerary_prompt = """Generate a JSON itinerary with this EXACT structure (fill in the values):
{
  "passenger": "Sidarth Roy",
  "pnr": "R1X4AB",
  "segments": [
    {"flight_number": "6E-2142", "origin": "DEL", "destination": "BOM", "departure": "0630", "fare_class": "Economy"},
    {"flight_number": "6E-4455", "origin": "BOM", "destination": "BLR", "departure": "1000", "fare_class": "Economy"}
  ],
  "total_fare": 8500.0
}
Return ONLY the JSON object above with these exact values. No other text."""

result = generate_and_validate(itinerary_prompt, Itinerary, skip_schema=True)
if result:
    print(f"\n  VALIDATED OUTPUT:")
    print(f"    passenger:  {result.passenger}")
    print(f"    pnr:        {result.pnr}")
    print(f"    segments:   {len(result.segments)} flight(s)")
    for i, seg in enumerate(result.segments):
        print(f"      [{i+1}] {seg.flight_number}: {seg.origin} -> {seg.destination} "
              f"at {seg.departure} ({seg.fare_class})")
        print(f"          origin validated: len('{seg.origin}') == 3, "
              f"destination validated: len('{seg.destination}') == 3")
    print(f"    total_fare: {result.total_fare}  (validated: > 0)")


# ══════════════════════════════════════════════════════════════════════════════
# PATTERN 5 OUTPUT: Print the OpenAI structured output reference
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 75}")
print("REFERENCE: OpenAI Structured Output (response_format=PydanticModel)")
print("=" * 75)
print(OPENAI_STRUCTURED_OUTPUT_REFERENCE)


# ══════════════════════════════════════════════════════════════════════════════
# KEY TAKEAWAYS
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 75)
print("KEY TAKEAWAYS")
print("=" * 75)
print("""
  1. LLMs return FREE TEXT -- even "JSON mode" can produce invalid structures.
     Pydantic is your safety net: it validates types, ranges, and business rules.

  2. THE RETRY PATTERN: generate -> validate -> on failure, send error back -> retry.
     Pydantic error messages are specific enough for the LLM to self-correct.
     Most models fix their output on attempt 2 (clear error = easy fix).

  3. FIELD VALIDATORS (@field_validator) check single fields:
     Enum constraints, format validation, normalization (e.g., lowercase).

  4. MODEL VALIDATORS (@model_validator) check cross-field business rules:
     "If status is rejected, refund must be 0" -- logic that spans multiple fields.
     This is impossible with json.loads() or basic type checking.

  5. NESTED MODELS: Define sub-models (FlightSegment) and use them as field types.
     Validation cascades: one invalid segment fails the entire parent model.

  6. SAME PYDANTIC MODELS work with:
     - Ollama (this POC): retry pattern with generate_and_validate()
     - OpenAI: response_format=PydanticModel (guaranteed valid, no retry needed)
     - Any LLM: the retry pattern is universal

  7. model_json_schema() generates the JSON schema FROM your Pydantic model.
     Send this schema in the prompt so the LLM knows exactly what to produce.
     The LLM reads field descriptions and constraints -- better prompts = better output.
""")

print("INTERVIEW ONE-LINER:")
print('  "I define Pydantic models for every structured LLM output -- they validate')
print('   types, ranges, and business rules. On validation failure, I send the error')
print('   back to the LLM for self-correction. Same models work with OpenAI structured')
print('   output or any LLM via the retry pattern."')
print()
print("POWERED BY: Ollama llama3.2 (real JSON generation) + Pydantic v2 (validation)")
print("=" * 75)
