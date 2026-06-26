"""
POC 14 -- Tool / Function Calling: The Model Picks, YOUR CODE Executes
=======================================================================
Goal: Understand how LLMs invoke external functions without ever running code.

Mental model before we touch any code:
  The LLM is a brain in a jar. It can think and talk but has NO hands.
  Tool calling gives it a menu card: "here are the functions you CAN request."
  When the user asks something that needs real data (flight status, booking ops),
  the model emits a STRUCTURED JSON call -- name + args.
  YOUR code reads that JSON, executes the function, and feeds the result back.
  The model then writes a human-friendly answer from the raw result.

  Model NEVER runs code. Model NEVER touches your database.
  It only says "please call get_flight_status with flight_number=6E-2142".
  This is the single most important thing interviewers want to hear.

The execution loop (exactly what OpenAI / Anthropic / Ollama all do):

  +--------+   user msg    +---------+   JSON tool call   +------------+
  |  User  | ----------->  |   LLM   | -----------------> | Your Code  |
  +--------+               +---------+                    +------------+
                                ^                               |
                                |   tool result (JSON)          |
                                +-------------------------------+
                                |
                                v
                           +---------+
                           |   LLM   |  (generates final answer from result)
                           +---------+

Powered by: Ollama llama3.2 (real LLM decision-making, no simulation)

Run:
    ollama pull llama3.2
    python poc14_tool_calling.py
"""

import sys, json
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")
from ollama_utils import ollama_generate


# ──────────────────────────────────────────────────────────────────────────────
# PART 1 -- Tool Schemas (OpenAI JSON format, the industry standard)
# ──────────────────────────────────────────────────────────────────────────────
# Every tool-calling API (OpenAI, Anthropic, Gemini, Ollama) expects tools
# described as JSON Schema objects. The schema tells the LLM:
#   - name: what the function is called (model uses this to decide)
#   - description: WHEN to use it (this is what the model reads!)
#   - parameters: what arguments to pass and their types
#
# The description is the most important field. A bad description =
# model picks the wrong tool. Think of it as a docstring the model reads.
#
# In OpenAI's API you'd pass these in the `tools` parameter:
#   response = client.chat.completions.create(
#       model="gpt-4o",
#       messages=messages,
#       tools=TOOL_SCHEMAS,          <-- this list right here
#       tool_choice="auto"           <-- see Part 5 below
#   )
#
# For our Ollama POC, we embed these descriptions into the prompt instead,
# because llama3.2 via ollama.chat doesn't have a native tools parameter
# like OpenAI. The LLM reads the descriptions and emits JSON -- same concept.

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_flight_status",
            # description: This is what the LLM reads to decide.
            # Be specific about WHEN to call it.
            "description": "Check the real-time status of a specific IndiGo flight. "
                           "Use when the user asks about a flight being on time, delayed, or cancelled. "
                           "Requires a flight number in format 6E-XXXX.",
            "parameters": {
                "type": "object",
                "properties": {
                    "flight_number": {
                        "type": "string",
                        "description": "The IndiGo flight number, e.g. 6E-2142"
                    },
                    "date": {
                        "type": "string",
                        "description": "Date in YYYY-MM-DD format. Defaults to today."
                    }
                },
                "required": ["flight_number"]   # date is optional
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_faq",
            # description drives routing: "policy", "allowance", "rules" -> this tool
            "description": "Search IndiGo's FAQ / policy knowledge base. "
                           "Use for questions about baggage allowance, cancellation policy, "
                           "delay compensation, pet travel rules, or any airline policy.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query, e.g. 'baggage allowance economy'"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_booking",
            # DANGEROUS tool -- modifies state. See Part 4 (human-in-the-loop).
            "description": "Cancel an existing IndiGo booking. This is IRREVERSIBLE. "
                           "Use only when the user explicitly requests cancellation and provides a PNR.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pnr": {
                        "type": "string",
                        "description": "The 6-character booking PNR, e.g. R1X4AB"
                    },
                    "reason": {
                        "type": "string",
                        "enum": ["voluntary", "schedule_change", "medical"],
                        "description": "Reason for cancellation. Affects refund amount."
                    }
                },
                "required": ["pnr"]
            }
        }
    },
]


# ──────────────────────────────────────────────────────────────────────────────
# PART 2 -- Tool Implementations (your backend functions)
# ──────────────────────────────────────────────────────────────────────────────
# In production these would hit a database, API, or microservice.
# The LLM NEVER sees this code. It only sees the schema above.

def get_flight_status(flight_number: str, date: str = "2026-06-22") -> dict:
    """Simulates IndiGo's flight status API."""
    statuses = {
        "6E-2142": {
            "flight": "6E-2142",
            "route": "DEL -> BOM",
            "status": "Delayed",
            "delay_minutes": 45,
            "gate": "B12",
            "scheduled": "07:15",
            "revised": "08:00",
        },
        "6E-1234": {
            "flight": "6E-1234",
            "route": "BLR -> DEL",
            "status": "On Time",
            "delay_minutes": 0,
            "gate": "A5",
            "scheduled": "14:30",
            "revised": "14:30",
        },
    }
    return statuses.get(flight_number, {"error": f"Flight {flight_number} not found in system"})


def search_faq(query: str) -> dict:
    """Simulates a keyword/semantic FAQ search over IndiGo's knowledge base."""
    faqs = {
        "baggage": "Economy: 15 kg checked + 7 kg cabin. Business: 25 kg checked + 7 kg cabin. "
                   "Excess baggage: INR 500/kg domestic, INR 750/kg international.",
        "cancel": "Full refund if cancelled within 24 hours of booking. "
                  "Flexi Plus: zero cancellation penalty anytime. "
                  "Standard fares: INR 500-3000 depending on how close to departure.",
        "delay": "Delays >2 hours: complimentary meal voucher. "
                 ">4 hours: compensation of INR 5000 or free rebooking. "
                 "Weather-related delays: rebooking only, no compensation.",
        "pet": "Pets under 8 kg (including carrier) allowed in cabin. "
               "Service animals: free with valid documentation. "
               "Emotional support animals: subject to approval.",
    }
    for keyword, answer in faqs.items():
        if keyword in query.lower():
            return {"answer": answer, "source": f"{keyword}_policy.md", "confidence": 0.92}
    return {"answer": "No relevant FAQ found for your query.", "source": "none", "confidence": 0.0}


def cancel_booking(pnr: str, reason: str = "voluntary") -> dict:
    """Simulates IndiGo's booking cancellation API. IRREVERSIBLE action."""
    bookings = {
        "R1X4AB": {"passenger": "Sidarth Roy", "flight": "6E-2142", "fare": "Flexi Plus", "amount": 5200},
        "K9M2PL": {"passenger": "Priya Sharma", "flight": "6E-1234", "fare": "Standard", "amount": 3800},
    }
    booking = bookings.get(pnr)
    if not booking:
        return {"error": f"PNR {pnr} not found"}

    # Cancellation fee depends on fare type and reason
    if reason == "medical":
        fee = "INR 0"
    elif booking["fare"] == "Flexi Plus":
        fee = "INR 0"
    else:
        fee = "INR 500"

    return {
        "pnr": pnr,
        "passenger": booking["passenger"],
        "status": "cancelled",
        "cancellation_fee": fee,
        "refund_amount": f"INR {booking['amount']}",
        "refund_timeline": "7-10 business days to original payment method",
    }


# Map tool names to functions -- YOUR code dispatches, not the LLM
TOOLS = {
    "get_flight_status": get_flight_status,
    "search_faq": search_faq,
    "cancel_booking": cancel_booking,
}


# ──────────────────────────────────────────────────────────────────────────────
# PART 3 -- LLM Decision Prompt (the model reads tool descriptions and decides)
# ──────────────────────────────────────────────────────────────────────────────
# We embed the tool descriptions into a prompt because we're using llama3.2
# via ollama_generate (text-in, text-out). With OpenAI you'd pass tool schemas
# natively and get back a structured tool_calls array in the response.
#
# Either way, the model's job is the same: read descriptions, pick a tool,
# emit structured args. YOUR code does the rest.

TOOL_DECISION_PROMPT = """You are an IndiGo Airlines assistant with access to these tools:

1. get_flight_status(flight_number, date)
   - Check real-time flight status (delays, gates, departure times)
   - Use when user mentions a flight number like 6E-XXXX

2. search_faq(query)
   - Search airline FAQ for policy information
   - Use for questions about baggage, cancellation, delays, pets, policies

3. cancel_booking(pnr, reason)
   - Cancel a booking. reason: voluntary, schedule_change, or medical
   - Use ONLY when user explicitly asks to cancel and provides a PNR code

4. none
   - No tool needed. For greetings, thanks, small talk.

Given the user message below, decide which tool to call.
Respond in ONLY this JSON format, nothing else:
{{"tool": "<tool_name or none>", "args": {{"<key>": "<value>"}}, "reasoning": "<one sentence why>"}}

User message: {query}"""


# ──────────────────────────────────────────────────────────────────────────────
# PART 4 -- Human-in-the-Loop: Safe vs Dangerous Tools
# ──────────────────────────────────────────────────────────────────────────────
# Not all tools are equal:
#   SAFE (auto-execute):     get_flight_status, search_faq -- read-only, no side effects
#   DANGEROUS (needs human): cancel_booking -- irreversible, modifies state
#
# In production (LangGraph, OpenAI Assistants), you'd implement this as:
#   - A "human approval" node in your graph
#   - A webhook that pauses execution and waits for user confirmation
#   - A Slack/Teams notification to the ops team
#
# This is NOT optional. An LLM hallucinating a PNR and cancelling someone's
# flight is a lawsuit. Human-in-the-loop is how you ship tool calling safely.

SAFE_TOOLS = {"get_flight_status", "search_faq"}
DANGEROUS_TOOLS = {"cancel_booking"}


def human_approval(tool_name: str, args: dict) -> bool:
    """
    In production: send Slack notification, wait for approval.
    Here we simulate automatic approval for the demo.
    In a real system you would NEVER auto-approve dangerous actions.
    """
    if tool_name in SAFE_TOOLS:
        return True    # auto-execute read-only tools
    # Dangerous tool -- in production, this would pause and wait
    print(f"  [HUMAN-IN-THE-LOOP] Tool '{tool_name}' requires approval.")
    print(f"  [APPROVAL REQUEST] Cancel booking with args: {json.dumps(args)}")
    print(f"  [AUTO-APPROVED for demo] In production, agent PAUSES here.")
    return True   # simulated approval for demo


# ──────────────────────────────────────────────────────────────────────────────
# PART 5 -- tool_choice Parameter (controlling LLM behavior)
# ──────────────────────────────────────────────────────────────────────────────
# OpenAI / Anthropic APIs support a tool_choice parameter that controls
# HOW the model uses tools:
#
#   tool_choice="auto"     (DEFAULT) Model decides: call a tool or answer directly.
#                          Best for general assistants.
#
#   tool_choice="none"     Model MUST NOT call any tool. Forces direct answer.
#                          Use for: summarization, chitchat, cost reduction.
#
#   tool_choice="required" Model MUST call at least one tool (any tool).
#                          Use for: data extraction pipelines where you always
#                          want structured output.
#
#   tool_choice={"type": "function", "function": {"name": "search_faq"}}
#                          FORCED: model MUST call this specific tool.
#                          Use for: when you already know which tool is needed
#                          (e.g., user clicked "check status" button in UI).
#
# In our Ollama setup, we simulate tool_choice via prompt engineering:
#   "auto"     -> include "none" as an option (default behavior below)
#   "none"     -> remove tool descriptions from prompt
#   "required" -> remove "none" from options, say "you MUST pick a tool"
#   "forced"   -> say "you MUST call <tool_name>"


# Answer generation prompt -- LLM converts raw tool output into natural language
ANSWER_PROMPT = """You are IndiGo Airlines' customer support assistant.
The user asked: "{query}"
You called the tool '{tool}' and got this result:

{result}

Based on this result, give a clear, helpful, concise response to the user.
Do not mention the tool name or that you called a function.
Just answer naturally as a support agent would."""


# ──────────────────────────────────────────────────────────────────────────────
# PART 6 -- The Full Execution Loop
# ──────────────────────────────────────────────────────────────────────────────
# This is the complete tool-calling pipeline:
#   1. User sends message
#   2. LLM reads tool descriptions + user message -> emits JSON {tool, args}
#   3. Your code validates the decision
#   4. Human-in-the-loop check for dangerous tools
#   5. Your code executes the function and gets the result
#   6. Result goes back to the LLM as context
#   7. LLM generates a natural-language answer from the raw result
#
# Steps 2 and 7 are the ONLY places the LLM is involved.
# Steps 3, 4, 5 are pure Python -- deterministic, auditable, safe.

def run_tool_calling(query: str):
    """Complete tool-calling pipeline: decide -> validate -> execute -> answer."""
    print(f"\n  [USER] {query}")

    # ── Step 1: LLM decides which tool to call ──
    raw = ollama_generate(TOOL_DECISION_PROMPT.format(query=query), temperature=0.0)

    # Parse JSON from LLM output (model might wrap it in markdown/text)
    try:
        start = raw.index("{")
        end = raw.rindex("}") + 1
        decision = json.loads(raw[start:end])
    except (ValueError, json.JSONDecodeError):
        # Fallback: if LLM doesn't produce valid JSON, default to FAQ search
        decision = {"tool": "search_faq", "args": {"query": query}, "reasoning": "JSON parse fallback"}

    tool_name = decision.get("tool", "none")
    args = decision.get("args", {})
    reasoning = decision.get("reasoning", "N/A")

    print(f"  [LLM DECIDES]  tool = {tool_name}")
    print(f"  [LLM DECIDES]  args = {json.dumps(args)}")
    print(f"  [LLM REASON]   {reasoning}")

    # ── Step 2: Handle "no tool needed" case ──
    # This is tool_choice="auto" behavior: model can choose to not use any tool.
    # "Thank you", "Hi", "Bye" should NOT trigger any tool.
    if tool_name == "none" or tool_name not in TOOLS:
        answer = ollama_generate(
            f"You are IndiGo Airlines' friendly assistant. Respond briefly and naturally to: {query}",
            temperature=0.3,
        )
        print(f"  [NO TOOL]      Direct answer (no function call needed)")
        print(f"  [ANSWER]       {answer[:200]}")
        return

    # ── Step 3: Human-in-the-loop check ──
    if not human_approval(tool_name, args):
        print(f"  [BLOCKED]      Human rejected the tool call.")
        return

    # ── Step 4: Execute the tool (YOUR code, not the LLM) ──
    func = TOOLS[tool_name]
    try:
        result = func(**args)
    except TypeError:
        # Safety net: if LLM passes extra/wrong args, filter to valid params
        valid_params = func.__code__.co_varnames[:func.__code__.co_argcount]
        filtered_args = {k: v for k, v in args.items() if k in valid_params}
        result = func(**filtered_args)

    print(f"  [TOOL RESULT]  {json.dumps(result)}")

    # ── Step 5: LLM generates natural-language answer from raw result ──
    answer = ollama_generate(
        ANSWER_PROMPT.format(query=query, tool=tool_name, result=json.dumps(result)),
        temperature=0.0,
    )
    print(f"  [FINAL ANSWER] {answer[:250]}")


# ──────────────────────────────────────────────────────────────────────────────
# PART 7 -- Run Test Queries
# ──────────────────────────────────────────────────────────────────────────────
# Each query tests a different aspect of tool calling:
#   1. Flight status -> get_flight_status (extract flight number from text)
#   2. Policy question -> search_faq (keyword matching in FAQ)
#   3. Cancellation -> cancel_booking (DANGEROUS, human-in-the-loop)
#   4. Gratitude -> none (no tool needed, direct response)
#   5. Pet question -> search_faq (different FAQ topic)

if __name__ == "__main__":
    print("=" * 78)
    print("POC 14 -- TOOL / FUNCTION CALLING (Ollama llama3.2)")
    print("The LLM decides which tool to call. YOUR code executes it.")
    print("=" * 78)

    queries = [
        "Is flight 6E-2142 on time today?",                       # -> get_flight_status
        "What is the baggage allowance for economy passengers?",   # -> search_faq
        "Please cancel my booking R1X4AB, I changed my plans.",    # -> cancel_booking (DANGEROUS)
        "Thank you for your help!",                                # -> none (no tool)
        "Can I bring my dog on an IndiGo flight?",                 # -> search_faq (pet policy)
    ]

    for q in queries:
        print(f"\n{'─' * 78}")
        run_tool_calling(q)

    # ──────────────────────────────────────────────────────────────────────────
    # KEY TAKEAWAYS -- what to say in the interview
    # ──────────────────────────────────────────────────────────────────────────
    print(f"\n{'=' * 78}")
    print("KEY TAKEAWAYS")
    print("=" * 78)
    print("""
  1. FUNCTION CALLING = the model emits a structured JSON call (name + args).
     YOUR code executes it. The model NEVER runs code, NEVER touches your DB.

  2. The TOOL SCHEMA (especially the description) is what the model reads to
     decide. A bad description = wrong tool selection. Treat descriptions like
     product requirements -- they're the interface between LLM and your code.

  3. The execution loop has exactly 2 LLM calls:
       Call 1: "which tool?" -> JSON {tool, args}
       Call 2: "here's the result, write a human answer" -> natural language
     Everything in between is deterministic Python.

  4. HUMAN-IN-THE-LOOP is mandatory for dangerous tools (cancel, delete, pay).
     Classify tools as safe (auto-execute) vs dangerous (needs approval).
     In LangGraph this is an interrupt node; in OpenAI Assistants it's a
     requires_action status.

  5. tool_choice controls behavior:
       auto     = model decides (default, best for assistants)
       none     = no tools (force direct answer)
       required = must call some tool (data extraction pipelines)
       forced   = must call THIS specific tool (UI-driven flows)

  Interview one-liner:
    "Function calling lets the LLM decide WHAT to call and with WHAT args,
     but my code decides WHETHER to execute. I classify tools as safe vs
     dangerous -- safe tools auto-execute, dangerous ones require human
     approval before the agent proceeds."
""")
