"""
POC 15 -- ReAct Agent: Reason + Act + Observe Loop
====================================================
Goal: Understand the ReAct pattern -- the foundation of ALL modern agent frameworks.

Mental model before we touch any code:
  A tool-calling LLM (POC 14) makes ONE decision: pick a tool, get a result, answer.
  But what if the answer requires MULTIPLE steps? What if the first tool's output
  tells you which tool to call next?

  ReAct (Reason + Act) solves this with a LOOP:
    1. THOUGHT  -- the LLM reasons about what it knows and what it needs
    2. ACTION   -- the LLM picks a tool and arguments
    3. OBSERVE  -- your code executes the tool, feeds the result back
    4. REPEAT   -- the LLM sees the observation and decides: do I need more info?
    5. ANSWER   -- when the LLM has enough info, it emits a Final Answer

  This is NOT a fixed pipeline. The number of steps is dynamic -- the LLM
  decides when it has enough information. That's what makes it an "agent".

The ReAct loop (ASCII diagram):

    User Query
        |
        v
   +----------+
   |  THOUGHT |  "I need to find flights from DEL to BOM..."
   +----------+
        |
        v
   +----------+
   |  ACTION  |  search_flights(origin="DEL", destination="BOM")
   +----------+
        |
        v
   +-----------+
   | OBSERVE   |  Your code runs the tool, returns JSON result
   +-----------+
        |
        v
   +----------+     need more info?     +----------+
   |  THOUGHT | ----------------------> |  ACTION  |  (loop back)
   +----------+       YES               +----------+
        |
        | NO, I have enough
        v
   +--------------+
   | FINAL ANSWER |  Natural language answer to the user
   +--------------+

  The "scratchpad" (accumulated Thought/Action/Observation history) is the
  agent's working memory. Each iteration, the LLM sees the FULL scratchpad
  so it can reason about everything it has learned so far.

Why this matters:
  ReAct is the foundation of LangChain agents, LangGraph, AutoGen, CrewAI.
  Every "agent" framework is just a fancy wrapper around this loop.
  If you understand ReAct, you understand agents.

Powered by: Ollama llama3.2 (real LLM reasoning, not scripted steps)

Run:
    ollama pull llama3.2
    python poc15_react_agent.py
"""

import sys, json, re
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")
from ollama_utils import ollama_generate


# ──────────────────────────────────────────────────────────────────────────────
# PART 1 -- Tool Definitions (the agent's "hands")
# ──────────────────────────────────────────────────────────────────────────────
# These are the same kinds of tools from POC 14, but now the agent can call
# MULTIPLE tools in sequence, using each result to inform the next step.
#
# Example multi-step reasoning:
#   User: "My flight 6E-2142 is delayed. What are my options?"
#   Step 1: THOUGHT: I need the flight status first.
#           ACTION: get_flight_status("6E-2142")
#           OBSERVE: {"status": "Delayed", "delay": 45}
#   Step 2: THOUGHT: 45 min delay. I need to check the delay compensation policy.
#           ACTION: search_faq("delay compensation")
#           OBSERVE: {"answer": ">2h: meal voucher. >4h: compensation..."}
#   Step 3: THOUGHT: 45 min is under 2h, so no formal compensation yet.
#           FINAL ANSWER: "Your flight is delayed 45 minutes. Since it's under
#                          2 hours, no compensation is triggered yet, but if
#                          it extends beyond 2 hours you'll get a meal voucher."
#
# A single-shot tool call (POC 14) could NOT do this -- it can't chain results.

def search_flights(origin: str, destination: str) -> dict:
    """Search available IndiGo flights between two cities."""
    flights_db = {
        ("DEL", "BOM"): [
            {"flight": "6E-2142", "depart": "06:30", "arrive": "08:45", "price": 4500, "status": "Delayed 45min"},
            {"flight": "6E-1876", "depart": "09:15", "arrive": "11:30", "price": 5200, "status": "On Time"},
            {"flight": "6E-3301", "depart": "14:00", "arrive": "16:15", "price": 3800, "status": "On Time"},
        ],
        ("BOM", "DEL"): [
            {"flight": "6E-2143", "depart": "10:00", "arrive": "12:15", "price": 4800, "status": "On Time"},
        ],
    }
    key = (origin.upper(), destination.upper())
    results = flights_db.get(key, [])
    if not results:
        return {"error": f"No flights found from {origin} to {destination}"}
    return {"flights": results, "count": len(results)}


def get_flight_status(flight_number: str) -> dict:
    """Check real-time status of a specific IndiGo flight."""
    statuses = {
        "6E-2142": {"flight": "6E-2142", "status": "Delayed", "delay_minutes": 45,
                     "gate": "B12", "route": "DEL -> BOM"},
        "6E-1876": {"flight": "6E-1876", "status": "On Time", "delay_minutes": 0,
                     "gate": "A5", "route": "DEL -> BOM"},
    }
    return statuses.get(flight_number, {"error": f"Flight {flight_number} not found"})


def search_faq(query: str) -> dict:
    """Search IndiGo's FAQ knowledge base for policy information."""
    faqs = {
        "baggage": "Economy: 15 kg checked + 7 kg cabin. Business: 25 kg. Excess: INR 500/kg.",
        "cancel": "Full refund within 24h of booking. Flexi Plus: zero penalty anytime. "
                  "Standard fares: INR 500-3000 depending on time before departure.",
        "delay": "Delays >2 hours: complimentary meal voucher. "
                 ">4 hours: INR 5000 compensation or free rebooking on next flight. "
                 "Weather delays: rebooking only, no cash compensation.",
        "pet": "Pets under 8 kg in cabin (including carrier). Service animals free with docs. "
               "Breeds with snub noses (pugs, bulldogs) not permitted due to altitude risk.",
    }
    for keyword, answer in faqs.items():
        if keyword in query.lower():
            return {"answer": answer, "source": f"{keyword}_policy"}
    return {"answer": "No relevant information found.", "source": "none"}


# Tool registry -- name -> function mapping
TOOLS = {
    "search_flights": search_flights,
    "get_flight_status": get_flight_status,
    "search_faq": search_faq,
}


# ──────────────────────────────────────────────────────────────────────────────
# PART 2 -- The ReAct Prompt Template
# ──────────────────────────────────────────────────────────────────────────────
# This prompt is the "operating system" of the agent. It tells the LLM:
#   1. What tools are available (name, args, when to use)
#   2. The EXACT format to follow (Thought/Action/Action Input/Observation)
#   3. When to stop (Final Answer)
#
# The format is critical. We parse the LLM's output with regex to extract
# the action name and arguments. If the format is wrong, parsing fails.
#
# This is the same prompting pattern used by:
#   - LangChain's AgentExecutor (the original ReAct agent)
#   - LangGraph's create_react_agent
#   - AutoGen's AssistantAgent
#   - OpenAI's Assistants API (internally)
#
# The paper: "ReAct: Synergizing Reasoning and Acting in Language Models"
# (Yao et al., 2022) -- this is what started the agent revolution.

REACT_SYSTEM = """You are an IndiGo Airlines support agent that reasons step-by-step.
You solve problems by thinking carefully and using tools when needed."""

REACT_PROMPT = """You have these tools available:

- search_flights(origin, destination): Find flights between two cities (use 3-letter airport codes: DEL, BOM, BLR, HYD, CCU)
- get_flight_status(flight_number): Check a specific flight's real-time status
- search_faq(query): Search airline FAQ for policy info (baggage, cancel, delay, pet)

RULES:
1. Use this EXACT format for each reasoning step:

Thought: <your reasoning about what to do next>
Action: <tool_name>
Action Input: {{"key": "value"}}

2. After you see an Observation (tool result), write another Thought.
3. When you have enough information to fully answer, use:

Thought: I now have enough information to answer the user's question.
Final Answer: <your complete, helpful answer>

4. IMPORTANT: Always start with "Thought:" and use exact prefixes.
5. Do NOT make up data. Only use information from tool results.

User question: {query}

{scratchpad}"""


# ──────────────────────────────────────────────────────────────────────────────
# PART 3 -- The ReAct Loop (the core agent engine)
# ──────────────────────────────────────────────────────────────────────────────
# This is the heart of every agent framework. The loop:
#   1. Build prompt = system + tools + user query + scratchpad (history)
#   2. Send to LLM -> get raw text output
#   3. Parse output for "Final Answer:" -> if found, we're done
#   4. Parse output for "Action:" + "Action Input:" -> execute tool
#   5. Append Thought + Action + Observation to scratchpad
#   6. Go to step 1 (LLM now sees the updated scratchpad)
#
# The scratchpad is the agent's "working memory". It grows with each step.
# This is why agents use more tokens than single-shot calls -- each step
# re-sends the entire history. Token cost = O(steps^2) in the worst case.
#
# max_steps is a SAFETY GUARDRAIL. Without it, a confused LLM could loop
# forever (calling the same tool repeatedly, or alternating between two tools).
# In production, you'd also add:
#   - Token budget limit (stop if total tokens > threshold)
#   - Time limit (stop if wall clock > 30 seconds)
#   - Cycle detection (stop if same action repeated 3 times)

def run_react_agent(query: str, max_steps: int = 5) -> str:
    """
    Run the ReAct agent loop.

    Args:
        query: User's question
        max_steps: Safety guardrail -- max reasoning steps before forced stop
    Returns:
        The agent's final answer (or a timeout message)
    """
    print(f"\n  QUERY: {query}")
    print(f"  MAX STEPS: {max_steps}")

    # Scratchpad = accumulated reasoning history
    # Each step appends: Thought + Action + Action Input + Observation
    # The LLM sees the FULL scratchpad on every iteration
    scratchpad = ""

    for step in range(1, max_steps + 1):
        print(f"\n  {'- ' * 35}")
        print(f"  [STEP {step}/{max_steps}]")

        # ── Build the full prompt with current scratchpad ──
        full_prompt = REACT_PROMPT.format(query=query, scratchpad=scratchpad)

        # ── Call the LLM ──
        raw = ollama_generate(full_prompt, system=REACT_SYSTEM, temperature=0.0)

        # Show what the LLM produced (truncated for readability)
        print(f"  [LLM OUTPUT]")
        for line in raw.strip().split("\n")[:8]:
            print(f"    {line}")

        # ── Check for Final Answer ──
        # If the LLM decides it has enough info, it outputs "Final Answer: ..."
        if "Final Answer:" in raw:
            final = raw.split("Final Answer:")[-1].strip()
            # Clean up any trailing observations or extra text
            if "\n\n" in final:
                final = final.split("\n\n")[0]
            print(f"\n  [FINAL ANSWER]")
            print(f"  {final[:400]}")
            return final

        # ── Parse Action and Action Input ──
        # We use regex to extract the tool name and JSON arguments
        action_match = re.search(r"Action:\s*(\w+)", raw)
        input_match = re.search(r"Action Input:\s*(\{.*?\})", raw, re.DOTALL)

        if not action_match:
            # LLM didn't follow the format -- treat entire output as answer
            print(f"\n  [FORMAT ERROR] No 'Action:' found. Treating as final answer.")
            clean = raw.strip()
            if "Thought:" in clean:
                clean = clean.split("Thought:")[-1].strip()
            print(f"  {clean[:300]}")
            return clean

        tool_name = action_match.group(1)

        # Parse JSON args (with fallback for malformed JSON)
        if input_match:
            try:
                tool_args = json.loads(input_match.group(1))
            except json.JSONDecodeError:
                tool_args = {}
                print(f"  [WARN] Could not parse Action Input JSON, using empty args")
        else:
            tool_args = {}
            print(f"  [WARN] No Action Input found, using empty args")

        # ── Execute the tool ──
        if tool_name in TOOLS:
            try:
                result = TOOLS[tool_name](**tool_args)
            except TypeError as e:
                result = {"error": f"Wrong arguments: {str(e)}"}
            observation = json.dumps(result)
            print(f"  [EXECUTE] {tool_name}({json.dumps(tool_args)})")
            print(f"  [OBSERVATION] {observation[:150]}")
        else:
            observation = json.dumps({"error": f"Unknown tool: {tool_name}"})
            print(f"  [ERROR] Unknown tool: {tool_name}")

        # ── Append to scratchpad ──
        # This is the agent's memory growing. Next iteration, the LLM sees
        # everything it has done so far + this new observation.
        scratchpad += f"\n{raw.strip()}\nObservation: {observation}\n"

    # ── Max steps reached -- safety guardrail triggered ──
    print(f"\n  [SAFETY] Max steps ({max_steps}) reached. Forcing answer.")
    # Give the LLM one final chance to summarize what it knows
    summary_prompt = (
        f"Based on what you've learned, answer this question concisely: {query}\n\n"
        f"Information gathered:\n{scratchpad}"
    )
    answer = ollama_generate(summary_prompt, system=REACT_SYSTEM, temperature=0.0)
    print(f"  [FORCED ANSWER] {answer[:300]}")
    return answer


# ──────────────────────────────────────────────────────────────────────────────
# PART 4 -- Run Test Queries
# ──────────────────────────────────────────────────────────────────────────────
# Each query tests different agent behavior:
#
#   Query 1: Simple FAQ lookup (1 step: search_faq -> answer)
#            Tests that the agent doesn't over-think simple questions.
#
#   Query 2: Multi-step reasoning (2+ steps: get_status -> search_faq -> combine)
#            The agent needs flight delay info AND compensation policy.
#            This is the core value of ReAct over single-shot tool calling.
#
#   Query 3: Flight search (1-2 steps: search_flights -> maybe get_status)
#            Tests tool argument extraction (city names -> airport codes).
#
# We keep it to 3 queries because each query = multiple LLM calls on CPU.
# On a CPU-only machine, each LLM call takes 5-15 seconds.

if __name__ == "__main__":
    print("=" * 78)
    print("POC 15 -- ReAct AGENT: REASON + ACT + OBSERVE (Ollama llama3.2)")
    print("The LLM drives the loop. It thinks, acts, observes, and decides when to stop.")
    print("=" * 78)

    queries = [
        # Simple: one tool call should suffice
        "What is the baggage allowance for economy class?",

        # Complex: needs flight status + delay policy (multi-step)
        "My flight 6E-2142 is delayed. What compensation can I get?",

        # Search: needs to find flights (tests arg extraction)
        "Are there any flights from Delhi to Mumbai today?",
    ]

    for q in queries:
        print(f"\n{'=' * 78}")
        run_react_agent(q, max_steps=5)

    # ──────────────────────────────────────────────────────────────────────────
    # KEY TAKEAWAYS -- what to say in the interview
    # ──────────────────────────────────────────────────────────────────────────
    print(f"\n{'=' * 78}")
    print("KEY TAKEAWAYS")
    print("=" * 78)
    print("""
  1. ReAct = THOUGHT -> ACTION -> OBSERVATION -> repeat until FINAL ANSWER.
     The LLM decides how many steps it needs. That's what makes it an "agent"
     vs a simple tool-calling pipeline (POC 14).

  2. The SCRATCHPAD is the agent's working memory. It accumulates all past
     thoughts, actions, and observations. The LLM sees the full history on
     each step, so it can reason about everything learned so far.

  3. SAFETY GUARDRAILS are mandatory:
       - max_steps: prevent infinite loops (confused LLM calling same tool)
       - token budget: prevent cost explosion (scratchpad grows every step)
       - cycle detection: stop if same action repeats 3+ times
     Without these, an agent in production WILL eventually loop forever.

  4. ReAct is the FOUNDATION of all agent frameworks:
       - LangChain AgentExecutor: ReAct loop with tool registry
       - LangGraph: ReAct as a graph (nodes=steps, edges=decisions)
       - AutoGen: multi-agent with ReAct inside each agent
       - CrewAI: role-based agents, each running ReAct internally

  5. Advanced patterns built on ReAct:
       - Reflexion: agent critiques its own output and retries
       - Plan-and-Execute: separate planner LLM + executor LLM
       - Tree of Thoughts: branch into multiple reasoning paths

  Interview one-liner:
    "ReAct gives the LLM a thought-action-observation loop with a scratchpad
     as working memory. I cap it with max_steps and cycle detection so it
     never loops forever. This is exactly what LangGraph's create_react_agent
     does under the hood."
""")
