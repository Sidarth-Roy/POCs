"""
POC 17 -- Multi-Agent: Supervisor + Specialist Workers
=======================================================
Goal: Understand when and why you'd split one agent into multiple agents,
      and the architecture patterns for coordinating them.

Mental model before we touch any code:
  A single ReAct agent (POC 15) can do everything: search flights, look up
  policies, cancel bookings. But as the system grows, problems emerge:
    - One huge system prompt with 20+ tools -> model gets confused
    - Booking logic mixed with policy search -> hard to test/debug
    - Each "department" needs different context/permissions

  Multi-agent = split by DOMAIN. Each worker agent is an expert:
    - BookingAgent: knows booking data, can lookup/cancel (has DB access)
    - PolicyAgent: knows airline policies (has knowledge base access)
    - FlightOpsAgent: knows real-time flight data (has API access)

  A SUPERVISOR agent coordinates them:
    1. Reads the user query
    2. Decomposes it into tasks (using LLM reasoning)
    3. Routes each task to the right worker
    4. Collects results from all workers
    5. Synthesizes a unified answer (using LLM generation)

Architecture (ASCII diagram):

                          +------------------+
                          |    User Query     |
                          +--------+---------+
                                   |
                                   v
                     +-------------+--------------+
                     |      SUPERVISOR (LLM)      |
                     |  Analyze -> Decompose ->   |
                     |  Route -> Synthesize       |
                     +---+--------+--------+------+
                         |        |        |
            task 1       |        |        |       task 3
         +---------------+        |        +---------------+
         v                        v                        v
  +--------------+      +-----------------+     +------------------+
  | BookingAgent |      |  PolicyAgent    |     | FlightOpsAgent   |
  | lookup(pnr)  |      |  search(query)  |     | status(flight)   |
  | cancel(pnr)  |      |                 |     |                  |
  +-------+------+      +--------+--------+     +---------+--------+
          |                      |                        |
          v                      v                        v
  +-------+------+     +--------+--------+     +---------+--------+
  | Booking DB   |     | Policy Docs     |     | Flight Status    |
  | PNR records  |     | Knowledge base  |     | Real-time API    |
  +--------------+     +-----------------+     +------------------+
          |                      |                        |
          +----------+-----------+------------------------+
                     |
                     v
           +---------+-----------+
           | SUPERVISOR (LLM)    |
           | Synthesize results  |
           | into final answer   |
           +---------------------+
                     |
                     v
             +-------+-------+
             |  User Answer  |
             +---------------+

Four multi-agent patterns (know these for interviews):

  1. SEQUENTIAL PIPELINE
     Agent A -> Agent B -> Agent C (each transforms the output)
     Example: Researcher -> Writer -> Editor
     Use when: tasks are naturally ordered (output of one feeds the next)

  2. SUPERVISOR-WORKER (this POC)
     Supervisor routes tasks to specialist workers, collects results.
     Example: Support supervisor -> Booking + Policy + FlightOps workers
     Use when: tasks are PARALLEL and independent (can run simultaneously)

  3. PLANNER-EXECUTOR
     Planner creates a full plan upfront, Executor follows it step by step.
     Example: "Plan: 1) check booking 2) check delay policy 3) synthesize"
     Use when: you want the plan visible/editable before execution starts

  4. GROUP CHAT / DEBATE
     Multiple agents discuss in a shared channel, converge on an answer.
     Example: Optimist + Pessimist + Moderator debate a business decision
     Use when: you want diverse perspectives (red-teaming, brainstorming)

When multi-agent is WORTH IT vs single-agent:
  WORTH IT when:
    - Each domain needs different context/tools/permissions
    - You want to test/deploy domains independently
    - Different domains need different models (cheap for FAQ, smart for booking)
    - Team ownership: booking team owns BookingAgent, ops team owns FlightOps

  NOT WORTH IT when:
    - Less than 5 tools total (one agent handles it fine)
    - All tools share the same context (no domain separation benefit)
    - Latency is critical (multi-agent adds supervisor overhead)
    - You're over-engineering a weekend project

Powered by: Ollama llama3.2 (supervisor planning + answer synthesis)

Run:
    ollama pull llama3.2
    python poc17_multi_agent.py
"""

import sys, json
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")
from ollama_utils import ollama_generate


# ──────────────────────────────────────────────────────────────────────────────
# PART 1 -- Worker Agents (domain specialists)
# ──────────────────────────────────────────────────────────────────────────────
# Each worker agent is a self-contained expert with:
#   - Its own data source (DB, knowledge base, API)
#   - Its own methods (the actions it can perform)
#   - Its own permissions (BookingAgent can cancel, PolicyAgent cannot)
#
# In production (LangGraph, AutoGen, CrewAI), each worker would be:
#   - A separate ReAct agent with its own tools
#   - Potentially running a different model (cheap model for FAQ, expensive for booking)
#   - Deployed as a separate microservice with its own scaling
#
# For this POC, workers are simple classes with data and methods.
# The architecture pattern is the same regardless of implementation complexity.

class BookingAgent:
    """
    Handles booking operations: lookup, cancel, modify.
    In production: connected to the airline's reservation system (PSS like Navitaire).
    Permissions: READ (lookup) + WRITE (cancel) -- most privileged agent.
    """
    name = "BookingAgent"

    # Simulated booking database
    BOOKINGS = {
        "R1X4AB": {
            "passenger": "Sidarth Roy",
            "flight": "6E-2142",
            "route": "DEL -> BOM",
            "fare_type": "Flexi Plus",
            "amount": 5200,
            "seat": "12A",
            "status": "confirmed",
        },
        "K9M2PL": {
            "passenger": "Priya Sharma",
            "flight": "6E-1876",
            "route": "DEL -> BOM",
            "fare_type": "Standard",
            "amount": 3800,
            "seat": "24C",
            "status": "confirmed",
        },
    }

    def lookup(self, pnr: str) -> dict:
        """Look up booking details by PNR."""
        booking = self.BOOKINGS.get(pnr.upper())
        if not booking:
            return {"error": f"PNR {pnr} not found in booking system"}
        return {"pnr": pnr, **booking}

    def cancel(self, pnr: str) -> dict:
        """Cancel a booking. Fee depends on fare type."""
        booking = self.BOOKINGS.get(pnr.upper())
        if not booking:
            return {"error": f"PNR {pnr} not found"}
        # Flexi Plus = zero penalty. Standard = INR 500 fee.
        fee = "INR 0" if booking["fare_type"] == "Flexi Plus" else "INR 500"
        return {
            "pnr": pnr,
            "passenger": booking["passenger"],
            "status": "cancelled",
            "cancellation_fee": fee,
            "refund_amount": f"INR {booking['amount']}",
            "refund_timeline": "7-10 business days",
        }


class PolicyAgent:
    """
    Handles policy/FAQ queries: baggage, cancellation, delays, pets.
    In production: connected to a vector DB of policy documents (Agentic RAG, POC 16).
    Permissions: READ-ONLY -- cannot modify any data.
    """
    name = "PolicyAgent"

    # Simulated policy knowledge base
    POLICIES = {
        "baggage": "Economy: 15 kg checked + 7 kg cabin. Business: 25 kg checked + 7 kg cabin. "
                   "Excess baggage: INR 500/kg domestic, INR 750/kg international.",
        "cancel": "Full refund if cancelled within 24 hours of booking. "
                  "Flexi Plus: zero cancellation penalty anytime. "
                  "Standard fares: INR 500-3000 depending on proximity to departure. "
                  "Refund processed within 7-10 business days.",
        "delay": "Delays over 2 hours: complimentary meal voucher. "
                 "Delays over 4 hours: INR 5000 compensation or free rebooking. "
                 "Weather-related delays: rebooking only, no cash compensation.",
        "pet": "Pets under 8 kg (including carrier) allowed in cabin. "
               "Service animals: free with valid documentation. "
               "Snub-nosed breeds (pugs, bulldogs) not permitted due to altitude risk.",
        "checkin": "Online check-in opens 48 hours before departure. "
                   "Closes 60 minutes before departure. "
                   "Airport counter check-in closes 45 minutes before departure.",
    }

    def search(self, query: str) -> dict:
        """Search policy knowledge base by keyword matching."""
        for keyword, policy_text in self.POLICIES.items():
            if keyword in query.lower():
                return {"topic": keyword, "policy": policy_text, "source": f"{keyword}_policy.md"}
        return {"topic": "unknown", "policy": "No matching policy found.", "source": "none"}


class FlightOpsAgent:
    """
    Handles real-time flight operations: status, delays, gates.
    In production: connected to the airline's OCC (Operations Control Center) API.
    Permissions: READ-ONLY -- cannot modify flight data.
    """
    name = "FlightOpsAgent"

    # Simulated real-time flight status
    FLIGHTS = {
        "6E-2142": {"flight": "6E-2142", "route": "DEL -> BOM", "status": "Delayed",
                     "delay_minutes": 45, "gate": "B12", "departure": "07:15", "revised": "08:00"},
        "6E-1876": {"flight": "6E-1876", "route": "DEL -> BOM", "status": "On Time",
                     "delay_minutes": 0, "gate": "A5", "departure": "09:15", "revised": "09:15"},
        "6E-3301": {"flight": "6E-3301", "route": "BLR -> HYD", "status": "On Time",
                     "delay_minutes": 0, "gate": "C7", "departure": "14:00", "revised": "14:00"},
    }

    def status(self, flight_number: str) -> dict:
        """Get real-time status of a specific flight."""
        return self.FLIGHTS.get(flight_number.upper(),
                                {"error": f"Flight {flight_number} not found in operations system"})


# Instantiate workers
booking_agent = BookingAgent()
policy_agent = PolicyAgent()
flight_ops_agent = FlightOpsAgent()

# Worker registry for dispatch
WORKERS = {
    "BookingAgent": booking_agent,
    "PolicyAgent": policy_agent,
    "FlightOpsAgent": flight_ops_agent,
}


# ──────────────────────────────────────────────────────────────────────────────
# PART 2 -- Supervisor Prompts (LLM-powered planning + synthesis)
# ──────────────────────────────────────────────────────────────────────────────
# The supervisor makes TWO LLM calls per query:
#   Call 1 (PLANNING): Analyze query, decompose into tasks, route to workers
#   Call 2 (SYNTHESIS): Combine worker results into a unified answer
#
# This is the supervisor-worker pattern. The supervisor never executes tasks
# itself -- it only PLANS and SYNTHESIZES. Workers do the actual work.

SUPERVISOR_PLAN_PROMPT = """You are a supervisor agent for IndiGo Airlines' support system.
You coordinate 3 specialist worker agents:

1. BookingAgent
   - lookup(pnr): Look up booking details by PNR code (e.g., R1X4AB)
   - cancel(pnr): Cancel a booking by PNR code
   Use for: booking lookups, cancellations, booking details

2. PolicyAgent
   - search(query): Search airline policies (baggage, cancel, delay, pet, checkin)
   Use for: policy questions, rules, allowances, fees

3. FlightOpsAgent
   - status(flight_number): Check real-time flight status (e.g., 6E-2142)
   Use for: flight delays, gate info, departure times

Given the user query, create a plan of tasks to execute.
Think about which workers are needed and what information each should provide.
Some queries need multiple workers (e.g., "cancel my booking" needs BookingAgent
for the cancellation AND PolicyAgent for the cancellation policy).

Mark each task as "required" or "optional":
  - required: query CANNOT be answered without this task
  - optional: nice to have but not critical

Respond in ONLY this JSON format:
{{"tasks": [{{"worker": "<AgentName>", "action": "<method_name>", "args": {{"<key>": "<value>"}}, "priority": "<required or optional>"}}], "reasoning": "<why this plan>"}}

User query: {query}"""


SUPERVISOR_SYNTHESIZE_PROMPT = """You are IndiGo Airlines' customer support supervisor.
The user asked: "{query}"

Your specialist agents gathered the following information:
{results}

Based on ALL the information above, provide a clear, complete, and helpful
response to the user. Combine information from multiple agents if needed.
Be concise but thorough. If any task returned an error, acknowledge it gracefully.

Do not mention agent names or internal systems. Answer as a single unified support agent."""


# ──────────────────────────────────────────────────────────────────────────────
# PART 3 -- Task Execution Engine (dispatches tasks to workers)
# ──────────────────────────────────────────────────────────────────────────────
# This is the "router" that maps supervisor's plan to actual worker method calls.
# In production (LangGraph), this would be a conditional edge in the graph.
# In AutoGen, this would be the GroupChatManager's speaker selection.

def execute_task(task: dict, fallback_query: str = "") -> dict:
    """
    Execute a single task by dispatching to the appropriate worker.

    Args:
        task: {"worker": str, "action": str, "args": dict, "priority": str}
        fallback_query: used as search query if args are missing
    Returns:
        Result dict from the worker
    """
    worker_name = task.get("worker", "")
    action = task.get("action", "")
    args = task.get("args", {})
    priority = task.get("priority", "required")

    # Find the worker
    worker = None
    for name, agent in WORKERS.items():
        if name.lower() == worker_name.lower() or worker_name.lower() in name.lower():
            worker = agent
            break

    if worker is None:
        return {"error": f"Unknown worker: {worker_name}", "priority": priority}

    # Dispatch to the correct method
    try:
        if isinstance(worker, BookingAgent):
            pnr = args.get("pnr", "")
            if "cancel" in action.lower():
                return worker.cancel(pnr)
            else:
                return worker.lookup(pnr)

        elif isinstance(worker, PolicyAgent):
            query = args.get("query", fallback_query)
            return worker.search(query)

        elif isinstance(worker, FlightOpsAgent):
            flight = args.get("flight_number", args.get("flight", ""))
            return worker.status(flight)

        else:
            return {"error": f"No dispatch handler for {worker_name}"}

    except Exception as e:
        # ── Failure handling ──
        # For REQUIRED tasks: the error propagates and the supervisor
        # acknowledges it in the final answer.
        # For OPTIONAL tasks: we skip gracefully and the supervisor
        # generates an answer without this data.
        return {"error": f"Task failed: {str(e)}", "priority": priority}


# ──────────────────────────────────────────────────────────────────────────────
# PART 4 -- The Full Multi-Agent Pipeline
# ──────────────────────────────────────────────────────────────────────────────
# The pipeline:
#   1. SUPERVISOR PLANS (LLM call #1): decompose query -> list of tasks
#   2. EXECUTE TASKS: dispatch each task to the right worker agent
#   3. SUPERVISOR SYNTHESIZES (LLM call #2): combine results -> final answer
#
# Failure handling strategy:
#   - Required task fails -> supervisor acknowledges gap in answer
#   - Optional task fails -> supervisor generates answer without it
#   - All tasks fail -> supervisor gives a graceful error message
#
# This is exactly how production multi-agent systems work:
#   LangGraph: supervisor node -> conditional edges -> worker nodes -> join node
#   AutoGen: GroupChat with supervisor as the manager
#   CrewAI: Crew with manager_llm parameter

def run_multi_agent(query: str):
    """Full supervisor-worker multi-agent pipeline."""
    print(f"\n  QUERY: {query}")

    # ── Step 1: Supervisor plans (LLM decides task decomposition) ──
    raw = ollama_generate(SUPERVISOR_PLAN_PROMPT.format(query=query), temperature=0.0)

    try:
        start = raw.index("{")
        end = raw.rindex("}") + 1
        plan = json.loads(raw[start:end])
    except (ValueError, json.JSONDecodeError):
        # Fallback plan: default to policy search
        plan = {
            "tasks": [{"worker": "PolicyAgent", "action": "search",
                       "args": {"query": query}, "priority": "required"}],
            "reasoning": "JSON parse fallback -- defaulting to policy search",
        }

    reasoning = plan.get("reasoning", "N/A")
    tasks = plan.get("tasks", [])

    print(f"\n  [SUPERVISOR PLAN]")
    print(f"  Reasoning: {reasoning}")
    print(f"  Tasks planned: {len(tasks)}")

    # ── Step 2: Execute all tasks ──
    all_results = {}
    required_failures = 0

    for i, task in enumerate(tasks, 1):
        worker_name = task.get("worker", "?")
        action = task.get("action", "?")
        args = task.get("args", {})
        priority = task.get("priority", "required")

        print(f"\n  [TASK {i}] {worker_name}.{action}({json.dumps(args)})")
        print(f"           priority: {priority}")

        result = execute_task(task, fallback_query=query)

        # Check for failures
        if "error" in result:
            print(f"  [RESULT] ERROR: {result['error']}")
            if priority == "required":
                required_failures += 1
        else:
            print(f"  [RESULT] {json.dumps(result)[:120]}")

        all_results[f"task{i}_{worker_name}_{action}"] = result

    # ── Step 3: Supervisor synthesizes final answer (LLM call #2) ──
    print(f"\n  [SUPERVISOR SYNTHESIZE]")

    if required_failures == len(tasks) and len(tasks) > 0:
        # All required tasks failed -- give graceful error
        print(f"  All {required_failures} required tasks failed. Graceful fallback.")
        answer = ("I apologize, but I wasn't able to retrieve the information you need. "
                  "Please contact IndiGo support at 0124-6173838 for immediate assistance.")
        print(f"  FINAL ANSWER: {answer}")
    else:
        # At least some tasks succeeded -- synthesize
        results_str = json.dumps(all_results, indent=2)
        answer = ollama_generate(
            SUPERVISOR_SYNTHESIZE_PROMPT.format(query=query, results=results_str),
            temperature=0.0,
        )
        print(f"  FINAL ANSWER: {answer[:400]}")

    return answer


# ──────────────────────────────────────────────────────────────────────────────
# PART 5 -- Run Test Queries
# ──────────────────────────────────────────────────────────────────────────────
# Each query tests different supervisor behavior:
#
#   Query 1: Single-worker (PolicyAgent only)
#     Simple policy question. Tests that supervisor doesn't over-decompose.
#
#   Query 2: Multi-worker (BookingAgent + PolicyAgent)
#     "Cancel my booking" needs BOTH the booking lookup (to check fare type)
#     AND the cancellation policy (to explain the rules). Tests task decomposition.
#
#   Query 3: Multi-worker (FlightOpsAgent + PolicyAgent)
#     "Flight delayed, what compensation?" needs the delay duration FROM
#     FlightOpsAgent AND the delay policy FROM PolicyAgent. The supervisor
#     must combine both to give a complete answer.
#
# We keep it to 3 queries (2 LLM calls each = 6 total LLM calls on CPU).

if __name__ == "__main__":
    print("=" * 78)
    print("POC 17 -- MULTI-AGENT: SUPERVISOR + SPECIALIST WORKERS (Ollama llama3.2)")
    print("Supervisor decomposes, routes, and synthesizes. Workers execute.")
    print("=" * 78)

    queries = [
        # Single-worker: just PolicyAgent
        "What is the baggage allowance for economy and business class?",

        # Multi-worker: BookingAgent (cancel) + PolicyAgent (cancel policy)
        "I want to cancel my booking R1X4AB. What will be the penalty?",

        # Multi-worker: FlightOpsAgent (status) + PolicyAgent (delay compensation)
        "Is flight 6E-2142 delayed? What compensation am I entitled to?",
    ]

    for q in queries:
        print(f"\n{'=' * 78}")
        run_multi_agent(q)

    # ──────────────────────────────────────────────────────────────────────────
    # KEY TAKEAWAYS -- what to say in the interview
    # ──────────────────────────────────────────────────────────────────────────
    print(f"\n{'=' * 78}")
    print("KEY TAKEAWAYS")
    print("=" * 78)
    print("""
  1. MULTI-AGENT splits a monolithic agent into DOMAIN SPECIALISTS.
     Each worker has its own data, tools, and permissions.
     The supervisor coordinates: plan -> dispatch -> synthesize.

  2. Four multi-agent PATTERNS (memorize for interviews):
       Sequential:        A -> B -> C (each transforms output)
       Supervisor-Worker:  Supervisor routes to parallel workers (this POC)
       Planner-Executor:   Plan upfront, then execute step by step
       Group Chat:         Agents debate in shared context (brainstorming)

  3. FAILURE HANDLING: classify tasks as required vs optional.
       Required fails -> acknowledge gap honestly in the answer
       Optional fails -> generate answer without it, user never notices
       All fail -> graceful fallback with support contact info

  4. WHEN to go multi-agent vs single-agent:
       Multi: 10+ tools, domain separation needed, different permissions
       Single: <5 tools, shared context, latency-critical
     Multi-agent adds latency (supervisor overhead) and complexity.
     Don't over-engineer -- start single, split when it hurts.

  5. Real-world frameworks:
       LangGraph:  graph nodes = agents, edges = routing logic
       AutoGen:    GroupChat with speaker selection
       CrewAI:     role-based agents with manager coordination
     All of them implement some variant of supervisor-worker.

  Interview one-liner (IndiGo experience):
    "At IndiGo scale I'd split into BookingAgent, PolicyAgent, and
     FlightOpsAgent -- each with its own data source and permissions.
     A supervisor LLM decomposes complex queries into parallel tasks,
     dispatches to workers, and synthesizes a unified answer. Required
     tasks that fail get acknowledged; optional ones degrade gracefully."
""")
