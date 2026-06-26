"""
POC 18 -- Async Python + Exponential Backoff for LLM Calls
==========================================================
Goal: Understand WHY async matters for LLM apps and HOW to build resilient
      retry logic with exponential backoff, jitter, and concurrency control.

Mental model before we touch any code:
  - LLM calls are I/O-BOUND (you wait ~2-10s per call for the model to respond).
  - During that wait, your CPU is doing NOTHING -- it could fire off more requests.
  - asyncio lets a single thread handle many I/O waits concurrently.
  - This is NOT parallelism (multiple CPUs). It's concurrency (one CPU, overlapping waits).
  - Think of it like a chef: while the pasta boils, they chop vegetables.
    They don't need two chefs (parallelism) -- they need to not stand there staring
    at the pot (blocking I/O).

  WHY this matters for LLM apps specifically:
  - RAG pipelines often need to call the LLM multiple times:
      multi-query retrieval, map-reduce summarization, parallel evaluations.
  - Sequential: 5 calls x 3s each = 15s total.
  - Async parallel: 5 calls x 3s each = ~3s total (5x speedup!).
  - LLM APIs are unreliable: rate limits (429), timeouts, server errors (500/503).
  - Without retry logic, one failed call = your entire pipeline crashes.

  The pattern: async call + exponential backoff + jitter + semaphore.
  This is the SAME pattern used by OpenAI/Azure/Anthropic SDKs internally.

Powered by: Ollama (llama3.2 via AsyncClient for real async LLM calls)

Run:
    ollama pull llama3.2
    python poc18_async_retry.py
"""

import asyncio
import time
import random
import ollama    # uses ollama.AsyncClient for true async -- no ollama_utils needed


# ──────────────────────────────────────────────────────────────────────────────
# CORE PATTERN: Async LLM Call with Exponential Backoff + Jitter + Timeout
# ──────────────────────────────────────────────────────────────────────────────
#
# EXPONENTIAL BACKOFF FORMULA:
#   delay = base_delay * (2 ^ attempt) * random_jitter
#
#   Example with base_delay=1.0:
#     Attempt 0 fails -> wait ~1.0s  (1 * 2^0 * jitter = 1.0 * random(0.5, 1.5))
#     Attempt 1 fails -> wait ~2.0s  (1 * 2^1 * jitter = 2.0 * random(0.5, 1.5))
#     Attempt 2 fails -> wait ~4.0s  (1 * 2^2 * jitter = 4.0 * random(0.5, 1.5))
#
# WHY exponential (not fixed delay)?
#   If the server is overloaded, fixed-interval retries keep hammering it.
#   Exponential backoff gives the server progressively more time to recover.
#
# WHY jitter (random multiplier)?
#   THE THUNDERING HERD PROBLEM:
#   Imagine 100 clients all fail at t=0. With fixed backoff:
#     - All 100 retry at t=1s -> server overwhelmed again
#     - All 100 retry at t=2s -> server overwhelmed again
#     - This creates synchronized retry storms
#   With jitter, retries spread out over a time window:
#     - Client A retries at 0.7s, Client B at 1.3s, Client C at 0.9s ...
#     - Server gets gradual, manageable load instead of spikes
#
# WHY timeout?
#   LLM calls can hang indefinitely (model loading, GPU contention).
#   asyncio.wait_for() sets a hard upper limit -- if no response in N seconds, cancel.
#   120s is a safe default for local Ollama (models need warmup on first call).

async def call_ollama_with_retry(
    prompt: str,
    model: str = "llama3.2",
    max_retries: int = 2,
    base_delay: float = 1.0,
    timeout: float = 120.0,
) -> str:
    """
    Async LLM call with retry + exponential backoff + jitter + timeout.

    This is the PRODUCTION pattern. In interviews, you'd describe it as:
    "I wrap async LLM calls with exponential backoff and jitter to handle
     transient failures without thundering herd. Timeout prevents hanging."

    Args:
        prompt: The user prompt to send to the LLM.
        model: Ollama model name (default: llama3.2).
        max_retries: Number of retries after the first failure (total attempts = max_retries + 1).
        base_delay: Starting delay in seconds (doubles each retry).
        timeout: Max seconds to wait for a single LLM call before giving up.

    Returns:
        The LLM response string.

    Raises:
        TimeoutError: If all attempts fail (retries exhausted).
    """
    # Create the async client -- this is Ollama's native async interface.
    # Under the hood, it uses httpx.AsyncClient to make non-blocking HTTP calls
    # to the Ollama server (localhost:11434). This is what makes the concurrency possible:
    # while one call awaits the HTTP response, the event loop can run other coroutines.
    client = ollama.AsyncClient()

    for attempt in range(max_retries + 1):
        try:
            # asyncio.wait_for() wraps the coroutine with a timeout.
            # If the LLM doesn't respond within `timeout` seconds, it raises
            # asyncio.TimeoutError and CANCELS the underlying coroutine.
            # This is critical -- without it, a hung request blocks your pipeline forever.
            response = await asyncio.wait_for(
                client.chat(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": 0.0, "num_predict": 100},
                ),
                timeout=timeout,
            )
            return response["message"]["content"]

        except asyncio.TimeoutError:
            # The LLM call took longer than `timeout` seconds.
            # Common causes: model loading (first call), GPU contention, large response.
            print(f"    Attempt {attempt+1}: TIMEOUT after {timeout}s")

        except Exception as e:
            # Catch-all for: connection refused (Ollama not running), model not found,
            # server errors, or any other transient failure.
            # In production, you'd log the full traceback and maybe alert on specific errors.
            print(f"    Attempt {attempt+1}: ERROR: {e}")

        # If we haven't exhausted retries, back off before the next attempt.
        if attempt < max_retries:
            # THE BACKOFF FORMULA:
            # base_delay=1.0, attempt=0 -> delay ~= 1.0 * 1 * random(0.5, 1.5) ~= 0.5-1.5s
            # base_delay=1.0, attempt=1 -> delay ~= 1.0 * 2 * random(0.5, 1.5) ~= 1.0-3.0s
            # base_delay=1.0, attempt=2 -> delay ~= 1.0 * 4 * random(0.5, 1.5) ~= 2.0-6.0s
            delay = base_delay * (2 ** attempt) * random.uniform(0.5, 1.5)
            print(f"    Waiting {delay:.2f}s before retry...")
            # asyncio.sleep() is NON-BLOCKING -- the event loop runs other tasks while we wait.
            # If you used time.sleep() here, you'd block the ENTIRE event loop. Never do that.
            await asyncio.sleep(delay)

    # All attempts exhausted -- raise so the caller knows this prompt failed.
    raise TimeoutError(f"All {max_retries + 1} attempts failed for prompt: {prompt[:50]}...")


# ──────────────────────────────────────────────────────────────────────────────
# PARALLEL CALLS: asyncio.gather + Semaphore for Rate Limiting
# ──────────────────────────────────────────────────────────────────────────────
#
# CONCURRENCY vs PARALLELISM (interview favorite):
#
#   Concurrency (asyncio):
#     - ONE thread, overlapping I/O waits
#     - Perfect for I/O-bound work (network calls, file reads, DB queries)
#     - Like one chef multitasking: boil pasta while chopping vegetables
#     - Uses cooperative scheduling: coroutines YIELD control at `await` points
#
#   Parallelism (multiprocessing):
#     - MULTIPLE CPUs running simultaneously
#     - Perfect for CPU-bound work (matrix math, image processing)
#     - Like multiple chefs each working on a different dish
#     - Uses preemptive scheduling: OS decides when to switch
#
#   For LLM apps: ALWAYS use async (concurrency).
#     - The bottleneck is waiting for the LLM server to respond (I/O)
#     - Not computing anything locally (CPU is idle)
#     - asyncio handles thousands of concurrent I/O waits efficiently
#
# WHY SEMAPHORE for rate limiting?
#   asyncio.gather fires ALL tasks at once. If you have 100 prompts,
#   that's 100 simultaneous requests to Ollama/OpenAI.
#   Problems:
#     - Ollama: local GPU can only process ~2-4 requests at a time
#     - OpenAI: rate limit is N requests/minute (429 Too Many Requests)
#     - Memory: each pending request holds prompt + response in memory
#
#   asyncio.Semaphore(N) = "only N tasks can enter this section at a time"
#   It's like a bouncer at a club: max N people inside, others wait in line.
#   When one finishes, the next in line enters. This is NOT a queue -- it's
#   a concurrency limiter (tasks still run in parallel, just capped at N).

async def batch_generate(prompts: list[str], max_concurrent: int = 3) -> list[str]:
    """
    Run multiple LLM calls concurrently with a concurrency cap.

    Uses asyncio.Semaphore to limit how many calls are in-flight simultaneously.
    This prevents overwhelming the LLM server while still getting parallelism benefits.

    Args:
        prompts: List of prompts to send to the LLM.
        max_concurrent: Maximum number of simultaneous LLM calls.

    Returns:
        List of responses (or Exception objects if return_exceptions=True in gather).
    """
    semaphore = asyncio.Semaphore(max_concurrent)

    async def limited_call(prompt: str) -> str:
        """Wrapper that acquires semaphore before making the LLM call."""
        # `async with semaphore` blocks (non-blocking await) if N tasks are already running.
        # When one of those N tasks finishes and releases the semaphore, this one proceeds.
        async with semaphore:
            return await call_ollama_with_retry(prompt)

    # Create all tasks at once -- they won't all run simultaneously because of the semaphore.
    tasks = [limited_call(p) for p in prompts]

    # asyncio.gather() runs all tasks concurrently and returns results IN ORDER.
    # return_exceptions=True means: if a task raises an exception, return the exception
    # object instead of propagating it. This way one failure doesn't kill the whole batch.
    return await asyncio.gather(*tasks, return_exceptions=True)


# ──────────────────────────────────────────────────────────────────────────────
# DEMO 1: Single Async Call with Retry
# ──────────────────────────────────────────────────────────────────────────────
# This demonstrates the basic pattern: one LLM call wrapped in retry logic.
# If the call succeeds on the first attempt, you just get the response.
# If it fails (timeout, server error), it retries with increasing delays.

async def demo_single_call():
    print("=" * 75)
    print("DEMO 1: SINGLE ASYNC CALL WITH RETRY")
    print("=" * 75)
    print("  Pattern: call_ollama_with_retry(prompt)")
    print("  What happens: send prompt -> if fail, wait 1s -> retry -> if fail, wait 2s -> retry")
    print()

    start = time.perf_counter()
    result = await call_ollama_with_retry(
        "What is 15 kg in pounds? Reply in one sentence."
    )
    elapsed = time.perf_counter() - start

    print(f"  Result: {result[:120]}")
    print(f"  Time: {elapsed:.2f}s")
    print(f"  (If this was the first call, model loading adds ~2-5s warmup)")


# ──────────────────────────────────────────────────────────────────────────────
# DEMO 2: Sequential vs Parallel -- Show the Time Difference
# ──────────────────────────────────────────────────────────────────────────────
# This is the MONEY demo for interviews. Same 3 calls, but:
#   Sequential: total_time = sum(individual_times) ~= 3 * avg_time
#   Parallel:   total_time = max(individual_times)  ~= 1 * avg_time
#
# The speedup is real and dramatic. For RAG pipelines with multi-query
# retrieval or map-reduce summarization, this is the difference between
# a 15-second response and a 3-second response.

async def demo_sequential_vs_parallel():
    print(f"\n{'=' * 75}")
    print("DEMO 2: SEQUENTIAL vs PARALLEL (3 calls)")
    print("=" * 75)
    print("  Sequential: call 1 finishes -> call 2 starts -> call 2 finishes -> call 3 starts")
    print("  Parallel:   call 1, 2, 3 all start together -> wait for slowest one")
    print()

    prompts = [
        "Name one Indian airline. One word only.",
        "What is the capital of India? One word only.",
        "What currency does India use? One word only.",
    ]

    # --- SEQUENTIAL: one at a time, total = sum of all call times ---
    print("  Running SEQUENTIAL (3 calls, one at a time)...")
    start = time.perf_counter()
    seq_results = []
    for p in prompts:
        r = await call_ollama_with_retry(p)
        seq_results.append(r)
    seq_time = time.perf_counter() - start

    print(f"\n  SEQUENTIAL ({seq_time:.2f}s):")
    for p, r in zip(prompts, seq_results):
        print(f"    Q: {p:45s}  A: {r[:30].strip()}")

    # --- PARALLEL: all at once via asyncio.gather, total = max of all call times ---
    print(f"\n  Running PARALLEL (3 calls, all at once)...")
    start = time.perf_counter()
    par_results = await batch_generate(prompts, max_concurrent=3)
    par_time = time.perf_counter() - start

    print(f"\n  PARALLEL ({par_time:.2f}s):")
    for p, r in zip(prompts, par_results):
        text = r[:30].strip() if isinstance(r, str) else str(r)[:30]
        print(f"    Q: {p:45s}  A: {text}")

    # Show the speedup
    speedup = seq_time / par_time if par_time > 0 else 0
    print(f"\n  SPEEDUP: {speedup:.1f}x  ({seq_time:.2f}s sequential -> {par_time:.2f}s parallel)")
    print(f"  (Speedup approaches N for N independent I/O-bound calls)")


# ──────────────────────────────────────────────────────────────────────────────
# DEMO 3: Batch with Rate Limiting (6 calls, max 2 concurrent)
# ──────────────────────────────────────────────────────────────────────────────
# Real-world scenario: you have 6 prompts but can only run 2 at a time.
# Maybe your GPU can only handle 2 concurrent inferences, or the API
# has a rate limit of 2 requests/second.
#
# The semaphore creates a sliding window:
#   t=0:  calls 1,2 start (semaphore at 0/2 available)
#   t=3s: call 1 finishes -> call 3 starts (semaphore releases 1 slot)
#   t=3s: call 2 finishes -> call 4 starts
#   t=6s: call 3 finishes -> call 5 starts
#   ...and so on.
#
# Total time ~= (N / max_concurrent) * avg_call_time
# For 6 calls, max 2 concurrent, avg 3s: ~= (6/2) * 3 = 9s
# (vs 18s sequential or ~3s with unlimited concurrency)

async def demo_batch_with_rate_limit():
    print(f"\n{'=' * 75}")
    print("DEMO 3: BATCH WITH RATE LIMIT (6 calls, max 2 concurrent)")
    print("=" * 75)
    print("  Semaphore(2): only 2 LLM calls in-flight at any time")
    print("  Pattern: RAG multi-query, map-reduce, parallel evaluations")
    print()

    batch_prompts = [
        f"In one word, what is {x}?" for x in [
            "the largest ocean", "the tallest mountain", "the longest river",
            "the smallest continent", "the deepest trench", "the hottest planet",
        ]
    ]

    start = time.perf_counter()
    results = await batch_generate(batch_prompts, max_concurrent=2)
    elapsed = time.perf_counter() - start

    for p, r in zip(batch_prompts, results):
        text = r[:40].strip() if isinstance(r, str) else str(r)[:40]
        print(f"    {p:50s} -> {text}")

    print(f"\n  Total: {elapsed:.2f}s (6 calls, max 2 concurrent)")
    print(f"  Expected: ~3x the time of a single call (6 calls / 2 concurrent = 3 batches)")


# ──────────────────────────────────────────────────────────────────────────────
# Run all demos
# ──────────────────────────────────────────────────────────────────────────────

async def main():
    await demo_single_call()
    await demo_sequential_vs_parallel()
    await demo_batch_with_rate_limit()


asyncio.run(main())


# ──────────────────────────────────────────────────────────────────────────────
# WHITEBOARD VERSION: The Minimal Retry Function
# ──────────────────────────────────────────────────────────────────────────────
# In an interview, if asked to write async retry on a whiteboard,
# this is the bare minimum you need. Everything above is production polish.

print(f"\n{'=' * 75}")
print("WHITEBOARD VERSION -- Minimal Async Retry (what to write in interviews)")
print("=" * 75)
print("""
    import asyncio, random, ollama

    async def call_with_retry(prompt, max_retries=3, base_delay=1.0, timeout=120.0):
        client = ollama.AsyncClient()
        for attempt in range(max_retries):
            try:
                resp = await asyncio.wait_for(
                    client.chat(model="llama3.2",
                                messages=[{"role": "user", "content": prompt}]),
                    timeout=timeout)
                return resp["message"]["content"]
            except Exception:
                if attempt < max_retries - 1:
                    delay = base_delay * (2 ** attempt) * random.uniform(0.5, 1.5)
                    await asyncio.sleep(delay)         # NON-BLOCKING sleep
        raise TimeoutError("All retries exhausted")

    # Parallel batch with rate limit:
    async def batch(prompts, max_concurrent=3):
        sem = asyncio.Semaphore(max_concurrent)
        async def limited(p):
            async with sem:
                return await call_with_retry(p)
        return await asyncio.gather(*[limited(p) for p in prompts])

    Key points to mention:
    - asyncio.wait_for() for timeout
    - 2^attempt for exponential backoff
    - random.uniform() for jitter (prevents thundering herd)
    - asyncio.sleep() NOT time.sleep() (non-blocking)
    - Semaphore for concurrency cap, not a queue
    - gather() returns results in order
""")


# ──────────────────────────────────────────────────────────────────────────────
# KEY TAKEAWAYS
# ──────────────────────────────────────────────────────────────────────────────

print("=" * 75)
print("KEY TAKEAWAYS")
print("=" * 75)
print("""
  1. LLM calls are I/O-BOUND -> use async (concurrency), not multiprocessing (parallelism).
     Your CPU is idle while waiting for the model -- let the event loop use that time.

  2. EXPONENTIAL BACKOFF: delay = base * 2^attempt * jitter
     Gives the server progressively more recovery time between retries.

  3. JITTER prevents the thundering herd problem:
     Without jitter, N clients retry at the exact same time -> server spikes.
     With jitter, retries spread across a time window -> server handles gradual load.

  4. SEMAPHORE for rate limiting: Semaphore(N) = max N concurrent tasks.
     Prevents overwhelming the LLM server. Essential for OpenAI rate limits
     and local Ollama GPU constraints.

  5. asyncio.gather() runs tasks concurrently and returns results IN ORDER.
     return_exceptions=True makes one failure not kill the whole batch.

  6. NEVER use time.sleep() in async code -- it blocks the event loop.
     ALWAYS use await asyncio.sleep() for non-blocking waits.

  7. asyncio.wait_for(coro, timeout=N) prevents hung requests from blocking forever.
""")

print("INTERVIEW ONE-LINER:")
print('  "I use async with exponential backoff and jitter for LLM calls --')
print('   concurrency via asyncio.gather for I/O-bound parallelism, semaphore')
print('   for rate limiting, and timeout to prevent hung requests."')
print()
print("POWERED BY: Ollama llama3.2 (real async LLM calls via ollama.AsyncClient)")
print("=" * 75)
