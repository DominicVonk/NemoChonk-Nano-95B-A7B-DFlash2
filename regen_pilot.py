"""Regenerate diverse coding + prose target responses from NemoChonk-Nano via Splash on port 18090."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path


def build_diverse_prompts(target_count: int = 240) -> list[tuple[str, str]]:
    """Return diverse (category, prompt) pairs spanning code, systems, ML, and prose."""
    prompts: list[tuple[str, str]] = []

    # 1. Python coding (60 prompts)
    py_tasks = [
        "Write a Python function to compute the longest increasing subsequence in O(n log n) time and explain the binary search step.",
        "Implement a thread-safe token bucket rate limiter in Python with type annotations and usage example.",
        "Write a Python async generator that fetches paginated JSON endpoints with exponential backoff and retry limits.",
        "Implement a Trie (prefix tree) in Python supporting insert, exact search, prefix search, and delete.",
        "Write a Python context manager that captures stdout and stderr into strings without losing exceptions.",
        "Implement a Fenwick tree (Binary Indexed Tree) in Python for point updates and prefix sums.",
        "Write a Python function that parses cron expressions (5 fields) and returns the next matching datetime.",
        "Implement a memory-efficient streaming median calculator in Python using two heaps.",
        "Write a Python decorator that memoizes async coroutines with a configurable TTL and max size.",
        "Implement a union-find (disjoint set union) structure in Python with path compression and union by rank.",
        "Write a Python function to detect cycles in a directed graph and return one cycle path if present.",
        "Implement an iterative quicksort in Python using three-way Dutch national flag partitioning.",
        "Write a Python script using sqlite3 with WAL mode to implement a persistent job queue with leasing.",
        "Implement an A* pathfinder on a 2D weighted grid in Python with diagonal movement support.",
        "Write a Python function to flatten arbitrarily nested dictionaries into dot-separated keys and unflatten back.",
        "Implement a minimal recursive-descent arithmetic expression evaluator in Python supporting +, -, *, /, ^, and parentheses.",
        "Write a Python dataclass validator that checks nested types and raises structured field-level errors.",
        "Implement a sliding-window maximum algorithm in Python in O(n) time using collections.deque.",
        "Write a Python function to compute edit distance (Levenshtein) and reconstruct the sequence of edits.",
        "Implement a consistent hashing ring in Python with virtual nodes and node addition/removal.",
        "Write a Python diff utility that computes the Myers diff or LCS-based unified diff between two text lists.",
        "Implement a Bloom filter in Python using hashlib double hashing and compute its theoretical false-positive rate.",
        "Write a Python function to serialize and deserialize a binary tree to a compact preorder string.",
        "Implement a priority task scheduler in Python asyncio with bounded concurrency and cancellation propagation.",
        "Write a Python function to find all strongly connected components using Tarjan's algorithm.",
        "Implement a clean CSV-to-JSONL streaming converter in Python handling quoted multiline fields and custom delimiters.",
        "Write a Python module that computes rolling mean, variance, and z-score using Welford's online algorithm.",
        "Implement an interval tree or sweep-line algorithm in Python to find the maximum number of overlapping meetings.",
        "Write a Python function that validates JSON Web Tokens (HS256) using only the standard library (hmac, hashlib, base64).",
        "Implement a simple bytecode stack virtual machine in Python supporting PUSH, ADD, MUL, JMP, JZ, and HALT.",
        "Write a Python function to solve the 0/1 knapsack problem and return both max value and chosen item indices.",
        "Implement a custom heapq-backed timer wheel or delayed execution queue in Python.",
        "Write a Python function that safely performs atomic file writes using temporary files and os.replace.",
        "Implement Kruskal's minimum spanning tree algorithm in Python with clear type annotations.",
        "Write a Python parser for INI configuration files supporting sections, comments, and multiline values.",
        "Implement a ring buffer (circular queue) in Python supporting overwrite-oldest and blocking modes.",
        "Write a Python function to generate all valid combinations of n pairs of parentheses iteratively.",
        "Implement a simple BM25 text ranker in Python over a list of documents without external libraries.",
        "Write a Python helper to compute SHA-256 checksums of a directory tree deterministically.",
        "Implement a top-k frequent elements tracker using a min-heap and compare its complexity against bucket sort.",
        "Write a Python function to convert Roman numerals to integers and back, rejecting malformed inputs.",
        "Implement a graph bipartiteness checker in Python using BFS coloring.",
        "Write a Python function that chunks an iterable into batches of size k while preserving generator laziness.",
        "Implement a simple circuit breaker class in Python with closed, open, and half-open states.",
        "Write a Python function to merge k sorted iterators lazily using heapq.merge or a custom heap.",
        "Implement a matrix exponentiation function in Python to compute the nth Fibonacci number modulo 10^9+7.",
        "Write a Python function to find the longest palindromic substring in O(n) or O(n^2) time and explain trade-offs.",
        "Implement a clean CLI argument parser example with argparse subcommands for a todo tracker.",
        "Write a Python function that extracts markdown fenced code blocks along with their language tags.",
        "Implement an LRU cache from scratch in Python using a doubly linked list and dictionary.",
        "Write a Python function to validate IPv4 and IPv6 CIDR blocks and check subnet membership using ipaddress.",
        "Implement a topological sort with lexicographically smallest tie-breaking in Python.",
        "Write a Python function to find articulation points (cut vertices) in an undirected graph.",
        "Implement a simple template engine in Python supporting {{ var }} interpolation and {% if %} blocks.",
        "Write a Python function to pack weighted items into the fewest bins using first-fit decreasing.",
        "Implement an async semaphore-bounded web crawler skeleton in Python with URL deduplication.",
        "Write a Python function that converts nested JSON objects into canonical sorted-key bytes for hashing.",
        "Implement a KMP substring search algorithm in Python and explain how the prefix function avoids backtracking.",
        "Write a Python function to compute the convex hull of 2D points using Andrew's monotone chain algorithm.",
        "Implement a small event emitter class in Python supporting once, on, off, and wildcard listeners.",
    ]
    prompts.extend(("python", p) for p in py_tasks)

    # 2. TypeScript / React / Next.js / NestJS / SQL (60 prompts)
    ts_tasks = [
        "Write a strongly typed TypeScript Result<T, E> discriminated union with map, flatMap, and unwrapOr helpers.",
        "Implement a React custom hook useAsync that tracks loading, data, error, and cancels stale responses via AbortController.",
        "Write a NestJS validation pipe and DTO using class-validator for creating a paginated order query.",
        "Implement a TypeScript deep-readonly and deep-partial utility type pair and show a compile-time usage example.",
        "Write a PostgreSQL query using recursive CTEs to compute an organization chart tree with depth and path.",
        "Implement a TypeScript typed event bus where event names map strictly to payload types.",
        "Write a React accessible modal dialog component with focus trap, Escape key handling, and aria attributes.",
        "Implement a Next.js App Router route handler that streams Server-Sent Events (SSE) with clean disconnect cleanup.",
        "Write a TypeScript token-bucket or sliding-window rate limiter middleware for Express or Fastify.",
        "Write a SQL query to calculate 7-day rolling active users and week-over-week retention from an events table.",
        "Implement a TypeScript priority queue (binary min-heap) with custom comparator and O(log n) push/pop.",
        "Write a React hook useLocalStorage that synchronizes state across browser tabs via the storage event.",
        "Implement a TypeScript function to batch concurrent promises with a max concurrency limit preserving input order.",
        "Write a PostgreSQL UPSERT query using ON CONFLICT DO UPDATE that only updates when incoming updated_at is newer.",
        "Implement a TypeScript state machine for an upload lifecycle (idle, uploading, paused, done, failed) making illegal states unrepresentable.",
        "Write a NestJS interceptor that logs request duration, status code, and correlation ID in structured JSON.",
        "Implement a TypeScript JSON Schema or Zod-style runtime validator for a nested webhook payload.",
        "Write a SQL query using window functions to detect session boundaries whenever user inactivity exceeds 30 minutes.",
        "Implement a React virtualized list hook that computes visible item indices from scroll offset and container height.",
        "Write a TypeScript exponential-backoff retry helper with full jitter and AbortSignal support.",
        "Implement a TypeScript structural diff function for plain JSON objects returning added, removed, and changed paths.",
        "Write a PostgreSQL query to find gaps and islands in consecutive daily login streaks per user.",
        "Implement a React optimistic mutation pattern with rollback on server failure.",
        "Write a TypeScript URL query string builder and parser that handles arrays, booleans, and undefined omission cleanly.",
        "Implement a NestJS guard for verifying API keys in constant time using crypto.timingSafeEqual.",
        "Write a SQL query to pivot monthly revenue by product category and compute percentage of total.",
        "Implement a TypeScript ring buffer for storing the latest N log entries with zero array-shift overhead.",
        "Write a React custom hook usePrevious and useDebouncedCallback explaining stale closure pitfalls.",
        "Implement a TypeScript trie-based autocomplete engine returning the top 5 weighted suggestions.",
        "Write a PostgreSQL migration and trigger to maintain an updated_at timestamp column automatically.",
        "Implement a TypeScript circuit breaker wrapper around fetch with typed timeout and failure thresholds.",
        "Write a React form controller component demonstrating controlled inputs, field-level errors, and draft persistence.",
        "Implement a TypeScript memoize function with WeakMap for object keys and Map for primitive keys.",
        "Write a SQL query to deduplicate rows in a staging table keeping the latest record per natural key.",
        "Implement a TypeScript WebSocket client wrapper with automatic reconnect, heartbeat ping, and outbound message queue.",
        "Write a Next.js middleware function that enforces locale routing and sets security response headers.",
        "Implement a TypeScript branded types pattern for UserId, OrderId, and Cents to prevent accidental mixing.",
        "Write a SQL query computing median and p95 latency per endpoint using PERCENTILE_CONT.",
        "Implement a React error boundary class component with reset keys and fallback render prop.",
        "Write a TypeScript parser for NDJSON streams using Web Streams TransformStream.",
        "Implement a NestJS transactional outbox publisher pattern outline with idempotent event dispatch.",
        "Write a TypeScript helper that flattens and merges partial theme token objects safely.",
        "Write a SQL query to find mutual friends between two users and rank by shared group count.",
        "Implement a React hook useIntersectionObserver for lazy-loading images with threshold and rootMargin.",
        "Write a TypeScript immutable linked list or stack with iterator support.",
        "Implement a TypeScript scheduler that coalesces rapid state updates into a single microtask flush.",
        "Write a PostgreSQL query using LATERAL join to fetch the 3 most recent orders for each active customer.",
        "Implement a TypeScript typed cookie serializer and parser supporting HttpOnly, SameSite, and Max-Age.",
        "Write a React keyboard-navigable combobox snippet supporting ArrowUp, ArrowDown, Enter, and Escape.",
        "Implement a TypeScript LRU cache with max byte size eviction in addition to entry count.",
        "Write a SQL query to compute running account balances and flag overdraft events chronologically.",
        "Implement a TypeScript promise timeout wrapper that clears its timer when the inner promise settles.",
        "Write a NestJS custom decorator to extract the authenticated tenant context from a request.",
        "Implement a TypeScript CSV generator that properly escapes commas, quotes, newlines, and formula prefixes.",
        "Write a React hook useMediaQuery that handles SSR hydration safely without mismatch warnings.",
        "Implement a TypeScript semaphore class for limiting concurrent database queries.",
        "Write a SQL query identifying anomalous daily spend spikes more than 3 standard deviations above a 30-day baseline.",
        "Implement a TypeScript binary search utility for sorted arrays returning insertion index.",
        "Write a React custom hook useUndoRedo storing bounded history snapshots cleanly.",
        "Implement a TypeScript CLI progress bar renderer using ANSI escape codes with ETA estimation.",
    ]
    prompts.extend(("typescript_sql", p) for p in ts_tasks)

    # 3. Systems: Rust, C++, Go, Bash, DevOps (60 prompts)
    sys_tasks = [
        "Write a Rust generic ring buffer backed by Vec<Option<T>> with push, pop, and len methods.",
        "Implement a C++20 thread-safe bounded MPMC queue using std::mutex and std::condition_variable.",
        "Write a Go HTTP middleware for structured request logging, panic recovery, and graceful shutdown.",
        "Write a Rust function to parse a simple key=value config file returning a typed error enum.",
        "Implement a C++20 span-based binary reader that safely decodes little-endian integers with bounds checking.",
        "Write a Go worker pool using errgroup that cancels remaining work on the first error.",
        "Write a Bash script that safely rotates log files, compresses old logs with gzip, and keeps only the last 7.",
        "Implement a Rust LRU cache using HashMap and a doubly-linked index arena (no unsafe).",
        "Write a C++20 small-buffer-optimized string or fixed-capacity vector outline with move semantics.",
        "Implement a Go singleflight-style deduplicator so concurrent callers share one in-flight lookup.",
        "Write a Rust iterator adapter that yields sliding windows or chunks over any Iterator.",
        "Implement a C++20 scoped timer class using std::chrono::steady_clock that logs microseconds on destruction.",
        "Write a Go TCP echo server with per-connection read deadlines and graceful listener shutdown.",
        "Write a multi-stage Dockerfile for a Rust binary using cargo-chef or dependency caching and a distroless runtime.",
        "Implement a Rust bitset supporting set, clear, test, count_ones, and bitwise OR.",
        "Write a C++20 function that converts IEEE-754 float32 to bfloat16 with round-to-nearest-even.",
        "Implement a Go token bucket rate limiter using time.Ticker or lazy timestamp refill.",
        "Write a Kubernetes Deployment and PodDisruptionBudget YAML for a stateless API with readiness and liveness probes.",
        "Implement a Rust command-line grep clone that searches files line-by-line with BufReader and line numbers.",
        "Write a C++20 memory-mapped read-only file RAII wrapper using POSIX mmap and munmap.",
        "Implement a Go context-aware retry loop with exponential backoff and jitter.",
        "Write a Bash script to monitor disk usage and emit a JSON summary of the top 5 largest subdirectories.",
        "Implement a Rust min-heap task scheduler using BinaryHeap and Reverse timestamps.",
        "Write a C++20 constexpr CRC32 lookup table and checksum function.",
        "Implement a Go JSON streaming decoder that reads newline-delimited objects and handles malformed lines gracefully.",
        "Write a Makefile template for a C++20 project with automatic header dependency tracking (-MMD -MP).",
        "Implement a Rust zero-copy line splitter over &[u8] handling both LF and CRLF endings.",
        "Write a C++20 atomic spinlock with backoff and explain when a mutex is preferable.",
        "Implement a Go in-memory TTL cache with background cleanup goroutine and Stop() method.",
        "Write a GitHub Actions workflow YAML that caches dependencies, runs tests, and uploads coverage artifacts.",
        "Implement a Rust trait and two implementations for pluggable storage backends (in-memory and filesystem).",
        "Write a C++20 aligned arena allocator that bumps a pointer and resets in O(1).",
        "Implement a Go circuit breaker state machine safe for concurrent goroutines.",
        "Write a systemd service unit file for a Go web service with restart limits, hardening flags, and journald logging.",
        "Implement a Rust async channel fan-in utility that merges messages from multiple receivers.",
        "Write a C++20 std::expected or variant-based JSON value representation with a pretty printer.",
        "Implement a Go HTTP reverse proxy wrapper that injects X-Request-ID and enforces upstream timeouts.",
        "Write a shell pipeline using awk and sort to summarize HTTP status code counts and p95 response times from access logs.",
        "Implement a Rust graph adjacency list with BFS shortest path returning Option<Vec<usize>>.",
        "Write a C++20 ring buffer for single-producer single-consumer lock-free communication using std::atomic.",
        "Implement a Go fan-out/fan-in pipeline that hashes files concurrently and returns deterministic sorted output.",
        "Write an nginx reverse proxy configuration block supporting WebSockets, TLS 1.3, and rate limiting.",
        "Implement a Rust custom Display and Error implementation without external crates.",
        "Write a C++20 function to transpose a matrix in blocked tiles for better cache locality.",
        "Implement a Go rate-limited batch flusher that flushes either when batch reaches N items or every T milliseconds.",
        "Write a Docker Compose file for a local dev stack with PostgreSQL, Redis, healthchecks, and named volumes.",
        "Implement a Rust parser combinator helper for matching identifiers and integer literals.",
        "Write a C++20 RAII guard (scope_exit) that executes a callable on scope exit unless dismissed.",
        "Implement a Go priority queue using container/heap with item priority updates.",
        "Write a Bash script that validates JSON files in a repo using jq and exits non-zero listing invalid paths.",
        "Implement a Rust bloom filter with fixed bit array and two hash functions.",
        "Write a C++20 function to pack 4-bit quantized weights with per-group FP16 scales.",
        "Implement a Go healthcheck endpoint aggregating database, cache, and disk checks with timeouts.",
        "Write a Terraform resource block defining an S3 bucket with versioning, encryption, and public access block.",
        "Implement a Rust thread pool using std::sync::mpsc and Arc<Mutex<Receiver>>.",
        "Write a C++20 prefix-sum (inclusive scan) implementation and explain SIMD vectorization considerations.",
        "Implement a Go middleware that compresses responses with gzip only when Accept-Encoding permits and payload exceeds 1KB.",
        "Write a macOS launchd plist for running a background Python daemon with KeepAlive and log redirection.",
        "Implement a Rust radix sort for u32 slices and explain why it beats comparison sorts on large inputs.",
        "Write a C++20 intrusive linked list node structure and push/pop operations.",
    ]
    prompts.extend(("systems", p) for p in sys_tasks)

    # 4. Technical prose, architecture, ML/LLM, and clear writing (60 prompts)
    prose_tasks = [
        "Explain how paged attention eliminates KV cache memory fragmentation during concurrent LLM serving.",
        "Compare optimistic concurrency control and pessimistic locking in relational databases with concrete examples.",
        "Explain why Mixture-of-Experts decode latency increases with verification block size even when FLOPs stay modest.",
        "Describe how write-ahead logging (WAL) guarantees durability and crash recovery in PostgreSQL.",
        "Explain the intuition behind FlashAttention and why tiling in SRAM reduces HBM traffic dramatically.",
        "Compare raft consensus leader election and log replication against eventual consistency models like Dynamo.",
        "Explain how speculative decoding with tree verification differs from linear chain verification.",
        "Describe the causes of tail latency (p99) spikes in microservice architectures and five practical mitigations.",
        "Explain why rotary position embeddings degrade beyond their training context length and how YaRN/NTK scaling helps.",
        "Compare zero-downtime schema migration strategies using the expand-and-contract pattern.",
        "Explain how blockwise quantization (Q8_0, AF4, MXFP4) trades numerical precision for memory bandwidth.",
        "Describe how Linux epoll and macOS kqueue scale to tens of thousands of idle sockets compared to select/poll.",
        "Explain the difference between causal self-attention, sliding-window attention, and linear recurrent state-space layers.",
        "Describe how HTTP/2 multiplexing works and why TCP head-of-line blocking motivated HTTP/3 over QUIC.",
        "Explain how AdamW decouples weight decay from adaptive gradient scaling and why that improves generalization.",
        "Describe a reliable webhook delivery system covering signing, retries, dead-letter queues, and idempotency.",
        "Explain why cosine learning-rate decay with linear warmup is standard for training transformers from scratch.",
        "Compare copy-on-write snapshots, incremental backups, and point-in-time recovery for production databases.",
        "Explain how CPU cache lines, false sharing, and memory alignment affect multithreaded performance.",
        "Describe how continuous batching (iteration-level scheduling) improves GPU utilization in LLM inference engines.",
        "Explain the bias-variance trade-off in machine learning with a clear intuitive example.",
        "Describe how OAuth 2.0 Authorization Code flow with PKCE prevents token interception on native and SPA clients.",
        "Explain why gradient checkpointing reduces activation memory at the cost of extra forward recomputation.",
        "Compare blue-green deployments, canary releases, and rolling updates for stateful vs stateless services.",
        "Explain how BPE and byte-level Tekken tokenizers construct vocabularies and handle unknown UTF-8 sequences.",
        "Describe the trade-offs between strong serializability and snapshot isolation in distributed SQL databases.",
        "Explain how memory bandwidth limits autoregressive LLM decoding while compute FLOPs dominate long-context prefill.",
        "Describe a structured incident postmortem format that focuses on systemic fixes rather than blame.",
        "Explain how Bloom filters and zone maps accelerate analytical queries in columnar formats like Parquet.",
        "Compare gRPC with Protocol Buffers against REST with JSON across latency, schema evolution, and browser support.",
        "Explain how RMSNorm and QK-Norm stabilize attention logits during deep transformer training.",
        "Describe how virtual memory, page tables, and TLB misses work on modern 64-bit operating systems.",
        "Explain the difference between throughput, latency, Little's Law, and saturation points in queuing systems.",
        "Describe how content-addressable storage enables fast caching and deduplication in build tools like Nix and Bazel.",
        "Explain how teacher forcing during training creates exposure bias and why regenerating target responses fixes it for drafters.",
        "Compare symmetric encryption (AES-GCM) and asymmetric cryptography (Ed25519/X25519) in hybrid encryption schemes.",
        "Explain how dynamic depthwise convolutions complement self-attention inside parallel block draft models.",
        "Describe strategies for preventing thundering herd problems when a popular cache entry expires.",
        "Explain how Apple Silicon unified memory architecture changes model loading and streaming compared to discrete GPUs.",
        "Describe the key principles of designing backward-compatible public APIs that evolve safely over years.",
        "Explain how rejection sampling in speculative decoding remains mathematically lossless at nonzero temperatures.",
        "Compare event sourcing with traditional CRUD persistence, highlighting when event sourcing is overkill.",
        "Explain how sliding-window KV rings bound memory and attention cost in lightweight draft models.",
        "Describe how structured logging, distributed tracing, and metrics complement each other in observability.",
        "Explain why grouped-query attention (GQA) and multi-query attention (MQA) drastically shrink KV cache footprints.",
        "Write a clear executive summary proposing a migration from polling webhooks to a queue-backed worker architecture.",
        "Explain how top-p (nucleus) sampling and temperature scaling shape next-token probability distributions.",
        "Describe how database connection pooling (PgBouncer transaction vs session mode) prevents connection exhaustion.",
        "Explain how sparse attention indexers select top-k relevant past tokens to keep attention sub-quadratic at 1M context.",
        "Describe a pragmatic code review checklist for catching concurrency bugs, boundary validation gaps, and silent failures.",
        "Explain how chunked cross-entropy avoids materializing massive [tokens, vocab] FP32 logit tensors during training.",
        "Compare monotonic clocks and wall-clock time and explain why timeouts and benchmarks must use monotonic clocks.",
        "Explain how pairwise candidate path selectors improve parallel block drafting coherence without extra backbone passes.",
        "Describe how backpressure works in streaming data pipelines and what happens when producers outpace consumers.",
        "Explain the difference between precision, recall, F1 score, and calibration in binary classification.",
        "Write a concise troubleshooting guide for diagnosing high memory pressure and swap thrashing on macOS.",
        "Explain how hybrid transformer + recurrent (DeltaProduct/GDN) models combine long-range recall with fast linear-time decoding.",
        "Describe best practices for secret management, key rotation, and least-privilege IAM in cloud deployments.",
        "Explain how prefix caching reuses KV states across multi-turn conversations and shared system prompts.",
        "Write a clear technical design note outlining how to benchmark speculative decoding acceptance length fairly.",
    ]
    prompts.extend(("prose", p) for p in prose_tasks)

    return prompts[:target_count]


def query_one(url: str, model: str, category: str, prompt: str, max_tokens: int, temperature: float, timeout: float) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(4):
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0
            choice = body["choices"][0]
            content = (choice["message"].get("content") or "").strip()
            usage = body.get("usage") or {}
            return {
                "category": category,
                "prompt": prompt,
                "response": content,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "finish_reason": choice.get("finish_reason"),
                "latency_s": round(dt, 3),
            }
        except Exception as e:
            last_err = e
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate pilot dataset from NemoChonk-Nano on port 18090")
    parser.add_argument("--url", default="http://127.0.0.1:18090/v1/chat/completions")
    parser.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    parser.add_argument("--output", type=Path, default=Path("dflash2/data/pilot_regen.jsonl"))
    parser.add_argument("--count", type=int, default=240)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    all_prompts = build_diverse_prompts(args.count)

    # Resume cleanly if partial output already exists
    done_prompts: set[str] = set()
    if args.output.exists():
        with args.output.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_prompts.add(json.loads(line)["prompt"])

    todo = [(cat, p) for cat, p in all_prompts if p not in done_prompts]
    print(f"[regen] {len(done_prompts)} already done, {len(todo)} remaining (concurrency={args.concurrency}, max_tokens={args.max_tokens})", flush=True)
    if not todo:
        return

    t_start = time.perf_counter()
    completed = 0
    total_comp_toks = 0
    errors = 0

    with args.output.open("a", encoding="utf-8") as out_f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = {
                ex.submit(query_one, args.url, args.model, cat, p, args.max_tokens, args.temperature, args.timeout): (cat, p)
                for cat, p in todo
            }
            for fut in concurrent.futures.as_completed(futs):
                cat, p = futs[fut]
                try:
                    rec = fut.result()
                    if rec["response"]:
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out_f.flush()
                        completed += 1
                        total_comp_toks += int(rec["completion_tokens"])
                    else:
                        errors += 1
                except Exception as e:
                    errors += 1
                    print(f"[regen] ERROR ({cat}): {e}", flush=True)
                if completed % 20 == 0 or completed + errors == len(todo):
                    el = time.perf_counter() - t_start
                    print(
                        f"[regen] {completed}/{len(todo)} done (err={errors}) | "
                        f"comp_toks={total_comp_toks} | agg={total_comp_toks/max(el,1e-6):.1f} tok/s | elapsed={el:.1f}s",
                        flush=True,
                    )

    size_mb = args.output.stat().st_size / (1024.0 * 1024.0)
    print(f"[regen] Complete! saved={args.output} ({size_mb:.2f} MB), completed={completed}, errors={errors}", flush=True)


if __name__ == "__main__":
    main()
