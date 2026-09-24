# TO-81 — "Is B over A worth the cost?" — latency as a reusable measurement (ADR)

- **Status:** Proposed
- **Date:** 2026-09-15
- **Scope:** `benchmark/common/profiling.py`, `benchmark/providers/inference.py`,
  `benchmark/runner.py`, `benchmark/config.py` (latency digest), `benchmark/io_csv.py`,
  `docs/methodology.md`, `docs/architecture.md`
- **Frozen artifacts:** unchanged. `metrics_*.csv` / `comparison_*.csv` keep their exact schemas and
  stay byte-identical (architecture.md §9.1). Latency lives entirely in the `--profile` lane.

> ADRs are decision history, not source of truth. Once accepted the design folds into
> `docs/methodology.md` / `docs/architecture.md`; code and docs cross-reference only those two.

---

## 1. The insight to support

One sentence, per declared contrast:

> **`hybrid_co_rerank` buys +0.060 ndcg@10 over `bm25` (95% CI [+0.043, +0.077]) for +180 ms per
> query — 30 ms per +0.01 ndcg. `bm25_rerank_w25` buys +0.049 for +61 ms — 12 ms per +0.01.**

Today the harness produces the first half of that sentence with a confidence interval and an
FDR-adjusted p-value, and **cannot produce the second half at all**. Every conclusion it supports is
one-sided.

Two properties make this an engineering problem rather than a timer:

- **Attribution.** "+180 ms" is only actionable if it decomposes — 150 ms rerank provider call, 12 ms
  `mget`, 14 ms retrieval, 4 ms fusion — because that is what tells you whether to shrink the window,
  change the model, or accept the cost.
- **Incrementality.** Contrasts accumulate. `config.yaml` declares 10 over 6 systems; adding a system
  `C` with `{C vs A}`, `{C vs B}` must compute **only what is net new**, reusing earlier responses
  *and* earlier latencies for A and B.

### 1.1 Worked example

```yaml
    bm25_rerank_w25:              # C: same reranker, quarter of the window
      retriever: bm25
      reranker: co-rr
      rerank_window_size: 25
```
```yaml
    - { a: bm25_rerank_w25, b: bm25_rerank, family: true }   # is the full window worth its cost?
    - { a: bm25_rerank_w25, b: bm25,        family: true }
```

| Lane | A, B (`bm25`, `bm25_rerank`, …) | C (`bm25_rerank_w25`) |
|---|---|---|
| Retrieval lists | cache hit (`search_key` unchanged) | cache hit — same leaf, same depth |
| Rerank scores | cache hit | **cache hit** — keys are per `(query, doc-text)`, and C's 25 docs are a subset of the 100 already scored |
| Metrics | recomputed (pure, local, milliseconds) | computed |
| Statistics | recomputed for all contrasts (seeded, deterministic → identical output) | computed |
| **Latency** | **must be reused** | **must be measured** — C makes a *different call*: 25 docs, not 100 |

The quality side of this example is already free. **The latency side is the entire job.**

---

## 2. What `--profile` gives you today — traced against this repo

Not a generic audit: this is what happens if you run `eval:run -- --profile` on the current tree.

### 2.1 Current state of this working copy

`.cache/inference.sqlite` is 24.7 MB with mtime **2026-07-08 14:28**. The most recent run
(`results/*_20260914T150421Z*`, all six systems, `cache.enabled: true`) wrote **nothing** to it.
The cache is fully warm; every lookup hits.

### 2.2 What a profiled run would emit right now

`TimingSearcher` / `TimingReranker` wrap the leaves **outside** the caching Decorators
(`runner._build_search_context` wraps what `config.make_searchers` already returned), so:

| Column | Value you'd see | What it actually measured |
|---|---|---|
| `retrieval_total_ms`, `retrieval_per_query_ms` | ~0.01–0.1 ms/query | sqlite reads — ES is never contacted |
| `rerank_p50_ms` / `p95_ms` | a few ms | the `mget` inside `ESReranker.rerank` — the only real network call left; the reranker itself is a sqlite lookup |
| `embed_*` / `rerank_*` counters | **all zero** | correct, and correctly labelled *marginal*: this run calls no provider at all |
| `rerank_n_queries` | 480 for the three rerank systems | correct |

A complete, plausible-looking table in which **every latency is wrong by one to three orders of
magnitude, and nothing in the file says so.** The only conclusion available is structural — which
systems invoke a reranker — which `config.yaml` already states.

### 2.3 A cold run is better, and still cannot carry the claim

Two defects survive clearing the cache:

- **First-touch warming distorts *across* systems inside one run.** Every pipeline retrieves at depth
  100 (`fuser.window == rerank_window_size == top_k`), so all leaf cache keys are identical. The
  baseline `bm25` pays for the bm25 leaf; `semantic_co` pays for embedding + knn; `hybrid_co_k60`
  gets both leaves from cache and reports **~0 ms retrieval** despite doing two retrievals. At the
  rerank end it inverts the ranking outright: by the time `hybrid_co_rerank` runs, most of its
  `(query, doc)` pairs were scored by `bm25_rerank` and `semantic_co_rerank`, so **the most expensive
  system reports the cheapest rerank**.
- **The limiter dominates the number.** At the shipped `requests_per_minute: 90`,
  `RateLimiter.acquire()` sleeps inside the timed span, spacing calls 667 ms apart. All three rerank
  systems report p50 ≈ 667 ms: our API budget, not Cohere's model.

Cost of that cold run: ~1,440 rerank calls (3 systems × 480 queries) at 667 ms spacing ≈ 20+ minutes,
re-paying for rerank scores and query embeddings. Its **counters** would be real money figures —
subject to the same first-touch caveat (each system's delta is marginal given what ran before it, not
its standalone cost).

### 2.4 What survives

The skeleton, and it is worth keeping: per-pipeline delta snapshots over shared components
(`runner._Profiler`), the Decorator seam, the non-frozen side file, and the API counters as the
**money** figure. What has to change is *what* is timed, *how*, *on what sample*, and *where the
result is kept*.

---

## 3. Requirements, derived from §1 and §2

- **R1 Per-contrast trade-off row** — Δquality (existing) beside Δlatency and cost-per-point.
- **R2 Component attribution** — each retrieval leaf; the vector leaf split into embedding / lookup;
  fusion; rerank split into `mget` / provider; end-to-end total.
- **R3 Per-query, not throughput** — a batch total ÷ query count divides away the per-request
  overhead a real query pays (§2.2).
- **R4 Per-system isolation** — every system's latency measured as if it ran alone, so no system's
  number depends on what ran before it (§2.3).
- **R5 Limiter- and cache-free spans** — the measured span excludes `RateLimiter.acquire()`, retry
  backoff, and any sqlite short-circuit.
- **R6 Reuse across runs** — adding C re-measures only C (§1.1).
- **R7 Staleness and environment visible** — a reused millisecond carries its age and the environment
  it came from; a contrast joining mismatched environments says so.
- **R8 The science is untouched** — no change to the six metrics, the frozen schemas, or §9.1
  byte-identity.

---

## 4. Decision 0 — latency stays out of the frozen artifacts

Considered and rejected: `latency_ms` in `metrics_*.csv`, latency rows in `comparison_*.csv`.

Quality is *derived* from qrels — a pure function of config + seed, which is why §9.1 can demand
byte-identical output and `test_reproducibility.py` can assert it. Latency is *measured*: it differs
every run, every host, with provider load. One file cannot carry both reproducibility classes without
either weakening the guarantee or holding a column that is empty most of the time.

Cost: one join on `variant`, trivial because systems are named in config. Benefit: the frozen lane
stays frozen, and the latency lane is free to have a different execution shape and a different sample
(§6) — which is what makes R3, R4 and R6 affordable. **This is the load-bearing decision.**

---

## 5. Decision 1 — the unit of reuse: a per-system ledger, not a per-key sidecar

The obvious reading of "reuse the latencies" is a millisecond stored next to every cached value — a
`timings(key, ms)` sidecar in `.cache/inference.sqlite`, hit and missed in lockstep with the value
cache. §1.1 shows why it fails.

**Amortized per-key latencies do not compose.** A 100-doc rerank call takes ~150 ms; spread over 100
`(query, doc)` keys that is 1.5 ms/pair. System C sends **25** docs — its real call costs perhaps
60 ms, not 25 × 1.5 = 37.5 ms, because request overhead is fixed, not per-doc. Retrieval is worse: a
per-key share of a batched `_msearch` is not what a single query pays (R3). A per-key latency is valid
only for the exact call shape that produced it, and recombining shapes is precisely what R6 asks for.

| | Option | Pros | Cons |
|---|---|---|---|
| **D1-A** | Per-key sidecar in the value cache | reuse follows cache reuse exactly; no new lookup logic | **does not compose across call shapes**; makes the pure-function cache host-sensitive; needs per-row staleness + environment machinery |
| **D1-B** | **Per-system ledger** keyed by a structural digest | stores the latency of the call the system actually makes; the unit of reuse is the unit the user adds/removes (R6); value cache stays pure | a second store with its own invalidation rules; a changed system is re-measured wholesale (correct, not free) |
| **D1-C** | No reuse — measure every system every pass | one environment, no staleness | re-measures and re-pays for A and B whenever C is added — violates R6 |

**D1-B.** `.cache/latency.sqlite` (gitignored, same lifetime as the value cache), one row per measured
system:

```
digest (PK), system_id, sample_id, n_sample, stages_json,
total_p50_ms, total_p90_ms, env_json, measured_at
```

`digest` = SHA-256 over everything that can move that system's latency: the resolved pipeline shape
(retrievers, fuser type + `rank_constant` + `window`, reranker, `rerank_window_size`, `top_k`), the
resolved settings of every service it names (provider, `model_id`, endpoint, `num_candidates`,
`msearch_chunk_size`), the **index fingerprint** (`uuid:doc_count`, as `cache.search_key` already
uses), and the `sample_id`. Same discipline as `search_key` / `qrels_digest`: nothing that moves the
number is left out of the key.

Falls out for free: changing the reranker model, the window, or reindexing with different BM25
parameters invalidates exactly the affected rows; adding an unrelated pipeline invalidates none.

---

## 6. Decision 2 — how a latency row is measured

A measured row must satisfy R3–R5. Four properties, one flag:

1. **Serial** (`msearch_chunk_size = 1`, one query at a time) — a real per-query round trip (R3).
2. **Isolated per system** — each system re-issues its own retrieval, embedding and rerank for the
   sample, so no number depends on what ran before it (R4).
3. **Cache-free** — the timed pass builds its components with `cache=None`. The existing
   `_build_search_context(cfg, cache=None, profile=True)` already does exactly this, so the latency
   pass reuses the normal builder and `_score_pipelines`: **no second execution path** (R5, DRY).
   Because the cache is a pure-function cache, running without it cannot change a value.
4. **Limiter-excluded** — the provider span moves inside `inference._post_json`, around the `urlopen`
   call only, excluding `rate_limiter.acquire()` and retry backoff. `requests_per_minute` is a
   property of our API budget, not of the system under test (§2.3).

**On a fixed sample.** Serial × 480 queries × 6 systems is too slow to re-run casually, and the
limiter makes it worse — but latency does not need the full query set. A p50/p90 is stable over a few
dozen queries, while quality needs every query for its statistics.

- `N = 50` queries (default), drawn deterministically from the frozen query set with `stats.seed`, and
  **identical for every system**, so numbers are paired and differences cannot come from a different
  query mix. `sample_id` (N + seed + dataset version) is part of the digest — changing it invalidates
  every row rather than silently mixing samples.
- Cost per measured system: ~50 ES round trips (free) + ~50 embed calls + ~50 rerank calls — well
  under a minute, cents. Cheap enough that a *new* system is never the reason not to run.
- `--latency-sample all` stays available for a final publishable number.

The sample pass's ranked results are discarded: it is a measurement pass, not a scoring pass. Quality
still comes from the full, cache-accelerated run.

---

## 7. Decision 3 — keeping reused numbers honest (R7)

Reuse means a contrast can join a row measured today with one measured three weeks ago on another
machine. Acceptable only if visible:

- **Environment digest** per row (host, OS, harness version, ES URL + server version, the
  serial/limiter-excluded flags). A contrast whose sides disagree is emitted with `comparable=false`
  and a reason — never as a bare millisecond delta. Same pattern as the structural `recall@k`
  exclusions in `runner._structural_exclusions`.
- **Anchor drift check.** Every latency pass re-measures the **baseline** system (`bm25`: ES only,
  free) regardless of ledger state, and compares it to the stored anchor. Drift beyond a named
  threshold (proposed 25%) means the environment moved: reused rows are flagged `drifted=true` and the
  run logs what to do. Environment validation for the price of 50 ES queries.
- **`measured_at` travels with every number** into the artifacts, so nobody has to wonder how old a
  millisecond is.
- **`--refresh-latency {missing|stale|all}`** (default `missing`).

---

## 8. Decision 4 — the component split (R2)

Two new seams; everything else is arithmetic over spans already taken.

- **`TimingEmbedder(Embedder)`** — mirrors the two existing Decorators (~20 lines), applied where
  `make_embedders` already hands the runner its map: query-embedding time.
- **The `urlopen` span** (§6.4): provider service time for embed and rerank.
- Derived: `vector_lookup = dense_total − embed`; `rerank_fetch (mget) = rerank_total − rerank_score`;
  `fusion_and_overhead = pipeline_total − Σ leaves − rerank_total`.
- **End-to-end total**: wrap the composed `SearchPipeline` in the existing `TimingSearcher` (one line
  in `_score_pipelines`) — in a serial pass, a true per-query total.

Fusion gets no Decorator: it is client-side, never cached, sub-millisecond, and a `TimingFuser` would
have to be threaded through `config.build_pipeline`, which constructs `RRFFuser` internally. Derived
cells clamp at 0 with a named tolerance (`ZERO_ABS_TOL`). Stage keys are **service names** (`bm25`,
`semantic_co`, …) plus `kind` — never hardcoded labels — so the table stays dataset- and
backend-agnostic (methodology.md §1.4 Generality).

---

## 9. Decision 5 — the artifacts

Two non-frozen files under `--profile`, plus the manifest block.

**`cost_latency_{ts}.csv`** — per system × stage, long format, with provenance:

```
system, stage, kind, p50_ms, p90_ms, mean_ms, n_sample, source, measured_at, drifted
```

Stages: `retrieval:<leaf>`, `embed:<leaf>`, `lookup:<leaf>`, `fusion`, `rerank:fetch`,
`rerank:score`, `total`. `source` ∈ `measured` | `reused`. The API counters stay where they are —
they are the **money** figure and, unlike latency, are exact and cheap on every run.

**`tradeoff_{ts}.csv`** — the §1 sentence, one row per contrast × metric:

```
system_a, system_b, metric, delta, delta_pct, significant,
latency_a_p50_ms, latency_b_p50_ms, latency_delta_ms, latency_delta_pct,
ms_per_point, comparable, note
```

`ms_per_point = latency_delta_ms / delta`, **emitted only when `significant` is true and `delta` is
positive**; otherwise empty with the reason in `note`. Dividing a latency delta by a quality delta
indistinguishable from zero manufactures a cost-per-point of any size you like — that guard is why
this is code and not a spreadsheet formula. `comparable=false` (environment mismatch or drift)
suppresses `ms_per_point` too.

**No statistics on the latency delta.** Quality deltas need a permutation test because they are small
relative to per-query variance; latency deltas are systematic and large — a rerank pass adds a network
round trip to every query. p50/p90 and the delta of p50s are enough. The serial pass does produce
per-query latency vectors and `Comparator.compare` already consumes that shape, so a paired CI is a
~5-line addition if it is ever wanted. It does not need to exist first.

### 9.1 Illustrative output (numbers invented)

```
system                ndcg@10   Δ vs bm25 (95% CI)       total p50   Δ ms   ms/+0.01   source
bm25                   0.412    —                           18 ms      —       —       measured (anchor)
semantic_co            0.437    +0.025 [+0.011, +0.038]     41 ms    +23       9       reused (3d)
hybrid_co_k60          0.451    +0.039 [+0.024, +0.053]     48 ms    +30       8       reused (3d)
bm25_rerank            0.468    +0.056 [+0.040, +0.072]    186 ms   +168      30       reused (3d)
bm25_rerank_w25   (C)  0.461    +0.049 [+0.033, +0.065]     79 ms    +61      12       measured
```

The §1.1 conclusion reads off the last two rows: **C buys 87% of the full window's quality gain for
36% of its latency cost.** Only C was measured.

---

## 10. Decision summary

Decision 0 (latency outside the frozen artifacts) + D1-B (per-system ledger) + D2 (serial, isolated,
cache-free, limiter-excluded, on a fixed 50-query sample) + D3 (environment digest, anchor drift
check, `measured_at`, `--refresh-latency`) + D4 (one new Decorator, one `urlopen` span, the rest
derived) + D5 (`cost_latency_*.csv` widened, `tradeoff_*.csv` added, no latency statistics).

Net effect on §1.1: adding C + two contrasts reads A and B from the value cache and the latency
ledger, measures C on the 50-query sample, recomputes metrics and statistics (deterministic, local),
and writes a trade-off row per new contrast. **Nothing already computed is paid for twice.**

---

## 11. Consequences

**Positive**

- The benchmark states both halves of its own conclusion, per contrast, and the component split says
  *where* the cost went — so "not worth it" arrives with a lead on what to change.
- Adding a system is cheap, which is what makes iterating on configs realistic.
- Frozen artifacts, schema lint and reproducibility test are untouched; a profiled run's relevance
  output is byte-identical to a normal run's — that identity is the test.
- The value cache stays a pure-function memo table: no impurity, no host sensitivity.
- The latency pass reuses `_build_search_context(cache=None)` + `_score_pipelines` — no second
  execution path.

**Negative / accepted**

- A second persistent store with its own invalidation rules. **The digest must stay honest**: anything
  that moves latency and is not in it becomes a silently stale number. This is the design's main
  correctness risk and where review effort belongs.
- Reused numbers are old by construction. Environment digest, anchor check and `measured_at` make
  that visible; they do not make it false.
- Latency is a p50/p90 over 50 queries — an estimate, fine for comparison, wrong for an SLA.
- Numbers are **client-side** latency through this harness (Python + HTTP client + network), not
  server-side `took`. Right for "what a query costs through this harness", wrong for production
  capacity planning.
- `--profile` now changes the execution shape (serial, sampled, cache-free) rather than merely
  observing. The manifest records the shape.
- `tradeoff_*.csv` is derived data — a fourth artifact to keep consistent with its two sources.

---

## 12. Out of scope (deliberate)

- Latency in `metrics_*.csv` / `comparison_*.csv` (Decision 0).
- A per-key timing sidecar in the value cache (D1-A — rejected, reasons in §5).
- Significance testing on latency deltas (§9).
- **Money-per-query conversion.** The counters already carry cost exactly; turning them into dollars
  needs a price table that changes under us. That belongs in the report, not the harness.
- Server-side ES `took`, throughput, concurrency, load models.
- A scalar "efficiency score" or a latency gate. The two numbers stay side by side; collapsing them
  hides the decision they exist to inform.
- Timing the index-build path (`eval:index`).

---

## 13. Validation

- **Identity test:** a profiled run and a normal run of the same config produce byte-identical
  `metrics_*.csv` / `comparison_*.csv` (R8).
- **Incrementality test:** run a config → add a pipeline + contrasts → re-run; assert exactly one
  ledger row is written and every other system reports `source=reused` (in-memory fakes, no network).
- **Digest test:** changing `rerank_window_size`, the reranker `model_id`, or the index fingerprint
  invalidates that system's row; adding an unrelated pipeline invalidates none.
- **Isolation test:** two systems sharing a leaf both report a non-zero retrieval latency (the §2.3
  first-touch defect cannot recur).
- Unit: `_post_json`'s span excludes limiter sleep — a fake limiter sleeping 500 ms must not move the
  recorded ms.
- Unit: `_Profiler` arithmetic — derived cells non-negative, components sum to the total within
  tolerance.
- Unit: `ms_per_point` empty when the quality delta is non-significant, ≤ 0, or `comparable=false`.
- `test_schema_lint.py` / `test_reproducibility.py`: unchanged, still passing.

---

## 14. Doc edits when accepted

- `methodology.md` — efficiency section: the latency estimand (per-query, end-to-end, serial, sampled,
  limiter-excluded, client-side), the sampling rationale (quality needs every query, latency needs
  dozens), why Δlatency carries no significance test, and the rule that Δquality and Δcost are
  reported side by side and never collapsed into one score.
- `architecture.md` §5.5 (the ledger as a separate store, and why it is not in the value cache), §5.6
  (latency pass, stage table, ledger reuse, anchor drift check — replacing the current
  "profile a cold-cache run" guidance, which §2 shows is insufficient), §9 (the two non-frozen
  artifacts), §9.1 (unchanged, plus a sentence stating the latency lane is outside the frozen set by
  design).
- `README.md` — running a latency pass, reading a trade-off row, `--refresh-latency`.
- `CLAUDE.md` — no change (frozen schemas untouched).

---

## 15. Open questions

1. **Ledger location** — `.cache/latency.sqlite` (dies with `rm -rf .cache`, which also clears the
   value cache) or `results/latency_ledger.sqlite` (survives, but then only the index fingerprint
   invalidates it)? Proposed: `.cache/`, since both stores are invalidated by the same events.
2. **Sample size / composition** — N=50 uniform? Rerank latency scales with the candidate window
   rather than the query, so stratifying by query length or `|R|` may not be worth it. Proposed:
   uniform N=50, revisit if p50/p90 prove unstable across passes.
3. **Anchor drift threshold** — 25%, and flag rather than block? Proposed: flag, never block.
4. **Hybrid fairness** — `HybridSearch` runs its leaves sequentially, so hybrid latency is
   `bm25 + dense`, while a production system would issue them concurrently. Report as measured
   (honest for this harness) or alongside the concurrent lower bound `max(bm25, dense)`? Proposed:
   both — it materially changes the hybrid verdict.
5. Should `examples/runs/` carry a latency pass so the curated reference run shows a trade-off table?
   That pins those numbers to one host.
