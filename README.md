# multipass-structural-memory-eval

**A diagnostic framework for memory systems** — RAG, knowledge graphs,
personal knowledge bases, conversational memory — that tests what the
system knows about its own structure, not just whether it can retrieve
memories.

## Contents

[What this is](#what-this-is) · [Status](#status) ·
[In production](#in-production) · [Install](#install) ·
[Corpora](#corpora) · [Next steps](#next-steps) · [Adapters](#adapters)

## What this is

See the [nine-category menu](docs/ideas.md#who-should-run-which-categories)
for what each test measures and which to run for your setup.

Standard memory benchmarks (LongMemEval, LoCoMo, MINE, GraphRAG-Bench,
BEAM) ask "can you find a memory?" That's necessary but not
sufficient. A filing cabinet can find a memory. The question is what
the **structure** of a memory system gives you beyond retrieval — and
whether your specific build, under your specific harness, with your
specific model, actually uses it.

SME defines a nine-category test menu. Categories 1–8 measure graph
structure and offline retrieval. Category 9 (The Handshake) measures
harness integration — whether the model actually reaches the memory
when it runs in production. Cats 1–8 are where every published
benchmark stops; Cat 9 is the gap every deployment engineer runs into.

Each category has a `Cat N` identifier (for code) and a descriptive
"palace-nod" name (The Lookup, The Stairway, The Blueprint, The
Handshake, and so on) so readable output doesn't require a lookup
table.

## Status

**Beta-level instrumentation, actively evolving (v0.2.0).** Ten adapters
(`flat`, `mempalace`, `mempalace-daemon`, `familiar`, `rlm`, `longhand`,
`ladybugdb`, `full-context`, `karpathy-compiled`, plus the `SMEAdapter`
ABC template), nine CLI commands (`retrieve`, `analyze`, `cat8`, `cat2c`,
`cat4`, `cat5`, `check`, `cat9`, `compile-wiki`), two evaluation corpora
([`jp-realm-v0.1`](sme/corpora/jp_realm_v0_1/) and
[`good-dog-corpus`](sme/corpora/good-dog-corpus/)), a
[LongMemEval cross-validation harness](docs/cross_validation_2026.md),
Karpathy-baseline conditions D1/D2 (full-corpus-in-context and
LLM-compiled wiki), B-Cubed scoring for alias resolution (Cat 4a), and a
specification for the remaining categories. Diagnostic posture, not
benchmark — the defensible findings are before/after deltas under
identical conditions and within-system A/B/C/D ablations. See the
[spec](docs/sme_spec_v8.md) and the [onboarding guide](docs/ideas.md)
for the full honest-limitations discussion.

## In production

**Built with it, maintained by it.** SME started in the [MemPalace
issue thread](https://github.com/MemPalace/mempalace/issues/101) that
proposed it (hence *Multipass* — make multiple passes over a
memory system and compare), and it's the instrument the author **built
a live LadybugDB knowledge graph with**. That graph is a working
testbed for a **mix of ingestion methodologies** on unstructured data —
different extractors and enrichment passes, run as bake-offs to see
which leaves the structure healthier. SME is the measurement layer for
that experiment: not a post-hoc audit of a finished graph, but the
readout that shows, run after run, what each methodology costs
structurally and what still needs doing.

It runs **nightly via a systemd timer**, reading a snapshot copy so it
never fights the graph's writers. The before/after delta across dated
readings is the product, and the trend is the point:

| Reading | Entities | In largest component | Isolates |
|---|---|---|---|
| 2026-05-11 | 161,312 | 4.9% | 94.8% |
| 2026-05-16 | 176,854 | 5.6% | 94.2% |
| 2026-05-24 | 188,535 | 7.0% | 92.7% |
| 2026-05-28 | 206,330 | 11.6% | 87.4% |

Connectivity more than doubled and the isolate fraction fell ~7 points
**while the graph grew by more than a quarter** — structure improving
faster than the graph accretes, as the ingestion methodology gets tuned against
SME's readings. The absolute levels are still high: a graph mixing
extraction methods carries orphans until the methodology settles.
That's the honest state, and the trend is the signal.

Its job has shifted from construction toward upkeep — three roles,
every night:

- **Hold the pattern** — confirm the ontology and edge discipline
  haven't quietly regressed as new content and new extractors land.
- **Find knowledge gaps to fill** — Cat 5 surfaces candidate "missing
  rooms": pairs of populated regions that share a rare entity type but
  have no edge between them — a connection the graph *should* have and
  doesn't.
- **Prevent drift** — a metric moving the wrong way is an early warning,
  long before retrieval quality visibly degrades.

(One signal still being worked: ~50% canonical ID collisions —
duplicate IDs from un-normalized name hashing — newly instrumented this
week, so no trend line yet; the next methodology iteration targets it.)

These are structural signals that pure retrieval metrics (Recall@K)
can't see — and the kind a graph owner can act on.

## Install

```bash
pip install -e .
# Optional extras:
pip install -e ".[topology]"   # Ripser + python-louvain (for gap detection)
pip install -e ".[ladybugdb]"  # LadybugDB adapter
pip install -e ".[dev]"        # pytest, ruff
```

Installs as the Python package `sme-eval` with CLI entrypoint
`sme-eval`. The GitHub repo is `multipass-structural-memory-eval`;
the acronym **SME** (Structural Memory Evaluation) is used throughout
the documentation and code.

**Quick start:** run your first diagnostic in 5 minutes with the
[onboarding guide](docs/ideas.md#quickstart-your-first-diagnostic-run).
Need the spec? Start at [docs/sme_spec_v8.md](docs/sme_spec_v8.md).

**Machine-readable output.** Every `sme-eval` verb takes `--json`:

- `--json PATH` writes the verb's full report to `PATH` and prints the human report on stdout, as before.
- `--json` with no PATH, or `--json -`, prints that same report as the only thing on stdout (one JSON document), and
  the human report goes to stderr: `sme-eval cat3 --adapter flat ... --json | jq .`
- `compile-wiki` prints text only, so its `--json` (no PATH) prints one envelope:
  `{"command", "ok", "exit_code", "output": [lines]}`. So does a verb that stops before writing its report (an error,
  a refusal), so in this mode stdout holds exactly one JSON document.
- These guarantees start once the arguments parse: a usage error (an unknown option, a value outside its choices) is
  argparse's own message on stderr and exit 2, with nothing on stdout.
- The exit code is the verb's own in every mode (for example `cat9`: 0 healthy, 1 a failed probe, 2 an empty
  manifest). With `--json` and no PATH, an exception in the verb is an envelope with `"error"` and exit 1 (130 for
  Ctrl-C), its traceback on stderr; with `--json PATH` or no `--json`, an exception is Python's own traceback and
  exit 1, as before.
- If the verb finishes and its report then cannot be read back, the envelope has `"error"` and the exit code stays the
  verb's own, so `"ok": false` can come with `"exit_code": 0`: read the envelope's `ok`, not the exit code alone.

## Corpora

SME ships two evaluation corpora and supports loading a third
(LongMemEval) for cross-validation:

- **[`jp-realm-v0.1`](sme/corpora/jp_realm_v0_1/)** — 30 questions
  against a personal knowledge palace (tech-domain, biographical).
  The original development corpus. Baseline readings for `familiar`,
  `mempalace-daemon`, and `rlm` adapters live in [`baselines/`](baselines/).

- **[`good-dog-corpus`](sme/corpora/good-dog-corpus/)** — 24 notes
  across 6 domains (veterinary research, municipal policy, breed
  standards, nutrition safety, behavioral research, community
  journalism). Non-technical, real-world, ontology-first. Designed to
  stress-test alias resolution, contradiction detection, and temporal
  supersession. Ships with a full [ontology design
  narrative](sme/corpora/good-dog-corpus/ONTOLOGY.md) explaining every
  schema decision. See the
  [good-dog-corpus README](sme/corpora/good-dog-corpus/README.md).

- **[LongMemEval](sme/corpora/longmemeval/)** — loader for the 500-
  question LongMemEval-cleaned dataset (Wu et al., ICLR 2025) with a
  primary-source-verified category mapping to SME. Used for
  [cross-validation](docs/cross_validation_2026.md) of SME's scoring
  against the field's most-cited benchmark.

The multi-corpus methodology is load-bearing: a single corpus shape
gives misleading conclusions because brittle default behaviours hide
on any single retrieval profile. See the [onboarding
guide](docs/ideas.md#why-you-need-multiple-corpus-shapes) for the
full argument.

## Next steps

- **[`docs/ideas.md`](docs/ideas.md) — onboarding guide.** Start here
  if you want to run SME against your own memory system. Covers the
  nine-category menu, how to write an adapter for your backend, how
  to write a corpus from your own content, how to run the implemented
  categories, and how to read what comes out the other end. This is
  also where the methodology framing lives — why A/B/C isolation
  matters, why multi-corpus testing is load-bearing, and why "the
  delta is the product, the levels are decoration."

- **[`docs/sme_spec_v8.md`](docs/sme_spec_v8.md) — full specification.**
  Precise category-by-category definitions, metric formulas, adapter
  interface contract, topology layer details, and the Cat 9 (The
  Handshake) harness-integration spec. Reference material — read the
  onboarding guide first if you want to get a test run going.

- **[`docs/cross_validation_2026.md`](docs/cross_validation_2026.md) —
  current work.** Cross-validation of SME categories against
  LongMemEval / MemoryBench, Karpathy-condition D baselines (full-
  corpus-in-context), and first readings from the live benchmark
  harness. Active development; this is where near-term SME findings
  land.

- **[`docs/research/cat9-cohort-comparison.md`](docs/research/cat9-cohort-comparison.md) — Cat 9 local cohort:** four local memory systems, one corpus, one local model; method first.

- **[`docs/industry_standards_integration.md`](docs/industry_standards_integration.md)
  — integration audit.** Survey of where SME rolls its own vs. where
  battle-tested standards exist (SHACL, PROV-O, OpenLineage, B-Cubed,
  Ripser). Constitutional principle: SME stays lightweight and locally
  runnable — no server hosting required.

- **[`docs/ingestigation.md`](docs/ingestigation.md) — Cat 4 deep
  dive.** Renames and re-scopes Category 4 with a primary-source-verified
  survey of existing tools (SHACL, W3C PROV-O, ProVe, Splink,
  OpenLineage, Great Expectations) and proposed sub-test additions.

## Adapters

SME ships adapters for several memory systems. Each adapter teaches
the framework to speak the wire protocol of a specific system so the
same eval questions can run across multiple backends. Adapters live in
`sme/adapters/` and implement the `SMEAdapter` ABC.

### `mempalace-daemon` — by [jphein](https://github.com/jphein)

`sme/adapters/mempalace_daemon.py` talks to a running
[`palace-daemon`](https://github.com/techempower-org/palace-daemon) over HTTP —
by [`jphein`](https://github.com/jphein). No filesystem access, no
ChromaDB import, no shared-process constraint with the daemon. Use
this adapter when MemPalace is fronted by the daemon (the daemon is
the single writer to the palace) — the existing `mempalace` adapter
is still correct for single-process upstream installs without the
daemon.

**Wired endpoints:**

- `query()` → `GET /search?q=…&kind=…&limit=…` with `X-API-Key`. Default
  `kind="content"` excludes Stop-hook auto-save checkpoints; pass
  `--kind all` to disable. Daemon-side `warnings` (e.g. broken HNSW
  index) are surfaced into `QueryResult.error` as `WARN: …` so Cat 9
  scoring can distinguish flagged retrieval from clean retrieval.
- `get_graph_snapshot()` → tries `GET /graph` first (palace-daemon
  ≥1.6.0); on 404, falls back to walking `mempalace_list_wings`,
  `mempalace_list_rooms` per wing, and `mempalace_list_tunnels` via
  `POST /mcp`. The MCP fallback is slower (~30s on a 151K-drawer
  palace) but works against any palace-daemon version.

**Auth resolution:** explicit `--api-url` / `--api-key` flags →
`~/.config/palace-daemon/env` (`PALACE_DAEMON_URL`, `PALACE_API_KEY`)
→ process environment.

**Invocation:**

```bash
# With explicit daemon URL
sme-eval retrieve --adapter mempalace-daemon \
    --api-url http://your-daemon:8085 \
    --questions corpus.yaml \
    --kind content \
    --json out.json

# Or, if ~/.config/palace-daemon/env is populated, no flags needed
sme-eval retrieve --adapter mempalace-daemon --questions corpus.yaml
```

The same `--api-url` / `--api-key` / `--kind` flags work on the
`cat4`, `cat5`, and `check` subcommands.

**Why this matters:** the engram-2 critique ("0.984 R@5 but 17% E2E
QA accuracy") is about the integration-under-production-model slice
that Cat 9 measures. Running SME's `retrieve` through the daemon
surfaces exactly the kind of gap that critique describes — the
adapter's WARN-soft-error treatment means the framework records
"retrieval ran but the daemon flagged it as degraded" as a first-
class signal, not as a hard failure that hides the issue.

#### Why the existing adapter still has a use

For users running upstream MemPalace without palace-daemon (the
default install pattern), the existing `mempalace` adapter is
correct — single process, no daemon, direct ChromaDB access is
fine. The daemon adapter is *additive*, for users who've adopted
palace-daemon's single-writer architecture.

### familiar — by [jphein](https://github.com/jphein)

[`familiar.realm.watch`](https://github.com/techempower-org/familiar.realm.watch)
is a retrieval pipeline that wraps palace-daemon with reranking,
temporal decay, extractive compression, and grounding directives.
[`jphein`](https://github.com/jphein) built it; `sme/adapters/familiar.py`
lets SME measure its full end-to-end contribution on top of the raw
daemon. The sibling `mempalace-daemon` adapter measures palace alone —
running both on the same corpus shows what the pipeline layer adds.

**Wired endpoints:**

- `query()` → `POST /api/familiar/eval` with body
  `{query, limit, kind, mock}`. Familiar's eval endpoint already
  returns SME-shape `{answer, context_string, retrieved_entities,
  retrieved_edges, error, warnings, available_in_scope}` natively
  (it was designed against the SME contract), so the adapter is
  mostly deserialization with the same WARN: error-prefix
  translation as `mempalace-daemon`.
- `get_graph_snapshot()` → `GET /api/familiar/graph`. Familiar
  proxies palace-daemon's `/graph` with a 5-minute server-side cache;
  payload mapping reuses `sme/adapters/_graph_mapping.py` shared with
  `mempalace-daemon`.
- `get_harness_manifest()` → forward-compat for Cat 9. Returns
  `[ToolCall, MCPResource]` once `sme.harness` ships; `[]` until then.

**Determinism:** `--mock` (default) skips LLM inference so Cat 1
substring scoring is reproducible across runs. Use `--no-mock` to
include the model output in the per-question record (intended for
future Cat 9 work).

**Invocation:**

```bash
# Default: --mock for Cat 1 determinism
sme-eval retrieve --adapter familiar     --api-url https://your-familiar-host     --questions corpus.yaml     --json familiar.json

# Compare against the same palace via the daemon adapter
sme-eval retrieve --adapter mempalace-daemon     --api-url http://your-daemon:8085     --questions corpus.yaml     --json daemon.json

# The score delta = what familiar's v0.2 pipeline is worth
```

The `--api-url`, `--mock`/`--no-mock`, and `--familiar-timeout` flags
work on `cat4`, `cat5`, `check`, and `retrieve` subcommands.

### `rlm` — by [jphein](https://github.com/jphein)

`sme/adapters/rlm_adapter.py` treats [RLM](https://github.com/jphein/rlm)
(a fork of [alexzhang13/rlm](https://github.com/alexzhang13/rlm)) as
the **read-side orchestrator** rather than a deterministic retrieval
pipeline. The LLM itself decides when to call `mempalace_search`,
with what queries, and how to compose results. `familiar`'s pipeline
is the *baseline* this adapter is benchmarked against, not the thing
it replaces.

**Design:** RLM gets `mempalace_search` registered as a `custom_tools`
callable. The adapter wraps that callable to capture every search
result into a per-query buffer; after `rlm.completion()` returns, the
buffer's contents become `context_string` (in tool-call order) and
`retrieved_entities` (one Entity per drawer). Same scoring contract
as every other adapter.

**Endpoint override:** `RLM_BASE_URL` / `RLM_MODEL` / `RLM_API_KEY`
env vars point the openai backend at any compatible endpoint --
local llama.cpp, hosted Llama 3.3 70B, anything OpenAI-shaped --
without touching the cloud-chat-assistant config-file fallback path.

**First two live readings on `jp-realm-v0.1` (30 questions):**

| Run | Mean recall | Tool-call distribution |
|---|---|---|
| rlm + Qwen 2.5 7B Q5_K_M | 46.67% | 25/30 zero-call, 2/30 used tool |
| rlm + Llama 3.3 70B | 46.67% | 22/30 zero-call, 8/30 used tool |
| familiar v0.3.9 (deterministic) | 78.33% | n/a |

Both RLM runs land at the same aggregate recall despite a 4x
difference in tool-invocation rate -- they ceiling at the
orchestrator's willingness to invoke the tool, not at retrieval
quality. This is the data behind the [9a invocation-rate
issue](https://github.com/M0nkeyFl0wer/multipass-structural-memory-eval/issues/3)
filed upstream. See the [onboarding
guide](docs/ideas.md#rlmadapter--research-scaffold-2026-04-26) for
the full discussion and the per-question deltas.

**Invocation:**

```bash
RLM_BASE_URL=https://your-endpoint RLM_MODEL=llama-3.3-70b RLM_API_KEY=... \
    PALACE_DAEMON_URL=http://your-daemon:8085 PALACE_API_KEY=... \
    sme-eval retrieve --adapter rlm \
    --questions sme/corpora/jp_realm_v0_1/questions.yaml \
    --json baselines/rlm_$(date +%Y%m%d).json
```

### `longhand` — verbatim-first cohort

`sme/adapters/longhand.py` measures
[Longhand](https://github.com/Wynelson94/longhand) (by Nate Nelson), a
persistent local memory server for Claude Code. Longhand reads the raw
session JSONL that Claude Code already writes
(`~/.claude/projects/<project>/<session-id>.jsonl`) and indexes it
locally into SQLite (verbatim source of truth) plus ChromaDB (vector
search) under `~/.longhand/` — no network, no API calls. Like MemPalace
it stores exact words rather than letting a model decide what matters,
which puts it in the same verbatim-first cohort.

**Daemon-strict by design.** The adapter shells out to the `longhand`
CLI (`longhand search --json`) rather than opening Longhand's ChromaDB
or SQLite directly — the same single-writer discipline as
`mempalace-daemon`'s HTTP-only access. A second process holding handles
to a store Longhand assumes it owns is exactly the failure mode the
daemon adapters exist to avoid.

**Shape:**

- `query()` → `longhand search <q> --json --limit N` (optional
  `--project`). Tolerates either a bare-list or `{results: [...]}` JSON
  shape; CLI/timeout/parse failures come back as a `QueryResult.error`
  (`CLI_ERROR` / `TIMEOUT` / `BAD_JSON` / `NO_RESULTS`) so Cat 9 scoring
  can tell a failed call-through from an empty store.
- `get_graph_snapshot()` → `([], [])`. Longhand is a verbatim session
  archive, not a knowledge graph, so structural categories (Cat 4/5/8)
  are not meaningful against it; the retrieval categories
  (Cat 1/2c/3/6) and Cat 9 are.
- `ingest_corpus()` → not implemented. Longhand ingests Claude Code
  sessions through its own hooks, not arbitrary seeded corpora — this is
  a diagnostic-only (Mode B) adapter, like `mempalace-daemon`.
- `get_harness_manifest()` → declares Longhand's MCP `search` tool as a
  Cat 9 surface; the probe exercises the same SQLite+Chroma read path
  the MCP tool uses.

**Invocation:**

```bash
# Resolves `longhand` on PATH by default
sme-eval retrieve --adapter longhand \
    --questions corpus.yaml \
    --json longhand.json
```

The adapter resolves the `longhand` binary on `PATH`. To point at a
specific binary or scope to a single project, construct
`LonghandAdapter(bin_path=..., project=...)` directly — the registry
exposes `bin_path`, `home_dir`, `n_results`, `timeout_s`, and `project`
as constructor kwargs.

### `full-context` — Karpathy Condition D1

`sme/conditions/full_context.py` concatenates every `.md` file under a
vault directory and returns that as the query's `context_string`. No
retrieval, no graph, no index. This is the deliberate-floor baseline
answering the question: *at what corpus size does structured retrieval
start outperforming flat context-window retrieval?*

Structural categories (Cat 4/5/8) are not meaningful here — there is
no graph. Retrieval categories (Cat 1/2c/3/6) produce maximum-recall,
maximum-token-cost readings since the entire corpus is in context.

```bash
sme-eval retrieve --adapter full-context \
    --db /path/to/vault/ \
    --questions corpus.yaml \
    --json d1.json
```

### `karpathy-compiled` — Karpathy Condition D2

`sme/conditions/karpathy_compiled.py` reads a pre-compiled wiki
produced by `sme-eval compile-wiki` — an LLM-condensed version of
the raw vault, modelled on [Karpathy's personal LLM-Wiki
setup](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f).
Trades one-time compilation cost for a denser, lower-noise context.
The interesting question D2 answers — and D1 cannot — is whether
LLM-compiled compression improves answer accuracy at the same context
budget.

```bash
# Compile the vault first (one-time, cached by content hash)
sme-eval compile-wiki --vault /path/to/vault/ --output /path/to/compiled/

# Then run retrieval against the compiled wiki
sme-eval retrieve --adapter karpathy-compiled \
    --db /path/to/compiled/ \
    --questions corpus.yaml \
    --json d2.json
```

### `ladybugdb` — embedded graph databases

`sme/adapters/ladybugdb.py` reads any
[LadybugDB](https://github.com/LadybugDB) `.ldb` graph, and it's
**schema-agnostic** by design: point it at a graph and it introspects
the node and relationship tables (`SHOW_TABLES`, `TABLE_INFO`,
`SHOW_CONNECTION`) and builds the projection queries on the fly — no
per-graph configuration, whatever ontology the graph happens to use. It
auto-detects both edge-table styles seen in the wild:

- **Consolidated** — a few rel tables (e.g. `ENTITY_TO_ENTITY`) with an
  `edge_type` property discriminating the semantic type.
- **Per-type** — many rel tables, one per semantic type, where the
  table name *is* the edge type.

Two independent access paths: **file mode** (`--db path/to/graph.ldb`,
read-only, required for `get_graph_snapshot()` and the structural
probes) and **API mode** (`--api-url`, wires `query()` to a running
`/search` endpoint for systems with writer-lock contention on the file).
Because file mode takes a read-only open, point it at a **backup or
snapshot copy** when a live writer (a daemon, an enrich pass) holds the
graph — a direct open will otherwise block on the writer lock.

```bash
# Structural health check on a LadybugDB graph (entity↔entity slice)
sme-eval check --adapter ladybugdb \
    --db /path/to/graph.ldb \
    --edge-tables ENTITY_TO_ENTITY \
    --json reading.json
```

## About the name

![Multi Pass. Mem Palace. A mockup of Leeloo Dallas's MULTI PASS ID card from The Fifth Element, stamped MEM PALACE where the issuing authority would normally appear, with the caption FREE PASS UNLOCK YOUR CREATIVITY ELIMINATES THE NEED TO REMEMBER EVERYTHING YOU'VE EVER TYPED.](docs/assets/issue_101_multipass_header.png)

> *"Multipass!"* — Leeloo, *The Fifth Element*. The name is a nod to
> this projects roots in a MemPalace issue thread https://github.com/MemPalace/mempalace/issues/101 (much respect to https://github.com/milla-jovovich). The name also captures what the framework actually does: **multiple passes**
> over every memory system under test, across multiple corpus shapes
> and multiple retrieval conditions (A / B / C), so brittle default
> behaviours that hide on any single pass become visible when the
> readings are compared side by side.

## License

MIT. See [`LICENSE`](LICENSE).
