# Cat 9 local cohort comparison: four local memory systems, one corpus, one local model

**Date:** 2026-12-16
**Issue:** techempower-org/mempalace#251 (split from #42)
**Scope:** local systems only. Celiums (a hosted, bring-your-own-key API) was left out by the owner's decision: this comparison sends nothing to an outside provider.
**Posture:** diagnostic, not a leaderboard. One corpus, one question set, one small model. Every figure carries its n; differences between systems carry a paired 95% interval.

---

## 1. Method

### 1.1 Question and what is measured

When a model is handed one search tool over a memory system, does the memory system return the evidence a question needs? Each system gets four readings:

| reading | what it measures | model involved |
|---|---|---|
| **direct retrieval recall** (primary) | the question text goes to the system's own `query()` at k=5; substring recall of the question's `expected_sources` over the returned context (cut to 4,000 characters) | no |
| **9b call-through** | each harness surface the adapter declares is probed once (`run_cat9b`) | no |
| **9a invocation rate** and **retrieved recall** | the model gets one `memory_search` tool over the system and answers; did it call the tool, and what is the substring recall over everything its own queries retrieved | yes |
| **reply recall** | substring recall over the model's final answer, read against a **closed-book** control (the same model, the same questions, no tool) | yes |

Direct retrieval recall is the memory system's own result. The 9a columns and reply recall measure a model using the system; with a 3B model they say more about the model than about the memory system (§1.8), and the table shows the tool-call rate beside them so a low number cannot pass as a memory result.

### 1.2 Corpus and questions

- **Corpus:** `sme/corpora/good-dog-corpus/vault`, 62 markdown notes in six topic folders (behavioral research, breed standards, community journalism, municipal policy, nutrition safety, veterinary research), built from public sources.
- **Questions:** `sme/corpora/good-dog-corpus/questions.yaml`, version `good-dog-corpus-v0.2-fixed`, 66 questions with `expected_sources` substrings: cat_1 7, cat_2c 13, cat_3 14, cat_4 6, cat_5 4, cat_6 10, cat_7 7, cat_8 5.
- **Scorer:** SME's substring contract (case-sensitive; recall = matched expected sources ÷ expected sources, averaged over questions). Known to be a limited signal (§1.8).

### 1.3 Systems

Each system ingested the same 62 notes with **its own ingest tool and its own defaults** (Mode B), so chunking and dedup are part of what is measured.

| system | version | source | how the store was built | stored units |
|---|---|---|---|---|
| flat baseline | chromadb 1.5.9 | this repo | `scripts/ingest_good_dog_flat.py` (blank-line paragraphs, min 120 chars), collection `good_dog_flat` | 865 chunks |
| mempalace | techempower-org/mempalace `37ad9a242b8c379fa5cbb28b79da86762f662333`, chromadb 1.5.9 backend | github.com/techempower-org/mempalace | `mempalace init --no-llm --yes --backend chroma`, then `mempalace mine --mode projects` (800-char drawers, 100 overlap); six rooms from the folders | 975 drawers |
| longhand | 1.3.2, wheel sha256 `75456d0b182aa9883c17ff2595f270b8485b29721d77202888edb5a9a6a54c87`; chromadb 0.6.3 | github.com/Wynelson94/longhand (PyPI `longhand`) | Longhand ingests only Claude Code session transcripts, so `scripts/vault_to_claude_sessions.py` writes each note as one deterministic session (a user turn naming the note, then the note verbatim in assistant turns of ≤ 2,000 characters, Longhand's per-event embedding cap); `longhand ingest` of that directory | 62 sessions, 419 events, 419 vectors |
| mcp-memory-service | 13.4.0 with the `[sqlite]` extra, wheel sha256 `fc8dd632fee01099bee2934c97f3435a33908069059349db5194b23b61a3f29a`; sqlite-vec 0.1.9 | github.com/doobidoo/mcp-memory-service (PyPI `mcp-memory-service`) | `memory ingest-directory <vault> --extensions md` (1,000-char chunks, 200 overlap), served by `memory server --http` on 127.0.0.1 | 526 of 629 chunks (103 rejected by its semantic dedup, §1.6) |

Both wheels were downloaded from the URLs PyPI's JSON API lists and checked against PyPI's published sha256 (`sha256sum -c`: OK); each PyPI project links to the repository named above. Each was installed from the checked wheel into its own fresh venv. The full dependency freeze is `baselines/cat9_local_cohort_2026-12-16/environment.txt`.

**One embedding model for all four:** all-MiniLM-L6-v2 in ONNX form (Chroma's `onnx.tar.gz`, the same files for every system), run by onnxruntime 1.32.0. mcp-memory-service ran with `MCP_MEMORY_USE_ONNX=1`, so no PyTorch model was involved.

### 1.4 The shared tool and the model

- **Tool:** every system gets the same `memory_search` tool (`sme/harness/cohort.py::search_descriptor`): it runs the system's own `query()` with the model's query text at k=5 and returns the system's own context string cut to 4,000 characters. Name, description, cap and system prompt are identical across systems; only the memory system behind the tool differs. Adapters whose own harness manifest exposes only a fixed 9b probe would otherwise ignore the model's query, which is why the cohort does not run 9a through each adapter's own manifest.
- **Model:** `llama3.2:3b` (Q4_K_M) through a local ollama 0.30.6 server on the same machine, `/api/chat` with tools, temperature 0, seed 42, `num_predict` 256, `think` false, at most 4 tool turns per question (`OllamaRunner`, auto mode). The same model, decoding and prompt serve every system and the closed-book control.
- **Retrieved recall** is scored only over tool output; the model's answer is kept apart (`trace_to_outcome`), so a model that knows an answer from training cannot raise retrieved recall.

### 1.5 Changes needed to run these versions

Recorded here because each changes what a reader would get by installing the same packages:

- **tokenizers pinned to 0.23.3 in both the longhand and the mcp-memory-service venvs.** pip resolved tokenizers 1.0.0, which removed `Tokenizer.enable_truncation` (called by chromadb 0.6.3's ONNX embedding function, which longhand 1.3.2 pins) and `Tokenizer.encode_batch` (called by mcp-memory-service 13.4.0's ONNX embedder). With 1.0.0 every embedding failed: longhand stored 0 vectors and mcp-memory-service stored 0 chunks. Both stores were wiped and rebuilt after the pin.
- **Longhand 1.3.2 removed `longhand search --json`;** the CLI prints a table only. SME's longhand adapter now falls back, when the CLI rejects `--json`, to Longhand's own MCP server (`longhand mcp-server`) and its `search` tool over stdio (`transport="auto"`; `sme/adapters/longhand.py`). The MCP payload carries hit text under `document`, which the adapter now reads. This is the same surface Longhand registers with MCP clients.
- **mcp-memory-service had no SME adapter;** `sme/adapters/mcp_memory_service.py` is new: HTTP to a running `memory server --http` (`POST /api/search`, `GET /api/health`), never opening its SQLite file.

### 1.6 mcp-memory-service's ingest-time dedup

mcp-memory-service rejects a chunk at ingest when it is semantically close to one already stored ("Duplicate content detected (semantically similar to …)"). On this corpus that removed 103 of 629 chunks; two separate ingests both stored 526. The default was kept, because it is the system's behaviour. Because dedup can cost recall that has nothing to do with retrieval, `scripts/cat9_cohort_dedup_audit.py` re-chunks the vault with the system's own loader, matches every chunk against the stored rows (self-check: 629 produced, 526 matched, 103 dropped, equal to the ingest's own count) and maps the dropped chunks to questions:

- a question's **gold chunks** are the chunks containing at least one of its expected sources. Short sources ("FDA", "DCM") occur in many chunks, so this definition is broad and the affected count below is an **upper count**;
- an expected source is **unreachable** when it occurs in some produced chunk and in no stored chunk.

Result (`baselines/cat9_local_cohort_2026-12-16/mcp-memory-service_dedup.json`): **50 of 66 questions** had at least one gold chunk dropped (upper count); **0 questions** lost every stored copy of an expected source. Recall for every system is reported on all 66 questions and on the 16 questions none of whose gold chunks were dropped (§2.3). No conclusion in this document rests on the 16-question subset alone.

### 1.7 Local-only controls

- **No provider calls.** Every model call went to the local ollama server; no hosted model, embedding or rerank API was configured for any system.
- **Clean environments:** every process started under `env -i` with a scratch HOME (mode 0700), `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `ANONYMIZED_TELEMETRY=False`, no credentials in the environment. Longhand: `LONGHAND_NO_UPDATE_CHECK=1`, `LONGHAND_DATA_DIR` in the scratch area, and a scratch HOME so it never saw a real `~/.claude`; its index was checked empty (`longhand stats`: 0 sessions, 0 vectors) before ingest. mcp-memory-service: `MCP_MDNS_ENABLED=false`, `MCP_MEMORY_ONNX_ALLOW_DOWNLOAD=0`, `MCP_QUALITY_SYSTEM_ENABLED=false` (its quality scorer would need a cross-encoder download; quality boosting is off for search by default, so ranking is unchanged), OAuth off, anonymous read-only access on 127.0.0.1.
- **onnxruntime telemetry.** onnxruntime 1.32.0 ships 1DS telemetry on Linux (`telemetry_1ds.cc`, endpoint `https://mobile.events.data.microsoft.com/OneCollector/1.0`). A first full run was **discarded** because of it: a socket sampler (below) recorded Longhand's MCP server connected to a Microsoft address on 443, and a reproduction under `strace` showed both Longhand processes resolving `mobile.events.data.microsoft.com` and connecting out. The same library is in all three environments, so every system's processes must be assumed to have sent telemetry in that run. Its results were deleted unpublished. Every process of the reported run sets **`ORT_DISABLE_TELEMETRY=1`** (the library's own opt-out); the wrappers start from `env -i`, so this explicit setting is the one in effect for these processes. The run's machines also gained `ORT_DISABLE_TELEMETRY=1` as a host-wide default during the day; it is a second layer for other processes, and the `env -i` wrappers do not inherit it. The four stores were built before the opt-out was found; telemetry does not change what a store holds, and the reported run's queries all ran with it off.
- **Evidence the opt-out holds:** the reported run's processes (each chunk under `strace -f -e trace=connect`) and the mcp-memory-service server (its whole life under the same trace) are summarised in §2.4. A sampler (every 2 s, any non-loopback socket of a run process) ran alongside; its positive control, a deliberate LAN connection from a marked process, was caught in three consecutive samples.
- **Not verified:** the machine allowed no network namespace (`unshare -n` refused) and no firewall rule was possible without root, so "offline" rests on the opt-outs and on the connect() traces, not on isolation.

### 1.8 Known limits

- **One corpus, 66 questions.** The question set is small; per-category cells have n from 4 to 14.
- **Substring scoring** credits a case-sensitive string match anywhere in the context; it cannot tell a passage that answers from one that merely mentions the string, and short expected sources match widely.
- **A 3B model with a 256-token answer budget bounds the 9a columns and reply recall.** They describe this model's tool use on this tool, not the memory systems; a larger-model pass is follow-up work. qwen3:4b was tried first and dropped: on this ollama version it ignored `think: false`, its reasoning used the whole token budget, and it never called the tool (0 of 3 smoke questions).
- **Ingest differs by design:** each system chunks and dedups its own way, which is part of what is measured but means stored units are not the same text.
- **Longhand is transcript-native;** the notes reach it as synthetic sessions, a shape it was not built for.
- **mempalace** answered with its default query routing (`route=True`), the behaviour a caller gets.
- **No timing is reported.** The machine carried an unrelated load (about 15 on 8 cores) from 06:44 to 08:24 PST on the run day, and the reported run was split into short jobs interleaved with other work; per-question seconds in the result files are not latency measurements.

## 2. Results

All numbers in this section come from the committed result files in [`baselines/cat9_local_cohort_2026-12-16/`](../../baselines/cat9_local_cohort_2026-12-16/). They were regenerated with `python scripts/cat9_cohort_table.py baselines/cat9_local_cohort_2026-12-16`. Each recall figure is a mean of per-question substring recall over n questions.

### 2.1 All 66 questions

| system | n | **direct retrieval recall** (no model) | 9a invocation rate | mean tool calls | retrieved recall (model's queries) | reply recall |
|---|---|---|---|---|---|---|
| flat baseline | 66 | 0.783 | 66/66 | 1.00 | 0.739 | 0.507 |
| mempalace | 66 | 0.722 | 66/66 | 1.00 | 0.667 | 0.489 |
| longhand | 66 | 0.825 | 66/66 | 1.00 | 0.807 | 0.523 |
| mcp-memory-service | 66 | 0.818 | 66/66 | 1.00 | 0.771 | 0.545 |
| closed-book control (same model, no tool) | 66 | — | — | — | — | 0.270 |

Paired differences in direct retrieval recall against the flat baseline (same 66 questions; percentile 95% CI from 10,000 paired bootstrap resamples, seed 251):

| system | n | mean difference | 95% CI |
|---|---|---|---|
| mempalace | 66 | −0.061 | [−0.151, +0.023] |
| longhand | 66 | +0.042 | [−0.013, +0.097] |
| mcp-memory-service | 66 | +0.035 | [−0.008, +0.079] |

**Cat 9b call-through** (each adapter's own declared surfaces, probed once):
- flat: empty manifest; it declares no harness surface.
- mempalace: 3/3 probes succeeded.
- longhand: 1/1 (its MCP `search`, through the stdio transport).
- mcp-memory-service: 2/2 (REST search and health).

### 2.2 Direct retrieval recall by question category

| category | n | flat | mempalace | longhand | mcp-memory-service |
|---|---|---|---|---|---|
| cat_1 | 7 | 0.952 | 1.000 | 0.952 | 0.881 |
| cat_2c | 13 | 0.831 | 0.462 | 0.900 | 0.888 |
| cat_3 | 14 | 0.564 | 0.643 | 0.629 | 0.652 |
| cat_4 | 6 | 0.900 | 0.900 | 0.900 | 0.900 |
| cat_5 | 4 | 0.625 | 0.625 | 0.625 | 0.750 |
| cat_6 | 10 | 0.857 | 0.857 | 0.824 | 0.924 |
| cat_7 | 7 | 0.905 | 0.738 | 0.952 | 0.857 |
| cat_8 | 5 | 0.700 | 0.800 | 0.900 | 0.700 |

These cells hold 4 to 14 questions each. They are descriptive only and carry no interval.

### 2.3 mcp-memory-service's dedup and the questions it touched

103 of 629 chunks were rejected at ingest (§1.6). 50 of 66 questions had at least one gold chunk among them; that count is an upper bound, because the gold definition is broad. 0 questions lost every stored copy of an expected source. Every system's recall on all 66 questions and on the 16 questions whose gold chunks all survived:

| system | direct, all (n = 66) | direct, survived (n = 16) | retrieved, all (n = 66) | retrieved, survived (n = 16) |
|---|---|---|---|---|
| flat baseline | 0.783 | 0.681 | 0.739 | 0.698 |
| mempalace | 0.722 | 0.698 | 0.667 | 0.583 |
| longhand | 0.825 | 0.790 | 0.807 | 0.821 |
| mcp-memory-service | 0.818 | 0.779 | 0.771 | 0.727 |

The 16-question subset is small and not a random sample (§1.6). Nothing below rests on it.

### 2.4 Network evidence for the reported run

From `network-evidence.json`:
- **strace, 16 connect() logs** (15 chunk logs plus the mcp-memory-service server's):
  - 724 `connect()` calls: 712 to loopback (the local ollama server and the local mcp-memory-service server) and 12 to AF_UNIX (local sockets, Longhand's process);
  - **0 to any other address.**
- **Socket sampler:** 10,204 samples, every 2 s, from 10:01 to 15:46; **0 non-loopback sockets** of a run process. Its positive control (a deliberate LAN connection from a marked process) was caught in 3 consecutive samples.
- **Two gaps, stated plainly:**
  - **flat 22–44:** this chunk's own connect() trace was overwritten. The driver re-ran its group at 14:39, the strict completeness check skipped the finished flat chunk, and that skip invocation wrote the same log name with 0 connects. For that chunk the evidence is the sampler only.
  - **The server's trace:** it recorded 0 `connect()` calls over its whole life. That is consistent with a process that only accepts connections, but no positive control was run on that particular trace.

### 2.5 Run record

- **Execution:** the run executed as 15 chunks (5 arms × 3 ranges of 22 questions), each its own short job on one machine, from 10:17 to 15:46 PST, with long waits for other jobs between them.
- **Reruns:** one chunk (mcp-memory-service, questions 22–44) was stopped mid-run at 14:28 to free the machine for another job. It wrote no file, and it was rerun in full from 14:40.
- **Errors:** every merged arm has 66 rows and 0 error rows.
- **Model:** llama3.2:3b (digest `a80c4f17…b5b8b72`), 594 model requests in total.
- **Timing:** per-chunk seconds are in the files but are not latency measurements (§1.8).

## 3. Reading

**This corpus and question set do not separate the four systems on retrieval recall.**
- All three paired intervals against the flat baseline include 0. The point estimates span 0.722 to 0.825; no pairwise interval between two non-baseline systems was computed, and the run makes no claim about one.
- The run supports no ranking among them, so none is given here.

What the run does support:
- **The memory tool reaches the evidence in every system.** With retrieval in the loop, the model's replies contain roughly 1.8 to 2 times as many expected sources as with no memory: reply recall 0.489–0.545 for the four systems against 0.270 for the closed-book control, all n = 66.
- **The 9a columns describe this model, not the memory systems.** llama3.2:3b called the tool on every question, exactly once, for every system (66/66, mean 1.00 calls). So the invocation rate cannot tell the systems apart here; it reflects a 3B model given one tool and a short budget (§1.8).
- **All four systems' declared surfaces were callable (9b).** The flat baseline declares none, which is a property of that adapter, not a failure.

Descriptive observations, with no claim attached: mempalace's lowest cell, cat_2c, n = 13, 0.462; mcp-memory-service's dedup rate on this corpus (16% of chunks). Each would need its own controlled test.

## 4. Follow-up work this result points to

- **A larger or harder corpus.** To separate systems whose recall differs by a few points, the paired intervals need to shrink by roughly half. That means several hundred questions, or questions built so that systems disagree (long-range multi-hop, near-duplicate distractors, superseded facts).
- **A better scorer.** A judged answer-support score in place of substring matching, so that a passage that only mentions an expected word stops counting.
- **A larger orchestrator model** (or several), so that 9a and reply recall measure more than one small model's behaviour.
- **Longhand on its native input.** Real session transcripts, rather than notes wrapped as synthetic sessions.
- **mcp-memory-service with dedup off,** as a separate arm, so its dedup effect can be measured directly rather than bounded.

## 5. Reproducing

1. Build each system's store from `sme/corpora/good-dog-corpus/vault` with the system's own tool (§1.3). For Longhand, first run `python scripts/vault_to_claude_sessions.py --vault … --out <scratch HOME>/.claude/projects/<dir>`.
2. Start a local `memory server --http` for mcp-memory-service and a local ollama with `llama3.2:3b`.
3. Run `scripts/cat9_local_cohort.py` once per arm and question range (`--arm`, `--range`), then `--merge`. The chunked form lets each job stay short on a shared machine; `--check-chunk` tells a driver which chunks are finished.
4. Regenerate the tables with `scripts/cat9_cohort_table.py <out-dir>`, and the dedup audit with `scripts/cat9_cohort_dedup_audit.py` (run with the mcp-memory-service interpreter).

Every process in the reported run had `ORT_DISABLE_TELEMETRY=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `ANONYMIZED_TELEMETRY=False`, plus each system's own opt-outs from §1.7.

