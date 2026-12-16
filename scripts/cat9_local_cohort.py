#!/usr/bin/env python3
"""Cat 9 local-cohort run: several local memory systems, one corpus, one local model.

For every system named with ``--system`` this writes one JSON reading with:

  - **9b**: the adapter's own harness manifest, each surface probed once
    (``run_cat9b``). An adapter that declares no surface reads "empty
    manifest", which is a finding, not an error.
  - **direct**: no model. ``adapter.query(question, n_results=K)`` per
    question, substring recall over the returned context. This is the
    retrieval floor the model's tool calls can reach.
  - **9a**: the local ollama model gets the same ``memory_search`` tool
    over every system (``sme.harness.cohort.search_descriptor``) and runs
    the tool loop (``OllamaRunner``, auto mode). Per question: tool calls,
    retrieved recall (what the tool returned) and reply recall (the answer).

Plus one **closed-book** reading (same model, same decoding, no tool) so
reply recall can be read against what the model answers without memory.

Local only: the systems are opened from local directories, the model is
called at ``--ollama-url`` (a local ollama server). Nothing else is called.

Usage::

    python scripts/cat9_local_cohort.py \\
        --questions sme/corpora/good-dog-corpus/questions.yaml \\
        --system flat=flat:/path/to/good_dog_flat_chroma:good_dog_flat \\
        --system mempalace=mempalace:/path/to/scratch_palace \\
        --model qwen3:4b --ollama-url http://127.0.0.1:11434 \\
        --out-dir baselines/cat9_local_cohort_2026-12-16

System spec: ``NAME=KIND:PATH[:COLLECTION]`` with KIND one of ``flat``,
``mempalace``, ``longhand`` (PATH = the longhand binary; COLLECTION unused)
or ``mcp-memory-service`` (everything after the first colon is the local
server's base URL, e.g. ``mms=mcp-memory-service:http://127.0.0.1:18765``).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from sme.categories.harness_integration import run_cat9a, run_cat9b
from sme.harness.cohort import (
    CLOSED_BOOK_SYSTEM_PROMPT,
    COHORT_SYSTEM_PROMPT,
    COHORT_TOOL_DESCRIPTION,
    COHORT_TOOL_NAME,
    DeterministicOllamaClient,
    closed_book_answer,
    search_descriptor,
    substring_recall,
    trace_to_outcome,
)
from sme.harness.runner import OllamaRunner


def _parse_system(spec: str) -> tuple[str, str, str, str]:
    if "=" not in spec or ":" not in spec.split("=", 1)[1]:
        raise SystemExit(f"bad --system {spec!r}: want NAME=KIND:PATH[:COLLECTION]")
    name, rest = spec.split("=", 1)
    kind, _, tail = rest.partition(":")
    if kind == "mcp-memory-service":
        return name, kind, tail, ""  # tail is a URL; it has its own colons
    path, _, collection = tail.partition(":")
    return name, kind, path, collection


def _open_adapter(kind: str, path: str, collection: str, n_results: int):
    if kind == "flat":
        from sme.adapters.flat_baseline import FlatBaselineAdapter

        return FlatBaselineAdapter(
            path, collection_name=collection or "mempalace_drawers", n_results=n_results
        )
    if kind == "mempalace":
        from sme.adapters.mempalace import MemPalaceAdapter

        # kg_path inside the scratch palace: absent unless the system built one,
        # so the run never reads a knowledge graph outside the controlled corpus.
        return MemPalaceAdapter(
            path,
            collection_name=collection or "mempalace_drawers",
            kg_path=str(Path(path) / "knowledge_graph.sqlite3"),
        )
    if kind == "longhand":
        from sme.adapters.longhand import LonghandAdapter

        return LonghandAdapter(bin_path=path, n_results=n_results)
    if kind == "mcp-memory-service":
        from sme.adapters.mcp_memory_service import McpMemoryServiceAdapter

        # PATH is the server's base URL here (a local `memory server --http`).
        return McpMemoryServiceAdapter(api_url=path, n_results=n_results)
    raise SystemExit(f"unknown system kind {kind!r}")


def _versions(ollama_url: str) -> dict:
    out: dict = {"python": platform.python_version()}
    for mod in ("chromadb", "mempalace", "onnxruntime", "numpy"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001 — a missing module is a recorded fact
            out[mod] = None
    try:
        with urllib.request.urlopen(f"{ollama_url.rstrip('/')}/api/version", timeout=10) as r:
            out["ollama"] = json.loads(r.read().decode()).get("version")
    except Exception as exc:  # noqa: BLE001
        out["ollama"] = f"unreachable: {type(exc).__name__}"
    return out


def _model_digest(ollama_url: str, model: str) -> str | None:
    try:
        with urllib.request.urlopen(f"{ollama_url.rstrip('/')}/api/tags", timeout=10) as r:
            for m in json.loads(r.read().decode()).get("models", []):
                if m.get("name") == model or m.get("model") == model:
                    return m.get("digest")
    except Exception:  # noqa: BLE001
        return None
    return None


def _cat9b_dict(res) -> dict:
    return {
        "empty_manifest": res.empty_manifest,
        "total_probes": res.total_probes,
        "successful_probes": res.successful_probes,
        "failed_probes": res.failed_probes,
        "call_through_rate": res.call_through_rate,
        "band": res.band,
        "probes": [
            {
                "name": r.descriptor.name,
                "kind": r.descriptor.kind,
                "success": r.result.success,
                "latency_ms": round(r.result.latency_ms or 0.0, 1),
                "error": r.result.error,
            }
            for r in res.readings
        ],
    }


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--questions", required=True)
    ap.add_argument("--system", action="append", required=True, help="NAME=KIND:PATH[:COLLECTION]")
    ap.add_argument("--model", required=True)
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--n-results", type=int, default=5)
    ap.add_argument("--max-chars", type=int, default=4000)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (smoke runs)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--corpus-label", default="")
    ap.add_argument(
        "--note", action="append", default=[], help="free-text provenance line (repeatable)"
    )
    args = ap.parse_args(argv)

    qdoc = yaml.safe_load(Path(args.questions).read_text(encoding="utf-8"))
    questions = list(qdoc.get("questions") or [])
    if args.limit:
        questions = questions[: args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    options = {"temperature": 0, "seed": 42, "num_predict": 256}
    client = DeterministicOllamaClient(args.ollama_url, options=options, think=False)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    common = {
        "corpus": args.corpus_label or qdoc.get("version"),
        "questions_file": args.questions,
        "question_count": len(questions),
        "model": args.model,
        "model_digest": _model_digest(args.ollama_url, args.model),
        "decoding": {**options, "think": False},
        "tool": {
            "name": COHORT_TOOL_NAME,
            "description": COHORT_TOOL_DESCRIPTION,
            "n_results": args.n_results,
            "max_chars": args.max_chars,
        },
        "system_prompt": COHORT_SYSTEM_PROMPT,
        "max_turns": args.max_turns,
        "versions": _versions(args.ollama_url),
        "notes": args.note,
        "started_utc": started,
    }

    # Closed-book control: once, independent of any memory system.
    cb_rows = []
    for q in questions:
        t0 = time.perf_counter()
        try:
            ans, err = closed_book_answer(client, args.model, q["text"]), None
        except Exception as exc:  # noqa: BLE001
            ans, err = "", f"{type(exc).__name__}: {exc}"
        cb_rows.append(
            {
                "id": q["id"],
                "sme_category": q.get("sme_category"),
                "reply_recall": round(substring_recall(ans, q.get("expected_sources") or []), 4),
                "answer": ans,
                "error": err,
                "seconds": round(time.perf_counter() - t0, 2),
            }
        )
    closed_book = {
        **common,
        "arm": "closed-book",
        "system_prompt": CLOSED_BOOK_SYSTEM_PROMPT,
        "mean_reply_recall": _mean([r["reply_recall"] for r in cb_rows]),
        "errors": sum(1 for r in cb_rows if r["error"]),
        "rows": cb_rows,
    }
    (out_dir / "closed_book.json").write_text(json.dumps(closed_book, indent=2) + "\n")
    print(f"closed-book: mean reply recall {closed_book['mean_reply_recall']}", flush=True)

    summary = {
        "common": common,
        "closed_book_mean_reply_recall": closed_book["mean_reply_recall"],
        "systems": [],
    }
    for spec in args.system:
        name, kind, path, collection = _parse_system(spec)
        adapter = _open_adapter(kind, path, collection, args.n_results)

        nineb = _cat9b_dict(run_cat9b(adapter))

        direct = []
        for q in questions:
            r = adapter.query(q["text"], n_results=args.n_results)
            ctx = (r.context_string or "")[: args.max_chars]
            direct.append(
                {
                    "id": q["id"],
                    "recall": round(substring_recall(ctx, q.get("expected_sources") or []), 4),
                    "error": r.error,
                }
            )

        tool = search_descriptor(adapter, n_results=args.n_results, max_chars=args.max_chars)
        runner = OllamaRunner(
            model=args.model,
            invocation_mode="auto",
            max_turns=args.max_turns,
            base_url=args.ollama_url,
            system=COHORT_SYSTEM_PROMPT,
            client=client,
        )
        traces: dict[str, dict] = {}

        def driver(text: str, _runner=runner, _tool=tool, _traces=traces):
            t0 = time.perf_counter()
            trace = _runner.run(text, [_tool])
            _traces[text] = {
                "seconds": round(time.perf_counter() - t0, 2),
                "queries": [c.arguments.get("query") for c in trace.tool_calls_attempted],
                "failed_calls": sum(1 for c in trace.tool_calls_attempted if not c.succeeded),
            }
            return trace_to_outcome(trace)

        res = run_cat9a(questions, driver, orchestrator=f"ollama:{args.model}")
        rows = []
        for q, rd, d in zip(questions, res.readings, direct):
            extra = traces.get(q["text"], {})
            rows.append(
                {
                    "id": rd.question_id,
                    "sme_category": q.get("sme_category"),
                    "tool_calls": rd.outcome.tool_calls,
                    "invoked": rd.outcome.invoked,
                    "retrieved_recall": round(rd.recall, 4),
                    "reply_recall": round(
                        substring_recall(rd.outcome.answer, rd.expected_sources), 4
                    ),
                    "direct_recall": d["recall"],
                    "direct_error": d["error"],
                    "error": rd.outcome.error,
                    **extra,
                }
            )
        reading = {
            **common,
            "system": name,
            "kind": kind,
            "cat9b": nineb,
            "direct": {
                "mean_recall": _mean([d["recall"] for d in direct]),
                "errors": sum(1 for d in direct if d["error"]),
            },
            "cat9a": {
                "invocation_rate": res.invocation_rate,
                "invoked": res.invoked_questions,
                "errored": res.errored_questions,
                "mean_tool_calls": _mean([r["tool_calls"] for r in rows]),
                "mean_retrieved_recall": _mean([r["retrieved_recall"] for r in rows]),
                "mean_reply_recall": _mean([r["reply_recall"] for r in rows]),
            },
            "rows": rows,
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (out_dir / f"{name}.json").write_text(json.dumps(reading, indent=2) + "\n")
        summary["systems"].append(
            {
                "system": name,
                "kind": kind,
                "cat9b": {
                    k: nineb[k]
                    for k in (
                        "empty_manifest",
                        "total_probes",
                        "successful_probes",
                        "call_through_rate",
                    )
                },
                "direct_mean_recall": reading["direct"]["mean_recall"],
                **reading["cat9a"],
            }
        )
        print(
            f"{name}: 9b {nineb['successful_probes']}/{nineb['total_probes']} · direct "
            f"{reading['direct']['mean_recall']} · 9a inv {res.invocation_rate} · retrieved "
            f"{reading['cat9a']['mean_retrieved_recall']} · reply {reading['cat9a']['mean_reply_recall']}",
            flush=True,
        )

    summary["model_requests"] = client.requests
    summary["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
