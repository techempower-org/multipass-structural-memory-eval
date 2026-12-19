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

Chunked (each call short, so a shared host's other jobs can get in between)::

    python scripts/cat9_local_cohort.py <same args> --arm closed-book --range 0:22
    python scripts/cat9_local_cohort.py <same args> --arm flat --range 22:44
    ...
    python scripts/cat9_local_cohort.py <same args> --merge

A chunk writes ``<out-dir>/chunks/<arm>__<start>-<end>.json`` atomically;
an existing chunk file is the resume marker and the call is skipped.
``--merge`` refuses when any arm's chunks leave a gap or overlap.

System spec: ``NAME=KIND:PATH[:COLLECTION]`` with KIND one of ``flat``,
``mempalace``, ``longhand`` (PATH = the longhand binary; COLLECTION unused)
or ``mcp-memory-service`` (everything after the first colon is the local
server's base URL, e.g. ``mms=mcp-memory-service:http://127.0.0.1:18765``).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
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


def _chunk_name(arm: str, start: int, end: int) -> str:
    return f"{arm}__{start:03d}-{end:03d}.json"


def _write_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)  # the resume marker exists only once the chunk is whole


def _closed_book_rows(client, model: str, questions: list[dict]) -> list[dict]:
    rows = []
    for q in questions:
        t0 = time.perf_counter()
        try:
            ans, err = closed_book_answer(client, model, q["text"]), None
        except Exception as exc:  # noqa: BLE001
            ans, err = "", f"{type(exc).__name__}: {exc}"
        rows.append(
            {
                "id": q["id"],
                "sme_category": q.get("sme_category"),
                "reply_recall": round(substring_recall(ans, q.get("expected_sources") or []), 4),
                "answer": ans,
                "error": err,
                "seconds": round(time.perf_counter() - t0, 2),
            }
        )
    return rows


def _direct_reading(result, expected_sources: list[str], max_chars: int) -> dict:
    """One direct ``query()`` as recall, error and emptiness.

    ``NO_RESULTS`` is the adapters' word for a search that found nothing: a
    valid empty retrieval (recall 0), not a failed call, so it is recorded as
    ``empty`` and not as an error. A row error makes its chunk unfinished,
    and one no-hit question must not keep a chunk from finishing. Transport,
    timeout and tool errors stay errors.
    """
    ctx = (result.context_string or "")[:max_chars]
    empty = result.error == "NO_RESULTS"
    return {
        "recall": round(substring_recall(ctx, expected_sources), 4),
        "error": None if empty else result.error,
        "empty": empty,
    }


def _system_rows(adapter, client, args, questions: list[dict]) -> list[dict]:
    direct = [
        _direct_reading(
            adapter.query(q["text"], n_results=args.n_results),
            q.get("expected_sources") or [],
            args.max_chars,
        )
        for q in questions
    ]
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

    def driver(text: str):
        t0 = time.perf_counter()
        trace = runner.run(text, [tool])
        traces[text] = {
            "seconds": round(time.perf_counter() - t0, 2),
            "queries": [c.arguments.get("query") for c in trace.tool_calls_attempted],
            "failed_calls": sum(1 for c in trace.tool_calls_attempted if not c.succeeded),
        }
        return trace_to_outcome(trace)

    res = run_cat9a(questions, driver, orchestrator=f"ollama:{args.model}")
    rows = []
    for q, rd, d in zip(questions, res.readings, direct):
        rows.append(
            {
                "id": rd.question_id,
                "sme_category": q.get("sme_category"),
                "tool_calls": rd.outcome.tool_calls,
                "invoked": rd.outcome.invoked,
                "retrieved_recall": round(rd.recall, 4),
                "reply_recall": round(substring_recall(rd.outcome.answer, rd.expected_sources), 4),
                "direct_recall": d["recall"],
                "direct_error": d["error"],
                "direct_empty": d["empty"],
                "error": rd.outcome.error,
                **traces.get(q["text"], {}),
            }
        )
    return rows


def _systems_by_name(specs: list[str]) -> dict[str, tuple[str, str, str]]:
    out = {}
    for spec in specs:
        name, kind, path, collection = _parse_system(spec)
        out[name] = (kind, path, collection)
    return out


_DECODING = {"temperature": 0, "seed": 42, "num_predict": 256}

# The settings a chunk's rows depend on, read from the command line and the
# questions alone (no network). A finished chunk made with other settings is not
# resumed, and merge refuses any chunk made with settings other than the run's.
# The model digest is checked at merge (it needs Ollama), so a model re-pulled
# under the same tag mid-run is caught there.
_SETTING_KEYS = (
    "corpus",
    "questions_file",
    "question_count",
    "questions_digest",
    "model",
    "decoding",
    "tool",
    "system_prompt",
    "max_turns",
)


def _questions_digest(questions: list[dict]) -> str:
    """sha256 of the questions as loaded (ids, text, expected sources, everything):
    a question edited in place, under the same id, changes it."""
    blob = json.dumps(questions, sort_keys=True, ensure_ascii=False, default=str)
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _settings(args, qdoc: dict, questions: list[dict]) -> dict:
    return {
        "corpus": args.corpus_label or qdoc.get("version"),
        "questions_file": args.questions_label or args.questions,
        "question_count": len(questions),
        "questions_digest": _questions_digest(questions),
        "model": args.model,
        "decoding": {**_DECODING, "think": False},
        "tool": {
            "name": COHORT_TOOL_NAME,
            "description": COHORT_TOOL_DESCRIPTION,
            "n_results": args.n_results,
            "max_chars": args.max_chars,
        },
        "system_prompt": COHORT_SYSTEM_PROMPT,
        "max_turns": args.max_turns,
    }


def _arm_system(args, arm: str) -> list | None:
    """The arm's system as [kind, path, collection]; None for closed-book."""
    if arm == "closed-book":
        return None
    systems = _systems_by_name(args.system)
    if arm not in systems:
        raise SystemExit(f"--arm {arm!r} is not a --system name ({', '.join(systems)})")
    return list(systems[arm])


def _identity(args, qdoc: dict, questions: list[dict], arm: str) -> dict:
    return {**_settings(args, qdoc, questions), "system": _arm_system(args, arm)}


def _chunk_identity(c: dict) -> dict:
    """The same fields, read back from a chunk. A chunk from before ``system`` was recorded has None there."""
    common = c.get("common") or {}
    return {**{k: common.get(k) for k in _SETTING_KEYS}, "system": c.get("system")}


def chunk_complete(
    path: Path, questions: list[dict], start: int, end: int, identity: dict | None = None
) -> tuple[bool, str]:
    """Is ``path`` a finished chunk for questions[start:end]? (ok, reason).

    Finished means: valid JSON, its ``range`` is [start, end], one row per
    question with exactly the expected ids in order, a ``finished_utc``
    completion marker, and no row with an error. With ``identity``, it must
    also have been made with those settings (``_identity``): a run resumed
    with another model, corpus, tool or system reruns the chunk. Anything
    else is rerun.
    """
    try:
        c = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return False, f"unreadable ({type(exc).__name__})"
    if not isinstance(c, dict) or c.get("range") != [start, end]:
        return False, "wrong or missing range"
    if identity is not None:
        have = _chunk_identity(c)
        differ = sorted(k for k in identity if have.get(k) != identity[k])
        if differ:
            return False, f"made with other settings ({', '.join(differ)})"
    if not c.get("finished_utc"):
        return False, "no completion marker"
    rows = c.get("rows")
    want = [q["id"] for q in questions[start:end]]
    if not isinstance(rows, list) or [r.get("id") for r in rows] != want:
        return (
            False,
            f"rows {len(rows) if isinstance(rows, list) else '?'} of {len(want)} or ids differ",
        )
    errs = sum(1 for r in rows if r.get("error") or r.get("direct_error"))
    if errs:
        return False, f"{errs} error rows"
    return True, "complete"


def _move_aside(path: Path) -> Path:
    """Rename ``path`` to ``<name>.incomplete-<unix time>[-<n>]`` and return the new path.

    Never replaces an earlier archive: ``os.link`` fails on an existing name
    (``rename`` would silently replace it, as two reruns within one second do),
    and the next free ``-<n>`` is taken instead.
    """
    stamp = int(time.time())
    for n in itertools.count():
        aside = path.with_name(f"{path.name}.incomplete-{stamp}" + (f"-{n}" if n else ""))
        try:
            os.link(path, aside)
        except FileExistsError:
            continue
        path.unlink()
        return aside
    raise AssertionError("unreachable")


def run_chunk(args, qdoc: dict, questions: list[dict], arm: str, start: int, end: int) -> Path:
    """One arm over questions[start:end] → <chunk-dir>/<arm>__<start>-<end>.json.

    9b runs once per system, in the chunk that starts at 0. A COMPLETE chunk
    file (``chunk_complete``) made with the same settings (``_identity``) is
    the resume marker and the chunk is skipped; any other file is renamed aside
    (kept, never deleted or replaced: ``_move_aside``) and the chunk runs.
    """
    chunk_dir = Path(args.out_dir) / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    path = chunk_dir / _chunk_name(arm, start, end)
    identity = _identity(args, qdoc, questions, arm)
    if path.exists():
        ok, why = chunk_complete(path, questions, start, end, identity)
        if ok:
            print(f"skip {path.name}: already done", flush=True)
            return path
        aside = _move_aside(path)
        print(
            f"rerun {path.name}: existing file not reused ({why}); kept as {aside.name}", flush=True
        )
    client = DeterministicOllamaClient(args.ollama_url, options=dict(_DECODING), think=False)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = time.perf_counter()
    common = {
        **_settings(args, qdoc, questions),
        "model_digest": _model_digest(args.ollama_url, args.model),
        "versions": _versions(args.ollama_url),
        "notes": args.note,
    }
    part = questions[start:end]
    chunk: dict = {
        "arm": arm,
        "range": [start, end],
        "common": common,
        "system": identity["system"],
        "started_utc": started,
    }
    if arm == "closed-book":
        chunk["rows"] = _closed_book_rows(client, args.model, part)
    else:
        kind, spath, collection = identity["system"]
        adapter = _open_adapter(kind, spath, collection, args.n_results)
        try:
            chunk["kind"] = kind
            if start == 0:
                chunk["cat9b"] = _cat9b_dict(run_cat9b(adapter))
            chunk["rows"] = _system_rows(adapter, client, args, part)
        finally:
            adapter.close()
    chunk["model_requests"] = client.requests
    chunk["seconds"] = round(time.perf_counter() - t0, 1)
    chunk["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _write_atomic(path, chunk)
    errs = sum(1 for r in chunk["rows"] if r.get("error") or r.get("direct_error"))
    print(
        f"{path.name}: {len(chunk['rows'])} rows, {errs} error rows, {chunk['seconds']} s",
        flush=True,
    )
    return path


def _refuse(why: str) -> int:
    print(f"REFUSE: {why}", file=sys.stderr)
    return 3


def merge(args, qdoc: dict, questions: list[dict]) -> int:
    """Chunks → closed_book.json, <system>.json and summary.json.

    Refuses, writing nothing, on: a chunk that is not finished or was made with
    settings other than this run's (``chunk_complete`` with ``_identity``: row
    ids and count, completion marker, no error rows, same settings, questions
    and system), a gap or overlap, an arm that does not cover every question,
    or chunks made with different model digests (a model re-pulled under the
    same tag).
    """
    n_questions = len(questions)
    out_dir = Path(args.out_dir)
    chunk_dir = out_dir / "chunks"
    arms = ["closed-book", *_systems_by_name(args.system)]
    merged: dict[str, dict] = {}
    by_arm: dict[str, list[dict]] = {}
    run_digests: set[str] = set()
    for arm in arms:
        identity = _identity(args, qdoc, questions, arm)
        chunks = []
        for p in sorted(chunk_dir.glob(f"{arm}__*.json")):
            try:
                c = json.loads(p.read_text())
                start, end = c["range"]
            except (OSError, ValueError, KeyError, TypeError) as exc:
                return _refuse(f"{p.name} is unreadable ({type(exc).__name__})")
            ok, why = chunk_complete(p, questions, start, end, identity)
            if not ok:
                return _refuse(f"{p.name} cannot be merged ({why})")
            chunks.append(c)
        chunks.sort(key=lambda c: c["range"][0])
        for c in chunks:
            digest = (c.get("common") or {}).get("model_digest")
            if digest:  # None: Ollama did not report one; nothing to compare
                run_digests.add(digest)
        pos = 0
        for c in chunks:
            if c["range"][0] != pos:
                print(f"REFUSE: {arm} has a gap or overlap at question {pos}", file=sys.stderr)
                return 3
            pos = c["range"][1]
        if pos != n_questions or not chunks:
            print(f"REFUSE: {arm} covers 0..{pos} of {n_questions}", file=sys.stderr)
            return 3
        by_arm[arm] = chunks
    if len(run_digests) > 1:
        return _refuse(f"the chunks were made with {len(run_digests)} different model digests")
    for arm, chunks in by_arm.items():
        merged[arm] = {
            "common": chunks[0]["common"],
            "kind": chunks[0].get("kind"),
            "cat9b": chunks[0].get("cat9b"),
            "rows": [r for c in chunks for r in c["rows"]],
            "chunks": [
                {
                    k: c[k]
                    for k in ("range", "started_utc", "finished_utc", "seconds", "model_requests")
                }
                for c in chunks
            ],
            "model_requests": sum(c["model_requests"] for c in chunks),
        }
    cb = merged.pop("closed-book")
    closed_book = {
        **cb["common"],
        "arm": "closed-book",
        "system_prompt": CLOSED_BOOK_SYSTEM_PROMPT,
        "mean_reply_recall": _mean([r["reply_recall"] for r in cb["rows"]]),
        "errors": sum(1 for r in cb["rows"] if r["error"]),
        "chunks": cb["chunks"],
        "rows": cb["rows"],
    }
    # summary.json names the readings, so it goes first and comes back last: a
    # merge interrupted between files leaves no summary, never an old summary
    # beside a mix of old and new readings (cat9_cohort_table refuses without one).
    (out_dir / "summary.json").unlink(missing_ok=True)
    _write_atomic(out_dir / "closed_book.json", closed_book)
    summary = {
        "common": cb["common"],
        "closed_book_mean_reply_recall": closed_book["mean_reply_recall"],
        "systems": [],
        "model_requests": cb["model_requests"],
    }
    for name, m in merged.items():
        rows = m["rows"]
        n = len(rows)
        cat9a = {
            "invocation_rate": sum(1 for r in rows if r["invoked"]) / n,
            "invoked": sum(1 for r in rows if r["invoked"]),
            "errored": sum(1 for r in rows if r["error"]),
            "mean_tool_calls": _mean([r["tool_calls"] for r in rows]),
            "mean_retrieved_recall": _mean([r["retrieved_recall"] for r in rows]),
            "mean_reply_recall": _mean([r["reply_recall"] for r in rows]),
        }
        reading = {
            **m["common"],
            "system": name,
            "kind": m["kind"],
            "cat9b": m["cat9b"],
            "direct": {
                "mean_recall": _mean([r["direct_recall"] for r in rows]),
                "errors": sum(1 for r in rows if r["direct_error"]),
            },
            "cat9a": cat9a,
            "chunks": m["chunks"],
            "rows": rows,
        }
        _write_atomic(out_dir / f"{name}.json", reading)
        nineb = m["cat9b"] or {}
        summary["systems"].append(
            {
                "system": name,
                "kind": m["kind"],
                "cat9b": {
                    k: nineb.get(k)
                    for k in (
                        "empty_manifest",
                        "total_probes",
                        "successful_probes",
                        "call_through_rate",
                    )
                },
                "direct_mean_recall": reading["direct"]["mean_recall"],
                **cat9a,
            }
        )
        summary["model_requests"] += m["model_requests"]
        print(
            f"{name}: n={n} · direct {reading['direct']['mean_recall']} · 9a inv "
            f"{cat9a['invocation_rate']} · retrieved {cat9a['mean_retrieved_recall']} · reply "
            f"{cat9a['mean_reply_recall']}",
            flush=True,
        )
    print(f"closed-book: n={len(cb['rows'])} · reply {closed_book['mean_reply_recall']}")
    _write_atomic(out_dir / "summary.json", summary)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--questions", required=True)
    ap.add_argument("--questions-label", default="", help="path recorded in the results")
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
    ap.add_argument("--arm", help="run one chunk: 'closed-book' or a --system NAME")
    ap.add_argument("--range", help="the chunk's questions, START:END (with --arm)")
    ap.add_argument("--merge", action="store_true", help="combine finished chunks; no model calls")
    ap.add_argument(
        "--check-chunk",
        action="store_true",
        help="with --arm/--range: exit 0 if that chunk file is complete, 1 if not (runs nothing)",
    )
    args = ap.parse_args(argv)

    qdoc = yaml.safe_load(Path(args.questions).read_text(encoding="utf-8"))
    questions = list(qdoc.get("questions") or [])
    if args.limit:
        questions = questions[: args.limit]

    if args.merge:
        return merge(args, qdoc, questions)
    if args.arm:
        if not args.range or ":" not in args.range:
            raise SystemExit("--arm needs --range START:END")
        a, b = (int(x) for x in args.range.split(":", 1))
        if not 0 <= a < b <= len(questions):
            raise SystemExit(f"--range {args.range} is outside 0:{len(questions)}")
        if args.check_chunk:
            path = Path(args.out_dir) / "chunks" / _chunk_name(args.arm, a, b)
            ok, why = (
                chunk_complete(path, questions, a, b, _identity(args, qdoc, questions, args.arm))
                if path.exists()
                else (False, "missing")
            )
            print(f"{path.name}: {why}")
            return 0 if ok else 1
        run_chunk(args, qdoc, questions, args.arm, a, b)
        return 0
    # Everything in one process (a small corpus or a smoke run): one chunk per arm.
    for arm in ["closed-book", *_systems_by_name(args.system)]:
        run_chunk(args, qdoc, questions, arm, 0, len(questions))
    return merge(args, qdoc, questions)


if __name__ == "__main__":
    raise SystemExit(main())
