#!/usr/bin/env python3
"""Which questions lost gold chunks to mcp-memory-service's ingest-time dedup?

mcp-memory-service rejects a chunk at ingest when it is semantically close to
one already stored ("Duplicate content detected"). That can cost the system
recall that has nothing to do with retrieval, so the cohort reports its
recall twice: on every question, and on the questions whose gold chunks all
survived.

This script re-chunks the vault with the system's own loader (same chunk
size as the ingest), reads the stored rows from its SQLite file (read-only),
and calls a chunk *dropped* when its exact text is not stored. Consistency
check before anything is reported: produced − matched must equal the
ingest's own "chunks stored" count difference (``--expect-dropped``).

Per question (``expected_sources`` substrings):
  - gold chunks: produced chunks containing at least one expected substring
  - affected: at least one gold chunk was dropped
  - unreachable: an expected substring occurs in some produced chunk but in
    no stored chunk (the store cannot return it at any depth)

Run with the mcp-memory-service interpreter (it imports the loader). No
chunk text is written out, only file names, chunk indexes and counts.

Usage::

    <mms-venv>/bin/python scripts/cat9_cohort_dedup_audit.py \\
        --vault sme/corpora/good-dog-corpus/vault --db <store>/memory.db \\
        --questions sme/corpora/good-dog-corpus/questions.yaml \\
        --chunk-size 1000 --expect-dropped 103 --out <out-dir>/mcp-memory-service_dedup.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
from pathlib import Path


def _produced_chunks(vault: Path, chunk_size: int) -> list[dict]:
    from mcp_memory_service.ingestion import get_loader_for_file

    async def run() -> list[dict]:
        out: list[dict] = []
        for path in sorted(vault.rglob("*.md")):
            loader = get_loader_for_file(path)
            if loader is None:
                continue
            loader.chunk_size = chunk_size
            async for chunk in loader.extract_chunks(path):
                out.append(
                    {
                        "file": path.relative_to(vault).as_posix(),
                        "index": chunk.chunk_index,
                        "content": chunk.content,
                    }
                )
        return out

    return asyncio.run(run())


def _stored_contents(db: Path) -> set[str]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT content FROM memories WHERE deleted_at IS NULL").fetchall()
    finally:
        con.close()
    return {r[0] for r in rows}


def main(argv: list[str] | None = None) -> int:
    import yaml

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--vault", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--chunk-size", type=int, default=1000)
    ap.add_argument("--expect-dropped", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    produced = _produced_chunks(Path(args.vault), args.chunk_size)
    stored = _stored_contents(Path(args.db))
    for c in produced:
        c["stored"] = c["content"] in stored
    dropped = [c for c in produced if not c["stored"]]
    matched = len(produced) - len(dropped)
    if len(dropped) != args.expect_dropped:
        print(
            f"REFUSE: {len(produced)} produced, {matched} matched a stored row, "
            f"{len(dropped)} dropped; expected {args.expect_dropped}",
            file=sys.stderr,
        )
        return 3

    stored_chunks = [c for c in produced if c["stored"]]
    qdoc = yaml.safe_load(Path(args.questions).read_text(encoding="utf-8"))
    rows = []
    for q in qdoc.get("questions") or []:
        exp = q.get("expected_sources") or []
        gold = [c for c in produced if any(s in c["content"] for s in exp)]
        gold_dropped = [c for c in gold if not c["stored"]]
        unreachable = [
            s
            for s in exp
            if any(s in c["content"] for c in produced)
            and not any(s in c["content"] for c in stored_chunks)
        ]
        rows.append(
            {
                "id": q["id"],
                "gold_chunks": len(gold),
                "gold_dropped": len(gold_dropped),
                "affected": bool(gold_dropped),
                "unreachable_sources": unreachable,
                "dropped_from": sorted({f"{c['file']}#{c['index']}" for c in gold_dropped}),
            }
        )
    report = {
        "produced_chunks": len(produced),
        "stored_rows": len(stored),
        "matched": matched,
        "dropped": len(dropped),
        "dropped_chunks": sorted(f"{c['file']}#{c['index']}" for c in dropped),
        "chunk_size": args.chunk_size,
        "questions": len(rows),
        "affected_questions": sum(r["affected"] for r in rows),
        "questions_with_unreachable_sources": sum(1 for r in rows if r["unreachable_sources"]),
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"produced {len(produced)} · stored {len(stored)} · matched {matched} · dropped {len(dropped)} · "
        f"affected questions {report['affected_questions']}/{len(rows)} · "
        f"with an unreachable source {report['questions_with_unreachable_sources']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
