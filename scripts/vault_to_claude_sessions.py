#!/usr/bin/env python3
"""Write a markdown vault as Claude Code session JSONL, for transcript-native systems.

Some memory systems (Longhand) ingest only Claude Code session transcripts,
not arbitrary documents. To run them on the same document corpus as the
other systems, each note becomes one synthetic session:

  - one ``user`` turn naming the note ("Record the note <relpath>."), and
  - ``assistant`` text turns carrying the note verbatim, packed on blank-line
    boundaries into blocks of at most ``--max-chars`` characters (default
    2000, Longhand's per-event embedding cap, so no text is cut off unseen).

Everything is deterministic: session and message ids are uuid5 of the
relative path and block number, and timestamps are a fixed epoch plus a
counter, so the same vault always yields byte-identical files.

Usage::

    python scripts/vault_to_claude_sessions.py \\
        --vault sme/corpora/good-dog-corpus/vault \\
        --out "$SCRATCH_HOME/.claude/projects/-corpus-good-dog"
"""

from __future__ import annotations

import argparse
import json
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

_NS = uuid.UUID("6f1c0a8e-2b51-4f5e-9d61-251c0b0a9a51")
_EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)
_PARA = re.compile(r"\n\s*\n")


def pack_blocks(text: str, max_chars: int) -> list[str]:
    """Paragraphs joined back with blank lines, never past ``max_chars``.
    A single paragraph longer than the cap is split on the cap. ``max_chars``
    must be at least 1: below that the split never shortens a paragraph."""
    if max_chars < 1:
        raise ValueError(f"max_chars must be at least 1, got {max_chars}")
    blocks: list[str] = []
    cur = ""
    for para in (p.strip() for p in _PARA.split(text)):
        if not para:
            continue
        while len(para) > max_chars:
            if cur:
                blocks.append(cur)
                cur = ""
            blocks.append(para[:max_chars])
            para = para[max_chars:]
        joined = f"{cur}\n\n{para}" if cur else para
        if len(joined) <= max_chars:
            cur = joined
        else:
            blocks.append(cur)
            cur = para
    if cur:
        blocks.append(cur)
    return blocks


def note_to_entries(rel: str, text: str, cwd: str, max_chars: int, t0: datetime) -> list[dict]:
    sid = str(uuid.uuid5(_NS, rel))
    entries: list[dict] = []
    parent = None
    turns = [("user", f"Record the note {rel}.")] + [
        ("assistant", b) for b in pack_blocks(text, max_chars)
    ]
    for i, (role, body) in enumerate(turns):
        mid = str(uuid.uuid5(_NS, f"{rel}#{i}"))
        message: dict = {"role": role}
        if role == "user":
            message["content"] = body
        else:
            message["model"] = "corpus-import"
            message["content"] = [{"type": "text", "text": body}]
        entries.append(
            {
                "type": role,
                "uuid": mid,
                "parentUuid": parent,
                "sessionId": sid,
                "timestamp": (t0 + timedelta(seconds=i)).isoformat().replace("+00:00", "Z"),
                "cwd": cwd,
                "isSidechain": False,
                "message": message,
            }
        )
        parent = mid
    return entries


def _at_least_one(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n}")
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--vault", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cwd", default="/corpus/good-dog", help="cwd recorded on every entry")
    ap.add_argument("--max-chars", type=_at_least_one, default=2000)
    args = ap.parse_args(argv)

    vault = Path(args.vault)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    notes = sorted(p for p in vault.rglob("*.md") if p.is_file())
    blocks = 0
    for n, path in enumerate(notes):
        rel = path.relative_to(vault).as_posix()
        entries = note_to_entries(
            rel,
            path.read_text(encoding="utf-8"),
            args.cwd,
            args.max_chars,
            _EPOCH + timedelta(hours=n),
        )
        blocks += len(entries) - 1
        sid = entries[0]["sessionId"]
        with (out / f"{sid}.jsonl").open("w", encoding="utf-8") as fh:
            for e in entries:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"wrote {len(notes)} sessions, {blocks} assistant blocks → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
