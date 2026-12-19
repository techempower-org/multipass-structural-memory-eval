#!/usr/bin/env python3
"""Markdown tables for a Cat 9 local-cohort run (scripts/cat9_local_cohort.py output).

Reads ``<out-dir>/<system>.json`` for each system named in summary.json, plus
``closed_book.json`` and, when present, ``mcp-memory-service_dedup.json``
(scripts/cat9_cohort_dedup_audit.py). Every recall figure carries its n.

Tables:
  1. per system, all questions: direct retrieval recall (model-free,
     primary), 9a invocation rate, mean tool calls, retrieved recall
     (model-chosen queries), reply recall; the closed-book reply recall
     as its own row
  2. direct retrieval recall by question category
  3. the dedup subset: each system's direct and retrieved recall on the
     questions whose gold chunks all survived mcp-memory-service's dedup,
     next to the same figure on all questions
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _f(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def paired_bootstrap_ci(
    a: list[float], b: list[float], *, resamples: int = 10_000, seed: int = 251
) -> tuple[float, float, float]:
    """Mean of (a - b) over paired questions and its percentile 95% CI.

    Questions are resampled with replacement (fixed seed, so the table is
    reproducible). A CI that contains 0 means the run does not separate the
    two systems on this question set.
    """
    import random

    if len(a) != len(b) or not a:
        raise ValueError("paired lists must be the same non-zero length")
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    n = len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo = means[int(0.025 * resamples)]
    hi = means[int(0.975 * resamples) - 1]
    return sum(d) / n, lo, hi


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("out_dir")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    if not (out / "summary.json").exists():
        # merge writes summary.json last: without it the readings may be a mix of two merges.
        print(
            f"REFUSE: {out / 'summary.json'} is missing (no merge, or one that did not finish)",
            file=sys.stderr,
        )
        return 3
    summary = json.loads((out / "summary.json").read_text())
    systems = [s["system"] for s in summary["systems"]]
    data = {s: json.loads((out / f"{s}.json").read_text()) for s in systems}
    cb = json.loads((out / "closed_book.json").read_text())
    dedup_path = out / "mcp-memory-service_dedup.json"
    dedup = json.loads(dedup_path.read_text()) if dedup_path.exists() else None

    print("### All questions\n")
    print(
        "| system | n | direct retrieval recall (no model) | 9a invocation rate | mean tool calls "
        "| retrieved recall (model's queries) | reply recall |"
    )
    print("|---|---|---|---|---|---|---|")
    for s in systems:
        rows = data[s]["rows"]
        n = len(rows)
        inv = sum(1 for r in rows if r["invoked"])
        print(
            f"| {s} | {n} | {_f(_mean([r['direct_recall'] for r in rows]))} | {inv}/{n} "
            f"| {_f(_mean([r['tool_calls'] for r in rows]))} "
            f"| {_f(_mean([r['retrieved_recall'] for r in rows]))} "
            f"| {_f(_mean([r['reply_recall'] for r in rows]))} |"
        )
    cbr = cb["rows"]
    print(
        f"| closed-book (no memory) | {len(cbr)} | — | — | — | — "
        f"| {_f(_mean([r['reply_recall'] for r in cbr]))} |"
    )

    base = systems[0]
    print(f"\n### Paired difference from `{base}` (direct retrieval recall, same questions)\n")
    print("| system | n | mean difference | 95% CI (paired bootstrap, 10,000 resamples) |")
    print("|---|---|---|---|")
    by_id = {s: {r["id"]: r["direct_recall"] for r in data[s]["rows"]} for s in systems}
    ids = [r["id"] for r in data[base]["rows"]]
    for s in systems[1:]:
        m, lo, hi = paired_bootstrap_ci([by_id[s][i] for i in ids], [by_id[base][i] for i in ids])
        print(f"| {s} | {len(ids)} | {m:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")

    print("\n### Direct retrieval recall by question category\n")
    cats = sorted({r.get("sme_category") or "?" for r in data[systems[0]]["rows"]})
    print("| category | n | " + " | ".join(systems) + " |")
    print("|---|---|" + "---|" * len(systems))
    for c in cats:
        vals = []
        n = 0
        for s in systems:
            rr = [
                r["direct_recall"] for r in data[s]["rows"] if (r.get("sme_category") or "?") == c
            ]
            n = len(rr)
            vals.append(_f(_mean(rr)))
        print(f"| {c} | {n} | " + " | ".join(vals) + " |")

    if dedup:
        keep = {r["id"] for r in dedup["rows"] if not r["affected"]}
        print("\n### mcp-memory-service dedup: questions whose gold chunks all survived\n")
        print(
            f"{dedup['dropped']} of {dedup['produced_chunks']} chunks were rejected at ingest; "
            f"{dedup['affected_questions']} of {dedup['questions']} questions had at least one gold "
            f"chunk among them (gold = a chunk containing an expected source; an upper count); "
            f"{dedup['questions_with_unreachable_sources']} questions lost every stored copy of an "
            f"expected source.\n"
        )
        print(
            "| system | direct, all (n) | direct, survived subset (n) | retrieved, all (n) "
            "| retrieved, survived subset (n) |"
        )
        print("|---|---|---|---|---|")
        for s in systems:
            rows = data[s]["rows"]
            sub = [r for r in rows if r["id"] in keep]
            print(
                f"| {s} | {_f(_mean([r['direct_recall'] for r in rows]))} ({len(rows)}) "
                f"| {_f(_mean([r['direct_recall'] for r in sub]))} ({len(sub)}) "
                f"| {_f(_mean([r['retrieved_recall'] for r in rows]))} ({len(rows)}) "
                f"| {_f(_mean([r['retrieved_recall'] for r in sub]))} ({len(sub)}) |"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
