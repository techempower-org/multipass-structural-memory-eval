"""The cohort's helper scripts: bootstrap CI and the vault → session converter."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


table = _load("cat9_cohort_table")
vault = _load("vault_to_claude_sessions")


def test_bootstrap_identical_systems_is_zero():
    a = [0.0, 0.5, 1.0, 1.0, 0.3]
    assert table.paired_bootstrap_ci(a, a) == (0.0, 0.0, 0.0)


def test_bootstrap_constant_shift_has_a_point_ci():
    a = [1.0] * 10
    b = [0.5] * 10
    m, lo, hi = table.paired_bootstrap_ci(a, b)
    assert (m, lo, hi) == (0.5, 0.5, 0.5)


def test_bootstrap_ci_brackets_the_mean_and_is_reproducible():
    a = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1]
    b = [0, 0, 1, 0, 0, 1, 1, 0, 1, 0]
    first = table.paired_bootstrap_ci(a, b)
    assert first == table.paired_bootstrap_ci(a, b)
    m, lo, hi = first
    assert lo <= m <= hi and lo < hi


def test_bootstrap_refuses_unpaired_input():
    with pytest.raises(ValueError):
        table.paired_bootstrap_ci([1.0], [1.0, 0.0])


def test_pack_blocks_respects_the_cap_and_loses_no_text():
    paras = [f"para {i} " + "x" * 300 for i in range(12)] + ["y" * 4500]
    text = "\n\n".join(paras)
    blocks = vault.pack_blocks(text, 2000)
    assert all(len(b) <= 2000 for b in blocks)
    joined = "".join(b.replace("\n\n", "") for b in blocks)
    assert joined == "".join(paras)


def test_converter_is_deterministic_and_claude_shaped(tmp_path):
    v = tmp_path / "vault" / "topic"
    v.mkdir(parents=True)
    (v / "note.md").write_text(
        "# Title\n\nFirst paragraph.\n\nSecond paragraph.\n", encoding="utf-8"
    )
    outs = []
    for run in ("a", "b"):
        out = tmp_path / run
        assert vault.main(["--vault", str(tmp_path / "vault"), "--out", str(out)]) == 0
        files = sorted(out.glob("*.jsonl"))
        assert len(files) == 1
        outs.append(files[0].read_bytes())
    assert outs[0] == outs[1]
    entries = [json.loads(line) for line in outs[0].decode().splitlines()]
    assert [e["type"] for e in entries] == ["user", "assistant"]
    assert entries[0]["message"]["content"] == "Record the note topic/note.md."
    assert entries[1]["parentUuid"] == entries[0]["uuid"]
    assert entries[1]["message"]["content"][0]["text"].startswith("# Title")
    assert len({e["sessionId"] for e in entries}) == 1


cohort = _load("cat9_local_cohort")


def _write_chunk(d, arm, start, end, rows, **extra):
    d.mkdir(parents=True, exist_ok=True)
    body = {
        "arm": arm,
        "range": [start, end],
        "common": {"corpus": "c", "model": "m"},
        "started_utc": "s",
        "finished_utc": "f",
        "seconds": 1.0,
        "model_requests": len(rows),
        "rows": rows,
        **extra,
    }
    (d / cohort._chunk_name(arm, start, end)).write_text(json.dumps(body))


def _sys_row(i):
    return {
        "id": f"q{i}",
        "invoked": True,
        "tool_calls": 1,
        "retrieved_recall": 1.0,
        "reply_recall": 0.5,
        "direct_recall": 1.0,
        "direct_error": None,
        "error": None,
    }


def _args(tmp_path):
    return type("A", (), {"out_dir": str(tmp_path), "system": ["flat=flat:/x:coll"]})()


def test_merge_joins_contiguous_chunks(tmp_path):
    d = tmp_path / "chunks"
    _write_chunk(
        d,
        "closed-book",
        0,
        2,
        [
            {"id": "q0", "reply_recall": 1.0, "error": None},
            {"id": "q1", "reply_recall": 0.0, "error": None},
        ],
    )
    _write_chunk(d, "closed-book", 2, 3, [{"id": "q2", "reply_recall": 0.5, "error": None}])
    _write_chunk(d, "flat", 0, 1, [_sys_row(0)], kind="flat", cat9b={"total_probes": 0})
    _write_chunk(d, "flat", 1, 3, [_sys_row(1), _sys_row(2)], kind="flat")
    assert cohort.merge(_args(tmp_path), 3) == 0
    flat = json.loads((tmp_path / "flat.json").read_text())
    assert [r["id"] for r in flat["rows"]] == ["q0", "q1", "q2"]
    assert flat["cat9b"] == {"total_probes": 0} and len(flat["chunks"]) == 2
    cb = json.loads((tmp_path / "closed_book.json").read_text())
    assert cb["mean_reply_recall"] == 0.5
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["model_requests"] == 6


def test_merge_refuses_a_gap(tmp_path, capsys):
    d = tmp_path / "chunks"
    _write_chunk(d, "closed-book", 0, 3, [{"id": "q", "reply_recall": 1.0, "error": None}] * 3)
    _write_chunk(d, "flat", 0, 1, [_sys_row(0)], kind="flat")
    _write_chunk(d, "flat", 2, 3, [_sys_row(2)], kind="flat")
    assert cohort.merge(_args(tmp_path), 3) == 3
    assert "gap or overlap at question 1" in capsys.readouterr().err
    assert not (tmp_path / "flat.json").exists()


def test_merge_refuses_a_short_arm(tmp_path, capsys):
    d = tmp_path / "chunks"
    _write_chunk(d, "closed-book", 0, 3, [{"id": "q", "reply_recall": 1.0, "error": None}] * 3)
    _write_chunk(d, "flat", 0, 2, [_sys_row(0), _sys_row(1)], kind="flat")
    assert cohort.merge(_args(tmp_path), 3) == 3
    assert "covers 0..2 of 3" in capsys.readouterr().err


def test_an_existing_chunk_is_skipped_without_opening_anything(tmp_path, capsys):
    d = tmp_path / "chunks"
    _write_chunk(d, "flat", 0, 1, [_sys_row(0)], kind="flat")
    args = _args(tmp_path)
    path = cohort.run_chunk(args, {}, [{"id": "q0", "text": "t"}], "flat", 0, 1)
    assert path.name == "flat__000-001.json"
    assert "skip flat__000-001.json" in capsys.readouterr().out
