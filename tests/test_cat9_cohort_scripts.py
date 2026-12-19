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


def _write_chunk(d, arm, start, end, rows, n=3, **extra):
    """A finished chunk made with ``_args``'s settings over ``_questions(n)``."""
    d.mkdir(parents=True, exist_ok=True)
    body = {
        "arm": arm,
        "range": [start, end],
        "common": cohort._settings(_args(d), {}, _questions(n)),
        "system": None if arm == "closed-book" else ["flat", "/x", "coll"],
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
    a = _Args(tmp_path)
    a.system = ["flat=flat:/x:coll"]
    return a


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
    assert cohort.merge(_args(tmp_path), {}, _questions(3)) == 0
    flat = json.loads((tmp_path / "flat.json").read_text())
    assert [r["id"] for r in flat["rows"]] == ["q0", "q1", "q2"]
    assert flat["cat9b"] == {"total_probes": 0} and len(flat["chunks"]) == 2
    cb = json.loads((tmp_path / "closed_book.json").read_text())
    assert cb["mean_reply_recall"] == 0.5
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["model_requests"] == 6


def _cb_rows(start, end):
    return [{"id": f"q{i}", "reply_recall": 1.0, "error": None} for i in range(start, end)]


def test_merge_refuses_a_gap(tmp_path, capsys):
    d = tmp_path / "chunks"
    _write_chunk(d, "closed-book", 0, 3, _cb_rows(0, 3))
    _write_chunk(d, "flat", 0, 1, [_sys_row(0)], kind="flat")
    _write_chunk(d, "flat", 2, 3, [_sys_row(2)], kind="flat")
    assert cohort.merge(_args(tmp_path), {}, _questions(3)) == 3
    assert "gap or overlap at question 1" in capsys.readouterr().err
    assert not (tmp_path / "flat.json").exists()


def test_merge_refuses_a_short_arm(tmp_path, capsys):
    d = tmp_path / "chunks"
    _write_chunk(d, "closed-book", 0, 3, _cb_rows(0, 3))
    _write_chunk(d, "flat", 0, 2, [_sys_row(0), _sys_row(1)], kind="flat")
    assert cohort.merge(_args(tmp_path), {}, _questions(3)) == 3
    assert "covers 0..2 of 3" in capsys.readouterr().err


def test_an_existing_chunk_is_skipped_without_opening_anything(tmp_path, capsys):
    d = tmp_path / "chunks"
    args = _Args(tmp_path)
    args.system = ["flat=flat:/x:coll"]
    qs = [{"id": "q0", "text": "t"}]
    _write_chunk(
        d,
        "flat",
        0,
        1,
        [_sys_row(0)],
        kind="flat",
        common=cohort._settings(args, {}, qs),
        system=["flat", "/x", "coll"],
    )
    path = cohort.run_chunk(args, {}, qs, "flat", 0, 1)
    assert path.name == "flat__000-001.json"
    assert "skip flat__000-001.json" in capsys.readouterr().out


def _questions(n):
    return [{"id": f"q{i}", "text": f"question {i}", "expected_sources": ["x"]} for i in range(n)]


def _good_chunk(d, arm, start, end, qs, **over):
    rows = [{"id": q["id"], "reply_recall": 1.0, "error": None} for q in qs[start:end]]
    body = {
        "arm": arm,
        "range": [start, end],
        "common": {},
        "started_utc": "s",
        "finished_utc": "f",
        "seconds": 1.0,
        "model_requests": 0,
        "rows": rows,
    }
    body.update(over)
    d.mkdir(parents=True, exist_ok=True)
    path = d / cohort._chunk_name(arm, start, end)
    path.write_text(json.dumps(body))
    return path


@pytest.mark.parametrize(
    "case",
    ["complete", "short", "no_marker", "error_row", "bad_json", "wrong_ids", "wrong_range"],
)
def test_chunk_complete_only_accepts_a_finished_chunk(tmp_path, case):
    qs = _questions(4)
    path = _good_chunk(tmp_path, "closed-book", 0, 4, qs)
    body = json.loads(path.read_text())
    if case == "short":
        body["rows"] = body["rows"][:3]
    elif case == "no_marker":
        body.pop("finished_utc")
    elif case == "error_row":
        body["rows"][2]["error"] = "TimeoutError"
    elif case == "wrong_ids":
        body["rows"][1]["id"] = "q9"
    elif case == "wrong_range":
        body["range"] = [0, 3]
    path.write_text("{" if case == "bad_json" else json.dumps(body))
    ok, why = cohort.chunk_complete(path, qs, 0, 4)
    assert ok is (case == "complete"), why


class _Args:
    def __init__(self, out_dir):
        self.out_dir = str(out_dir)
        self.ollama_url = "http://127.0.0.1:9"
        self.corpus_label = "c"
        self.questions_label = "q.yaml"
        self.questions = "q.yaml"
        self.model = "m"
        self.n_results = 5
        self.max_chars = 4000
        self.max_turns = 4
        self.note = []
        self.system = []


def test_a_partial_chunk_is_rerun_and_kept_aside(tmp_path, monkeypatch):
    qs = _questions(4)
    partial = _good_chunk(tmp_path / "chunks", "closed-book", 0, 4, qs)
    body = json.loads(partial.read_text())
    body["rows"] = body["rows"][:2]  # a job killed mid-chunk
    body.pop("finished_utc")
    partial.write_text(json.dumps(body))
    monkeypatch.setattr(cohort, "closed_book_answer", lambda client, model, text: "x")
    monkeypatch.setattr(cohort, "_model_digest", lambda url, model: None)
    monkeypatch.setattr(cohort, "_versions", lambda url: {})
    path = cohort.run_chunk(_Args(tmp_path), {"version": "v"}, qs, "closed-book", 0, 4)
    ok, why = cohort.chunk_complete(path, qs, 0, 4)
    assert ok, why
    aside = list((tmp_path / "chunks").glob("closed-book__000-004.json.incomplete-*"))
    assert len(aside) == 1 and len(json.loads(aside[0].read_text())["rows"]) == 2


def test_check_chunk_flag_exit_codes(tmp_path, capsys):
    qfile = tmp_path / "q.yaml"
    qfile.write_text(
        "questions:\n"
        + "".join(f"- id: q{i}\n  text: t{i}\n  expected_sources: [x]\n" for i in range(4))
    )
    base = [
        "--questions",
        str(qfile),
        "--system",
        "flat=flat:/x:c",
        "--model",
        "m",
        "--out-dir",
        str(tmp_path),
        "--arm",
        "closed-book",
        "--range",
        "0:4",
        "--check-chunk",
    ]
    assert cohort.main(base) == 1  # missing
    made = _Args(tmp_path)
    made.questions, made.questions_label, made.corpus_label = str(qfile), "", ""
    qs = cohort.yaml.safe_load(qfile.read_text())["questions"]
    path = _good_chunk(
        tmp_path / "chunks", "closed-book", 0, 4, qs, common=cohort._settings(made, {}, qs)
    )
    assert cohort.main(base) == 0  # complete
    made.model = "another"
    _good_chunk(tmp_path / "chunks", "closed-book", 0, 4, qs, common=cohort._settings(made, {}, qs))
    assert cohort.main(base) == 1  # complete, but made with another model
    made.model = "m"
    path = _good_chunk(
        tmp_path / "chunks", "closed-book", 0, 4, qs, common=cohort._settings(made, {}, qs)
    )
    body = json.loads(path.read_text())
    body["rows"] = body["rows"][:1]
    path.write_text(json.dumps(body))
    assert cohort.main(base) == 1  # partial
    assert "closed-book__000-004.json" in capsys.readouterr().out


# ---- experiment identity: resume and merge (review round 1) ------------------------


def _cb_args(tmp_path, **over):
    a = _Args(tmp_path)
    for k, v in over.items():
        setattr(a, k, v)
    return a


def _closed_book_stubs(monkeypatch, digest=None):
    monkeypatch.setattr(cohort, "closed_book_answer", lambda client, model, text: "x")
    monkeypatch.setattr(cohort, "_model_digest", lambda url, model: digest)
    monkeypatch.setattr(cohort, "_versions", lambda url: {})


def test_a_finished_chunk_from_another_model_is_rerun_not_resumed(tmp_path, monkeypatch, capsys):
    qs = _questions(4)
    _closed_book_stubs(monkeypatch)
    first = cohort.run_chunk(
        _cb_args(tmp_path, model="model-a"), {"version": "v"}, qs, "closed-book", 0, 4
    )
    capsys.readouterr()
    again = cohort.run_chunk(
        _cb_args(tmp_path, model="model-b"), {"version": "v"}, qs, "closed-book", 0, 4
    )
    out = capsys.readouterr().out
    assert "made with other settings (model)" in out and "skip" not in out
    assert json.loads(again.read_text())["common"]["model"] == "model-b"
    aside = list(first.parent.glob("closed-book__000-004.json.incomplete-*"))
    assert len(aside) == 1 and json.loads(aside[0].read_text())["common"]["model"] == "model-a"


def test_a_finished_chunk_with_the_same_settings_is_resumed(tmp_path, monkeypatch, capsys):
    qs = _questions(4)
    _closed_book_stubs(monkeypatch)
    cohort.run_chunk(_cb_args(tmp_path), {"version": "v"}, qs, "closed-book", 0, 4)
    capsys.readouterr()
    cohort.run_chunk(_cb_args(tmp_path), {"version": "v"}, qs, "closed-book", 0, 4)
    assert "skip closed-book__000-004.json" in capsys.readouterr().out


def test_a_finished_system_chunk_records_its_system_and_is_resumed(tmp_path, monkeypatch, capsys):
    qs = _questions(3)
    _closed_book_stubs(monkeypatch)
    opened = []

    class _Adapter:
        def close(self):
            pass

    monkeypatch.setattr(cohort, "_open_adapter", lambda *a: opened.append(a) or _Adapter())
    monkeypatch.setattr(
        cohort,
        "_system_rows",
        lambda adapter, client, args, part: [
            {"id": q["id"], "error": None, "direct_error": None} for q in part
        ],
    )
    args = _cb_args(tmp_path, system=["flat=flat:/x:coll"])
    path = cohort.run_chunk(args, {"version": "v"}, qs, "flat", 1, 3)
    assert json.loads(path.read_text())["system"] == ["flat", "/x", "coll"]
    capsys.readouterr()
    cohort.run_chunk(args, {"version": "v"}, qs, "flat", 1, 3)
    assert "skip flat__001-003.json" in capsys.readouterr().out
    assert len(opened) == 1


def test_a_chunk_for_another_system_path_is_not_resumed(tmp_path):
    qs = [{"id": "q0", "text": "t"}]
    args = _cb_args(tmp_path, system=["flat=flat:/new:coll"])
    _write_chunk(
        tmp_path / "chunks",
        "flat",
        0,
        1,
        [_sys_row(0)],
        common=cohort._settings(args, {}, qs),
        system=["flat", "/old", "coll"],
    )
    path = tmp_path / "chunks" / "flat__000-001.json"
    ok, why = cohort.chunk_complete(path, qs, 0, 1, cohort._identity(args, {}, qs, "flat"))
    assert not ok and why == "made with other settings (system)"


def _run_all(tmp_path, monkeypatch, qs, ranges, model_for=None, digest_for=None):
    """Closed-book chunks over ``ranges`` (and nothing else), each with its own model/digest."""
    for i, (a, b) in enumerate(ranges):
        _closed_book_stubs(monkeypatch, digest=(digest_for or {}).get(i))
        args = _cb_args(tmp_path, model=(model_for or {}).get(i, "m"))
        cohort.run_chunk(args, {"version": "v"}, qs, "closed-book", a, b)


def test_merge_refuses_chunks_from_two_models_and_writes_nothing(tmp_path, monkeypatch, capsys):
    qs = _questions(4)
    _run_all(tmp_path, monkeypatch, qs, [(0, 2), (2, 4)], model_for={1: "model-b"})
    assert cohort.merge(_cb_args(tmp_path), {}, qs) == 3
    err = capsys.readouterr().err
    assert "closed-book__002-004.json cannot be merged (made with other settings (model))" in err
    assert not (tmp_path / "closed_book.json").exists()


def test_merge_refuses_chunks_from_two_model_digests(tmp_path, monkeypatch, capsys):
    qs = _questions(4)
    _run_all(tmp_path, monkeypatch, qs, [(0, 2), (2, 4)], digest_for={0: "sha-1", 1: "sha-2"})
    assert cohort.merge(_cb_args(tmp_path), {}, qs) == 3
    assert "2 different model digests" in capsys.readouterr().err
    assert not (tmp_path / "summary.json").exists()


def test_merge_accepts_an_unknown_digest_next_to_a_known_one(tmp_path, monkeypatch):
    qs = _questions(4)
    _run_all(tmp_path, monkeypatch, qs, [(0, 2), (2, 4)], digest_for={0: "sha-1"})
    assert cohort.merge(_cb_args(tmp_path), {}, qs) == 0


def test_merge_refuses_an_arm_made_with_other_settings_than_the_run(tmp_path, monkeypatch, capsys):
    qs = [{"id": "q0", "text": "t"}]
    _run_all(tmp_path, monkeypatch, qs, [(0, 1)])
    args = _cb_args(tmp_path, system=["flat=flat:/x:coll"], max_turns=9)
    _write_chunk(
        tmp_path / "chunks",
        "flat",
        0,
        1,
        [_sys_row(0)],
        common=cohort._settings(args, {"version": "v"}, qs),
        system=["flat", "/x", "coll"],
    )
    assert cohort.merge(args, {}, qs) == 3
    err = capsys.readouterr().err
    assert (
        "closed-book__000-001.json cannot be merged (made with other settings (max_turns))" in err
    )


@pytest.mark.parametrize("case", ["error_row", "no_marker", "wrong_ids"])
def test_merge_refuses_an_unfinished_chunk_and_writes_nothing(tmp_path, capsys, case):
    d = tmp_path / "chunks"
    rows = _cb_rows(0, 3)
    extra = {}
    if case == "error_row":
        rows[1]["error"] = "TimeoutError"  # a closed-book request that timed out
    elif case == "wrong_ids":
        rows[2]["id"] = "q9"
    _write_chunk(d, "closed-book", 0, 3, rows, **extra)
    if case == "no_marker":
        p = d / cohort._chunk_name("closed-book", 0, 3)
        body = json.loads(p.read_text())
        body.pop("finished_utc")
        p.write_text(json.dumps(body))
    _write_chunk(d, "flat", 0, 3, [_sys_row(i) for i in range(3)], kind="flat")
    assert cohort.merge(_args(tmp_path), {}, _questions(3)) == 3
    assert "closed-book__000-003.json cannot be merged" in capsys.readouterr().err
    assert not any(tmp_path.glob("*.json"))


def test_merge_refuses_an_unreadable_chunk(tmp_path, capsys):
    d = tmp_path / "chunks"
    d.mkdir()
    (d / cohort._chunk_name("closed-book", 0, 3)).write_text("{")
    assert cohort.merge(_args(tmp_path), {}, _questions(3)) == 3
    assert "is unreadable (JSONDecodeError)" in capsys.readouterr().err


# ---- --max-chars (review round 1) -------------------------------------------------


@pytest.mark.parametrize("cap", [0, -1])
def test_pack_blocks_refuses_a_cap_below_one(cap):
    # Empty text: refused before any splitting. (With text, a version without the
    # check never returns, which would hang the suite instead of failing it.)
    with pytest.raises(ValueError, match="at least 1"):
        vault.pack_blocks("", cap)


@pytest.mark.parametrize("cap", ["0", "-5"])
def test_converter_refuses_max_chars_below_one(tmp_path, capsys, cap):
    (tmp_path / "v").mkdir()
    (tmp_path / "v" / "n.md").write_text("")  # empty: see test_pack_blocks_refuses_a_cap_below_one
    with pytest.raises(SystemExit) as exc:
        vault.main(
            ["--vault", str(tmp_path / "v"), "--out", str(tmp_path / "o"), "--max-chars", cap]
        )
    assert exc.value.code == 2
    assert "must be at least 1" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


# ---- review round 2 --------------------------------------------------------------


def test_two_archives_in_one_second_are_both_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(cohort.time, "time", lambda: 1_700_000_000.0)
    path = tmp_path / "flat__000-004.json"
    kept = []
    for body in ("first", "second", "third"):
        path.write_text(body)
        kept.append(cohort._move_aside(path))
    assert not path.exists()
    assert [p.read_text() for p in kept] == ["first", "second", "third"]
    assert [p.name for p in kept] == [
        "flat__000-004.json.incomplete-1700000000",
        "flat__000-004.json.incomplete-1700000000-1",
        "flat__000-004.json.incomplete-1700000000-2",
    ]


class _Result:
    def __init__(self, context_string="", error=None):
        self.context_string, self.error = context_string, error


def test_a_no_hit_direct_query_is_an_empty_retrieval_not_an_error():
    d = cohort._direct_reading(_Result(error="NO_RESULTS"), ["src.md"], 4000)
    assert d == {"recall": 0.0, "error": None, "empty": True}


@pytest.mark.parametrize(
    "error", ["TIMEOUT: 30s", "CLI_ERROR rc=2: boom", "MCP_TOOL_ERROR: locked"]
)
def test_a_failed_direct_query_stays_an_error(error):
    d = cohort._direct_reading(_Result(error=error), ["src.md"], 4000)
    assert d["error"] == error and d["empty"] is False


def test_a_hit_is_scored_on_the_cut_context():
    d = cohort._direct_reading(_Result(context_string="x" * 10 + "src.md"), ["src.md"], 10)
    assert d == {"recall": 0.0, "error": None, "empty": False}
    d = cohort._direct_reading(_Result(context_string="see src.md"), ["src.md"], 4000)
    assert d == {"recall": 1.0, "error": None, "empty": False}


def test_a_chunk_with_a_no_hit_row_is_finished(tmp_path):
    qs = _questions(2)
    rows = [_sys_row(0), {**_sys_row(1), "direct_recall": 0.0, "direct_empty": True}]
    path = _good_chunk(tmp_path, "flat", 0, 2, qs, rows=rows)
    assert cohort.chunk_complete(path, qs, 0, 2) == (True, "complete")


# ---- review round 3 --------------------------------------------------------------


def test_merge_refuses_chunks_made_with_another_model_than_requested(tmp_path, monkeypatch, capsys):
    qs = _questions(4)
    _run_all(tmp_path, monkeypatch, qs, [(0, 2), (2, 4)], model_for={0: "model-a", 1: "model-a"})
    assert cohort.merge(_cb_args(tmp_path, model="model-b"), {}, qs) == 3
    assert "made with other settings (model)" in capsys.readouterr().err
    assert not any(tmp_path.glob("*.json"))


def test_a_finished_chunk_for_edited_questions_is_rerun(tmp_path, monkeypatch, capsys):
    qs = _questions(4)
    _closed_book_stubs(monkeypatch)
    cohort.run_chunk(_cb_args(tmp_path), {"version": "v"}, qs, "closed-book", 0, 4)
    capsys.readouterr()
    edited = [dict(q) for q in qs]
    edited[1]["text"] = "an edited question under the same id"
    cohort.run_chunk(_cb_args(tmp_path), {"version": "v"}, edited, "closed-book", 0, 4)
    assert "made with other settings (questions_digest)" in capsys.readouterr().out


def test_merge_refuses_chunks_for_other_expected_sources(tmp_path, monkeypatch, capsys):
    qs = _questions(4)
    _run_all(tmp_path, monkeypatch, qs, [(0, 4)])
    edited = [dict(q) for q in qs]
    edited[3]["expected_sources"] = ["y"]
    assert cohort.merge(_cb_args(tmp_path), {}, edited) == 3
    assert "made with other settings (questions_digest)" in capsys.readouterr().err
    assert not any(tmp_path.glob("*.json"))


# ---- an interrupted merge (review: architecture finding) ---------------------------


def _mergeable(tmp_path):
    d = tmp_path / "chunks"
    _write_chunk(d, "closed-book", 0, 3, _cb_rows(0, 3))
    _write_chunk(d, "flat", 0, 3, [_sys_row(i) for i in range(3)], kind="flat")


def test_an_interrupted_merge_leaves_no_summary(tmp_path, monkeypatch):
    _mergeable(tmp_path)
    (tmp_path / "summary.json").write_text('{"systems": [{"system": "flat"}]}')  # an older merge's
    real = cohort._write_atomic
    calls = []

    def write_then_fail(path, obj):
        calls.append(path.name)
        if len(calls) == 2:  # closed_book.json written, then the first system reading fails
            raise OSError("disk full")
        real(path, obj)

    monkeypatch.setattr(cohort, "_write_atomic", write_then_fail)
    with pytest.raises(OSError, match="disk full"):
        cohort.merge(_args(tmp_path), {}, _questions(3))
    assert calls == ["closed_book.json", "flat.json"]
    assert not (tmp_path / "summary.json").exists()


def test_a_finished_merge_writes_the_summary_last(tmp_path, monkeypatch):
    _mergeable(tmp_path)
    real = cohort._write_atomic
    calls = []
    monkeypatch.setattr(cohort, "_write_atomic", lambda p, o: (calls.append(p.name), real(p, o)))
    assert cohort.merge(_args(tmp_path), {}, _questions(3)) == 0
    assert calls == ["closed_book.json", "flat.json", "summary.json"]


def test_the_table_refuses_a_directory_without_a_summary(tmp_path, capsys):
    (tmp_path / "closed_book.json").write_text("{}")
    assert table.main([str(tmp_path)]) == 3
    assert "summary.json is missing" in capsys.readouterr().err
