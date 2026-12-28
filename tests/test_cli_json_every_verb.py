"""--json on every sme-eval verb (#266).

Every verb takes ``--json``. A verb that builds a JSON report (native) prints that report on stdout when ``--json`` has
no PATH (or ``-``), its human text on stderr; ``--json PATH`` still writes the file. A verb that prints text only
(envelope) answers ``--json`` with one document: ``{"command", "ok", "exit_code", "output": [lines]}``. The verb's
exit code is never changed.

The two sets below are this test's own: a verb added to the parser fails ``test_every_verb_is_placed`` until it is
put in one of them (and in ``sme.cli``'s matching set).
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import sys
from unittest.mock import patch

import pytest

import sme.cli as cli

NATIVE = {
    "analyze", "retrieve", "cat8", "cat4", "check", "cat5", "cat3", "cat6", "cat2c", "cat9",
    "candidate-strategy", "longmemeval",
}  # fmt: skip
ENVELOPE = {"compile-wiki"}


class _Stop(BaseException):
    pass


def _real_parser() -> argparse.ArgumentParser:
    """The CLI's own parser, as main() builds it, taken before anything runs."""
    got = {}

    def grab(self, *a, **k):
        got["p"] = self
        raise _Stop

    with patch.object(argparse.ArgumentParser, "parse_args", grab):
        with pytest.raises(_Stop):
            cli.main([])
    return got["p"]


PARSER = _real_parser()
VERBS = {
    name: child
    for a in PARSER._actions
    if isinstance(a, argparse._SubParsersAction)
    for name, child in a.choices.items()
}


@pytest.fixture(autouse=True)
def _in_a_temporary_directory(tmp_path, monkeypatch):
    # a broken routing writes the report to a file named "-" in the working directory: never in the repo's
    monkeypatch.chdir(tmp_path)


def _dummy_args(verb: str) -> list[str]:
    """Values for the verb's required options, enough for it to parse."""
    argv = []
    for a in VERBS[verb]._actions:
        if a.required and a.option_strings:
            argv += [a.option_strings[0], str(a.choices[0]) if a.choices else "x"]
    return argv


def _handler_name(verb: str) -> str:
    return VERBS[verb].get_default("func").__name__


def test_every_verb_is_placed():
    assert not NATIVE & ENVELOPE
    assert set(VERBS) == NATIVE | ENVELOPE, "a verb was added without --json placement"


def test_the_code_places_them_the_same_way():
    assert set(cli._JSON_NATIVE) == NATIVE
    assert set(cli._JSON_ENVELOPE) == ENVELOPE


@pytest.mark.parametrize("verb", sorted(NATIVE | ENVELOPE))
def test_every_verb_takes_json_with_no_path(verb):
    args = PARSER.parse_args([verb, *_dummy_args(verb), "--json"])
    assert str(args.json) == "-"
    args = PARSER.parse_args([verb, *_dummy_args(verb), "--json", "-"])
    assert str(args.json) == "-"


@pytest.mark.parametrize("verb", sorted(NATIVE))
def test_a_native_verb_writes_its_report_to_the_json_path(verb):
    # what the stdout mode relies on: the handler writes its report to args.json (one site or more), as before
    # (directly, or through a name it took from args.json first: longmemeval's out_path)
    tree = ast.parse(inspect.getsource(getattr(cli, _handler_name(verb))))
    reads = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "json" and ast.unparse(n.value) == "args"]
    writes = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "write_text"]
    assert reads and writes, f"{_handler_name(verb)} no longer writes its report to the --json path"


def _stub(verb, report, rc=0, write=True):
    """A native handler's shape: human text on stdout, the report to args.json, its own exit code."""

    def handler(args):
        print(f"{verb}: human text")
        if write and args.json:
            from pathlib import Path

            Path(args.json).write_text(json.dumps(report, indent=2))
        return rc

    handler.__name__ = _handler_name(verb)
    return handler


@pytest.mark.parametrize("verb", sorted(NATIVE))
def test_a_native_verb_prints_its_report_on_stdout(verb, capsys):
    report = {"verb": verb, "score": 0.5}
    with patch.object(cli, _handler_name(verb), _stub(verb, report, rc=3)):
        rc = cli.main([verb, *_dummy_args(verb), "--json"])
    out, err = capsys.readouterr()
    assert rc == 3  # the verb's own exit code
    assert json.loads(out) == report  # exactly one document, the report itself
    assert f"{verb}: human text" in err and "human text" not in out


@pytest.mark.parametrize("verb", sorted(ENVELOPE))
def test_a_text_only_verb_answers_with_one_envelope(verb, capsys):
    def handler(args):
        print("line one")
        print("line two")
        return 1

    handler.__name__ = _handler_name(verb)
    with patch.object(cli, _handler_name(verb), handler):
        rc = cli.main([verb, *_dummy_args(verb), "--json"])
    out, err = capsys.readouterr()
    assert rc == 1
    assert json.loads(out) == {"command": verb, "ok": False, "exit_code": 1, "output": ["line one", "line two"]}
    assert "line one" in err


def test_a_text_only_verb_refuses_a_json_path(capsys):
    with pytest.raises(SystemExit) as e:
        PARSER.parse_args(["compile-wiki", *_dummy_args("compile-wiki"), "--json", "out.json"])
    assert e.value.code == 2


def test_a_native_verb_that_writes_no_report_answers_with_the_envelope(capsys):
    with patch.object(cli, "cmd_cat9", _stub("cat9", {}, rc=2, write=False)):
        rc = cli.main(["cat9", *_dummy_args("cat9"), "--json"])
    out, _ = capsys.readouterr()
    assert rc == 2
    assert json.loads(out) == {"command": "cat9", "ok": False, "exit_code": 2, "output": ["cat9: human text"]}


def test_an_exception_is_one_envelope_and_exit_1(capsys):
    def boom(args):
        print("started")
        raise RuntimeError("the adapter is down")

    boom.__name__ = "cmd_cat3"
    with patch.object(cli, "cmd_cat3", boom):
        rc = cli.main(["cat3", *_dummy_args("cat3"), "--json"])
    out, err = capsys.readouterr()
    doc = json.loads(out)
    assert rc == 1 and doc["ok"] is False and doc["exit_code"] == 1
    assert doc["error"] == "RuntimeError: the adapter is down" and doc["output"] == ["started"]
    assert "Traceback" in err


def test_a_json_path_is_written_as_before(tmp_path, capsys):
    path = tmp_path / "r.json"
    with patch.object(cli, "cmd_cat6", _stub("cat6", {"a": 1})):
        rc = cli.main(["cat6", *_dummy_args("cat6"), "--json", str(path)])
    out, _ = capsys.readouterr()
    assert rc == 0 and json.loads(path.read_text()) == {"a": 1}
    assert "cat6: human text" in out  # the text stays on stdout when the report goes to a file


def test_without_json_the_text_is_unchanged(capsys):
    with patch.object(cli, "cmd_cat6", _stub("cat6", {"a": 1})):
        rc = cli.main(["cat6", *_dummy_args("cat6")])
    out, _ = capsys.readouterr()
    assert rc == 0 and out == "cat6: human text\n"


def _questions(recalls):
    return {
        "questions": [
            {"id": f"q{i}", "min_hops": 2, "recall": r, "hit": r > 0, "tokens": 10, "correct": r >= 1.0}
            for i, r in enumerate(recalls)
        ]
    }


def test_cat2c_end_to_end_stdout_is_the_same_report_as_the_file(tmp_path, capsys):
    # the real handler, no stub: what --json prints on stdout is what --json PATH writes, byte for byte
    graph = tmp_path / "graph.json"
    flat = tmp_path / "flat.json"
    graph.write_text(json.dumps(_questions([1.0, 0.5, 0.0])))
    flat.write_text(json.dumps(_questions([0.5, 0.0, 0.0])))
    path = tmp_path / "report.json"
    assert cli.main(["cat2c", "--graph", str(graph), "--flat", str(flat), "--json", str(path)]) == 0
    capsys.readouterr()
    assert cli.main(["cat2c", "--graph", str(graph), "--flat", str(flat), "--json"]) == 0
    out, err = capsys.readouterr()
    assert out == path.read_text() + ("" if path.read_text().endswith("\n") else "\n")
    assert json.loads(out)  # one document
    assert err.strip()  # the scorecard text went to stderr
    assert "JSON report written to stdout" in err and "sme-eval-json-" not in err  # not the deleted temporary file


# ── review round 1 (bot review at 736b5f0) ──────────────────────────


def test_a_string_system_exit_keeps_its_message(capsys):
    # sys.exit("unknown adapter: x"): Python prints the message (stderr) and exits 1; the envelope keeps it too
    def handler(args):
        raise SystemExit("unknown adapter: nonexistent")

    handler.__name__ = "cmd_cat3"
    with patch.object(cli, "cmd_cat3", handler):
        rc = cli.main(["cat3", *_dummy_args("cat3"), "--json"])
    out, err = capsys.readouterr()
    assert rc == 1
    assert json.loads(out) == {"command": "cat3", "ok": False, "exit_code": 1, "output": ["unknown adapter: nonexistent"]}
    assert "unknown adapter: nonexistent" in err


def test_a_temporary_directory_that_cannot_be_made_is_an_envelope(capsys):
    def no_dir(*a, **k):
        raise OSError(28, "No space left on device")

    ran = []
    with patch.object(cli.tempfile, "TemporaryDirectory", no_dir), patch.object(
        cli, "cmd_cat6", lambda args: ran.append(1) or 0
    ):
        rc = cli.main(["cat6", *_dummy_args("cat6"), "--json"])
    out, err = capsys.readouterr()
    doc = json.loads(out)
    assert rc == 1 and ran == [] and doc["ok"] is False and doc["exit_code"] == 1
    assert doc["error"] == "OSError: [Errno 28] No space left on device"


def test_a_report_that_cannot_be_read_back_is_an_envelope(capsys):
    # the verb wrote its report and exited 0, then the read back failed: an envelope, the verb's exit code kept
    real_read = cli.Path.read_text

    def read_text(self, *a, **k):
        if self.name == "report.json":
            raise PermissionError(13, "Permission denied")
        return real_read(self, *a, **k)

    with patch.object(cli, "cmd_cat6", _stub("cat6", {"a": 1})), patch.object(cli.Path, "read_text", read_text):
        rc = cli.main(["cat6", *_dummy_args("cat6"), "--json"])
    out, _ = capsys.readouterr()
    doc = json.loads(out)
    assert rc == 0 and doc["ok"] is False and doc["exit_code"] == 0
    assert doc["error"] == "PermissionError: [Errno 13] Permission denied" and doc["output"] == ["cat6: human text"]


def test_a_usage_error_is_argparse_own_and_prints_no_json(capsys):
    # the guarantees start after the parse: a value outside its choices is argparse's exit 2, stdout empty
    with pytest.raises(SystemExit) as e:
        cli.main(["cat9", *_dummy_args("cat9"), "--subtest", "no-such-subtest", "--json"])
    out, err = capsys.readouterr()
    assert e.value.code == 2 and out == "" and "invalid choice" in err


# ── review round 2 (bot review at a182fce) ──────────────────────────


@pytest.mark.parametrize("verb", sorted(NATIVE))
def test_the_temporary_report_is_never_named(verb, capsys):
    # it is deleted before the command returns, so "JSON report written to /tmp/..." would name a file that is gone
    seen = []

    def handler(args):
        args.json.write_text("{}")
        seen.append(str(args.json))
        print(f"\nJSON report written to {args.json}")
        return 0

    handler.__name__ = _handler_name(verb)
    with patch.object(cli, _handler_name(verb), handler):
        assert cli.main([verb, *_dummy_args(verb), "--json"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out) == {} and seen[0] not in err
    assert err == "\nJSON report written to stdout\n"


def test_the_temporary_report_is_not_named_in_an_envelope(capsys):
    def handler(args):
        print(f"cannot write {args.json}")
        return 2

    handler.__name__ = "cmd_cat6"
    with patch.object(cli, "cmd_cat6", handler):
        assert cli.main(["cat6", *_dummy_args("cat6"), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["output"] == ["cannot write stdout"]


def test_a_json_path_is_still_named(tmp_path, capsys):
    path = tmp_path / "r.json"

    def handler(args):
        print(f"JSON report written to {args.json}")
        return 0

    handler.__name__ = "cmd_cat6"
    with patch.object(cli, "cmd_cat6", handler):
        cli.main(["cat6", *_dummy_args("cat6"), "--json", str(path)])
    assert capsys.readouterr().out == f"JSON report written to {path}\n"


@pytest.mark.parametrize("verb", ["cat3", "compile-wiki"])
def test_an_interrupt_is_one_envelope_and_exit_130(verb, capsys):
    def handler(args):
        print("started")
        raise KeyboardInterrupt

    handler.__name__ = _handler_name(verb)
    with patch.object(cli, _handler_name(verb), handler):
        rc = cli.main([verb, *_dummy_args(verb), "--json"])
    out, err = capsys.readouterr()
    assert rc == 130  # what a shell reports for a Python program stopped by Ctrl-C
    assert json.loads(out) == {
        "command": verb, "ok": False, "exit_code": 130, "output": ["started"], "error": "KeyboardInterrupt",
    }  # fmt: skip
    assert "Traceback" in err


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
