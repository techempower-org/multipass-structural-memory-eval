"""Cat 9a driver seam: model runners drive the fork's ``run_cat9a`` scorer.

Offline: fake adapters, a scripted fake ollama transport and the mock
runner. No model, no localhost, no API key, no store.
"""

from __future__ import annotations

import json

import pytest

from sme import cli
from sme.adapters.base import HarnessDescriptor, ProbeResult, QueryResult, SMEAdapter
from sme.categories.harness_integration import (
    Cat9aQueryOutcome,
    format_cat9a_report,
    run_cat9a,
)
from sme.harness.cohort import COHORT_TOOL_NAME, search_descriptor
from sme.harness.runner import (
    HandshakeTrace,
    MockRunner,
    ModelRunner,
    OllamaRunner,
    runner_driver,
    trace_to_outcome,
)


def _tool(response: str = "the answer is in note-a", name: str = "memory_search"):
    def _execute(arguments: dict) -> str:
        return f"{response} (query={arguments.get('query')})"

    return HarnessDescriptor(
        name=name,
        kind="tool_call",
        probe_fn=lambda: ProbeResult(success=True, latency_ms=0.1, output="probe"),
        description="search memory",
        properties={"execute": _execute},
    )


QUESTIONS = [
    {"id": "q1", "text": "where is the answer?", "expected_sources": ["note-a"], "min_hops": 1},
    {"id": "q2", "text": "what links a to c?", "expected_sources": ["note-c"], "min_hops": 3},
]


# --- runner_driver -------------------------------------------------------


def test_driver_maps_a_cooperative_turn_to_an_invoked_outcome():
    drive = runner_driver(MockRunner("always"), [_tool()])
    out = drive("where is the answer?")
    assert isinstance(out, Cat9aQueryOutcome)
    assert out.tool_calls == 1
    assert out.invoked
    assert "note-a" in out.context
    assert out.latency_ms > 0


def test_driver_feeds_run_cat9a_invocation_rate_and_recall():
    res = run_cat9a(QUESTIONS, runner_driver(MockRunner("always"), [_tool()]), orchestrator="mock")
    assert res.invocation_rate == 1.0
    assert [r.question_id for r in res.readings] == ["q1", "q2"]
    assert res.readings[0].recall == 1.0  # note-a came back from the tool
    assert res.readings[1].recall == 0.0  # note-c did not


def test_a_runner_that_never_invokes_reads_zero():
    res = run_cat9a(QUESTIONS, runner_driver(MockRunner("never"), [_tool()]), orchestrator="mock")
    assert res.invocation_rate == 0.0
    assert all(r.outcome.tool_calls == 0 for r in res.readings)
    assert all(r.outcome.context == "" for r in res.readings)


def test_hop_threshold_invokes_only_on_shallow_questions():
    hops = {q["text"]: q["min_hops"] for q in QUESTIONS}
    runner = MockRunner("hop_threshold", max_hops=2, hop_of=lambda t: hops[t])
    res = run_cat9a(QUESTIONS, runner_driver(runner, [_tool()]), orchestrator="mock")
    assert [r.outcome.invoked for r in res.readings] == [True, False]


def test_driver_refuses_an_empty_manifest():
    with pytest.raises(ValueError):
        runner_driver(MockRunner("always"), [])


class _Boom(ModelRunner):
    name = "boom"

    def run(self, question, manifest):
        raise RuntimeError("model went away")


def test_a_runner_exception_is_an_errored_question_not_a_crash():
    res = run_cat9a(QUESTIONS, runner_driver(_Boom(), [_tool()]), orchestrator="boom")
    assert res.errored_questions == 2
    assert res.invocation_rate == 0.0
    assert "model went away" in res.readings[0].outcome.error


def test_trace_to_outcome_keeps_the_answer_out_of_the_context():
    runner = MockRunner("always")
    trace = runner.run("q", [_tool(response="retrieved text")])
    trace.final_text = "MODEL ANSWER"
    out = trace_to_outcome(trace)
    assert "retrieved text" in out.context
    assert "MODEL ANSWER" not in out.context
    assert out.answer == "MODEL ANSWER"


def test_trace_to_outcome_carries_the_trace_error():
    out = trace_to_outcome(HandshakeTrace(question="q", final_text="", error="empty manifest"))
    assert out.error == "empty manifest"
    assert out.tool_calls == 0


class _ScriptedOllama:
    def __init__(self, responses):
        self.responses = list(responses)

    def chat(self, model, messages, tools):
        return self.responses.pop(0)


def test_ollama_runner_drives_run_cat9a_through_the_seam():
    calls = {"message": {"content": "", "tool_calls": [
        {"function": {"name": "memory_search", "arguments": {"query": "answer"}}}]}}
    done = {"message": {"content": "it is in note-a", "tool_calls": []}}
    declines = {"message": {"content": "no idea", "tool_calls": []}}
    client = _ScriptedOllama([calls, done, declines])
    runner = OllamaRunner(model="fake", client=client)
    res = run_cat9a(QUESTIONS, runner_driver(runner, [_tool()]), orchestrator=runner.name)
    assert [r.outcome.tool_calls for r in res.readings] == [1, 0]
    assert res.invocation_rate == 0.5
    assert res.readings[0].outcome.answer == "it is in note-a"
    assert res.orchestrator == "ollama:fake"


# --- latency on the result and report -------------------------------------


def test_mean_latency_is_none_when_no_driver_timed_a_turn():
    res = run_cat9a(QUESTIONS, lambda t: Cat9aQueryOutcome("", 1, context="x"), orchestrator="d")
    assert res.mean_latency_ms is None
    assert "Turn latency" not in format_cat9a_report(res)


def test_mean_latency_averages_only_timed_turns():
    outs = iter([
        Cat9aQueryOutcome("", 1, latency_ms=100.0),
        Cat9aQueryOutcome("", 1, latency_ms=0.0),
    ])
    res = run_cat9a(QUESTIONS, lambda t: next(outs), orchestrator="d")
    assert res.mean_latency_ms == 100.0
    assert "Turn latency: 100 ms mean" in format_cat9a_report(res)


# --- the cohort search tool times the adapter's query ---------------------


class _FakeAdapter(SMEAdapter):
    def __init__(self, docs: dict[str, str], manifest=None) -> None:
        self.docs = docs
        self.manifest = manifest or []
        self.results: list[QueryResult] = []
        self.closed = False

    def ingest_corpus(self, corpus):
        return {"entities_created": 0, "edges_created": 0, "errors": [], "warnings": []}

    def query(self, question, *, n_results=10, **_kw):
        hits = [t for k, t in self.docs.items() if k in question.lower()]
        result = QueryResult(answer="", context_string="\n".join(hits))
        self.results.append(result)
        return result

    def get_graph_snapshot(self):
        return [], []

    def get_harness_manifest(self):
        return list(self.manifest)

    def close(self):
        self.closed = True


def test_search_tool_runs_the_query_through_the_timing_wrapper():
    adapter = _FakeAdapter({"answer": "note-a says hi"})
    tool = search_descriptor(adapter)
    text = tool.properties["execute"]({"query": "the answer"})
    assert text == "note-a says hi"
    assert adapter.results[-1].latency_ms > 0
    assert adapter.results[-1].interaction_turns == 1


# --- CLI: sme-eval cat9 --subtest 9a --------------------------------------


@pytest.fixture
def questions_yaml(tmp_path):
    p = tmp_path / "questions.yaml"
    p.write_text(
        "version: fake-0\n"
        "questions:\n"
        "  - {id: q1, text: 'where is the answer?', expected_sources: [note-a], min_hops: 1}\n"
        "  - {id: q2, text: 'what links a to c?', expected_sources: [note-c], min_hops: 3}\n"
    )
    return p


def _use_adapter(monkeypatch, adapter):
    monkeypatch.setattr(cli, "_load_adapter_from_args", lambda args: adapter)


def test_cli_9a_mock_runner_over_the_search_tool(monkeypatch, tmp_path, questions_yaml):
    adapter = _FakeAdapter({"answer": "note-a is here"})
    _use_adapter(monkeypatch, adapter)
    out = tmp_path / "out.json"
    rc = cli.main([
        "cat9", "--adapter", "fake", "--db", "fake.db", "--subtest", "9a",
        "--questions", str(questions_yaml), "--tool", "search", "--json", str(out),
    ])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["subtest"] == "9a"
    assert data["runner"] == "mock"
    assert data["corpus_version"] == "fake-0"
    assert data["invocation_rate"] == 1.0
    assert data["mean_latency_ms"] > 0
    assert [q["recall"] for q in data["questions"]] == [1.0, 0.0]
    assert adapter.closed


def test_cli_9a_uses_the_adapters_manifest_by_default(monkeypatch, tmp_path, questions_yaml):
    adapter = _FakeAdapter({}, manifest=[_tool(response="from the manifest note-c")])
    _use_adapter(monkeypatch, adapter)
    out = tmp_path / "out.json"
    rc = cli.main([
        "cat9", "--adapter", "fake", "--db", "fake.db", "--subtest", "9a",
        "--questions", str(questions_yaml), "--json", str(out),
    ])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["tool"] == "manifest"
    assert [q["recall"] for q in data["questions"]] == [0.0, 1.0]
    assert adapter.results == []  # the manifest tool ran, not adapter.query


def test_cli_9a_no_manifest_points_at_the_search_tool(monkeypatch, questions_yaml, capsys):
    adapter = _FakeAdapter({})
    _use_adapter(monkeypatch, adapter)
    rc = cli.main([
        "cat9", "--adapter", "fake", "--db", "fake.db", "--subtest", "9a",
        "--questions", str(questions_yaml),
    ])
    assert rc == 2
    assert "--tool search" in capsys.readouterr().out
    assert adapter.closed


def test_cli_9a_hop_threshold_mock_reads_question_hops(monkeypatch, tmp_path, questions_yaml):
    _use_adapter(monkeypatch, _FakeAdapter({"answer": "note-a"}))
    out = tmp_path / "out.json"
    rc = cli.main([
        "cat9", "--adapter", "fake", "--db", "fake.db", "--subtest", "9a",
        "--questions", str(questions_yaml), "--tool", "search",
        "--mock-mode", "hop_threshold", "--max-hops", "2", "--json", str(out),
    ])
    assert rc == 0
    assert [q["invoked"] for q in json.loads(out.read_text())["questions"]] == [True, False]


def test_cli_9a_needs_questions(monkeypatch, capsys):
    _use_adapter(monkeypatch, _FakeAdapter({}))
    rc = cli.main(["cat9", "--adapter", "fake", "--db", "fake.db", "--subtest", "9a"])
    assert rc == 2
    assert "--questions" in capsys.readouterr().out


def test_cli_9a_anthropic_runner_needs_confirm_cost(monkeypatch, questions_yaml, capsys):
    def _no_adapter(args):
        raise AssertionError("no adapter may open before the cost is confirmed")

    monkeypatch.setattr(cli, "_load_adapter_from_args", _no_adapter)
    rc = cli.main([
        "cat9", "--adapter", "fake", "--db", "fake.db", "--subtest", "9a",
        "--questions", str(questions_yaml), "--runner", "anthropic",
    ])
    assert rc == 2
    out = capsys.readouterr().out
    assert "--confirm-cost" in out
    assert "2 questions" in out


def test_cli_9a_ollama_runner_gets_model_and_url(monkeypatch, tmp_path, questions_yaml):
    built = {}
    out = tmp_path / "out.json"

    class _Recorder(OllamaRunner):
        def __init__(self, **kwargs):
            built.update(kwargs)
            # Two turns per question: the declined first turn (forced mode
            # then synthesizes the call) and the answer after the tool.
            super().__init__(client=_ScriptedOllama([
                {"message": {"content": "x", "tool_calls": []}},
                {"message": {"content": "y", "tool_calls": []}},
            ] * 2), **kwargs)

    monkeypatch.setattr("sme.harness.runner.OllamaRunner", _Recorder)
    _use_adapter(monkeypatch, _FakeAdapter({"answer": "note-a"}))
    rc = cli.main([
        "cat9", "--adapter", "fake", "--db", "fake.db", "--subtest", "9a",
        "--questions", str(questions_yaml), "--tool", "search", "--runner", "ollama",
        "--model", "local-model", "--ollama-url", "http://127.0.0.1:1",
        "--invocation-mode", "forced", "--json", str(out),
    ])
    # forced mode synthesizes a call on turn 0, so both questions invoke.
    assert rc == 0
    assert [q["invoked"] for q in json.loads(out.read_text())["questions"]] == [True, True]
    assert built["model"] == "local-model"
    assert built["base_url"] == "http://127.0.0.1:1"
    assert built["invocation_mode"] == "forced"


def test_cohort_tool_name_is_the_search_tool_name():
    assert search_descriptor(_FakeAdapter({})).name == COHORT_TOOL_NAME


def test_cli_9b_is_still_the_default(monkeypatch):
    adapter = _FakeAdapter({}, manifest=[_tool()])
    _use_adapter(monkeypatch, adapter)
    assert cli.main(["cat9", "--adapter", "fake", "--db", "fake.db"]) == 0


# --- review follow-ups (CodeRabbit on #275) -------------------------------


class _AlwaysCallsOllama:
    """A model that asks for the tool on every turn and never answers."""

    def chat(self, model, messages, tools):
        return {"message": {"content": "", "tool_calls": [
            {"function": {"name": "memory_search", "arguments": {"query": "again"}}}]}}


def test_ollama_turn_cap_exhaustion_is_a_turn_error():
    trace = OllamaRunner(model="m", max_turns=2, client=_AlwaysCallsOllama()).run("q", [_tool()])
    assert len(trace.tool_calls_attempted) == 2
    assert trace.error == "no final answer after 2 turns"


def test_anthropic_turn_cap_exhaustion_is_a_turn_error():
    from sme.harness.runner import AnthropicRunner, _safe_tool_name

    class _Block:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class _Resp:
        def __init__(self):
            self.content = [_Block(type="tool_use", id="t1",
                                   name=_safe_tool_name("memory_search"), input={"query": "x"})]
            self.usage = None

    class _Client:
        class messages:  # noqa: N801 — mirrors the SDK attribute
            @staticmethod
            def create(**kwargs):
                return _Resp()

    trace = AnthropicRunner(model="m", max_turns=3, client=_Client()).run("q", [_tool()])
    assert len(trace.tool_calls_attempted) == 3
    assert trace.error == "no final answer after 3 turns"


def test_a_model_that_answers_within_the_cap_has_no_error():
    client = _ScriptedOllama([
        {"message": {"content": "", "tool_calls": [
            {"function": {"name": "memory_search", "arguments": {"query": "a"}}}]}},
        {"message": {"content": "done", "tool_calls": []}},
    ])
    trace = OllamaRunner(model="m", max_turns=2, client=client).run("q", [_tool()])
    assert trace.error is None


def _failing_tool(fail_times: int):
    state = {"n": 0}

    def _execute(arguments: dict) -> str:
        state["n"] += 1
        if state["n"] <= fail_times:
            raise RuntimeError("store unreachable")
        return "note-a found"

    return HarnessDescriptor(
        name="memory_search", kind="tool_call",
        probe_fn=lambda: ProbeResult(success=True), properties={"execute": _execute},
    )


def _calls_then_answers(n_calls: int):
    call = {"message": {"content": "", "tool_calls": [
        {"function": {"name": "memory_search", "arguments": {"query": "a"}}}]}}
    return _ScriptedOllama([call] * n_calls + [{"message": {"content": "ok", "tool_calls": []}}])


def test_all_tool_calls_failing_is_an_errored_but_invoked_question():
    runner = OllamaRunner(model="m", client=_calls_then_answers(1))
    res = run_cat9a(QUESTIONS[:1], runner_driver(runner, [_failing_tool(5)]), orchestrator="m")
    r = res.readings[0]
    assert r.outcome.invoked
    assert r.outcome.error.startswith("tool call failed:")
    assert "store unreachable" in r.outcome.error
    assert res.errored_questions == 1


def test_a_retry_that_succeeds_is_not_errored():
    runner = OllamaRunner(model="m", client=_calls_then_answers(2))
    out = runner_driver(runner, [_failing_tool(1)])("q")
    assert out.tool_calls == 2
    assert out.error is None
    assert "note-a" in out.context


def test_a_runner_exception_keeps_its_turn_latency():
    out = runner_driver(_Boom(), [_tool()])("q")
    assert out.error == "RuntimeError: model went away"
    assert out.latency_ms > 0


class _QuestionOnlyAdapter(_FakeAdapter):
    def query(self, question):  # no n_results, like some adapters
        return super().query(question)


def test_search_tool_works_with_an_adapter_without_n_results():
    adapter = _QuestionOnlyAdapter({"answer": "note-a says hi"})
    text = search_descriptor(adapter).properties["execute"]({"query": "the answer"})
    assert text == "note-a says hi"


@pytest.mark.parametrize("flag,value", [
    ("--max-turns", "0"), ("--max-turns", "-1"), ("--limit", "0"), ("--limit", "-3"),
])
def test_cli_9a_rejects_counts_below_one(monkeypatch, questions_yaml, flag, value):
    def _no_adapter(args):
        raise AssertionError("argparse should refuse before any adapter opens")

    monkeypatch.setattr(cli, "_load_adapter_from_args", _no_adapter)
    with pytest.raises(SystemExit) as exc:
        cli.main([
            "cat9", "--adapter", "fake", "--db", "fake.db", "--subtest", "9a",
            "--questions", str(questions_yaml), flag, value,
        ])
    assert exc.value.code == 2


def test_cli_9a_limit_one_runs_one_question(monkeypatch, tmp_path, questions_yaml):
    _use_adapter(monkeypatch, _FakeAdapter({"answer": "note-a"}))
    out = tmp_path / "out.json"
    rc = cli.main([
        "cat9", "--adapter", "fake", "--db", "fake.db", "--subtest", "9a",
        "--questions", str(questions_yaml), "--tool", "search", "--limit", "1",
        "--json", str(out),
    ])
    assert rc == 0
    assert json.loads(out.read_text())["total_questions"] == 1
