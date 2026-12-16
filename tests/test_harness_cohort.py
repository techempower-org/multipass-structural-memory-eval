"""Cat 9 cohort helpers (sme.harness.cohort) — offline.

A fake adapter and a scripted fake ollama transport: no model, no
localhost, no store. Proves the cohort's level-field contract: the tool
runs the adapter's query with the MODEL's text, the retrieved-recall
context never contains the model's answer, and the decoding options ride
on every request.
"""

from __future__ import annotations

from sme.adapters.base import QueryResult, SMEAdapter
from sme.categories.harness_integration import run_cat9a
from sme.harness.cohort import (
    COHORT_TOOL_NAME,
    DeterministicOllamaClient,
    closed_book_answer,
    search_descriptor,
    substring_recall,
    trace_to_outcome,
)
from sme.harness.runner import OllamaRunner


class _FakeAdapter(SMEAdapter):
    def __init__(self, docs: dict[str, str], error: str | None = None) -> None:
        self.docs = docs
        self.error = error
        self.seen: list[tuple[str, int]] = []

    def ingest_corpus(self, corpus):
        return {"entities_created": 0, "edges_created": 0, "errors": [], "warnings": []}

    def query(self, question, *, n_results=10, **_kw):
        self.seen.append((question, n_results))
        if self.error:
            return QueryResult(answer="", error=self.error)
        hits = [t for k, t in self.docs.items() if k in question.lower()]
        return QueryResult(answer="", context_string="\n".join(hits))

    def get_graph_snapshot(self):
        return [], []


def _tool_call(query):
    return {
        "message": {
            "content": "",
            "tool_calls": [{"function": {"name": COHORT_TOOL_NAME, "arguments": {"query": query}}}],
        }
    }


def _answer(text):
    return {"message": {"content": text, "tool_calls": []}}


class _Scripted:
    """Transport: returns scripted responses in order, records bodies."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.bodies: list[dict] = []

    def __call__(self, url, body):
        self.bodies.append(body)
        return self.responses.pop(0)


def test_search_descriptor_runs_the_models_query_and_caps_output():
    adapter = _FakeAdapter({"fda": "FDA opened the DCM investigation in July 2018. " * 10})
    tool = search_descriptor(adapter, n_results=3, max_chars=50)
    out = tool.properties["execute"]({"query": "FDA dcm"})
    assert adapter.seen == [("FDA dcm", 3)]
    assert len(out) == 50 and out.startswith("FDA opened")


def test_search_descriptor_adapter_error_raises_and_probe_reports_it():
    adapter = _FakeAdapter({}, error="store unreachable")
    tool = search_descriptor(adapter)
    try:
        tool.properties["execute"]({"query": "x"})
    except RuntimeError as exc:
        assert "store unreachable" in str(exc)
    else:  # pragma: no cover — the contract is a raise
        raise AssertionError("adapter error did not raise")
    probe = tool.probe_fn()
    assert probe.success is False and "store unreachable" in probe.error


def test_empty_query_is_a_failed_call_not_a_silent_search():
    adapter = _FakeAdapter({"x": "y"})
    tool = search_descriptor(adapter)
    try:
        tool.properties["execute"]({"query": "  "})
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("empty query accepted")
    assert adapter.seen == []


def test_retrieved_context_excludes_the_models_answer():
    """The answer says 'July 2018' but the store returned nothing: retrieved
    recall must be 0 and reply recall must not leak into it."""
    adapter = _FakeAdapter({})
    transport = _Scripted([_tool_call("fda dcm"), _answer("It was July 2018, FDA, DCM.")])
    client = DeterministicOllamaClient("http://fake", transport=transport)
    runner = OllamaRunner(model="m", client=client)
    tool = search_descriptor(adapter)
    q = [
        {
            "id": "q1",
            "text": "When did the FDA open the DCM investigation?",
            "expected_sources": ["July 2018", "FDA", "DCM"],
        }
    ]
    res = run_cat9a(q, lambda text: trace_to_outcome(runner.run(text, [tool])), orchestrator="m")
    r = res.readings[0]
    assert r.outcome.tool_calls == 1 and res.invocation_rate == 1.0
    assert r.recall == 0.0
    assert substring_recall(r.outcome.answer, r.expected_sources) == 1.0


def test_retrieved_recall_counts_only_what_the_tool_returned():
    adapter = _FakeAdapter({"fda": "FDA DCM July 2018"})
    transport = _Scripted([_tool_call("fda timeline"), _answer("no idea")])
    client = DeterministicOllamaClient("http://fake", transport=transport)
    runner = OllamaRunner(model="m", client=client)
    out = trace_to_outcome(runner.run("q", [search_descriptor(adapter)]))
    assert out.tool_calls == 1
    assert substring_recall(out.context, ["July 2018", "FDA", "DCM"]) == 1.0
    assert substring_recall(out.answer, ["July 2018"]) == 0.0


def test_a_model_that_never_calls_is_not_invoked():
    adapter = _FakeAdapter({"fda": "FDA"})
    transport = _Scripted([_answer("FDA, July 2018")])
    runner = OllamaRunner(
        model="m", client=DeterministicOllamaClient("http://f", transport=transport)
    )
    out = trace_to_outcome(runner.run("q", [search_descriptor(adapter)]))
    assert out.tool_calls == 0 and out.invoked is False and out.context == ""
    assert adapter.seen == []


def test_decoding_options_and_think_ride_on_every_request():
    transport = _Scripted([_tool_call("a"), _answer("b")])
    client = DeterministicOllamaClient("http://f/", transport=transport)
    OllamaRunner(model="m", client=client).run("q", [search_descriptor(_FakeAdapter({}))])
    assert len(transport.bodies) == 2 and client.requests == 2
    for body in transport.bodies:
        assert body["options"] == {"temperature": 0, "seed": 42, "num_predict": 256}
        assert body["think"] is False and body["stream"] is False
        assert body["tools"][0]["function"]["name"] == COHORT_TOOL_NAME


def test_closed_book_sends_no_tools():
    transport = _Scripted([_answer("  July 2018  ")])
    client = DeterministicOllamaClient("http://f", transport=transport)
    assert closed_book_answer(client, "m", "When?") == "July 2018"
    assert "tools" not in transport.bodies[0]
    assert transport.bodies[0]["messages"][-1] == {"role": "user", "content": "When?"}


def test_substring_recall_contract():
    assert substring_recall("FDA DCM", ["FDA", "July 2018"]) == 0.5
    assert substring_recall("anything", []) == 0.0
    assert substring_recall("fda", ["FDA"]) == 0.0  # case-sensitive, like cmd_retrieve
