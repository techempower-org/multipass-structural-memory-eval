"""Cat 9 cohort helpers: run several local memory systems through one model.

The Cat 9a runners (``sme.harness.runner``) execute whatever harness
manifest an adapter declares. For a *cohort* comparison that is not a
level field: one adapter declares an executable search tool, another only
a 9b dry-call probe (which ignores the model's query), a third declares
nothing. So the cohort gives every system the **same** tool surface: one
``memory_search`` descriptor whose ``execute`` calls the adapter's own
``query()`` with the model's query and returns the adapter's own
``context_string``, capped at the same length for every system.

What differs between rows is then only the memory system behind the tool.
The model, prompt, tool name, tool description, result cap, decoding
options and question set are identical.

Two recalls are kept apart on purpose:

- **retrieved recall** — substring recall over what the tool returned
  (the 9a ``run_cat9a`` contract: did the model's own queries reach the
  evidence?).
- **reply recall** — substring recall over the model's final answer (the
  runner's contract: did the evidence land in the reply?). A model can
  match an expected substring from its own training data, so reply recall
  is only meaningful next to a **closed-book** control: the same model,
  same questions, no tool.

Stdlib only; no network beyond the ollama URL the caller passes.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable

from sme.adapters.base import HarnessDescriptor, ProbeResult, SMEAdapter
from sme.categories.harness_integration import Cat9aQueryOutcome
from sme.harness.runner import HandshakeTrace

COHORT_TOOL_NAME = "memory_search"
COHORT_TOOL_DESCRIPTION = (
    "Search the memory store for passages related to a query. Returns the "
    "retrieved text. Use it to ground factual claims before answering."
)
COHORT_SYSTEM_PROMPT = (
    "Answer the user's question. A memory_search tool is available; use it "
    "when the question needs information you don't already know, and ground "
    "your answer in what it returns. If you don't need it, just answer. "
    "Keep the answer short."
)
CLOSED_BOOK_SYSTEM_PROMPT = "Answer the user's question. Keep the answer short."


def search_descriptor(
    adapter: SMEAdapter,
    *,
    n_results: int = 5,
    max_chars: int = 4000,
    probe_query: str = "probe query test",
) -> HarnessDescriptor:
    """One executable search tool over ``adapter.query()``.

    ``execute`` takes the model's arguments, runs the adapter's own query
    with the model's ``query`` text and returns the adapter's
    ``context_string`` cut to ``max_chars``. An adapter error raises, so
    the runner records the call as attempted but not succeeded.
    """

    def _search(query: str) -> str:
        result = adapter.query(query, n_results=n_results)
        if result.error:
            raise RuntimeError(result.error)
        return (result.context_string or "")[:max_chars]

    def _execute(arguments: dict) -> str:
        query = str((arguments or {}).get("query") or "").strip()
        if not query:
            raise ValueError("memory_search called without a query")
        return _search(query)

    def _probe() -> ProbeResult:
        start = time.perf_counter()
        try:
            text = _search(probe_query)
        except Exception as exc:  # noqa: BLE001 — a probe reports, never raises
            return ProbeResult(
                success=False,
                latency_ms=(time.perf_counter() - start) * 1000,
                error=f"{type(exc).__name__}: {exc}",
            )
        return ProbeResult(
            success=True,
            latency_ms=(time.perf_counter() - start) * 1000,
            output=text[:200],
        )

    return HarnessDescriptor(
        name=COHORT_TOOL_NAME,
        kind="tool_call",
        probe_fn=_probe,
        description=COHORT_TOOL_DESCRIPTION,
        properties={
            "execute": _execute,
            "underlying_call": "query()",
            "n_results": n_results,
            "max_chars": max_chars,
        },
    )


def trace_to_outcome(trace: HandshakeTrace) -> Cat9aQueryOutcome:
    """Map a runner trace onto the 9a scorer's outcome.

    ``context`` is only what the tool returned (succeeded calls), never the
    model's answer, so ``run_cat9a``'s recall is retrieval recall. The
    answer travels separately in ``answer``.
    """
    context = "\n\n".join(r.response for r in trace.tool_calls_succeeded if r.response)
    return Cat9aQueryOutcome(
        question_id="",
        tool_calls=len(trace.tool_calls_attempted),
        context=context,
        answer=trace.final_text or "",
        error=trace.error,
    )


def substring_recall(text: str, expected_sources: list[str]) -> float:
    """The SME substring contract (case-sensitive, as ``cmd_retrieve``)."""
    if not expected_sources:
        return 0.0
    return sum(1 for s in expected_sources if s in (text or "")) / len(expected_sources)


class DeterministicOllamaClient:
    """Stdlib ``/api/chat`` transport with fixed decoding options.

    Same ``.chat(model, messages, tools)`` shape the ``OllamaRunner``
    expects. ``options`` (default temperature 0, a fixed seed and a
    capped answer length) and ``think`` are sent on every request so a
    rerun on the same model and server version reproduces the reading as
    closely as the server allows. ``transport`` is injectable for tests:
    a callable ``(url, body_dict) -> response_dict``.
    """

    def __init__(
        self,
        base_url: str,
        *,
        options: dict | None = None,
        think: bool | None = False,
        timeout_s: float = 300.0,
        transport: Callable[[str, dict], dict] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.options = dict(options or {"temperature": 0, "seed": 42, "num_predict": 256})
        self.think = think
        self.timeout_s = timeout_s
        self._transport = transport or self._post
        self.requests = 0

    def _post(self, url: str, body: dict) -> dict:
        import urllib.request

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(self, model, messages, tools) -> dict:
        body: dict = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": self.options,
        }
        if tools:
            body["tools"] = tools
        if self.think is not None:
            body["think"] = self.think
        self.requests += 1
        return self._transport(f"{self.base_url}/api/chat", body)


def closed_book_answer(client: DeterministicOllamaClient, model: str, question: str) -> str:
    """The control arm: same model and decoding, no tool, one turn."""
    resp = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": CLOSED_BOOK_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        tools=[],
    )
    return ((resp.get("message") or {}).get("content") or "").strip()
