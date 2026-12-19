"""mcp-memory-service adapter for SME.

`mcp-memory-service <https://github.com/doobidoo/mcp-memory-service>`_ (by
Heinrich Krupp) is a local memory server for MCP clients: memories in
SQLite with ``sqlite-vec`` vectors (the default backend), searched by
vector similarity fused with BM25. It serves MCP over stdio and the same
storage over a local HTTP REST API (``memory server --http``).

**Daemon-strict, like ``mempalace_daemon`` and ``longhand``.** The adapter
never opens the SQLite file; it talks to a running server over HTTP, the
supported read boundary that does not fight the server's own writer. Run
the server yourself (bound to 127.0.0.1), ingest with the system's own tool
(``memory ingest-directory``), then point this adapter at ``--api-url``.

- ``query()``  → ``POST /api/search`` ``{"query", "n_results"}``; each hit's
  ``memory.content`` becomes one numbered block of ``context_string``.
- ``get_graph_snapshot()`` → ``([], [])``: the memory graph is not exposed
  as entities/edges over this API.
- ``ingest_corpus()`` → not implemented (Mode B): ingest with the system's
  own CLI so its chunking and dedup are what gets measured.
- ``get_harness_manifest()`` → the REST search surface and the health
  surface, each probed with one live call for Cat 9b.

No-raise contract: network and HTTP failures come back as
``QueryResult.error`` / failed probes. stdlib only.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from sme.adapters.base import (
    Edge,
    Entity,
    HarnessDescriptor,
    ProbeResult,
    QueryResult,
    SMEAdapter,
)

DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_LIMIT = 10
DEFAULT_TIMEOUT = 30.0


class McpMemoryServiceAdapter(SMEAdapter):
    def __init__(
        self,
        *,
        api_url: str = DEFAULT_API_URL,
        api_key: str = "",
        n_results: int = DEFAULT_LIMIT,
        timeout_s: float = DEFAULT_TIMEOUT,
        opener: Callable[..., Any] | None = None,
        **_unused: Any,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.n_results = n_results
        self.timeout_s = timeout_s
        self._opener = opener

    # --- HTTP --------------------------------------------------------

    def _request(self, method: str, path: str, body: dict | None = None) -> tuple[int, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"content-type": "application/json"} if body is not None else {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.api_url}{path}", data=data, headers=headers, method=method
        )
        opener = self._opener or urllib.request.urlopen
        try:
            with opener(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                status = resp.status if hasattr(resp, "status") else resp.getcode()
                return status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as e:
            return e.code, {"_error": f"HTTP {e.code}"}
        except (urllib.error.URLError, OSError) as e:
            return -1, {"_error": f"connection failed: {getattr(e, 'reason', e)}"}
        except (ValueError, TypeError) as e:
            return -1, {"_error": f"bad response: {type(e).__name__}: {e}"}

    # --- SMEAdapter --------------------------------------------------

    def ingest_corpus(self, corpus: list[dict]) -> dict:
        raise NotImplementedError(
            "McpMemoryServiceAdapter is diagnostic-only (Mode B): ingest with the "
            "system's own tool (`memory ingest-directory <dir>`) so its chunking and "
            "dedup are what SME measures, then query a running `memory server --http`."
        )

    def query(self, question: str, *, n_results: int | None = None) -> QueryResult:
        k = n_results or self.n_results
        status, body = self._request("POST", "/api/search", {"query": question, "n_results": k})
        if status != 200 or not isinstance(body, dict):
            err = body.get("_error") if isinstance(body, dict) else None
            return QueryResult(answer="", context_string="", error=err or f"HTTP {status}")
        results = body.get("results") or []
        parts: list[str] = []
        for i, hit in enumerate(results[:k]):
            mem = hit.get("memory") or {}
            text = mem.get("content") or ""
            score = hit.get("similarity_score")
            label = f"similarity={score:.3f}" if isinstance(score, (int, float)) else "similarity=?"
            parts.append(f"[{i + 1}] {label}\n{text}")
        ctx = "\n\n".join(parts)
        return QueryResult(
            answer=ctx,
            context_string=ctx,
            retrieval_path=[{"route": body.get("search_type"), "hits": len(results)}],
        )

    def get_graph_snapshot(self) -> tuple[list[Entity], list[Edge]]:
        return [], []

    # --- Cat 9 -------------------------------------------------------

    def get_harness_manifest(self) -> list[HarnessDescriptor]:
        return [
            HarnessDescriptor(
                name="mcp_memory_service_search",
                kind="tool_call",
                probe_fn=self._probe_search,
                description="REST search (POST /api/search): the retrieval the MCP tools serve",
                properties={"route": "POST /api/search", "underlying_call": "query()"},
            ),
            HarnessDescriptor(
                name="mcp_memory_service_health",
                kind="tool_call",
                probe_fn=self._probe_health,
                description="REST health (GET /api/health)",
                properties={"route": "GET /api/health"},
            ),
        ]

    def _probe_search(self) -> ProbeResult:
        start = time.perf_counter()
        r = self.query("probe query test", n_results=1)
        ms = (time.perf_counter() - start) * 1000
        if r.error:
            return ProbeResult(success=False, latency_ms=ms, error=r.error)
        return ProbeResult(success=True, latency_ms=ms, output=r.context_string[:200])

    def _probe_health(self) -> ProbeResult:
        start = time.perf_counter()
        status, body = self._request("GET", "/api/health")
        ms = (time.perf_counter() - start) * 1000
        if status != 200:
            err = body.get("_error") if isinstance(body, dict) else None
            return ProbeResult(success=False, latency_ms=ms, error=err or f"HTTP {status}")
        return ProbeResult(success=True, latency_ms=ms, output=json.dumps(body)[:200])
