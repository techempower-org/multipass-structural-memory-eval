"""McpMemoryServiceAdapter — offline, through an injected opener (no server)."""

from __future__ import annotations

import io
import json
import urllib.error

from sme.adapters.mcp_memory_service import McpMemoryServiceAdapter
from sme.categories.harness_integration import run_cat9b
from sme.cli import _registry_by_alias


class _Resp(io.BytesIO):
    def __init__(self, body: dict, status: int = 200):
        super().__init__(json.dumps(body).encode())
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Opener:
    def __init__(self, routes):
        self.routes = routes
        self.requests: list[tuple[str, str, dict | None]] = []

    def __call__(self, req, timeout=None):
        body = json.loads(req.data.decode()) if req.data else None
        path = req.full_url.split("://", 1)[1].split("/", 1)[1]
        self.requests.append((req.get_method(), "/" + path, body))
        out = self.routes["/" + path]
        if isinstance(out, Exception):
            raise out
        return _Resp(out)


def _hit(text, score):
    return {
        "memory": {"content": text, "content_hash": "h", "tags": [], "metadata": {}},
        "similarity_score": score,
    }


def test_query_posts_search_and_numbers_each_hit():
    op = _Opener(
        {
            "/api/search": {
                "results": [_hit("FDA DCM July 2018", 0.91), _hit("second", 0.5)],
                "total_found": 2,
                "query": "q",
                "search_type": "hybrid",
            }
        }
    )
    a = McpMemoryServiceAdapter(api_url="http://127.0.0.1:9/", opener=op)
    r = a.query("when did FDA open the DCM investigation", n_results=2)
    assert r.error is None
    assert op.requests == [
        (
            "POST",
            "/api/search",
            {"query": "when did FDA open the DCM investigation", "n_results": 2},
        )
    ]
    assert r.context_string.startswith("[1] similarity=0.910\nFDA DCM July 2018")
    assert "[2] similarity=0.500\nsecond" in r.context_string
    assert r.retrieval_path == [{"route": "hybrid", "hits": 2}]


def test_unreachable_server_is_an_error_not_a_raise():
    op = _Opener({"/api/search": urllib.error.URLError("refused")})
    r = McpMemoryServiceAdapter(opener=op).query("x")
    assert r.context_string == "" and "connection failed" in r.error


def test_http_error_status_is_reported():
    op = _Opener({"/api/search": urllib.error.HTTPError("u", 401, "no", {}, io.BytesIO(b""))})
    r = McpMemoryServiceAdapter(opener=op).query("x")
    assert r.error == "HTTP 401"


def test_api_key_rides_as_bearer_only_when_given():
    seen = []

    def opener(req, timeout=None):
        seen.append(req.get_header("Authorization"))
        return _Resp({"results": []})

    McpMemoryServiceAdapter(opener=opener).query("x")
    McpMemoryServiceAdapter(opener=opener, api_key="k").query("x")
    assert seen == [None, "Bearer k"]


def test_cat9b_probes_both_surfaces_live():
    op = _Opener({"/api/search": {"results": []}, "/api/health": {"status": "healthy"}})
    res = run_cat9b(McpMemoryServiceAdapter(opener=op))
    assert res.total_probes == 2 and res.successful_probes == 2
    assert [m for m, _, _ in op.requests] == ["POST", "GET"]


def test_cat9b_counts_a_dead_server_as_failed_probes():
    err = urllib.error.URLError("refused")
    res = run_cat9b(
        McpMemoryServiceAdapter(opener=_Opener({"/api/search": err, "/api/health": err}))
    )
    assert res.total_probes == 2 and res.successful_probes == 0


def test_registered_under_both_aliases():
    reg = _registry_by_alias()
    assert reg["mcp-memory-service"] is reg["mcp_memory_service"]
    assert reg["mcp-memory-service"].loader() is McpMemoryServiceAdapter
