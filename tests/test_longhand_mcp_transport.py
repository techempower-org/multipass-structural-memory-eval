"""LonghandAdapter's MCP stdio transport — against a fake stdio server.

The fake is a tiny Python script standing in for ``longhand``: given
``mcp-server`` it speaks newline-delimited JSON-RPC (initialize, then
tools/call search), and given ``search ... --json`` it fails the way
Longhand >= 1.x does. No real Longhand, no network.
"""

from __future__ import annotations

import json
import sys
import textwrap

import pytest

from sme.adapters.longhand import LonghandAdapter

_FAKE = textwrap.dedent(
    """\
    #!{python}
    import json, sys
    if sys.argv[1:2] == ["search"]:
        sys.stderr.write("No such option: --json (Possible options: --session)\\n")
        sys.exit(2)
    if sys.argv[1:2] != ["mcp-server"]:
        sys.exit(3)
    MODE = {mode!r}
    for line in sys.stdin:
        msg = json.loads(line)
        if "id" not in msg:
            continue  # notifications/initialized
        if msg["method"] == "initialize":
            if MODE == "silent_init":
                continue
            print(json.dumps({{"jsonrpc": "2.0", "method": "notifications/message", "params": {{}}}}), flush=True)
            res = {{"protocolVersion": "2025-06-18", "capabilities": {{}}, "serverInfo": {{"name": "fake"}}}}
        elif msg["method"] == "tools/call":
            args = msg["params"]["arguments"]
            with open({log!r}, "a") as fh:
                fh.write(json.dumps(msg["params"]) + "\\n")
            if MODE == "hang":
                continue
            if MODE == "tool_error":
                res = {{"content": [{{"type": "text", "text": "store locked"}}], "isError": True}}
            else:
                hits = [{{"event_id": "e1", "document": "FDA opened the DCM investigation in July 2018",
                          "metadata": {{"session_id": "s-1", "event_type": "assistant_text"}}, "distance": 0.2}}]
                res = {{"content": [{{"type": "text", "text": json.dumps(hits[: args["limit"]])}}]}}
        else:
            res = {{}}
        print(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "result": res}}), flush=True)
    """
)


@pytest.fixture
def fake(tmp_path):
    def make(mode="ok"):
        log = tmp_path / "calls.jsonl"
        b = tmp_path / f"longhand-{mode}"
        b.write_text(_FAKE.format(python=sys.executable, mode=mode, log=str(log)), encoding="utf-8")
        b.chmod(0o755)
        return b, log

    return make


def test_auto_falls_back_to_mcp_when_cli_has_no_json(fake, tmp_path):
    b, log = fake()
    a = LonghandAdapter(bin_path=str(b), home_dir=str(tmp_path))
    try:
        r = a.query("when did the FDA open the DCM investigation", n_results=3)
    finally:
        a.close()
    assert r.error is None and a.transport == "mcp"
    assert "July 2018" in r.context_string and "[?/s-1]" in r.context_string
    call = json.loads(log.read_text().splitlines()[0])
    assert call["name"] == "search"
    assert call["arguments"]["query"] == "when did the FDA open the DCM investigation"
    assert call["arguments"]["limit"] == 3


def test_one_server_serves_many_queries(fake, tmp_path):
    b, log = fake()
    a = LonghandAdapter(bin_path=str(b), home_dir=str(tmp_path), transport="mcp")
    try:
        first_proc = None
        for q in ("a", "b", "c"):
            assert a.query(q).error is None
            first_proc = first_proc or a._mcp.proc
            assert a._mcp.proc is first_proc
    finally:
        a.close()
    assert len(log.read_text().splitlines()) == 3


def test_tool_error_is_reported_not_raised(fake, tmp_path):
    b, _ = fake("tool_error")
    a = LonghandAdapter(bin_path=str(b), home_dir=str(tmp_path), transport="mcp")
    try:
        r = a.query("x")
    finally:
        a.close()
    assert r.error == "MCP_TOOL_ERROR: store locked"


def test_a_silent_server_times_out_and_is_closed(fake, tmp_path):
    b, _ = fake("hang")
    a = LonghandAdapter(bin_path=str(b), home_dir=str(tmp_path), transport="mcp", timeout_s=1.0)
    r = a.query("x")
    assert r.error.startswith("TIMEOUT") and a._mcp is None


def test_close_is_idempotent(fake, tmp_path):
    b, _ = fake()
    a = LonghandAdapter(bin_path=str(b), home_dir=str(tmp_path), transport="mcp")
    a.query("x")
    a.close()
    a.close()


def test_unknown_transport_is_rejected(fake, tmp_path):
    b, _ = fake()
    with pytest.raises(ValueError, match="unknown transport"):
        LonghandAdapter(bin_path=str(b), home_dir=str(tmp_path), transport="grpc")


def test_a_server_that_never_initializes_is_not_left_running(fake, tmp_path, monkeypatch):
    """The client object never reaches the adapter, so it must end its own child."""
    import sme.adapters.longhand as longhand

    b, _ = fake("silent_init")
    started = []
    real_popen = longhand.subprocess.Popen

    def popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        started.append(proc)
        return proc

    monkeypatch.setattr(longhand.subprocess, "Popen", popen)
    a = LonghandAdapter(bin_path=str(b), home_dir=str(tmp_path), transport="mcp", timeout_s=1.0)
    for _ in range(2):
        r = a.query("x")
        assert r.error.startswith("TIMEOUT") and a._mcp is None
    assert len(started) == 2
    assert all(p.poll() is not None for p in started)
