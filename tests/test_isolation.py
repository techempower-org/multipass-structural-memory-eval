"""Regression guard: the suite must not be able to reach paid APIs or the network.

If one of these fails, the autouse fixture in conftest.py has been weakened,
and a plain `pytest` (including the pre-commit hook) may be spending money.
"""

from __future__ import annotations

import os
import socket
import subprocess

import pytest

from sme.eval.judge_base import RubricJudge
from sme.eval.llm_clients import load_api_key

# SME_ALLOW_NETWORK=1 turns the guard off for the whole run (an operator's choice); these assertions are about the
# guard, so they skip then instead of failing.
pytestmark = pytest.mark.skipif(
    os.environ.get("SME_ALLOW_NETWORK") == "1", reason="SME_ALLOW_NETWORK=1: the isolation guard is off by request"
)


def test_no_llm_key_in_environment():
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        assert os.environ.get(var) is None, f"{var} is visible to tests"


@pytest.mark.parametrize("service,env", [
    ("openai", "OPENAI_API_KEY"),
    ("anthropic", "ANTHROPIC_API_KEY"),
    ("openrouter", "OPENROUTER_API_KEY"),
])
def test_keyring_is_unreachable(service, env):
    # The real failure: load_api_key consults the keyring BEFORE the env.
    assert load_api_key(service, env_fallback=env) is None


def test_judge_cannot_build_a_live_client():
    # The exact probe the calibration tests use to decide whether to go live.
    assert RubricJudge(provider="openai")._resolve_client() is None


def test_outbound_connection_is_blocked():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(OSError, match="network blocked"):
            s.connect(("192.0.2.1", 443))  # TEST-NET-1, never routable
    finally:
        s.close()


def test_connect_ex_is_blocked():
    # connect_ex() returns an errno instead of raising, and is a separate method from connect().
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(OSError, match="network blocked"):
            s.connect_ex(("192.0.2.1", 443))
    finally:
        s.close()


def test_udp_sendto_is_blocked():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        with pytest.raises(OSError, match="network blocked"):
            s.sendto(b"x", ("192.0.2.1", 53))
        with pytest.raises(OSError, match="network blocked"):
            s.sendto(b"x", 0, ("192.0.2.1", 53))
    finally:
        s.close()


@pytest.mark.skipif(not hasattr(socket.socket, "sendmsg"), reason="no sendmsg on this platform")
def test_udp_sendmsg_with_an_address_is_blocked():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        with pytest.raises(OSError, match="network blocked"):
            s.sendmsg([b"x"], [], 0, ("192.0.2.1", 53))
    finally:
        s.close()


def test_an_empty_path_gets_only_the_stub():
    # The guard's own PATH builder (imported here, not at module level, so the rest of the file runs without it).
    from tests.conftest import _guarded_path

    assert _guarded_path("/stub", "") == "/stub"  # never "/stub:" (an empty entry is the current directory)
    assert _guarded_path("/stub", "/usr/bin") == "/stub" + os.pathsep + "/usr/bin"
    sep = os.pathsep
    for old in (f"/usr/bin{sep}", f"{sep}/usr/bin", f"/usr/bin{sep}{sep}/bin", sep):
        got = _guarded_path("/stub", old)
        assert "" not in got.split(sep), (old, got)
        assert got.startswith("/stub")


def test_the_guarded_path_has_no_empty_entry():
    assert "" not in os.environ["PATH"].split(os.pathsep)


def test_loopback_is_still_allowed():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    c = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        assert c.connect_ex(srv.getsockname()) == 0
    finally:
        c.close()
        srv.close()


def test_a_child_process_finds_only_the_secret_tool_stub():
    # A shell or child interpreter does not see the in-process subprocess.run patch; PATH is what it inherits.
    r = subprocess.run(["/bin/sh", "-c", "command -v secret-tool; secret-tool lookup service openai"],
                       capture_output=True, text=True, check=False)
    lines = r.stdout.splitlines()
    assert lines and lines[0].endswith("sme-test-stub/secret-tool"), r.stdout
    assert lines[1:] == []  # the stub prints nothing
    assert r.returncode != 0
