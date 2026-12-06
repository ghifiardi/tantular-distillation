import os
import subprocess
import sys
from pathlib import Path

from agent_service.app import check_distinct_keys

ROOT = Path(__file__).resolve().parents[2]


def test_equal_keys_rejected_without_leaking_value():
    msg = check_distinct_keys({"AGENT_API_KEY": "s3cret", "TANTULAR_GATEWAY_KEY": "s3cret"})
    assert msg and "AGENT_API_KEY" in msg and "s3cret" not in msg


def test_different_or_unset_keys_pass():
    assert check_distinct_keys({"AGENT_API_KEY": "a", "TANTULAR_GATEWAY_KEY": "b"}) is None
    assert check_distinct_keys({"AGENT_API_KEY": "a"}) is None
    assert check_distinct_keys({"TANTULAR_GATEWAY_KEY": "a"}) is None
    assert check_distinct_keys({}) is None


def test_startup_exits_nonzero_on_equal_keys():
    env = {**os.environ, "AGENT_API_KEY": "s3cret", "TANTULAR_GATEWAY_KEY": "s3cret"}
    r = subprocess.run([sys.executable, "-m", "agent_service.app"], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=30)
    assert r.returncode != 0
    assert "AGENT_API_KEY" in r.stderr
    assert "s3cret" not in r.stdout + r.stderr
