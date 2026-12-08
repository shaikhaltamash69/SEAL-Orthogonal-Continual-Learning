"""
tests/test_archive_runs_protocol3.py

Test that archive_runs.py correctly identifies Protocol 3 runs as valid.
Protocol 3 uses 15 facts (same pool as Protocol 2).
"""
import json
import pytest
from pathlib import Path
import sys

# Add tools to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from archive_runs import get_expected_steps, classify_run


def test_protocol3_expected_steps():
    """Protocol 3 should expect 15 steps (same as Protocol 2)."""
    log_p3 = {"config": {"protocol_version": 3}}
    assert get_expected_steps(log_p3) == 15, "Protocol 3 should expect 15 steps"
    
    log_p2 = {"config": {"protocol_version": 2}}
    assert get_expected_steps(log_p2) == 15, "Protocol 2 should expect 15 steps"
    
    log_p1 = {"config": {"protocol_version": 1}}
    assert get_expected_steps(log_p1) == 19, "Protocol 1 should expect 19 steps"
    
    log_absent = {"config": {}}
    assert get_expected_steps(log_absent) == 19, "Missing protocol_version defaults to Protocol 1 (19 steps)"


def test_protocol3_complete_run_is_valid(tmp_path):
    """A Protocol 3 run with 15 steps and end_time should be valid."""
    run_dir = tmp_path / "C3b_pertask_seed42_20261207_123456"
    run_dir.mkdir()
    
    log_data = {
        "config": {
            "protocol_version": 3,
            "seed": 42
        },
        "steps": {str(i): {"fact_id": f"fact_{i:03d}"} for i in range(15)},
        "end_time": "2026-12-07T14:00:00"
    }
    
    log_path = run_dir / "run_log.json"
    with open(log_path, "w") as f:
        json.dump(log_data, f)
    
    category, reason = classify_run(run_dir)
    assert category == "valid", f"Complete Protocol 3 run should be valid, got {category}: {reason}"
    assert "15/15" in reason, f"Reason should mention 15/15 steps, got: {reason}"
    assert "protocol 3" in reason.lower(), f"Reason should mention protocol 3, got: {reason}"


def test_protocol3_incomplete_run_is_aborted(tmp_path):
    """A Protocol 3 run with <15 steps should be aborted."""
    run_dir = tmp_path / "C3b_pertask_seed42_20261207_123456"
    run_dir.mkdir()
    
    log_data = {
        "config": {
            "protocol_version": 3,
            "seed": 42
        },
        "steps": {str(i): {"fact_id": f"fact_{i:03d}"} for i in range(10)},  # Only 10 steps
        "end_time": "2026-12-07T14:00:00"
    }
    
    log_path = run_dir / "run_log.json"
    with open(log_path, "w") as f:
        json.dump(log_data, f)
    
    category, reason = classify_run(run_dir)
    assert category == "aborted", f"Incomplete Protocol 3 run should be aborted, got {category}: {reason}"
    assert "10/15" in reason, f"Reason should mention 10/15 steps, got: {reason}"


def test_protocol3_no_endtime_is_aborted(tmp_path):
    """A Protocol 3 run without end_time should be aborted."""
    run_dir = tmp_path / "C3b_pertask_seed42_20261207_123456"
    run_dir.mkdir()
    
    log_data = {
        "config": {
            "protocol_version": 3,
            "seed": 42
        },
        "steps": {str(i): {"fact_id": f"fact_{i:03d}"} for i in range(15)}
        # No end_time
    }
    
    log_path = run_dir / "run_log.json"
    with open(log_path, "w") as f:
        json.dump(log_data, f)
    
    category, reason = classify_run(run_dir)
    assert category == "aborted", f"Protocol 3 run without end_time should be aborted, got {category}: {reason}"
    assert "No end_time" in reason, f"Reason should mention missing end_time, got: {reason}"


def test_mixed_protocols():
    """Verify all protocols have correct expected steps."""
    assert get_expected_steps({"config": {"protocol_version": 1}}) == 19
    assert get_expected_steps({"config": {"protocol_version": 2}}) == 15
    assert get_expected_steps({"config": {"protocol_version": 3}}) == 15
    assert get_expected_steps({"config": {}}) == 19  # default
