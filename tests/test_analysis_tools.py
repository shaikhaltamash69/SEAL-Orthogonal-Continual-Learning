"""
tests/test_analysis_tools.py

Tests for Task 4D analysis tools: leave_one_out.py and overlap_vs_retention.py
"""
from __future__ import annotations

import json
import pytest
import sys
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.leave_one_out import (
    analyze_leave_one_out,
    load_checkpoint_adapters
)
from tools.overlap_vs_retention import (
    compute_adapter_overlap,
    compute_pairwise_overlaps,
    extract_retention_metrics,
    compute_correlation,
    analyze_overlap_vs_retention
)


# ---------------------------------------------------------------------------
# Tests for leave_one_out.py
# ---------------------------------------------------------------------------

def test_leave_one_out_basic_structure(tmp_path):
    """Test that analyze_leave_one_out returns expected structure."""
    # Create minimal run_log.json
    run_dir = tmp_path / "test_run"
    run_dir.mkdir()
    
    run_log = {
        "run_id": "test_run_seed42",
        "steps": {
            "0": {
                "fact_id": "fact_001",
                "accuracy_matrix": {"fact_001": 0.8}
            },
            "1": {
                "fact_id": "fact_002",
                "accuracy_matrix": {"fact_001": 0.7, "fact_002": 0.9}
            },
            "2": {
                "fact_id": "fact_003",
                "accuracy_matrix": {"fact_001": 0.6, "fact_002": 0.8, "fact_003": 0.85}
            }
        }
    }
    
    with open(run_dir / "run_log.json", "w") as f:
        json.dump(run_log, f)
    
    analysis = analyze_leave_one_out(run_dir)
    
    assert analysis["run_id"] == "test_run_seed42"
    assert analysis["num_facts"] == 3
    assert len(analysis["steps"]) == 3
    
    # Check first step
    step0 = analysis["steps"][0]
    assert step0["step"] == 0
    assert step0["fact_id"] == "fact_001"
    assert step0["actual_accuracy"] == {"fact_001": 0.8}
    assert step0["leave_one_out_analysis"]["adapter_id"] == 1
    assert step0["leave_one_out_analysis"]["baseline_checkpoint"] == 0


def test_leave_one_out_no_run_log(tmp_path):
    """Test that analyze_leave_one_out raises error when run_log.json is missing."""
    run_dir = tmp_path / "test_run"
    run_dir.mkdir()
    
    with pytest.raises(FileNotFoundError, match="No run_log.json"):
        analyze_leave_one_out(run_dir)


def test_load_checkpoint_adapters_missing_checkpoint(tmp_path):
    """Test that load_checkpoint_adapters returns empty dict for missing checkpoint."""
    checkpoint_dir = tmp_path / "checkpoint_step_000"
    # Don't create the directory
    
    adapters = load_checkpoint_adapters(checkpoint_dir)
    assert adapters == {}


# ---------------------------------------------------------------------------
# Tests for overlap_vs_retention.py
# ---------------------------------------------------------------------------

def test_compute_adapter_overlap():
    """Test overlap computation for a single pair."""
    # Create two simple A matrices
    A_i = torch.randn(16, 128)  # (rank, in_features)
    A_t = torch.randn(16, 128)
    
    overlap = compute_adapter_overlap(A_i, A_t)
    
    # Overlap should be positive
    assert overlap >= 0
    
    # Overlap with itself should be larger
    self_overlap = compute_adapter_overlap(A_i, A_i)
    assert self_overlap > overlap


def test_compute_adapter_overlap_orthogonal():
    """Test that orthogonal matrices have low overlap."""
    # Create orthogonal A matrices
    rank = 8
    in_features = 32
    
    # Use QR decomposition to get orthogonal matrices
    A_i = torch.randn(in_features, rank)
    A_t = torch.randn(in_features, rank)
    
    Q_i, _ = torch.linalg.qr(A_i, mode='reduced')
    Q_t, _ = torch.linalg.qr(A_t, mode='reduced')
    
    A_i = Q_i.T  # (rank, in_features)
    A_t = Q_t.T
    
    overlap = compute_adapter_overlap(A_i, A_t)
    
    # Orthogonal matrices should have low overlap
    # (not exactly zero due to random initialization)
    assert overlap < 100  # Reasonable threshold


def test_compute_pairwise_overlaps():
    """Test pairwise overlap computation for multiple adapters."""
    # Create 3 adapters with 2 modules each
    adapters = {
        1: {
            "module_a": torch.randn(16, 128),
            "module_b": torch.randn(16, 128)
        },
        2: {
            "module_a": torch.randn(16, 128),
            "module_b": torch.randn(16, 128)
        },
        3: {
            "module_a": torch.randn(16, 128),
            "module_b": torch.randn(16, 128)
        }
    }
    
    overlaps = compute_pairwise_overlaps(adapters)
    
    # Should have 3 pairs: (1,2), (1,3), (2,3)
    assert len(overlaps) == 3
    assert (1, 2) in overlaps
    assert (1, 3) in overlaps
    assert (2, 3) in overlaps
    
    # All overlaps should be positive
    for overlap in overlaps.values():
        assert overlap >= 0


def test_extract_retention_metrics():
    """Test extraction of retention metrics from run_log."""
    run_log = {
        "steps": {
            "0": {
                "fact_id": "fact_000",
                "accuracy_matrix": {"fact_000": 0.8}
            },
            "1": {
                "fact_id": "fact_001",
                "accuracy_matrix": {"fact_000": 0.7, "fact_001": 0.9}
            },
            "2": {
                "fact_id": "fact_002",
                "accuracy_matrix": {"fact_000": 0.6, "fact_001": 0.85, "fact_002": 0.95}
            }
        }
    }
    
    retention = extract_retention_metrics(run_log)
    
    # Retention is measured when eval_step > learning_step
    # fact_000 learned at step 0, evaluated at steps 1, 2
    assert (0, 1) in retention
    assert retention[(0, 1)] == 0.7
    assert (0, 2) in retention
    assert retention[(0, 2)] == 0.6
    
    # fact_001 learned at step 1, evaluated at step 2
    assert (1, 2) in retention
    assert retention[(1, 2)] == 0.85
    
    # fact_002 learned at step 2, no retention measurements yet
    # (would need step 3+)


def test_compute_correlation_perfect_positive():
    """Test correlation computation with perfect positive correlation."""
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 4.0, 6.0, 8.0, 10.0]  # y = 2x
    
    r, n = compute_correlation(x, y)
    
    assert n == 5
    assert abs(r - 1.0) < 1e-6  # Should be exactly 1.0


def test_compute_correlation_perfect_negative():
    """Test correlation computation with perfect negative correlation."""
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [10.0, 8.0, 6.0, 4.0, 2.0]  # y = 12 - 2x
    
    r, n = compute_correlation(x, y)
    
    assert n == 5
    assert abs(r - (-1.0)) < 1e-6  # Should be exactly -1.0


def test_compute_correlation_no_correlation():
    """Test correlation computation with no correlation."""
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [3.0, 3.0, 3.0, 3.0, 3.0]  # constant
    
    r, n = compute_correlation(x, y)
    
    assert n == 5
    assert r == 0.0  # Should be exactly 0.0 (zero variance in y)


def test_compute_correlation_insufficient_data():
    """Test correlation with insufficient data."""
    x = [1.0]
    y = [2.0]
    
    r, n = compute_correlation(x, y)
    
    assert n == 1
    assert r == 0.0


def test_analyze_overlap_vs_retention_no_run_log(tmp_path):
    """Test that analyze_overlap_vs_retention raises error when run_log.json is missing."""
    run_dir = tmp_path / "test_run"
    run_dir.mkdir()
    
    with pytest.raises(FileNotFoundError, match="No run_log.json"):
        analyze_overlap_vs_retention(run_dir)


def test_analyze_overlap_vs_retention_no_checkpoints(tmp_path):
    """Test that analyze_overlap_vs_retention raises error when no checkpoints exist."""
    run_dir = tmp_path / "test_run"
    run_dir.mkdir()
    
    run_log = {
        "run_id": "test_run_seed42",
        "steps": {"0": {"fact_id": "fact_000", "accuracy_matrix": {"fact_000": 0.8}}}
    }
    
    with open(run_dir / "run_log.json", "w") as f:
        json.dump(run_log, f)
    
    with pytest.raises(FileNotFoundError, match="No checkpoints found"):
        analyze_overlap_vs_retention(run_dir)


# ---------------------------------------------------------------------------
# Integration tests with real C13 smoke data
# ---------------------------------------------------------------------------

def test_leave_one_out_with_c13_smoke():
    """Test leave_one_out with actual C13 smoke test data (if available)."""
    # Look for C13 smoke test run
    run_dir = ROOT / "results" / "C13_pertask_selfedit_smoke_seed42_20261209_143240"
    
    if not run_dir.exists():
        pytest.skip("C13 smoke test data not available")
    
    analysis = analyze_leave_one_out(run_dir)
    
    assert "run_id" in analysis
    assert "C13_pertask_selfedit_smoke" in analysis["run_id"]
    assert analysis["num_facts"] == 3
    assert len(analysis["steps"]) == 3


def test_overlap_vs_retention_with_c13_smoke():
    """Test overlap_vs_retention with actual C13 smoke test data (if available)."""
    # Look for C13 smoke test run with checkpoints
    run_dir = ROOT / "results" / "C13_pertask_selfedit_smoke_seed42_20261209_143240"
    
    if not run_dir.exists():
        pytest.skip("C13 smoke test data not available")
    
    # Check if checkpoints exist
    checkpoint_dirs = list(run_dir.glob("checkpoint_step_*"))
    if not checkpoint_dirs:
        pytest.skip("C13 smoke test checkpoints not available")
    
    try:
        analysis = analyze_overlap_vs_retention(run_dir)
        
        assert "run_id" in analysis
        assert "C13_pertask_selfedit_smoke" in analysis["run_id"]
        assert analysis["num_adapters"] >= 1
        assert "correlation" in analysis
        assert "r" in analysis["correlation"]
        assert "n" in analysis["correlation"]
        
    except ValueError as e:
        # If we can't load adapters (missing safetensors dependency), skip
        if "Could not load adapters" in str(e):
            pytest.skip(f"Could not load adapters: {e}")
        else:
            raise


# ---------------------------------------------------------------------------
# Command-line interface tests
# ---------------------------------------------------------------------------

def test_leave_one_out_cli_help():
    """Test that leave_one_out.py --help works."""
    import subprocess
    
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "leave_one_out.py"), "--help"],
        capture_output=True,
        text=True
    )
    
    assert result.returncode == 0
    assert "Leave-one-out validation analysis" in result.stdout


def test_overlap_vs_retention_cli_help():
    """Test that overlap_vs_retention.py --help works."""
    import subprocess
    
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "overlap_vs_retention.py"), "--help"],
        capture_output=True,
        text=True
    )
    
    assert result.returncode == 0
    assert "correlation between adapter overlap" in result.stdout
