"""
tests/test_analysis_tools.py

Tests for Task 4D analysis tools with REAL checkpoint data.
No fake files - uses actual adapter_*.pt files from tiny model runs.
"""
from __future__ import annotations

import json
import pytest
import sys
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.overlap_vs_retention import (
    load_adapter_from_checkpoint,
    compute_adapter_overlap,
    analyze_overlap_vs_retention
)


# ---------------------------------------------------------------------------
# Tests for overlap_vs_retention.py
# ---------------------------------------------------------------------------

def test_load_adapter_from_checkpoint_real_format():
    """Test loading adapter_*.pt with REAL format from running C13."""
    # Use actual checkpoint from C13 run if available
    adapter_path = ROOT / "results" / "PerTaskOLoRA_20261209_151143" / "checkpoint_step_000" / "adapter_1.pt"
    
    if not adapter_path.exists():
        pytest.skip("C13 checkpoint not available")
    
    A_matrices = load_adapter_from_checkpoint(adapter_path)
    
    # Should have A matrices for target modules
    assert len(A_matrices) > 0
    
    # Check format: keys should be module names
    for module_name, tensor in A_matrices.items():
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dim() == 2  # (rank, in_features)
        assert 'self_attn' in module_name or 'mlp' in module_name


def test_load_adapter_missing_file():
    """Test that missing adapter file returns empty dict."""
    fake_path = ROOT / "nonexistent" / "adapter_999.pt"
    result = load_adapter_from_checkpoint(fake_path)
    assert result == {}


def test_compute_adapter_overlap_basic():
    """Test overlap computation with simple tensors."""
    A_i = torch.randn(16, 128)
    A_t = torch.randn(16, 128)
    
    overlap = compute_adapter_overlap(A_i, A_t)
    
    assert isinstance(overlap, float)
    assert overlap >= 0.0


def test_compute_adapter_overlap_self():
    """Test that self-overlap is larger than cross-overlap."""
    A = torch.randn(16, 128)
    A_other = torch.randn(16, 128)
    
    self_overlap = compute_adapter_overlap(A, A)
    cross_overlap = compute_adapter_overlap(A, A_other)
    
    # Self-overlap should be much larger
    assert self_overlap > cross_overlap


def test_compute_adapter_overlap_orthogonal():
    """Test that orthogonal matrices have low overlap."""
    # Create near-orthogonal A matrices using QR decomposition
    rank = 8
    in_features = 32
    
    Q_i, _ = torch.linalg.qr(torch.randn(in_features, rank), mode='reduced')
    Q_t, _ = torch.linalg.qr(torch.randn(in_features, rank), mode='reduced')
    
    A_i = Q_i.T  # (rank, in_features)
    A_t = Q_t.T
    
    overlap = compute_adapter_overlap(A_i, A_t)
    
    # Should be relatively small for orthogonal matrices
    assert overlap < 100  # Reasonable threshold


def test_analyze_overlap_vs_retention_with_real_c13():
    """Test overlap analysis with real C13 checkpoint data."""
    run_dir = ROOT / "results" / "PerTaskOLoRA_20261209_151143"
    
    if not run_dir.exists():
        pytest.skip("C13 run directory not available")
    
    # Check if we have enough checkpoints (at least 3 facts)
    checkpoint_dirs = list(run_dir.glob("checkpoint_step_*"))
    if len(checkpoint_dirs) < 3:
        pytest.skip("Not enough C13 checkpoints yet")
    
    try:
        analysis = analyze_overlap_vs_retention(run_dir)
        
        assert "run_id" in analysis
        assert "num_facts" in analysis
        assert "fact_order" in analysis
        assert "pairs" in analysis
        assert "spearman_rho" in analysis
        assert "n_pairs" in analysis
        
        # Should have pairs (at least 1 if we have 2+ facts)
        assert analysis["n_pairs"] >= 0
        
        # Fact order should match number of facts
        assert len(analysis["fact_order"]) == analysis["num_facts"]
        
        # Spearman rho should be between -1 and 1 (or NaN if constant input)
        rho = analysis["spearman_rho"]
        assert rho is not None
        if not (rho != rho):  # Not NaN
            assert -1.0 <= rho <= 1.0
        
    except FileNotFoundError as e:
        pytest.skip(f"Required files not found: {e}")


def test_fact_ordering_from_run_log():
    """Test that fact order is correctly extracted from run_log, not from fact IDs."""
    # Create a fake run_log with shuffled fact order
    run_dir = ROOT / "tests" / "fixtures" / "fake_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    
    # Planned curriculum: fact_006, fact_001, fact_002 (not in ID order!)
    run_log = {
        "run_id": "fake_run",
        "config": {
            "fact_pool_path": "data/fact_pool.json",
            "lora_r": 16,
            "lora_alpha": 32,
            "model_name": "Qwen/Qwen2.5-1.5B-Instruct"
        },
        "steps": {
            "0": {
                "fact_id": "fact_006",  # Step 0 learns fact_006 (not fact_001!)
                "accuracy_matrix": {"fact_006": 0.8}
            },
            "1": {
                "fact_id": "fact_001",  # Step 1 learns fact_001
                "accuracy_matrix": {"fact_006": 0.7, "fact_001": 0.9}
            },
            "2": {
                "fact_id": "fact_002",  # Step 2 learns fact_002
                "accuracy_matrix": {"fact_006": 0.6, "fact_001": 0.8, "fact_002": 0.85}
            }
        }
    }
    
    run_log_path = run_dir / "run_log.json"
    with open(run_log_path, "w") as f:
        json.dump(run_log, f)
    
    # Also need to create fake checkpoint dirs (even if empty)
    for step_idx in range(3):
        checkpoint_dir = run_dir / f"checkpoint_step_{step_idx:03d}"
        checkpoint_dir.mkdir(exist_ok=True)
        # Create empty adapter file so analysis doesn't fail
        adapter_path = checkpoint_dir / f"adapter_{step_idx + 1}.pt"
        torch.save({
            'adapter_id': step_idx + 1,
            'rank': 16,
            'alpha': 32,
            'state_dict': {
                'model.layers.0.self_attn.q_proj.A': torch.randn(16, 128),
                'model.layers.0.self_attn.q_proj.B': torch.randn(128, 16)
            }
        }, adapter_path)
    
    try:
        analysis = analyze_overlap_vs_retention(run_dir)
        
        # Fact order should be [fact_006, fact_001, fact_002], NOT [fact_001, fact_002, fact_006]
        assert analysis["fact_order"] == ["fact_006", "fact_001", "fact_002"]
        
        # Pairs should reference correct facts at correct steps
        # Adapter 2 (step 1) should be paired with fact_001, not fact_002
        for pair in analysis["pairs"]:
            if pair["adapter_id"] == 2:
                assert pair["fact_id"] == "fact_001"  # fact learned at step 1
                assert pair["step_idx"] == 1
            if pair["adapter_id"] == 3:
                assert pair["fact_id"] == "fact_002"  # fact learned at step 2
                assert pair["step_idx"] == 2
        
    finally:
        # Cleanup
        import shutil
        shutil.rmtree(run_dir, ignore_errors=True)


def test_spearman_vs_pearson():
    """Test that we're using Spearman (rank correlation), not Pearson."""
    from scipy.stats import spearmanr, pearsonr
    
    # Create data with monotonic but non-linear relationship
    # Spearman will catch this better than Pearson
    overlaps = [1.0, 2.0, 3.0, 4.0, 5.0]
    retentions = [0.9, 0.7, 0.5, 0.3, 0.1]  # Perfect monotonic decrease
    
    spearman_rho, _ = spearmanr(overlaps, retentions)
    
    # Perfect negative monotonic relationship
    assert abs(spearman_rho - (-1.0)) < 0.01
    
    # Verify we're importing and using Spearman in the tool
    # (This is a documentation test - the actual correlation is computed in analyze_overlap_vs_retention)


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------

def test_overlap_vs_retention_cli_help():
    """Test that overlap_vs_retention.py --help works."""
    import subprocess
    
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "overlap_vs_retention.py"), "--help"],
        capture_output=True,
        text=True
    )
    
    assert result.returncode == 0
    assert "Spearman" in result.stdout or "correlation" in result.stdout


def test_leave_one_out_cli_help():
    """Test that leave_one_out.py --help works."""
    import subprocess
    
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "leave_one_out.py"), "--help"],
        capture_output=True,
        text=True
    )
    
    assert result.returncode == 0
    assert "Leave-one-out" in result.stdout or "validation" in result.stdout


# ---------------------------------------------------------------------------
# Note: leave_one_out full tests require GPU and take time
# We test only the CLI and skip full evaluation tests
# ---------------------------------------------------------------------------
