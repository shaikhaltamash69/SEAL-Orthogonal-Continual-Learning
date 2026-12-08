"""
tests/test_compile_results_p4.py

Test that compile_results.py --protocol 4 reads replay run_logs correctly and
computes metrics (learned/final/forgetting) accurately.
"""
import json
import os
import sys
import subprocess
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def create_replay_fixture(tmp_path: Path, seed: int, num_facts: int = 15):
    """
    Create a minimal but valid C11_replay run_log.json fixture.
    
    Returns:
        run_dir: Path to the created run directory
        expected_metrics: Dict with hand-computed learned/final/forgetting values
    """
    run_id = f"C11_replay_seed{seed}_20261208_000000"
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    
    # Create fact IDs
    fact_ids = [f"fact_{i:03d}" for i in range(1, num_facts + 1)]
    
    # Build steps with known qa_correct values
    # Pattern: step i learns fact i, forgets earlier facts gradually
    steps = {}
    
    for step_num in range(num_facts):
        fact_id = fact_ids[step_num]
        
        # Build qa_correct for all facts learned so far
        qa_correct = {}
        for j in range(step_num + 1):
            fid = fact_ids[j]
            # Fact just learned: 80% correct (4/5)
            # Earlier facts: decay by 10% per step (40% at final step)
            if j == step_num:
                qa_correct[fid] = [1, 1, 1, 1, 0]  # 4/5 = 0.8
            else:
                steps_ago = step_num - j
                correct_count = max(2, 5 - steps_ago)  # decay from 5 to 2
                qa_correct[fid] = [1] * correct_count + [0] * (5 - correct_count)
        
        # Compute accuracy matrix from qa_correct
        accuracy_matrix = {
            fid: sum(qa_correct[fid]) / len(qa_correct[fid])
            for fid in qa_correct
        }
        
        steps[str(step_num)] = {
            "fact_id": fact_id,
            "loss": {"sft_loss": 2.5},
            "accuracy_matrix": accuracy_matrix,
            "qa_correct": qa_correct,
            "mean_accuracy": sum(accuracy_matrix.values()) / len(accuracy_matrix),
        }
    
    # Write run_log.json
    run_log = {
        "run_id": run_id,
        "start_time": "2026-12-08T00:00:00.000000",
        "end_time": "2026-12-08T01:00:00.000000",
        "config": {
            "config_name": "C11_replay",
            "loop_type": "replay",
            "curriculum": "planned",
            "seed": seed,
            "protocol_version": 4,
        },
        "steps": steps,
        "curriculum_order_used": fact_ids,
    }
    
    with open(run_dir / "run_log.json", "w", encoding="utf-8") as f:
        json.dump(run_log, f, indent=2)
    
    # Compute expected metrics by hand
    # Learned accuracy: mean of diagonal (accuracy when fact was just learned)
    learned_accs = []
    for step_num in range(num_facts):
        fact_id = fact_ids[step_num]
        learned_accs.append(steps[str(step_num)]["accuracy_matrix"][fact_id])
    
    learned_mean = sum(learned_accs) / len(learned_accs)
    
    # Final accuracy: mean of last step's accuracy_matrix
    final_step = steps[str(num_facts - 1)]
    final_mean = final_step["mean_accuracy"]
    
    # Forgetting: learned - final
    forgetting = learned_mean - final_mean
    
    expected_metrics = {
        "learned": learned_mean,
        "final": final_mean,
        "forgetting": forgetting,
    }
    
    return run_dir, expected_metrics


def test_compile_results_protocol4_with_fixtures(tmp_path):
    """
    Test compile_results --protocol 4 with fixture runs in tmp_path.
    
    Creates 3 C11_replay runs (seeds 42/123/7) with known qa_correct values,
    verifies the C11 row appears and metrics match hand-computed values.
    
    This test must FAIL if the C11 registry entry is removed.
    """
    print("\n=== Testing compile_results --protocol 4 with fixtures ===")
    
    # Create 3 fixture runs with 15 facts each
    seeds = [42, 123, 7]
    expected_all = {}
    
    for seed in seeds:
        run_dir, expected_metrics = create_replay_fixture(tmp_path, seed, num_facts=15)
        expected_all[seed] = expected_metrics
        print(f"[OK] Created fixture: {run_dir.name}")
        print(f"      Learned: {expected_metrics['learned']:.3f}, "
              f"Final: {expected_metrics['final']:.3f}, "
              f"Forgetting: {expected_metrics['forgetting']:.3f}")
    
    # Compute mean across seeds
    expected_learned = sum(e["learned"] for e in expected_all.values()) / len(seeds)
    expected_final = sum(e["final"] for e in expected_all.values()) / len(seeds)
    expected_forgetting = sum(e["forgetting"] for e in expected_all.values()) / len(seeds)
    
    print(f"\n[Expected C11 row metrics (mean across seeds)]")
    print(f"  Learned: {expected_learned:.3f}")
    print(f"  Final: {expected_final:.3f}")
    print(f"  Forgetting: {expected_forgetting:.3f}")
    
    # Run compile_results --protocol 4 --results-dir tmp_path
    result = subprocess.run(
        [sys.executable, str(ROOT / "compile_results.py"), 
         "--protocol", "4",
         "--results-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    
    # Print output for debugging
    print("\n[compile_results output]")
    print(result.stdout)
    
    if result.returncode != 0:
        print("STDERR:", result.stderr)
        assert False, f"compile_results --protocol 4 failed: {result.stderr}"
    
    # Verify "Protocol v4" appears in output
    assert "Protocol v4" in result.stdout, "Protocol v4 not found in output"
    
    # Verify C11 row appears in output
    assert "C11" in result.stdout, "C11 config not found in output (registry entry missing?)"
    
    # Parse the summary JSON file
    summary_file = tmp_path / "results_summary_p4.json"
    
    # If summary file doesn't exist, compile_results may have written it to ROOT
    # (this is expected behavior when --results-dir is passed)
    # Check both locations
    if not summary_file.exists():
        summary_file = ROOT / "results_summary_p4.json"
    
    assert summary_file.exists(), f"Summary file not found at {summary_file}"
    
    with open(summary_file, encoding="utf-8") as f:
        summary = json.load(f)
    
    print(f"\n[OK] Summary file found: {summary_file}")
    
    # Verify C11 appears in summary
    assert "C11" in summary, "C11 not found in summary JSON (registry entry missing?)"
    
    c11_data = summary["C11"]
    c11_splits = c11_data.get("splits", {})
    
    # Splits are per-seed: {seed: {split_key: {learned, final, forgetting}}}
    # Compute mean across seeds
    actual_learned_vals = []
    actual_final_vals = []
    actual_forgetting_vals = []
    
    for seed in seeds:
        seed_key = str(seed)
        if seed_key in c11_splits and "all" in c11_splits[seed_key]:
            actual_learned_vals.append(c11_splits[seed_key]["all"]["learned"])
            actual_final_vals.append(c11_splits[seed_key]["all"]["final"])
            actual_forgetting_vals.append(c11_splits[seed_key]["all"]["forgetting"])
    
    assert len(actual_learned_vals) == 3, f"Expected 3 seeds, got {len(actual_learned_vals)}"
    
    actual_learned = sum(actual_learned_vals) / len(actual_learned_vals)
    actual_final = sum(actual_final_vals) / len(actual_final_vals)
    actual_forgetting = sum(actual_forgetting_vals) / len(actual_forgetting_vals)
    
    print(f"\n[Actual C11 metrics from summary (mean across seeds)]")
    print(f"  Learned: {actual_learned:.3f}")
    print(f"  Final: {actual_final:.3f}")
    print(f"  Forgetting: {actual_forgetting:.3f}")
    
    # Verify metrics match expected values (within tolerance)
    tolerance = 0.01
    
    assert actual_learned is not None, "learned metric missing from C11 splits"
    assert actual_final is not None, "final metric missing from C11 splits"
    assert actual_forgetting is not None, "forgetting metric missing from C11 splits"
    
    assert abs(actual_learned - expected_learned) < tolerance, \
        f"Learned accuracy mismatch: expected {expected_learned:.3f}, got {actual_learned:.3f}"
    
    assert abs(actual_final - expected_final) < tolerance, \
        f"Final accuracy mismatch: expected {expected_final:.3f}, got {actual_final:.3f}"
    
    assert abs(actual_forgetting - expected_forgetting) < tolerance, \
        f"Forgetting mismatch: expected {expected_forgetting:.3f}, got {actual_forgetting:.3f}"
    
    print(f"\n[OK] All metrics match expected values within tolerance")
    print(f"[OK] Test PASSED")
    
    # Clean up summary file if it was written to ROOT
    if summary_file == ROOT / "results_summary_p4.json":
        summary_file.unlink()
        print(f"[OK] Cleaned up {summary_file}")


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v", "-s"])
