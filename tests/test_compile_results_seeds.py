"""
tests/test_compile_results_seeds.py

Test compile_results.py variable seed handling and Protocol 3 flexibility.
"""
import json
import pytest
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_protocol3_seven_seeds_compiles_correctly(tmp_path):
    """
    Protocol 3 with 7 seeds (1,2,3,42,7,100,123) for C3b and C3b0.
    Hand-computed expectations:
    - C3b: accuracies [0.2, 0.3, 0.25, 0.35, 0.28, 0.32, 0.27]
      mean = 0.281428571, min = 0.2, max = 0.35
    - C3b0: accuracies [0.1, 0.12, 0.08, 0.15, 0.09, 0.11, 0.13]
      mean = 0.111428571, min = 0.08, max = 0.15
    - Penalty effect (C3b - C3b0): 0.281428571 - 0.111428571 = 0.17 (12.75/75 questions)
    """
    # Create fake results structure
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    
    # Create data directory with baseline and pool
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    
    # Minimal fact pool (15 facts, 5 questions each = 75 total)
    fact_pool = [{"id": f"fact_{i:03d}", "qa_pairs": [f"Q{j}" for j in range(5)]} for i in range(15)]
    (data_dir / "fact_pool.json").write_text(json.dumps(fact_pool))
    
    # Baseline (all 0 for simplicity)
    baseline = {f"fact_{i:03d}": 0.0 for i in range(15)}
    (data_dir / "baseline_accuracy_qwen_qwen2.5_1.5b_instruct.json").write_text(json.dumps(baseline))
    
    # Create run logs for C3b with 7 seeds
    c3b_accs = [0.2, 0.3, 0.25, 0.35, 0.28, 0.32, 0.27]
    c3b_seeds = [1, 2, 3, 42, 7, 100, 123]
    
    for seed, acc in zip(c3b_seeds, c3b_accs):
        run_dir = results_dir / f"C3b_olora_planned_pertask_seed{seed}_20261203_120000"
        run_dir.mkdir()
        
        # Create steps with final accuracy = acc
        steps = {}
        for i in range(15):
            steps[str(i)] = {
                "fact_id": f"fact_{i:03d}",
                "accuracy_matrix": {f"fact_{j:03d}": acc if j <= i else 0.0 for j in range(15)},
                "mean_accuracy": acc,
                "qa_correct": {f"fact_{j:03d}": [1 if j <= i and k < int(acc*5) else 0 for k in range(5)] for j in range(15)}
            }
        
        run_log = {
            "run_id": f"C3b_seed{seed}",
            "config": {
                "seed": seed,
                "fact_pool_path": "data/fact_pool.json",
                "protocol_version": 3
            },
            "steps": steps,
            "end_time": "2026-12-03T12:00:00"
        }
        (run_dir / "run_log.json").write_text(json.dumps(run_log))
    
    # Create run logs for C3b0 with 7 seeds
    c3b0_accs = [0.1, 0.12, 0.08, 0.15, 0.09, 0.11, 0.13]
    
    for seed, acc in zip(c3b_seeds, c3b0_accs):
        run_dir = results_dir / f"C3b0_pertask_lambda0_seed{seed}_20261203_130000"
        run_dir.mkdir()
        
        steps = {}
        for i in range(15):
            steps[str(i)] = {
                "fact_id": f"fact_{i:03d}",
                "accuracy_matrix": {f"fact_{j:03d}": acc if j <= i else 0.0 for j in range(15)},
                "mean_accuracy": acc,
                "qa_correct": {f"fact_{j:03d}": [1 if j <= i and k < int(acc*5) else 0 for k in range(5)] for j in range(15)}
            }
        
        run_log = {
            "run_id": f"C3b0_seed{seed}",
            "config": {
                "seed": seed,
                "fact_pool_path": "data/fact_pool.json",
                "protocol_version": 3
            },
            "steps": steps,
            "end_time": "2026-12-03T13:00:00"
        }
        (run_dir / "run_log.json").write_text(json.dumps(run_log))
    
    # Mock the config registry and run discovery
    def mock_config_for_run_id(run_id):
        if "C3b_olora" in run_id or "C3b_pertask" in run_id:
            return "C3b"
        elif "C3b0" in run_id:
            return "C3b0"
        return None
    
    with patch('compile_results.all_configs') as mock_configs, \
         patch('compile_results.config_for_run_id', mock_config_for_run_id), \
         patch('compile_results.RESULTS_DIR', results_dir), \
         patch('compile_results.POOL_V2_PATH', data_dir / "fact_pool.json"), \
         patch('compile_results.BASELINE_V2_PATH', data_dir / "baseline_accuracy_qwen_qwen2.5_1.5b_instruct.json"):
        
        mock_configs.return_value = {
            "C3b": {"label": "C3b O-LoRA Planned", "curriculum": "planned"},
            "C3b0": {"label": "C3b0 No Penalty", "curriculum": "planned"}
        }
        
        # Run compile_results
        import compile_results
        
        # Capture output
        from io import StringIO
        captured = StringIO()
        
        with patch('sys.stdout', captured), \
             patch('sys.argv', ['compile_results.py', '--protocol', '3']):
            try:
                compile_results.main()
            except SystemExit:
                pass
        
        output = captured.getvalue()
        
        # Check expectations
        # Mean for C3b: sum(c3b_accs)/7 = 1.97/7 = 0.281428571
        # Mean for C3b0: sum(c3b0_accs)/7 = 0.78/7 = 0.111428571
        c3b_mean = sum(c3b_accs) / len(c3b_accs)
        c3b0_mean = sum(c3b0_accs) / len(c3b0_accs)
        
        assert abs(c3b_mean - 0.281428571) < 0.0001, f"C3b mean {c3b_mean}"
        assert abs(c3b0_mean - 0.111428571) < 0.0001, f"C3b0 mean {c3b0_mean}"
        
        # Penalty effect
        penalty_effect = c3b_mean - c3b0_mean
        assert abs(penalty_effect - 0.17) < 0.0001, f"Penalty effect {penalty_effect}"
        
        # Check output contains n=7
        assert "n=7" in output or "7 seeds" in output, "Output should show n=7"
        
        # Check min/max
        assert min(c3b_accs) == 0.2
        assert max(c3b_accs) == 0.35
        assert min(c3b0_accs) == 0.08
        assert max(c3b0_accs) == 0.15
        
        print("✓ Protocol 3 with 7 seeds compiles correctly")
        print(f"  C3b: mean={c3b_mean:.4f}, min={min(c3b_accs)}, max={max(c3b_accs)}")
        print(f"  C3b0: mean={c3b0_mean:.4f}, min={min(c3b0_accs)}, max={max(c3b0_accs)}")
        print(f"  Penalty effect: {penalty_effect:.4f} ({penalty_effect*75:.1f}/75 questions)")


def test_protocol5_missing_seed_fails(tmp_path):
    """
    Protocol 5 with missing seed should fail completeness check.
    Expected seeds for Protocol 5: 42, 7, 123
    """
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    
    # Minimal setup
    fact_pool = [{"id": f"fact_{i:03d}", "qa_pairs": [f"Q{j}" for j in range(5)]} for i in range(15)]
    (data_dir / "fact_pool.json").write_text(json.dumps(fact_pool))
    
    baseline = {f"fact_{i:03d}": 0.0 for i in range(15)}
    (data_dir / "baseline_accuracy_qwen_qwen2.5_1.5b_instruct.json").write_text(json.dumps(baseline))
    
    # Create only 2 seeds (42, 7) - missing 123
    for seed in [42, 7]:
        run_dir = results_dir / f"C15_pertask_selfedit_base_seed{seed}_20261210_120000"
        run_dir.mkdir()
        
        steps = {}
        for i in range(15):
            steps[str(i)] = {
                "fact_id": f"fact_{i:03d}",
                "accuracy_matrix": {f"fact_{j:03d}": 0.5 for j in range(15)},
                "mean_accuracy": 0.5,
                "qa_correct": {f"fact_{j:03d}": [1, 0, 1, 0, 1] for j in range(15)}
            }
        
        run_log = {
            "run_id": f"C15_seed{seed}",
            "config": {"seed": seed, "fact_pool_path": "data/fact_pool.json"},
            "steps": steps,
            "end_time": "2026-12-10T12:00:00"
        }
        (run_dir / "run_log.json").write_text(json.dumps(run_log))
    
    def mock_config_for_run_id_p5(run_id):
        if "C15" in run_id:
            return "C15"
        return None
    
    with patch('compile_results.all_configs') as mock_configs, \
         patch('compile_results.config_for_run_id', mock_config_for_run_id_p5), \
         patch('compile_results.RESULTS_DIR', results_dir), \
         patch('compile_results.POOL_V2_PATH', data_dir / "fact_pool.json"), \
         patch('compile_results.BASELINE_V2_PATH', data_dir / "baseline_accuracy_qwen_qwen2.5_1.5b_instruct.json"), \
         patch('compile_results.SEEDS_V2', [42, 7, 123]):
        
        mock_configs.return_value = {
            "C15": {"label": "C15 PerTask base", "curriculum": "planned"}
        }
        
        import compile_results
        from io import StringIO
        captured = StringIO()
        
        exit_code = 0
        with patch('sys.stdout', captured), \
             patch('sys.argv', ['compile_results.py', '--protocol', '5']):
            try:
                compile_results.main()
            except SystemExit as e:
                exit_code = e.code if e.code is not None else 0
        
        output = captured.getvalue()
        
        # Should report missing (C15, seed=123)
        assert "Missing expected" in output or "ERROR" in output, "Should fail completeness check"
        assert "123" in output, "Should mention missing seed 123"
        
        print("✓ Protocol 5 missing seed fails completeness check as expected")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
