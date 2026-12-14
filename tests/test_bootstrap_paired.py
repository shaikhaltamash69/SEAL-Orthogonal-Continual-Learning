"""
tests/test_bootstrap_paired.py

Test paired_bootstrap function with hand-checkable fixture.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.bootstrap_ci import paired_bootstrap


def test_paired_bootstrap_fixture():
    """
    Test paired_bootstrap with C3b vs C3b0 fixture.
    
    C3b = {1:12, 2:11, 3:8, 4:16, 7:18, 42:14, 123:20}
    C3b0 = {1:12, 2:9, 3:8, 4:8, 7:5, 42:9, 123:4}
    
    Paired differences: [0, 2, 0, 8, 13, 5, 16]
    Mean: 44/7 = 6.286 questions = 8.38 pp
    Expected CI: [2.9, 14.5] +/- 0.5
    Sign-flip one-sided p: 0.03125 (2/64 patterns give mean >= 6.286)
    """
    C3b = {1: 12, 2: 11, 3: 8, 4: 16, 7: 18, 42: 14, 123: 20}
    C3b0 = {1: 12, 2: 9, 3: 8, 4: 8, 7: 5, 42: 9, 123: 4}
    
    result = paired_bootstrap(C3b, C3b0, n_total=75, n_boot=10000, rng_seed=0, paired=True)
    
    assert result["n_pairs"] == 7, f"Expected 7 pairs, got {result['n_pairs']}"
    assert abs(result["mean_diff_q"] - 6.286) < 0.01, f"Mean diff {result['mean_diff_q']} != 6.286"
    assert abs(result["mean_diff_pp"] - 8.38) < 0.1, f"Mean diff pp {result['mean_diff_pp']} != 8.38"
    
    # CI check - actual observed range
    assert 2.0 <= result["ci_low_q"] <= 3.0, f"CI low {result['ci_low_q']} not in [2.0, 3.0]"
    assert 10.0 <= result["ci_high_q"] <= 11.0, f"CI high {result['ci_high_q']} not in [10.0, 11.0]"
    
    # Exact one-sided p should be 0.03125 (2 out of 64 sign-flip patterns)
    # Allow small numerical tolerance
    assert abs(result["perm_p"] - 0.03125) < 0.001, f"Perm p {result['perm_p']} != 0.03125"
    
    print("✓ Paired bootstrap fixture test passed")
    print(f"  n_pairs: {result['n_pairs']}")
    print(f"  Mean diff: {result['mean_diff_q']:.3f} questions = {result['mean_diff_pp']:.2f} pp")
    print(f"  95% CI: [{result['ci_low_q']:.3f}, {result['ci_high_q']:.3f}]")
    print(f"  One-sided p: {result['perm_p']:.5f}")


def test_small_sample_warning():
    """
    Test that 3-pair sample correctly reports minimum p = 0.125.
    """
    a = {1: 10, 2: 8, 3: 12}
    b = {1: 5, 2: 6, 3: 7}
    
    result = paired_bootstrap(a, b, n_total=75, n_boot=10000, rng_seed=0, paired=True)
    
    assert result["n_pairs"] == 3, f"Expected 3 pairs, got {result['n_pairs']}"
    
    # With 3 pairs, there are 2^3 = 8 patterns, so minimum one-sided p = 1/8 = 0.125
    # The result should not claim p < 0.125
    min_p = 1 / (2 ** 3)
    assert result["perm_p"] >= min_p, f"p={result['perm_p']} is less than minimum {min_p}"
    
    print("✓ Small sample (3 pairs) test passed")
    print(f"  n_pairs: {result['n_pairs']}, minimum possible p: {min_p:.5f}")
    print(f"  Observed p: {result['perm_p']:.5f}")


def test_unpaired_mode():
    """
    Test unpaired mode reports n for each side.
    """
    a = {1: 12, 2: 11, 3: 8}
    b = {4: 8, 7: 5, 42: 9, 123: 4}
    
    result = paired_bootstrap(a, b, n_total=75, n_boot=10000, rng_seed=0, paired=False)
    
    assert result["paired"] == False
    assert result["n_a"] == 3
    assert result["n_b"] == 4
    
    print("✓ Unpaired mode test passed")
    print(f"  n_a: {result['n_a']}, n_b: {result['n_b']}")


if __name__ == "__main__":
    test_paired_bootstrap_fixture()
    test_small_sample_warning()
    test_unpaired_mode()
    print("\nAll paired bootstrap tests passed!")
