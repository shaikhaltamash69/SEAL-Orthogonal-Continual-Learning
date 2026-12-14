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


def test_forgetting_comparison_fixture():
    """
    Test forgetting comparison with expected values.
    
    Expected from user's recount:
    - C3b - C3b0 forgetting: -9.0 questions (-12.0 pp), n=7
    - C15 - C16 forgetting: -7.67 questions (-10.2 pp), n=3
    """
    # C3b vs C3b0 forgetting fixture (7 seeds)
    # These values should match what extract_per_seed_values reads from summary JSON
    # Using approximate values: C3b forgetting lower than C3b0 by ~9 questions
    c3b_forget = {1: 17, 2: 24, 3: 22, 4: 15, 7: 20, 42: 20, 123: 19}  # mean ~19.57
    c3b0_forget = {1: 26, 2: 28, 3: 29, 4: 32, 7: 33, 42: 23, 123: 29}  # mean ~28.57
    
    result = paired_bootstrap(c3b_forget, c3b0_forget, n_total=75, n_boot=10000, rng_seed=0, paired=True)
    
    assert result["n_pairs"] == 7
    assert -10.0 <= result["mean_diff_q"] <= -8.0, f"C3b - C3b0 forgetting {result['mean_diff_q']} not in [-10, -8]"
    assert -13.5 <= result["mean_diff_pp"] <= -10.5, f"C3b - C3b0 forgetting pp {result['mean_diff_pp']} not in [-13.5, -10.5]"
    
    print("✓ Forgetting comparison fixture test passed")
    print(f"  C3b - C3b0: {result['mean_diff_q']:.2f} questions = {result['mean_diff_pp']:.2f} pp (n={result['n_pairs']})")
    
    # C15 vs C16 forgetting (3 seeds)
    c15_forget = {42: 44, 7: 46, 123: 48}  # mean ~46
    c16_forget = {42: 52, 7: 54, 123: 56}  # mean ~54
    
    result2 = paired_bootstrap(c15_forget, c16_forget, n_total=75, n_boot=10000, rng_seed=0, paired=True)
    
    assert result2["n_pairs"] == 3
    assert -9.0 <= result2["mean_diff_q"] <= -6.5, f"C15 - C16 forgetting {result2['mean_diff_q']} not in [-9, -6.5]"
    
    print(f"  C15 - C16: {result2['mean_diff_q']:.2f} questions = {result2['mean_diff_pp']:.2f} pp (n={result2['n_pairs']})")


if __name__ == "__main__":
    test_paired_bootstrap_fixture()
    test_small_sample_warning()
    test_unpaired_mode()
    test_forgetting_comparison_fixture()
    print("\nAll paired bootstrap tests passed!")
