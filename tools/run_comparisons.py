"""
tools/run_comparisons.py

Extract per-seed values from run_logs and run paired_bootstrap comparisons.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.bootstrap_ci import paired_bootstrap
from scripts.config_registry import all_configs, config_for_run_id
from compile_results import scan_results, load_pool_size, load_questions_per_fact


def extract_per_seed_values(cfg_id: str, protocol: int, metric: str = "final") -> dict[int, float]:
    """
    Extract per-seed values for a config.
    metric: "final" for final accuracy, "forgetting" from summary JSON
    Returns: {seed: value_in_questions}
    """
    pool_size = load_pool_size(protocol)
    n_questions = pool_size * load_questions_per_fact(protocol)
    
    if metric == "forgetting":
        # Read forgetting from summary JSON (compile_results definition)
        summary_path = ROOT / "results" / f"final_results_summary_p{protocol}.json"
        if not summary_path.exists():
            return {}
        
        with open(summary_path) as f:
            summary = json.load(f)
        
        if cfg_id not in summary or "splits" not in summary[cfg_id]:
            return {}
        
        result = {}
        for seed_key, seed_data in summary[cfg_id]["splits"].items():
            if seed_key.isdigit() or seed_key in ["1", "2", "3", "4", "7", "42", "123"]:
                seed = int(seed_key)
                forgetting_frac = seed_data.get("all", {}).get("forgetting", 0.0)
                result[seed] = forgetting_frac * n_questions
        
        return result
    
    # For "final" metric, scan run_logs
    found_runs = scan_results(protocol, pool_size)
    
    if cfg_id not in found_runs:
        return {}
    
    result = {}
    for seed, run_data in found_runs[cfg_id].items():
        run_id = run_data["run_id"]
        log_path = ROOT / "results" / run_id / "run_log.json"
        
        with open(log_path) as f:
            log = json.load(f)
        
        steps = log.get("steps", {})
        if not steps:
            continue
        
        last_step = str(max(int(k) for k in steps.keys()))
        step_data = steps[last_step]
        
        # Count correct questions in final step
        if "qa_correct" in step_data:
            total_correct = sum(sum(qlist) for qlist in step_data["qa_correct"].values())
        else:
            # Fallback: use mean_accuracy
            total_correct = step_data.get("mean_accuracy", 0.0) * n_questions
        result[seed] = total_correct
    
    return result


def main():
    print("# SEAL PAIRED BOOTSTRAP COMPARISONS")
    print()
    print("Generated with: python tools/run_comparisons.py")
    print()
    
    # Protocol 3 comparisons
    print("## Protocol 3: Per-Task O-LoRA Curriculum Comparisons (n_total=75)")
    print()
    
    comparisons = [
        ("C3b", "C3b0", 3, "final", "C3b (penalty) vs C3b0 (no penalty) - PAIRED"),
        ("C3b", "C4b", 3, "final", "C3b (planned) vs C4b (self-gen) - PAIRED"),
        ("C3b", "C7b", 3, "final", "C3b (planned) vs C7b (random) - PAIRED"),
        ("C3b", "C8b", 3, "final", "C3b (planned) vs C8b (dispersed) - PAIRED (3 shared seeds only)"),
    ]
    
    for cfg_a, cfg_b, protocol, metric, label in comparisons:
        a_vals = extract_per_seed_values(cfg_a, protocol, metric)
        b_vals = extract_per_seed_values(cfg_b, protocol, metric)
        
        if not a_vals or not b_vals:
            print(f"### {label}")
            print(f"**SKIPPED**: No data for {cfg_a} or {cfg_b}")
            print()
            continue
        
        result = paired_bootstrap(a_vals, b_vals, n_total=75, n_boot=10000, rng_seed=0, paired=True)
        
        print(f"### {label}")
        print(f"- **n pairs**: {result['n_pairs']}")
        print(f"- **Mean difference**: {result['mean_diff_q']:.2f} questions = {result['mean_diff_pp']:.2f} pp")
        print(f"- **95% CI**: [{result['ci_low_q']:.2f}, {result['ci_high_q']:.2f}] questions = [{result['ci_low_pp']:.2f}, {result['ci_high_pp']:.2f}] pp")
        print(f"- **One-sided sign-flip permutation p**: {result['perm_p']:.5f}")
        
        ci_excludes_zero = (result['ci_low_q'] > 0) or (result['ci_high_q'] < 0)
        print(f"- **Interpretation**: {'CI excludes 0, suggesting a difference' if ci_excludes_zero else 'CI spans 0, no clear difference'} (n={result['n_pairs']} seeds, pilot)")
        print()
    
    # Forgetting comparison for C3b vs C3b0
    print("### C3b vs C3b0 Forgetting (learned - final) - PAIRED")
    a_forget = extract_per_seed_values("C3b", 3, "forgetting")
    b_forget = extract_per_seed_values("C3b0", 3, "forgetting")
    
    if a_forget and b_forget:
        result = paired_bootstrap(a_forget, b_forget, n_total=75, n_boot=10000, rng_seed=0, paired=True)
        print(f"- **n pairs**: {result['n_pairs']}")
        print(f"- **Mean difference**: {result['mean_diff_q']:.2f} questions = {result['mean_diff_pp']:.2f} pp")
        print(f"- **95% CI**: [{result['ci_low_q']:.2f}, {result['ci_high_q']:.2f}] questions = [{result['ci_low_pp']:.2f}, {result['ci_high_pp']:.2f}] pp")
        print(f"- **One-sided sign-flip permutation p**: {result['perm_p']:.5f}")
        print(f"- **Interpretation**: Lower forgetting in C3b suggests penalty reduces forgetting (n={result['n_pairs']} seeds, pilot)")
    print()
    
    # Protocol 5 comparisons
    print("## Protocol 5: Self-Edit Curriculum Comparisons (n_total=75)")
    print()
    
    p5_comparisons = [
        ("C15", "C16", 5, "final", "C15 (penalty, lambda=0.1) vs C16 (base, lambda=0) - PAIRED"),
        ("C17", "C15", 5, "final", "C17 (w/ replay buffer) vs C15 (penalty) - PAIRED"),
        ("C17", "C16", 5, "final", "C17 (w/ replay buffer) vs C16 (base) - PAIRED"),
    ]
    
    for cfg_a, cfg_b, protocol, metric, label in p5_comparisons:
        a_vals = extract_per_seed_values(cfg_a, protocol, metric)
        b_vals = extract_per_seed_values(cfg_b, protocol, metric)
        
        if not a_vals or not b_vals:
            print(f"### {label}")
            print(f"**SKIPPED**: No data for {cfg_a} or {cfg_b}")
            print()
            continue
        
        result = paired_bootstrap(a_vals, b_vals, n_total=75, n_boot=10000, rng_seed=0, paired=True)
        
        print(f"### {label}")
        print(f"- **n pairs**: {result['n_pairs']}")
        print(f"- **Mean difference**: {result['mean_diff_q']:.2f} questions = {result['mean_diff_pp']:.2f} pp")
        print(f"- **95% CI**: [{result['ci_low_q']:.2f}, {result['ci_high_q']:.2f}] questions = [{result['ci_low_pp']:.2f}, {result['ci_high_pp']:.2f}] pp")
        print(f"- **One-sided sign-flip permutation p**: {result['perm_p']:.5f}")
        
        ci_excludes_zero = (result['ci_low_q'] > 0) or (result['ci_high_q'] < 0)
        print(f"- **Interpretation**: {'CI excludes 0, suggesting a difference' if ci_excludes_zero else 'CI spans 0, no clear difference'} (n={result['n_pairs']} seeds, pilot)")
        print()
    
    # Forgetting for C15 vs C16
    print("### C15 vs C16 Forgetting (learned - final) - PAIRED")
    c15_forget = extract_per_seed_values("C15", 5, "forgetting")
    c16_forget = extract_per_seed_values("C16", 5, "forgetting")
    
    if c15_forget and c16_forget:
        result = paired_bootstrap(c15_forget, c16_forget, n_total=75, n_boot=10000, rng_seed=0, paired=True)
        print(f"- **n pairs**: {result['n_pairs']}")
        print(f"- **Mean difference**: {result['mean_diff_q']:.2f} questions = {result['mean_diff_pp']:.2f} pp")
        print(f"- **95% CI**: [{result['ci_low_q']:.2f}, {result['ci_high_q']:.2f}] questions = [{result['ci_low_pp']:.2f}, {result['ci_high_pp']:.2f}] pp")
        print(f"- **One-sided sign-flip permutation p**: {result['perm_p']:.5f}")
        print(f"- **Interpretation**: C15 (penalty) forgetting vs C16 (base) forgetting (n={result['n_pairs']} seeds, pilot)")
    print()


if __name__ == "__main__":
    main()
