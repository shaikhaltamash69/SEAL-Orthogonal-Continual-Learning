"""
tools/bootstrap_ci.py

WP4: Clustered bootstrap confidence intervals for continual learning evaluation.
Resamples facts with replacement, then questions within facts, to compute
empirical 95% bootstrap intervals for:
  1. Single config final accuracy
  2. Curriculum Transfer Gap (CTG) differences between configs (e.g. C3 - C4, C6 - C5)
Supports both new runs (with per-step qa_correct logs) and retroactive v1 runs.

Usage:
    python tools/bootstrap_ci.py --config C3
    python tools/bootstrap_ci.py --diff C3 C4
    python tools/bootstrap_ci.py --diff C6 C5
    python tools/bootstrap_ci.py --config C4 --split new
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.config_registry import all_configs, config_for_run_id, SEEDS_V1
from compile_results import load_baseline, scan_results, load_pool_size, load_questions_per_fact


def extract_question_correctness(run_id: str, results_dir: Path = ROOT / "results") -> dict[str, list[int]]:
    """
    Extract final-step per-question correctness {fact_id: [0/1, ...]} for a completed run.
    If qa_correct is present in step log, uses it; otherwise reconstructs from accuracy_matrix.
    """
    log_path = results_dir / run_id / "run_log.json"
    with open(log_path) as f:
        log = json.load(f)

    steps = log.get("steps", {})
    last_step = str(max(int(k) for k in steps.keys()))
    step_data = steps[last_step]

    # Case 1: qa_correct is explicitly logged
    if "qa_correct" in step_data:
        return {fid: [int(x) for x in res] for fid, res in step_data["qa_correct"].items()}

    # Case 2: reconstruct from accuracy_matrix (each fact has 2 questions in pool)
    acc_matrix = step_data.get("accuracy_matrix", {})
    reconstructed = {}
    for fid, acc in acc_matrix.items():
        if math.isclose(acc, 1.0, abs_tol=1e-3):
            reconstructed[fid] = [1, 1]
        elif math.isclose(acc, 0.5, abs_tol=1e-3):
            reconstructed[fid] = [1, 0]
        else:
            reconstructed[fid] = [0, 0]
    return reconstructed


def bootstrap_config(
    cfg_id: str,
    runs_map: dict[int, dict],
    fact_ids: list[str],
    n_boot: int = 2000,
    rng: random.Random | None = None,
) -> list[float]:
    """
    Run bootstrap resampling for a single config across its available seeds.
    Returns list of bootstrap replicate mean accuracies.
    """
    if rng is None:
        rng = random.Random(42)

    # Pre-extract correctness per seed: {seed: {fact_id: [0/1, ...]}}
    seed_data = {}
    for seed, r in runs_map.items():
        seed_data[seed] = extract_question_correctness(r["run_id"])

    seeds = list(seed_data.keys())
    N = len(fact_ids)
    boot_means = []

    for _ in range(n_boot):
        # 1. Sample facts with replacement
        sampled_facts = [rng.choice(fact_ids) for _ in range(N)]
        
        seed_accs = []
        for s in seeds:
            total_correct = 0
            total_q = 0
            for fid in sampled_facts:
                q_list = seed_data[s].get(fid, [0, 0])
                # 2. Sample questions within fact with replacement
                sampled_q = [rng.choice(q_list) for _ in range(len(q_list))]
                total_correct += sum(sampled_q)
                total_q += len(sampled_q)
            seed_accs.append(total_correct / total_q if total_q > 0 else 0.0)

        boot_means.append(sum(seed_accs) / len(seed_accs))

    return boot_means


def bootstrap_diff(
    cfg_a: str,
    cfg_b: str,
    runs_a: dict[int, dict],
    runs_b: dict[int, dict],
    fact_ids: list[str],
    n_boot: int = 2000,
    rng: random.Random | None = None,
) -> list[float]:
    """
    Run paired bootstrap resampling for the difference (cfg_a - cfg_b).
    """
    if rng is None:
        rng = random.Random(42)

    seed_data_a = {s: extract_question_correctness(r["run_id"]) for s, r in runs_a.items()}
    seed_data_b = {s: extract_question_correctness(r["run_id"]) for s, r in runs_b.items()}
    seeds_a = list(seed_data_a.keys())
    seeds_b = list(seed_data_b.keys())
    N = len(fact_ids)

    boot_diffs = []

    for _ in range(n_boot):
        # Shared resampled facts
        sampled_facts = [rng.choice(fact_ids) for _ in range(N)]

        # Config A
        accs_a = []
        for s in seeds_a:
            corr = 0
            tot = 0
            for fid in sampled_facts:
                ql = seed_data_a[s].get(fid, [0, 0])
                res = [rng.choice(ql) for _ in range(len(ql))]
                corr += sum(res)
                tot += len(res)
            accs_a.append(corr / tot if tot > 0 else 0.0)
        mean_a = sum(accs_a) / len(accs_a)

        # Config B
        accs_b = []
        for s in seeds_b:
            corr = 0
            tot = 0
            for fid in sampled_facts:
                ql = seed_data_b[s].get(fid, [0, 0])
                res = [rng.choice(ql) for _ in range(len(ql))]
                corr += sum(res)
                tot += len(res)
            accs_b.append(corr / tot if tot > 0 else 0.0)
        mean_b = sum(accs_b) / len(accs_b)

        boot_diffs.append(mean_a - mean_b)

    return boot_diffs


def compute_ci(replicates: list[float], alpha: float = 0.05) -> tuple[float, float, float, float]:
    """
    Compute point estimate, standard error, and percentile [low, high] CI.
    """
    replicates.sort()
    n = len(replicates)
    mean_val = sum(replicates) / n
    variance = sum((x - mean_val) ** 2 for x in replicates) / (n - 1)
    se = math.sqrt(variance)
    low_idx = int((alpha / 2.0) * n)
    high_idx = int((1.0 - alpha / 2.0) * n)
    low = replicates[min(low_idx, n - 1)]
    high = replicates[min(high_idx, n - 1)]
    return mean_val, se, low, high


def paired_bootstrap(
    a: dict[int, float],
    b: dict[int, float],
    n_total: int = 75,
    n_boot: int = 10000,
    rng_seed: int = 0,
    paired: bool = True
) -> dict:
    """
    Paired or unpaired bootstrap CI for per-seed values.
    
    Args:
        a: dict mapping seed -> value (e.g., correct questions)
        b: dict mapping seed -> value
        n_total: total questions for percentage conversion
        n_boot: number of bootstrap resamples
        rng_seed: RNG seed for reproducibility
        paired: if True, pair by seed and use only common seeds
    
    Returns:
        dict with n_pairs/n_a/n_b, mean_diff_q, mean_diff_pp, ci_low, ci_high, perm_p
    """
    rng = random.Random(rng_seed)
    
    if paired:
        common_seeds = sorted(set(a.keys()) & set(b.keys()))
        if not common_seeds:
            raise ValueError("No common seeds for paired analysis")
        a_vals = [a[s] for s in common_seeds]
        b_vals = [b[s] for s in common_seeds]
        n_pairs = len(common_seeds)
        
        # Point estimate
        diffs = [a_vals[i] - b_vals[i] for i in range(n_pairs)]
        mean_diff_q = sum(diffs) / n_pairs
        mean_diff_pp = (mean_diff_q / n_total) * 100
        
        # Bootstrap CI
        boot_diffs = []
        for _ in range(n_boot):
            indices = [rng.randint(0, n_pairs - 1) for _ in range(n_pairs)]
            boot_mean = sum(diffs[i] for i in indices) / n_pairs
            boot_diffs.append(boot_mean)
        
        boot_diffs.sort()
        ci_low = boot_diffs[int(0.025 * n_boot)]
        ci_high = boot_diffs[int(0.975 * n_boot)]
        
        # Exact one-sided sign-flip permutation p-value
        # Count how many sign-flip patterns give a mean >= observed
        # For n pairs, there are 2^n patterns
        if n_pairs <= 20:  # Exact enumeration feasible
            count_extreme = 0
            total_patterns = 2 ** n_pairs
            for pattern in range(total_patterns):
                flipped_sum = sum(diffs[i] if (pattern & (1 << i)) else -diffs[i] for i in range(n_pairs))
                flipped_mean = flipped_sum / n_pairs
                if flipped_mean >= mean_diff_q:
                    count_extreme += 1
            perm_p = count_extreme / total_patterns
        else:
            # Monte Carlo approximation
            count_extreme = 0
            n_perm = 10000
            for _ in range(n_perm):
                flipped = [d if rng.random() < 0.5 else -d for d in diffs]
                if sum(flipped) / n_pairs >= mean_diff_q:
                    count_extreme += 1
            perm_p = count_extreme / n_perm
        
        return {
            "n_pairs": n_pairs,
            "mean_diff_q": mean_diff_q,
            "mean_diff_pp": mean_diff_pp,
            "ci_low_q": ci_low,
            "ci_high_q": ci_high,
            "ci_low_pp": (ci_low / n_total) * 100,
            "ci_high_pp": (ci_high / n_total) * 100,
            "perm_p": perm_p,
            "paired": True
        }
    else:
        # Unpaired: report n for each side
        a_vals = list(a.values())
        b_vals = list(b.values())
        mean_a = sum(a_vals) / len(a_vals)
        mean_b = sum(b_vals) / len(b_vals)
        mean_diff_q = mean_a - mean_b
        mean_diff_pp = (mean_diff_q / n_total) * 100
        
        # Bootstrap CI for unpaired difference
        boot_diffs = []
        for _ in range(n_boot):
            boot_a = [a_vals[rng.randint(0, len(a_vals) - 1)] for _ in range(len(a_vals))]
            boot_b = [b_vals[rng.randint(0, len(b_vals) - 1)] for _ in range(len(b_vals))]
            boot_mean = (sum(boot_a) / len(boot_a)) - (sum(boot_b) / len(boot_b))
            boot_diffs.append(boot_mean)
        
        boot_diffs.sort()
        ci_low = boot_diffs[int(0.025 * n_boot)]
        ci_high = boot_diffs[int(0.975 * n_boot)]
        
        return {
            "n_a": len(a_vals),
            "n_b": len(b_vals),
            "mean_diff_q": mean_diff_q,
            "mean_diff_pp": mean_diff_pp,
            "ci_low_q": ci_low,
            "ci_high_q": ci_high,
            "ci_low_pp": (ci_low / n_total) * 100,
            "ci_high_pp": (ci_high / n_total) * 100,
            "paired": False
        }


def main():
    parser = argparse.ArgumentParser(description="Clustered bootstrap confidence intervals for continual learning.")
    parser.add_argument("--config", type=str, default=None, help="Config ID (e.g. C3)")
    parser.add_argument("--diff", type=str, nargs=2, default=None, help="Compute difference between two configs (e.g. --diff C3 C4)")
    parser.add_argument("--paired", action="store_true", help="Use paired_bootstrap CLI mode with --values-a and --values-b")
    parser.add_argument("--values-a", type=str, default=None, help="JSON dict of seed->value for group A")
    parser.add_argument("--values-b", type=str, default=None, help="JSON dict of seed->value for group B")
    parser.add_argument("--n-total", type=int, default=75, help="Total questions for percentage conversion")
    parser.add_argument("--unpaired", action="store_true", help="Use unpaired bootstrap (default: paired)")
    parser.add_argument("--protocol", type=int, default=1, choices=[1, 2, 3, 4, 5], help="Protocol version (default: 1). Protocols 2/3/4/5 use P2 pool and baseline.")
    parser.add_argument("--split", type=str, choices=["all", "new", "pre"], default="all",
                        help="Fact split to evaluate: all, new (prior acc=0), pre (prior acc>0)")
    parser.add_argument("--n-boot", type=int, default=2000, help="Number of bootstrap resamples (default: 2000)")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level (default: 0.05 -> 95% CI)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility")
    args = parser.parse_args()

    pool_size = load_pool_size(args.protocol)
    questions_per_fact = load_questions_per_fact(args.protocol)
    found_runs = scan_results(args.protocol, pool_size)
    baseline = load_baseline(args.protocol)

    # Load the actual fact pool to get correct fact IDs
    # Protocol 3 uses same pool as protocol 2
    pool_path = ROOT / "data" / ("fact_pool_original_19.json" if args.protocol == 1 else "fact_pool.json")
    with open(pool_path) as f:
        pool_data = json.load(f)
    all_facts = [f.get("id", f.get("fact_id")) for f in pool_data]
    
    # Determine fact subset
    if args.split == "new":
        eval_facts = [fid for fid in all_facts if baseline.get(fid, 0.0) == 0.0]
    elif args.split == "pre":
        eval_facts = [fid for fid in all_facts if baseline.get(fid, 0.0) > 0.0]
    else:
        eval_facts = all_facts

    # CLI mode: paired_bootstrap with --values-a and --values-b
    if args.paired:
        if not args.values_a or not args.values_b:
            print("[ERROR] --paired requires --values-a and --values-b as JSON dicts")
            sys.exit(1)
        
        a_dict = json.loads(args.values_a)
        b_dict = json.loads(args.values_b)
        
        # Convert keys to int
        a = {int(k): float(v) for k, v in a_dict.items()}
        b = {int(k): float(v) for k, v in b_dict.items()}
        
        result = paired_bootstrap(a, b, n_total=args.n_total, n_boot=10000, rng_seed=0, paired=not args.unpaired)
        
        print(f"\n{'='*75}")
        if result["paired"]:
            print(f"PAIRED BOOTSTRAP CI (n={result['n_pairs']} pairs)")
            print(f"  Mean difference: {result['mean_diff_q']:.3f} questions = {result['mean_diff_pp']:.2f} pp")
            print(f"  95% CI: [{result['ci_low_q']:.3f}, {result['ci_high_q']:.3f}] questions")
            print(f"          [{result['ci_low_pp']:.2f}, {result['ci_high_pp']:.2f}] pp")
            print(f"  One-sided sign-flip permutation p: {result['perm_p']:.5f}")
            if result["n_pairs"] <= 3:
                min_p = 1 / (2 ** result["n_pairs"])
                print(f"  Warning: n={result['n_pairs']} pairs, minimum possible one-sided p = {min_p:.5f}")
        else:
            print(f"UNPAIRED BOOTSTRAP CI (n_a={result['n_a']}, n_b={result['n_b']})")
            print(f"  Mean difference: {result['mean_diff_q']:.3f} questions = {result['mean_diff_pp']:.2f} pp")
            print(f"  95% CI: [{result['ci_low_q']:.3f}, {result['ci_high_q']:.3f}] questions")
            print(f"          [{result['ci_low_pp']:.2f}, {result['ci_high_pp']:.2f}] pp")
        print(f"{'='*75}\n")
        return

    rng = random.Random(args.seed)

    print(f"\n{'='*75}")
    print(f"BOOTSTRAP CONFIDENCE INTERVALS (Protocol {args.protocol}, Split: {args.split.upper()})")
    print(f"  Facts in split: {len(eval_facts)}  |  Bootstrap replicates: {args.n_boot}  |  Alpha: {args.alpha}")
    print(f"  Resampling: seeds (with replacement), then facts, then questions within fact")
    # Protocol 3 uses same seed count as protocol 2
    n_seeds = len(SEEDS_V1) if args.protocol == 1 else 3
    print(f"  n_seeds={n_seeds}, underpowered")
    print(f"{'='*75}")

    if args.diff:
        cfg_a, cfg_b = args.diff
        if cfg_a not in found_runs or cfg_b not in found_runs:
            print(f"[ERROR] Runs for {cfg_a} or {cfg_b} not found.")
            sys.exit(1)
        runs_a = found_runs[cfg_a]
        runs_b = found_runs[cfg_b]
        
        # Compute point estimate from actual data
        mean_a = sum(r["acc"] for r in runs_a.values()) / len(runs_a)
        mean_b = sum(r["acc"] for r in runs_b.values()) / len(runs_b)
        point_diff = mean_a - mean_b
        
        # Bootstrap for CI
        diffs = bootstrap_diff(cfg_a, cfg_b, runs_a, runs_b, eval_facts, n_boot=args.n_boot, rng=rng)
        mean_d, se_d, low_d, high_d = compute_ci(diffs, alpha=args.alpha)
        ci_pct = int((1.0 - args.alpha) * 100)
        print(f"\nDifference ({cfg_a} - {cfg_b}):")
        print(f"  Point estimate: {point_diff:+.4f} ({point_diff*100:+.2f} pp)")
        print(f"  Bootstrap mean: {mean_d:+.4f} ({mean_d*100:+.2f} pp)")
        print(f"  Std Error:      {se_d:.4f}")
        print(f"  {ci_pct}% CI:         [{low_d:+.4f}, {high_d:+.4f}] ([{low_d*100:+.2f} pp, {high_d*100:+.2f} pp])")
        signif = "Significant (CI excludes 0)" if (low_d > 0 or high_d < 0) else "Not significant (CI spans 0)"
        print(f"  Status:         {signif}")

    elif args.config:
        cfg = args.config
        if cfg not in found_runs:
            print(f"[ERROR] Runs for {cfg} not found.")
            sys.exit(1)
        runs = found_runs[cfg]
        
        # Compute point estimate from actual data
        point_acc = sum(r["acc"] for r in runs.values()) / len(runs)
        
        # Bootstrap for CI
        boots = bootstrap_config(cfg, runs, eval_facts, n_boot=args.n_boot, rng=rng)
        mean_v, se_v, low_v, high_v = compute_ci(boots, alpha=args.alpha)
        ci_pct = int((1.0 - args.alpha) * 100)
        print(f"\nConfig {cfg}:")
        print(f"  Point estimate: {point_acc:.4f} ({point_acc*100:.2f}%)")
        print(f"  Bootstrap mean: {mean_v:.4f} ({mean_v*100:.2f}%)")
        print(f"  Std Error:      {se_v:.4f}")
        print(f"  {ci_pct}% CI:         [{low_v:.4f}, {high_v:.4f}] ([{low_v*100:.2f}%, {high_v*100:.2f}%])")
    else:
        # Default: print C3, C4, and difference C3-C4
        print("\n[Default run: C3 vs C4 and C6 vs C5 CTG differences]")
        for c_a, c_b in [("C3", "C4"), ("C6", "C5")]:
            if c_a in found_runs and c_b in found_runs:
                mean_a = sum(r["acc"] for r in found_runs[c_a].values()) / len(found_runs[c_a])
                mean_b = sum(r["acc"] for r in found_runs[c_b].values()) / len(found_runs[c_b])
                point_diff = mean_a - mean_b
                diffs = bootstrap_diff(c_a, c_b, found_runs[c_a], found_runs[c_b], eval_facts, n_boot=args.n_boot, rng=rng)
                mean_d, se_d, low_d, high_d = compute_ci(diffs, alpha=args.alpha)
                print(f"  {c_a} - {c_b}: point={point_diff:+.4f}, bootstrap={mean_d:+.4f} [{low_d:+.4f}, {high_d:+.4f}] (95% CI)")

    print(f"{'='*75}\n")


if __name__ == "__main__":
    main()
