"""
compile_results.py  (WP1 / WP4 updated)

Compile multi-seed results from results/ and print summary tables.

Key features:
  - Imports config registry from scripts/config_registry.py (single source of truth)
  - Only includes runs with end_time and complete step count
  - Warns on multiple complete runs for (config, seed) and takes the latest
  - Computes fallback rates and exits non-zero if fallback rate > 0.20 (override: --allow-high-fallback)
  - Exits non-zero if any expected (config, seed) is missing
  - Prints accuracy as question counts (e.g. 5/38) and shows per-seed values + min-max ranges
  - WP4: Computes and prints learned accuracy, final accuracy, and forgetting (learned - final),
    split by ALL facts, NEW facts (prior acc = 0), and PRE-KNOWN facts (prior acc > 0)
  - WP4: Always prints Untrained Model baseline row in every table
  - CTG reporting with seed-range overlap check (WITHIN SEED RANGE)
  - Protocol selection via --protocol {1, 2}

Usage:
    python compile_results.py
    python compile_results.py --protocol 1
    python compile_results.py --allow-high-fallback
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.config_registry import (
    FOLDER_PREFIX_TO_CONFIG,
    SEEDS_V1,
    SEEDS_V2,
    all_configs,
    config_for_run_id,
)


RESULTS_DIR = ROOT / "results"
BASELINE_V1_PATH = ROOT / "data" / "baseline_accuracy.json"
BASELINE_V2_PATH = ROOT / "data" / "baseline_accuracy_qwen_qwen2.5_1.5b_instruct.json"
POOL_V1_PATH = ROOT / "data" / "fact_pool_original_19.json"
POOL_V2_PATH = ROOT / "data" / "fact_pool.json"

SELF_GEN_CURRICULA = {"self_generated"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_pool_size(protocol: int) -> int:
    """Load pool size for the given protocol (1 -> 19 facts, 2/3/4 -> 15 facts)."""
    # Protocols 2, 3, and 4 use same pool
    pool_path = POOL_V1_PATH if protocol == 1 else POOL_V2_PATH
    with open(pool_path) as f:
        return len(json.load(f))


def load_questions_per_fact(protocol: int) -> int:
    """
    Return questions per fact for the protocol.
    Protocol 1: 2 questions/fact, Protocol 2/3/4: 5 questions/fact.
    """
    # Protocols 2, 3, and 4 use same pool
    pool_path = POOL_V1_PATH if protocol == 1 else POOL_V2_PATH
    with open(pool_path) as f:
        pool = json.load(f)
        if pool:
            # P1 has "qa_pairs", P2 also has "qa_pairs"
            return len(pool[0].get("qa_pairs", []))
    # Fallback
    return 2 if protocol == 1 else 5


def load_baseline(protocol: int) -> dict[str, float]:
    """
    Load baseline accuracy per fact for the given protocol.
    Protocol 1: data/baseline_accuracy.json
    Protocol 2/3/4: data/baseline_accuracy_qwen_qwen2.5_1.5b_instruct.json
    
    Handles both:
      - Simple flat dict: {fact_id: float}
      - Nested dict: {fact_id: {qa_accuracy_before_training: float, ...}}
    Returns {fact_id: accuracy_float}.
    """
    # Protocol 4 uses same baseline as protocols 2 and 3
    baseline_path = BASELINE_V1_PATH if protocol == 1 else BASELINE_V2_PATH
    if not baseline_path.exists():
        return {}
    with open(baseline_path) as f:
        raw = json.load(f)
    result = {}
    for fact_id, val in raw.items():
        if isinstance(val, (int, float)):
            result[fact_id] = float(val)
        elif isinstance(val, dict):
            result[fact_id] = float(val.get("qa_accuracy_before_training", 0.0))
    return result


def fallback_rate(log: dict) -> float | None:
    """
    Return the fraction of curriculum-choice steps where fallback_used=True.
    Returns None if there are no curriculum choices (planned curriculum).
    """
    choices = [
        step.get("curriculum_choice", {})
        for step in log.get("steps", {}).values()
        if "curriculum_choice" in step
    ]
    if not choices:
        return None
    n_fallback = sum(1 for c in choices if c.get("fallback_used", False))
    return n_fallback / len(choices)


def scan_results(protocol: int, pool_size: int, results_dir: Path = None) -> dict[str, dict[int, dict]]:
    """
    Scan results/ and return {config_id: {seed: {run_id, acc, fallback_rate, metrics}}}.
    Only includes complete, valid runs for the requested protocol.
    Warns when multiple complete runs exist for a (config, seed) and takes latest.
    Computes WP4 metrics (learned, final, forgetting) for all, new, and pre-known facts.
    """
    if results_dir is None:
        results_dir = RESULTS_DIR
    
    baseline = load_baseline(protocol)
    found: dict[str, dict[int, list]] = {}

    for entry in results_dir.iterdir():
        if not entry.is_dir() or entry.name == "archive":
            continue
        run_id = entry.name
        cfg_id = config_for_run_id(run_id)
        if cfg_id is None:
            continue

        log_path = entry / "run_log.json"
        if not log_path.exists():
            continue

        try:
            with open(log_path) as f:
                log = json.load(f)
        except Exception:
            continue

        # Protocol filter: absent protocol_version counts as v1
        run_protocol = log.get("config", {}).get("protocol_version", 1)
        if run_protocol != protocol:
            continue

        # Completeness check
        if "end_time" not in log:
            continue
        steps = log.get("steps", {})
        if len(steps) != pool_size:
            continue

        seed = log.get("config", {}).get("seed")
        if seed is None:
            continue

        order = log.get("curriculum_order_used", [])
        if not order:
            # Fallback to step numerical order
            sorted_step_keys = sorted(steps.keys(), key=lambda k: int(k))
            order = [steps[k].get("fact_id") for k in sorted_step_keys if "fact_id" in steps[k]]

        last_step_key = str(max(int(k) for k in steps.keys()))
        last_acc_matrix = steps[last_step_key].get("accuracy_matrix", {})
        final_acc = steps[last_step_key].get("mean_accuracy", 0.0)

        # WP4: Compute per-fact learned, final, and forgetting
        learned_dict = {}
        final_dict = {}
        forget_dict = {}
        for s_idx, fid in enumerate(order):
            s_key = str(s_idx)
            s_acc_matrix = steps.get(s_key, {}).get("accuracy_matrix", {})
            l_acc = s_acc_matrix.get(fid, 0.0)
            f_acc = last_acc_matrix.get(fid, 0.0)
            learned_dict[fid] = l_acc
            final_dict[fid] = f_acc
            forget_dict[fid] = l_acc - f_acc

        new_facts = [fid for fid in order if baseline.get(fid, 0.0) == 0.0]
        pre_facts = [fid for fid in order if baseline.get(fid, 0.0) > 0.0]

        def _calc_split(fact_subset: list[str]) -> dict[str, float]:
            if not fact_subset:
                return {"learned": 0.0, "final": 0.0, "forgetting": 0.0}
            m_l = sum(learned_dict[f] for f in fact_subset) / len(fact_subset)
            m_f = sum(final_dict[f] for f in fact_subset) / len(fact_subset)
            return {"learned": m_l, "final": m_f, "forgetting": m_l - m_f}

        metrics = {
            "all": _calc_split(order),
            "new": _calc_split(new_facts),
            "pre": _calc_split(pre_facts),
        }

        fb = fallback_rate(log)

        found.setdefault(cfg_id, {}).setdefault(seed, []).append({
            "run_id": run_id,
            "acc": final_acc,
            "fallback_rate": fb,
            "metrics": metrics,
        })

    # For each (config, seed), keep only the latest run_id
    result: dict[str, dict[int, dict]] = {}
    for cfg_id, seed_map in found.items():
        result[cfg_id] = {}
        for seed, runs in seed_map.items():
            if len(runs) > 1:
                runs.sort(key=lambda r: r["run_id"])
                print(
                    f"[WARN] Multiple complete runs for ({cfg_id}, seed={seed}): "
                    + ", ".join(r["run_id"] for r in runs)
                    + f" — using latest: {runs[-1]['run_id']}"
                )
            result[cfg_id][seed] = runs[-1]

    return result


def questions_str(acc: float, n_questions: int) -> str:
    """Format accuracy as 'N/38 (PP.PP%)'."""
    q = round(acc * n_questions)
    return f"{q}/{n_questions} ({acc*100:.2f}%)"


def pp_str(diff: float, n_q: int) -> str:
    """Format difference as '+N/38 (+PP.PPpp)'."""
    q = round(diff * n_q)
    sign = "+" if diff >= 0 else ""
    return f"{sign}{q}/{n_q} ({sign}{diff*100:.2f}pp)"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Fix Windows console encoding for Unicode characters (λ, etc.)
    if sys.platform == "win32" and hasattr(sys.stdout, 'buffer'):
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    parser = argparse.ArgumentParser(description="Compile SEAL multi-seed results.")
    parser.add_argument(
        "--protocol", type=int, default=1, choices=[1, 2, 3, 4, 5],
        help="Protocol version to filter on (default: 1). Protocols 2/3/4/5 use P2 pool and baseline.",
    )
    parser.add_argument(
        "--allow-high-fallback", action="store_true",
        help="Do not exit non-zero when fallback rate > 0.2 for self-gen runs.",
    )
    parser.add_argument(
        "--results-dir", type=str, default=None,
        help="Results directory to scan (default: ROOT/results)",
    )
    args = parser.parse_args()

    # Set results directory
    results_dir = Path(args.results_dir) if args.results_dir else RESULTS_DIR

    pool_size = load_pool_size(args.protocol)
    questions_per_fact = load_questions_per_fact(args.protocol)
    n_questions_all = pool_size * questions_per_fact
    seeds = SEEDS_V1 if args.protocol == 1 else SEEDS_V2

    cfgs = all_configs(args.protocol)
    baseline = load_baseline(args.protocol)

    # Determine fact split counts - filter baseline to only facts in current protocol's pool
    pool_path = POOL_V1_PATH if args.protocol == 1 else POOL_V2_PATH
    with open(pool_path) as f:
        pool_facts = {fact.get("id", fact.get("fact_id")) for fact in json.load(f)}
    
    # Filter baseline to only include facts in the current pool
    baseline_filtered = {fid: acc for fid, acc in baseline.items() if fid in pool_facts}
    
    new_facts_count = sum(1 for v in baseline_filtered.values() if v == 0.0)
    pre_facts_count = sum(1 for v in baseline_filtered.values() if v > 0.0)
    n_q_new = new_facts_count * questions_per_fact
    n_q_pre = pre_facts_count * questions_per_fact

    # Baseline accuracy splits
    if baseline_filtered:
        base_acc_all = sum(baseline_filtered.values()) / len(baseline_filtered)
        base_acc_new = 0.0  # By definition, new facts have 0% baseline
        pre_vals = [v for v in baseline_filtered.values() if v > 0.0]
        base_acc_pre = sum(pre_vals) / len(pre_vals) if pre_vals else None
    else:
        base_acc_all = base_acc_new = base_acc_pre = None

    # Scan results
    found = scan_results(args.protocol, pool_size, results_dir)
    exit_code = 0

    # ── Check completeness ────────────────────────────────────────────────────
    # Protocol 3: require at least 3 seeds per config (original 42/7/123 OR any extras)
    # Other protocols: require exact seeds from SEEDS_V1/SEEDS_V2
    if args.protocol == 3:
        # Protocol 3: flexible seed count
        min_seeds_required = 3
        insufficient = []
        
        for cfg_id in cfgs:
            seed_count = len(found.get(cfg_id, {}))
            if seed_count < min_seeds_required:
                available_seeds = list(found.get(cfg_id, {}).keys()) if cfg_id in found else []
                insufficient.append(f"  {cfg_id}: {seed_count} seeds (need ≥{min_seeds_required}), have: {available_seeds}")
        
        if insufficient:
            print(f"[ERROR] Configs with fewer than {min_seeds_required} seeds:")
            for line in insufficient:
                print(line)
            print("  Re-run missing experiments before compiling.")
            exit_code = 1
    else:
        # Other protocols: exact seed check
        missing = []
        for cfg_id in cfgs:
            for seed in seeds:
                if cfg_id not in found or seed not in found.get(cfg_id, {}):
                    missing.append(f"({cfg_id}, seed={seed})")
        if missing:
            print("[ERROR] Missing expected (config, seed) pairs:")
            for m in missing:
                print(f"  {m}")
            print("  Re-run missing experiments before compiling.")
            exit_code = 1

    # ── Check fallback rates ──────────────────────────────────────────────────
    HIGH_FALLBACK_THRESHOLD = 0.20
    high_fallback_cfgs = []
    for cfg_id, seed_map in found.items():
        cfg_info = cfgs.get(cfg_id, {})
        if cfg_info.get("curriculum") not in SELF_GEN_CURRICULA:
            continue
        for seed, run_data in seed_map.items():
            fb = run_data.get("fallback_rate")
            if fb is not None and fb > HIGH_FALLBACK_THRESHOLD:
                high_fallback_cfgs.append(
                    f"  ({cfg_id}, seed={seed}): fallback_rate={fb:.2%} > {HIGH_FALLBACK_THRESHOLD:.0%}"
                )
    if high_fallback_cfgs and not args.allow_high_fallback:
        print(
            "[ERROR] High fallback rate (> 20%) in self-generated curriculum runs.\n"
            "  These results are NOT valid self-generated curricula.\n"
            "  Fix the curriculum parser and re-run, OR pass --allow-high-fallback."
        )
        for line in high_fallback_cfgs:
            print(line)
        exit_code = 1

    # ── Summary Data Structure ────────────────────────────────────────────────
    summary: dict[str, dict] = {}

    for cfg_id, cfg_info in cfgs.items():
        label = cfg_info["label"]
        seed_runs = found.get(cfg_id, {})
        
        # Protocol 3: use ALL available seeds
        # Other protocols: use only expected seeds
        if args.protocol == 3:
            available_seeds = sorted(seed_runs.keys())
        else:
            available_seeds = [s for s in seeds if s in seed_runs]
        
        seed_final_accs = {s: seed_runs[s]["acc"] for s in available_seeds}

        vals_clean = list(seed_final_accs.values())
        mean_acc = sum(vals_clean) / len(vals_clean) if vals_clean else 0.0
        min_acc = min(vals_clean) if vals_clean else 0.0
        max_acc = max(vals_clean) if vals_clean else 0.0
        n_seeds = len(vals_clean)

        # WP4 metric splits per seed
        splits_per_seed = {}
        for s in available_seeds:
            if s in seed_runs:
                splits_per_seed[s] = seed_runs[s].get("metrics", {})

        summary[cfg_id] = {
            "mean": mean_acc,
            "min": min_acc,
            "max": max_acc,
            "per_seed": seed_final_accs,
            "label": label,
            "splits": splits_per_seed,
            "n_seeds": n_seeds,
            "available_seeds": available_seeds,
        }

    # ── Table 1: Final Accuracy (Overview) ────────────────────────────────────
    print()
    print("=" * 120)  # Wider for more seeds
    print(f"  SEAL RESULTS: FINAL ACCURACY (Protocol v{args.protocol}, {n_questions_all} questions)")
    print("=" * 120)
    # Header shows ALL seed columns
    all_seeds_found = sorted(set(s for cfg_data in summary.values() for s in cfg_data["per_seed"].keys()))
    seed_headers = "".join(f"  s={s:<6}" for s in all_seeds_found)
    print(
        f"  {'ID':<5} {'Method':<25} {seed_headers}  {'Min':>7}  {'Max':>7}"
    )
    print("  " + "-" * 116)

    # Untrained model row
    if base_acc_all is not None:
        b_q = round(base_acc_all * n_questions_all)
        b_row = f"  {'---':<5} {'Untrained model':<25}"
        b_row += f"  {b_q}/{n_questions_all} ({base_acc_all*100:.2f}%)" + "  (same pre-training state)"
        print(b_row)
        print("  " + "-" * 81)

    for cfg_id in cfgs:
        if cfg_id not in summary:
            continue
        data = summary[cfg_id]
        label = data["label"]
        seed_accs = data["per_seed"]
        n_seeds_cfg = data["n_seeds"]
        row = f"  {cfg_id:<5} {label:<25}"
        # Show ALL seeds
        for s in all_seeds_found:
            v = seed_accs.get(s)
            if v is not None:
                q = round(v * n_questions_all)
                row += f"  {q:>2}/{n_questions_all:<3}"
            else:
                row += f"  {'--':>6} "
        min_q = round(data["min"] * n_questions_all)
        max_q = round(data["max"] * n_questions_all)
        all_same = (min_q == max_q)
        row += f"  {min_q:>3}/{n_questions_all}" if not all_same else f"  {'(all same)':>7}"
        row += f"  {max_q:>3}/{n_questions_all}" if not all_same else ""
        print(row)

    # ── Table 2: WP4 Continual Learning Metrics by Fact Split ─────────────────
    def _print_split_table(split_key: str, split_title: str, n_q: int, base_val: float | None):
        print()
        print("-" * 85)
        print(f"  SPLIT: {split_title} ({n_q} questions)")
        print("-" * 85)
        print(f"  {'Config':<5} {'Method':<24} {'Learned (mean [min, max])':<27} {'Final (mean)':<14} {'Forgetting':<14}")
        print("  " + "-" * 81)

        # Untrained row
        if base_val is not None:
            b_q_str = questions_str(base_val, n_q)
            print(f"  {'---':<5} {'Untrained model':<24} {b_q_str:<27} {b_q_str:<14} {'0/0 (0.00pp)':<14}")
            print("  " + "-" * 81)

        for cfg_id in cfgs:
            if cfg_id not in summary:
                continue
            data = summary[cfg_id]
            label = data["label"]
            splits = data["splits"]
            available = data["available_seeds"]

            learned_vals = [splits[s][split_key]["learned"] for s in available if s in splits and split_key in splits[s]]
            final_vals = [splits[s][split_key]["final"] for s in available if s in splits and split_key in splits[s]]
            forget_vals = [splits[s][split_key]["forgetting"] for s in available if s in splits and split_key in splits[s]]

            if not learned_vals:
                continue

            m_l = sum(learned_vals) / len(learned_vals)
            min_l, max_l = min(learned_vals), max(learned_vals)
            m_f = sum(final_vals) / len(final_vals)
            m_fg = sum(forget_vals) / len(forget_vals)

            learned_display = f"{round(m_l*n_q)}/{n_q} ({m_l*100:.1f}%) [{round(min_l*n_q)}-{round(max_l*n_q)}]"
            final_display = f"{round(m_f*n_q)}/{n_q} ({m_f*100:.1f}%)"
            forget_display = pp_str(m_fg, n_q)

            print(f"  {cfg_id:<5} {label:<24} {learned_display:<27} {final_display:<14} {forget_display:<14}")

    _print_split_table("all", f"ALL FACTS ({pool_size} facts)", n_questions_all, base_acc_all)
    _print_split_table("new", f"NEW FACTS ONLY ({new_facts_count} facts, prior accuracy = 0%)", n_q_new, base_acc_new)
    if pre_facts_count > 0:
        _print_split_table("pre", f"PRE-KNOWN FACTS ({pre_facts_count} facts, prior accuracy > 0%)", n_q_pre, base_acc_pre)

    # ── Table 3: CTG Analysis ─────────────────────────────────────────────────
    print()
    print("=" * 85)
    if args.protocol == 3:
        print("  CURRICULUM TRANSFER GAPS & PENALTY EFFECT (Protocol 3)")
    else:
        print("  CURRICULUM TRANSFER GAPS (CTG = planned - self_gen)")
    print("=" * 85)

    def _ctg_analysis(planned_id: str, other_id: str, method: str, comparison: str = "self_gen", split_key: str = "all", n_q: int = n_questions_all):
        if planned_id not in summary or other_id not in summary:
            return
        p_splits = summary[planned_id]["splits"]
        o_splits = summary[other_id]["splits"]
        
        # Use all available seeds, pair where both have it
        p_available = set(summary[planned_id]["available_seeds"])
        o_available = set(summary[other_id]["available_seeds"])
        paired_seeds = sorted(p_available & o_available)
        
        # If no paired seeds, use all from each side
        if paired_seeds:
            p_finals = [p_splits[s][split_key]["final"] for s in paired_seeds if s in p_splits and split_key in p_splits[s]]
            o_finals = [o_splits[s][split_key]["final"] for s in paired_seeds if s in o_splits and split_key in o_splits[s]]
        else:
            p_finals = [p_splits[s][split_key]["final"] for s in p_available if s in p_splits and split_key in p_splits[s]]
            o_finals = [o_splits[s][split_key]["final"] for s in o_available if s in o_splits and split_key in o_splits[s]]

        if not p_finals or not o_finals:
            return

        p_mean = sum(p_finals) / len(p_finals)
        o_mean = sum(o_finals) / len(o_finals)
        diff_mean = p_mean - o_mean

        p_range = max(p_finals) - min(p_finals)
        o_range = max(o_finals) - min(o_finals)
        max_range = max(p_range, o_range)
        within_range = abs(diff_mean) <= max_range

        flag = "  << WITHIN SEED RANGE (not statistically significant)" if within_range else ""
        
        if comparison == "penalty":
            direction = "penalty helps" if diff_mean > 0 else ("no penalty better" if diff_mean < 0 else "tied")
            gap_name = "Penalty effect"
        else:
            direction = "planned better" if diff_mean > 0 else (f"{comparison} better" if diff_mean < 0 else "tied")
            gap_name = "CTG"
        
        q_diff = round(diff_mean * n_q)
        sign = "+" if diff_mean >= 0 else ""

        n_p = len(p_finals)
        n_o = len(o_finals)
        n_info = f" (n={n_p} vs n={n_o})" if n_p != n_o else f" (n={n_p})"

        print(
            f"  {method} {gap_name} ({planned_id} - {other_id}) [{split_key.upper()}]: "
            f"{sign}{q_diff}/{n_q} ({sign}{diff_mean*100:.2f}pp) [{direction}]{flag}{n_info}"
        )
        print(
            f"    {planned_id}: {min(p_finals)*100:.1f}% - {max(p_finals)*100:.1f}% (range {p_range*100:.1f}pp)"
        )
        print(
            f"    {other_id}: {min(o_finals)*100:.1f}% - {max(o_finals)*100:.1f}% (range {o_range*100:.1f}pp)"
        )

    if args.protocol == 3:
        # Protocol 3: Per-task O-LoRA curriculum comparisons and penalty effect
        print("  Curriculum Transfer Gaps (C3b planned baseline):")
        _ctg_analysis("C3b", "C4b", "C3b vs C4b (self-gen)", "self-gen", "all", n_questions_all)
        print()
        _ctg_analysis("C3b", "C7b", "C3b vs C7b (random)  ", "random", "all", n_questions_all)
        print()
        _ctg_analysis("C3b", "C8b", "C3b vs C8b (dispersed)", "dispersed", "all", n_questions_all)
        
        print("\n  Penalty Effect (orthogonality penalty λ=0.1 vs λ=0):")
        _ctg_analysis("C3b", "C3b0", "C3b vs C3b0 (penalty)", "penalty", "all", n_questions_all)
    else:
        # Protocol 1 and 2: Original CTG analysis
        print("  Overall (All Facts):")
        _ctg_analysis("C3", "C4", "O-LoRA", "self-gen", "all", n_questions_all)
        print()
        _ctg_analysis("C6", "C5", "LoRI  ", "self-gen", "all", n_questions_all)

        print("\n  On Genuinely New Facts Only:")
        _ctg_analysis("C3", "C4", "O-LoRA", "self-gen", "new", n_q_new)
        print()
        _ctg_analysis("C6", "C5", "LoRI  ", "self-gen", "new", n_q_new)
    
    print("=" * 85)

    # ── Save JSON Summary ─────────────────────────────────────────────────────
    out = {}
    for cfg_id, data in summary.items():
        out[cfg_id] = {
            "mean": data["mean"],
            "min": data["min"],
            "max": data["max"],
            "per_seed": {str(k): v for k, v in data["per_seed"].items()},
            "splits": data["splits"],
        }
    if base_acc_all is not None:
        out["untrained"] = {
            "mean": base_acc_all,
            "all": base_acc_all,
            "new": base_acc_new,
            "pre": base_acc_pre,
        }
    # Save protocol-specific summary
    # Use "final_results_summary" for default dir, "results_summary" for custom dir
    if args.results_dir:
        out_path_protocol = results_dir / f"results_summary_p{args.protocol}.json"
    else:
        out_path_protocol = results_dir / f"final_results_summary_p{args.protocol}.json"
    
    with open(out_path_protocol, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved: {out_path_protocol}")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
