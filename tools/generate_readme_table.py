"""
tools/generate_readme_table.py

Generate README results table from compile_results.py output for Protocol 3.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "results" / "final_results_summary_p3.json"


def main():
    if not RESULTS_PATH.exists():
        print(f"Error: {RESULTS_PATH} not found. Run: python compile_results.py --protocol 3", file=sys.stderr)
        sys.exit(1)
    
    with open(RESULTS_PATH) as f:
        data = json.load(f)
    
    # Config order and labels
    configs = [
        ("C3b", "Planned"),
        ("C4b", "Self-Generated"),
        ("C7b", "Random"),
        ("C8b", "Dispersed"),
        ("C3b0", "Planned (lambda=0)"),
    ]
    
    print("| Config | Curriculum | Final Accuracy | Learned | Forgetting |")
    print("|--------|------------|----------------|---------|------------|")
    
    for cfg_id, curriculum in configs:
        if cfg_id not in data:
            continue
        
        cfg_data = data[cfg_id]
        
        # Get per-seed final accuracies
        per_seed = cfg_data.get("per_seed", {})
        seeds = ["42", "7", "123"]
        final_vals = [per_seed.get(s, 0.0) for s in seeds if s in per_seed]
        
        if not final_vals:
            continue
        
        mean_final = cfg_data["mean"]
        min_final = min(final_vals)
        max_final = max(final_vals)
        
        # Format final accuracy
        min_q = round(min_final * 75)
        max_q = round(max_final * 75)
        mean_pct = mean_final * 100
        final_str = f"{mean_pct:.1f}% ({min_q}-{max_q}/75)"
        
        # Get learned and forgetting from splits
        splits = cfg_data.get("splits", {})
        
        # Average learned and forgetting across seeds
        learned_vals = []
        forget_vals = []
        for s in seeds:
            if s in splits and "all" in splits[s]:
                learned_vals.append(splits[s]["all"]["learned"])
                forget_vals.append(splits[s]["all"]["forgetting"])
        
        if learned_vals:
            mean_learned = sum(learned_vals) / len(learned_vals)
            learned_str = f"{mean_learned*100:.1f}%"
        else:
            learned_str = "-"
        
        if forget_vals:
            mean_forget = sum(forget_vals) / len(forget_vals)
            forget_str = f"+{mean_forget*100:.2f}pp"
        else:
            forget_str = "-"
        
        print(f"| {cfg_id} | {curriculum} | {final_str} | {learned_str} | {forget_str} |")
    
    # Untrained baseline
    if "untrained" in data:
        print("| Untrained | Baseline | 0.0% | - | - |")


if __name__ == "__main__":
    main()
