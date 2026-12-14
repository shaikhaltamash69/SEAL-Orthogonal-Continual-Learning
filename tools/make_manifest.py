"""
tools/make_manifest.py

Generate docs/RESULTS_MANIFEST.md listing all results/*/run_log.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    results_dir = ROOT / "results"
    
    rows = []
    for run_dir in sorted(results_dir.iterdir()):
        if not run_dir.is_dir() or run_dir.name == "archive":
            continue
        
        log_path = run_dir / "run_log.json"
        if not log_path.exists():
            continue
        
        with open(log_path) as f:
            log = json.load(f)
        
        cfg = log.get("config", {})
        config_name = run_dir.name.split("_seed")[0]
        seed = cfg.get("seed", "?")
        protocol = cfg.get("protocol_version", "?")
        steps = len(log.get("steps", {}))
        has_end = "✓" if log.get("end_time") else "✗"
        
        # Compute final accuracy
        step_data = log.get("steps", {})
        if step_data:
            last_step = str(max(int(k) for k in step_data.keys()))
            final_data = step_data[last_step]
            
            if "qa_correct" in final_data:
                total_correct = sum(sum(qlist) for qlist in final_data["qa_correct"].values())
                total_q = sum(len(qlist) for qlist in final_data["qa_correct"].values())
            else:
                # Fallback to mean_accuracy
                total_correct = int(final_data.get("mean_accuracy", 0.0) * 75)
                total_q = 75
            
            final_acc = f"{total_correct}/{total_q}"
        else:
            final_acc = "0/0"
        
        # Mark excluded runs
        excluded = ""
        if steps != 15:
            excluded = "EXCLUDED (steps != 15)"
        elif not log.get("end_time"):
            excluded = "EXCLUDED (no end_time)"
        
        rows.append({
            "config": config_name,
            "seed": seed,
            "protocol": protocol,
            "steps": steps,
            "complete": has_end,
            "final": final_acc,
            "excluded": excluded
        })
    
    # Write manifest
    output_path = ROOT / "docs" / "RESULTS_MANIFEST.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# RESULTS MANIFEST\n\n")
        f.write("Generated with: `python tools/make_manifest.py`\n\n")
        f.write("| Config | Seed | Protocol | Steps | Complete | Final Accuracy | Status |\n")
        f.write("|--------|------|----------|-------|----------|----------------|--------|\n")
        
        for row in rows:
            f.write(f"| {row['config']} | {row['seed']} | {row['protocol']} | {row['steps']} | {row['complete']} | {row['final']} | {row['excluded']} |\n")
    
    print(f"Manifest written to {output_path}")
    print(f"Total runs: {len(rows)}")
    excluded_count = sum(1 for r in rows if r['excluded'])
    print(f"Excluded: {excluded_count}")
    print(f"Valid: {len(rows) - excluded_count}")


if __name__ == "__main__":
    main()
