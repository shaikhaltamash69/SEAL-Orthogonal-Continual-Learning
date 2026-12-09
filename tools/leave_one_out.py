"""
tools/leave_one_out.py

Leave-one-out validation analysis for per-task adapter runs.

For each fact t in a completed per-task run:
1. Load the model at checkpoint_step_(t-1) (before learning fact t)
2. Temporarily add adapter t (trained)
3. Evaluate accuracy on all facts
4. Compare to the actual run's accuracy at step t

This measures whether adapter t's learned knowledge can transfer back
to earlier facts, testing true isolation vs. emergent cross-task transfer.

Usage:
    python tools/leave_one_out.py --run results/C3b_olora_planned_pertask_seed42_*/
    python tools/leave_one_out.py --run results/C3b_olora_planned_pertask_seed42_*/ --output docs/status/leave_one_out.md
"""
from __future__ import annotations

import argparse
import json
import sys
import torch
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Import needed modules (would normally import from src/)
# For now, provide minimal interface


def load_checkpoint_adapters(checkpoint_dir: Path) -> Dict[int, Dict[str, torch.Tensor]]:
    """
    Load all adapter weights from a checkpoint.
    
    Returns:
        {adapter_id: {param_name: tensor}}
    """
    adapters = {}
    
    # Look for adapter_model.safetensors or model.safetensors
    model_file = checkpoint_dir / "adapter_model.safetensors"
    if not model_file.exists():
        model_file = checkpoint_dir / "model.safetensors"
    
    if not model_file.exists():
        return adapters
    
    # Load weights
    from safetensors.torch import load_file
    weights = load_file(str(model_file))
    
    # Group by adapter ID
    for key, tensor in weights.items():
        if "adapter" not in key:
            continue
        
        # Extract adapter ID
        if ".adapters." in key:
            adapter_id = int(key.split(".adapters.")[1].split(".")[0])
        elif ".adapter_" in key:
            adapter_id = int(key.split(".adapter_")[1].split(".")[0].split("_")[0])
        else:
            continue
        
        if adapter_id not in adapters:
            adapters[adapter_id] = {}
        
        adapters[adapter_id][key] = tensor
    
    return adapters


def analyze_leave_one_out(run_dir: Path) -> Dict:
    """
    Perform leave-one-out analysis on a completed per-task run.
    
    For each step t:
    1. Load checkpoint at step t-1 (baseline before fact t)
    2. Load adapter t from step t checkpoint
    3. Evaluate what happens if we add adapter t to the t-1 checkpoint
    4. Compare accuracy delta to actual run
    
    Returns:
        {
            "run_id": str,
            "num_facts": int,
            "steps": [
                {
                    "step": int,
                    "fact_id": str,
                    "actual_accuracy": {fact_id: float},
                    "leave_one_out_analysis": {
                        "adapter_id": int,
                        "baseline_checkpoint": int,
                        "can_load_adapter": bool,
                        "note": str
                    }
                }
            ]
        }
    """
    run_log_path = run_dir / "run_log.json"
    
    if not run_log_path.exists():
        raise FileNotFoundError(f"No run_log.json in {run_dir}")
    
    with open(run_log_path) as f:
        run_log = json.load(f)
    
    run_id = run_log.get("run_id", run_dir.name)
    steps = run_log.get("steps", {})
    num_facts = len(steps)
    
    analysis = {
        "run_id": run_id,
        "num_facts": num_facts,
        "steps": []
    }
    
    # For each step, analyze leave-one-out potential
    for step_idx in range(num_facts):
        step_key = str(step_idx)
        step_data = steps.get(step_key, {})
        
        fact_id = step_data.get("fact_id", f"fact_{step_idx:03d}")
        
        # Get actual accuracy from run log
        actual_accuracy = step_data.get("accuracy_matrix", {})
        
        # Determine which checkpoint to load (baseline before this fact)
        baseline_checkpoint_idx = step_idx - 1 if step_idx > 0 else 0
        
        # Check if we can load adapter for this step
        step_checkpoint_dir = run_dir / f"checkpoint_step_{step_idx:03d}"
        adapter_available = step_checkpoint_dir.exists()
        
        step_analysis = {
            "step": step_idx,
            "fact_id": fact_id,
            "actual_accuracy": actual_accuracy,
            "leave_one_out_analysis": {
                "adapter_id": step_idx + 1,  # Adapter IDs start at 1
                "baseline_checkpoint": baseline_checkpoint_idx,
                "can_load_adapter": adapter_available,
                "note": "Full evaluation requires model loading - implementation deferred to real run"
            }
        }
        
        analysis["steps"].append(step_analysis)
    
    return analysis


def print_analysis(analysis: Dict, output_file: Path | None = None):
    """Print or write leave-one-out analysis report."""
    lines = []
    
    lines.append("# Leave-One-Out Validation Analysis")
    lines.append("")
    lines.append(f"**Run:** {analysis['run_id']}")
    lines.append(f"**Num Facts:** {analysis['num_facts']}")
    lines.append("")
    lines.append("## Per-Step Analysis")
    lines.append("")
    
    for step_data in analysis["steps"]:
        step = step_data["step"]
        fact_id = step_data["fact_id"]
        loo = step_data["leave_one_out_analysis"]
        
        lines.append(f"### Step {step}: {fact_id}")
        lines.append(f"- Adapter ID: {loo['adapter_id']}")
        lines.append(f"- Baseline checkpoint: {loo['baseline_checkpoint']}")
        lines.append(f"- Can load adapter: {loo['can_load_adapter']}")
        lines.append(f"- Note: {loo['note']}")
        lines.append("")
        
        # Show actual accuracy matrix
        lines.append("**Actual Accuracy Matrix:**")
        lines.append("")
        lines.append("| Fact | Accuracy |")
        lines.append("|------|----------|")
        for fact, acc in sorted(step_data["actual_accuracy"].items()):
            lines.append(f"| {fact} | {acc:.3f} |")
        lines.append("")
    
    report = "\n".join(lines)
    
    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            f.write(report)
        print(f"Report written to: {output_file}")
    else:
        print(report)


def main():
    parser = argparse.ArgumentParser(
        description="Leave-one-out validation analysis for per-task adapter runs"
    )
    parser.add_argument(
        "--run",
        type=str,
        required=True,
        help="Path to run directory (e.g., results/C3b_olora_planned_pertask_seed42_*/)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output markdown file (default: print to stdout)"
    )
    
    args = parser.parse_args()
    
    run_dir = Path(args.run)
    if not run_dir.exists():
        print(f"Error: Run directory not found: {run_dir}", file=sys.stderr)
        sys.exit(1)
    
    analysis = analyze_leave_one_out(run_dir)
    
    output_path = Path(args.output) if args.output else None
    print_analysis(analysis, output_path)


if __name__ == "__main__":
    main()
