"""
tools/overlap_vs_retention.py

Analyze correlation between adapter subspace overlap and knowledge retention.

For per-task runs (C3b, C13, C14):
1. Compute pairwise adapter overlap (||A_i A_t^T||_F^2) for all adapter pairs
2. Extract retention metrics: accuracy on fact i at all subsequent steps
3. Correlate overlap with retention: does higher overlap between adapters i and t
   predict better retention of fact i after learning fact t?

Hypothesis: Higher overlap → worse retention (more interference)
           Lower overlap → better retention (better isolation)

Usage:
    python tools/overlap_vs_retention.py --run results/C3b_olora_planned_pertask_seed42_*/
    python tools/overlap_vs_retention.py --run results/C13_pertask_selfedit_seed42_*/ --output docs/status/overlap_vs_retention.md
"""
from __future__ import annotations

import argparse
import json
import sys
import torch
from pathlib import Path
from typing import Dict, List, Tuple
import math

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_adapters_from_checkpoint(checkpoint_dir: Path) -> Dict[int, Dict[str, torch.Tensor]]:
    """
    Load all adapter A matrices from a checkpoint.
    
    Returns:
        {adapter_id: {module_name: A_tensor}}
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
    
    # Group by adapter ID and extract A matrices
    for key, tensor in weights.items():
        if "adapter" not in key or not (key.endswith("_A") or key.endswith(".A")):
            continue
        
        # Extract adapter ID and module name
        if ".adapters." in key:
            adapter_id = int(key.split(".adapters.")[1].split(".")[0])
            module_name = key.split(".adapters.")[0]
        elif ".adapter_" in key and "_A" in key:
            parts = key.split(".adapter_")
            module_name = parts[0]
            adapter_id = int(parts[1].split("_")[0])
        else:
            continue
        
        if adapter_id not in adapters:
            adapters[adapter_id] = {}
        
        adapters[adapter_id][module_name] = tensor.float()
    
    return adapters


def compute_adapter_overlap(A_i: torch.Tensor, A_t: torch.Tensor) -> float:
    """
    Compute ||A_i A_t^T||_F^2 for a single pair of A matrices.
    
    Args:
        A_i: (rank, in_features)
        A_t: (rank, in_features)
    
    Returns:
        Overlap value (Frobenius norm squared)
    """
    # A_i @ A_t^T -> (rank, rank)
    cross_product = A_i @ A_t.T
    
    # Frobenius norm squared
    overlap = (torch.norm(cross_product, p='fro') ** 2).item()
    
    return overlap


def compute_pairwise_overlaps(adapters: Dict[int, Dict[str, torch.Tensor]]) -> Dict[Tuple[int, int], float]:
    """
    Compute overlap for all pairs (i, t) where i < t.
    
    Returns:
        {(adapter_i, adapter_t): mean_overlap_across_modules}
    """
    overlaps = {}
    adapter_ids = sorted(adapters.keys())
    
    for t_idx, t_id in enumerate(adapter_ids):
        for i_id in adapter_ids[:t_idx]:
            # Compute mean overlap across all target modules
            module_overlaps = []
            
            # Find common modules
            common_modules = set(adapters[i_id].keys()) & set(adapters[t_id].keys())
            
            for module_name in common_modules:
                A_i = adapters[i_id][module_name]
                A_t = adapters[t_id][module_name]
                
                overlap = compute_adapter_overlap(A_i, A_t)
                module_overlaps.append(overlap)
            
            if module_overlaps:
                overlaps[(i_id, t_id)] = sum(module_overlaps) / len(module_overlaps)
    
    return overlaps


def extract_retention_metrics(run_log: Dict) -> Dict[Tuple[int, int], float]:
    """
    Extract retention metrics: accuracy of fact i at step t (where t > i).
    
    Returns:
        {(fact_step_i, eval_step_t): accuracy}
    """
    retention = {}
    steps = run_log.get("steps", {})
    
    for step_idx in range(len(steps)):
        step_key = str(step_idx)
        step_data = steps.get(step_key, {})
        
        accuracy_matrix = step_data.get("accuracy_matrix", {})
        
        # For each fact evaluated at this step
        for fact_id, acc in accuracy_matrix.items():
            # Determine fact's original step (assume fact_id format: "fact_NNN")
            try:
                if fact_id.startswith("fact_"):
                    fact_step = int(fact_id.split("_")[1])
                else:
                    continue
            except (ValueError, IndexError):
                continue
            
            # Only record if this is a retention measurement (eval_step > learning_step)
            if step_idx > fact_step:
                retention[(fact_step, step_idx)] = acc
    
    return retention


def compute_correlation(x: List[float], y: List[float]) -> Tuple[float, int]:
    """
    Compute Pearson correlation coefficient.
    
    Returns:
        (correlation, n_samples)
    """
    if len(x) != len(y) or len(x) < 2:
        return 0.0, len(x)
    
    n = len(x)
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    
    numerator = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(n))
    denom_x = math.sqrt(sum((x[i] - mean_x) ** 2 for i in range(n)))
    denom_y = math.sqrt(sum((y[i] - mean_y) ** 2 for i in range(n)))
    
    if denom_x == 0 or denom_y == 0:
        return 0.0, n
    
    correlation = numerator / (denom_x * denom_y)
    return correlation, n


def analyze_overlap_vs_retention(run_dir: Path) -> Dict:
    """
    Analyze correlation between adapter overlap and knowledge retention.
    
    Returns:
        {
            "run_id": str,
            "num_adapters": int,
            "pairwise_overlaps": {(i, t): overlap},
            "retention_metrics": {(i, t): accuracy},
            "correlation": {
                "r": float,
                "n": int,
                "interpretation": str
            },
            "pairs": [
                {
                    "adapter_i": int,
                    "adapter_t": int,
                    "overlap": float,
                    "retention": float | None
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
    
    # Load adapters from final checkpoint
    checkpoint_dirs = sorted([d for d in run_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint_step_")])
    if not checkpoint_dirs:
        raise FileNotFoundError(f"No checkpoints found in {run_dir}")
    
    final_checkpoint = checkpoint_dirs[-1]
    adapters = load_adapters_from_checkpoint(final_checkpoint)
    
    if not adapters:
        raise ValueError(f"Could not load adapters from {final_checkpoint}")
    
    # Compute pairwise overlaps
    overlaps = compute_pairwise_overlaps(adapters)
    
    # Extract retention metrics
    retention = extract_retention_metrics(run_log)
    
    # Match overlaps with retention
    pairs = []
    overlap_values = []
    retention_values = []
    
    for (i, t), overlap in overlaps.items():
        # Map adapter IDs to fact steps (adapter ID starts at 1, step starts at 0)
        fact_i = i - 1
        eval_t = t - 1
        
        retention_key = (fact_i, eval_t)
        retention_acc = retention.get(retention_key, None)
        
        pairs.append({
            "adapter_i": i,
            "adapter_t": t,
            "overlap": overlap,
            "retention": retention_acc
        })
        
        if retention_acc is not None:
            overlap_values.append(overlap)
            retention_values.append(retention_acc)
    
    # Compute correlation
    r, n = compute_correlation(overlap_values, retention_values)
    
    # Interpret correlation
    if n < 2:
        interpretation = "Insufficient data"
    elif abs(r) < 0.3:
        interpretation = "Weak/no correlation"
    elif abs(r) < 0.7:
        interpretation = "Moderate correlation"
    else:
        interpretation = "Strong correlation"
    
    if n >= 2 and r < 0:
        interpretation += " (negative: higher overlap → lower retention)"
    elif n >= 2 and r > 0:
        interpretation += " (positive: higher overlap → higher retention)"
    
    return {
        "run_id": run_id,
        "num_adapters": len(adapters),
        "pairwise_overlaps": {f"{i},{t}": v for (i, t), v in overlaps.items()},
        "retention_metrics": {f"{i},{t}": v for (i, t), v in retention.items()},
        "correlation": {
            "r": r,
            "n": n,
            "interpretation": interpretation
        },
        "pairs": pairs
    }


def print_analysis(analysis: Dict, output_file: Path | None = None):
    """Print or write overlap vs retention analysis report."""
    lines = []
    
    lines.append("# Overlap vs Retention Correlation Analysis")
    lines.append("")
    lines.append(f"**Run:** {analysis['run_id']}")
    lines.append(f"**Num Adapters:** {analysis['num_adapters']}")
    lines.append("")
    
    corr = analysis["correlation"]
    lines.append("## Correlation Results")
    lines.append("")
    lines.append(f"- **Pearson r:** {corr['r']:.3f}")
    lines.append(f"- **Sample size:** {corr['n']} pairs")
    lines.append(f"- **Interpretation:** {corr['interpretation']}")
    lines.append("")
    
    lines.append("## Pairwise Data")
    lines.append("")
    lines.append("| Adapter i | Adapter t | Overlap | Retention (acc at t) |")
    lines.append("|-----------|-----------|---------|----------------------|")
    
    for pair in analysis["pairs"]:
        i = pair["adapter_i"]
        t = pair["adapter_t"]
        overlap = pair["overlap"]
        retention = pair["retention"]
        
        retention_str = f"{retention:.3f}" if retention is not None else "N/A"
        lines.append(f"| {i} | {t} | {overlap:.4f} | {retention_str} |")
    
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
        description="Analyze correlation between adapter overlap and knowledge retention"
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
    
    try:
        analysis = analyze_overlap_vs_retention(run_dir)
        output_path = Path(args.output) if args.output else None
        print_analysis(analysis, output_path)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
