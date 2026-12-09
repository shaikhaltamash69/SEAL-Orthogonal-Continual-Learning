"""
tools/overlap_vs_retention.py

Analyze correlation between adapter subspace overlap and knowledge retention.

Correct implementation requirements:
1. Load adapter_{id}.pt files from PerTaskOLoRA_* checkpoint directories
2. Take learning order from run_log (fact id by step index), not from id number
3. Use Spearman rho and report n
4. Pair each adapter's overlap with earlier adapters against that fact's FINAL accuracy

Usage:
    python tools/overlap_vs_retention.py --run results/PerTaskOLoRA_20261209_*/
    python tools/overlap_vs_retention.py --run results/PerTaskOLoRA_20261209_*/ --output docs/status/overlap_vs_retention.md
"""
from __future__ import annotations

import argparse
import json
import sys
import torch
from pathlib import Path
from typing import Dict, List, Tuple
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_adapter_from_checkpoint(adapter_path: Path) -> Dict[str, torch.Tensor]:
    """
    Load adapter_{id}.pt file.
    
    Format: {adapter_id, rank, alpha, state_dict: {module.A: ..., module.B: ...}}
    
    Returns:
        {module_name: A_tensor}
    """
    if not adapter_path.exists():
        return {}
    
    data = torch.load(adapter_path, map_location='cpu')
    state_dict = data['state_dict']
    
    # Extract A matrices only
    A_matrices = {}
    for key, tensor in state_dict.items():
        if key.endswith('.A'):
            module_name = key[:-2]  # Remove '.A'
            A_matrices[module_name] = tensor.float()
    
    return A_matrices


def compute_adapter_overlap(A_i: torch.Tensor, A_t: torch.Tensor) -> float:
    """
    Compute ||A_i A_t^T||_F^2 for a single pair.
    
    Args:
        A_i: (rank, in_features)
        A_t: (rank, in_features)
    
    Returns:
        Frobenius norm squared
    """
    cross_product = A_i @ A_t.T  # (rank, rank)
    overlap = (torch.norm(cross_product, p='fro') ** 2).item()
    return overlap


def analyze_overlap_vs_retention(run_dir: Path) -> Dict:
    """
    Analyze correlation between adapter overlap and retention.
    
    Returns dict with:
        - run_id
        - fact_order (from run_log)
        - pairwise_overlaps
        - final_accuracies
        - spearman_rho
        - n_pairs
    """
    # Find run_log.json (might be in C13_* subdirectory or run_dir itself)
    run_log_path = run_dir / "run_log.json"
    if not run_log_path.exists():
        # Try finding it in C13_* subdirectories
        c13_dirs = list(run_dir.parent.glob("C13_*"))
        for c13_dir in c13_dirs:
            candidate = c13_dir / "run_log.json"
            if candidate.exists():
                run_log_path = candidate
                break
    
    if not run_log_path.exists():
        raise FileNotFoundError(f"No run_log.json found in {run_dir} or C13_* dirs")
    
    with open(run_log_path) as f:
        run_log = json.load(f)
    
    run_id = run_log.get("run_id", run_dir.name)
    steps = run_log.get("steps", {})
    num_facts = len(steps)
    
    # Extract fact order from run_log (step index -> fact_id)
    fact_order = []
    for step_idx in range(num_facts):
        step_data = steps.get(str(step_idx), {})
        fact_id = step_data.get("fact_id", f"fact_{step_idx:03d}")
        fact_order.append(fact_id)
    
    # Extract FINAL accuracies (last step's accuracy_matrix)
    final_step = steps.get(str(num_facts - 1), {})
    final_accuracies = final_step.get("accuracy_matrix", {})
    
    # Load all adapters from checkpoints
    all_adapters = {}  # {adapter_id: {module_name: A_tensor}}
    for adapter_id in range(1, num_facts + 1):
        # adapter_id corresponds to step_idx + 1
        step_idx = adapter_id - 1
        checkpoint_dir = run_dir / f"checkpoint_step_{step_idx:03d}"
        adapter_path = checkpoint_dir / f"adapter_{adapter_id}.pt"
        
        if adapter_path.exists():
            all_adapters[adapter_id] = load_adapter_from_checkpoint(adapter_path)
    
    if not all_adapters:
        raise ValueError(f"No adapters loaded from {run_dir}")
    
    # Compute pairwise overlaps and pair with retention
    pairs = []
    overlap_values = []
    retention_values = []
    
    for t_id in range(2, num_facts + 1):  # Start from adapter 2 (step 1)
        t_adapters = all_adapters.get(t_id, {})
        if not t_adapters:
            continue
        
        # For adapter t, compute mean overlap with all previous adapters
        overlaps_with_prev = []
        for i_id in range(1, t_id):
            i_adapters = all_adapters.get(i_id, {})
            if not i_adapters:
                continue
            
            # Compute mean overlap across all common modules
            module_overlaps = []
            common_modules = set(i_adapters.keys()) & set(t_adapters.keys())
            
            for module_name in common_modules:
                A_i = i_adapters[module_name]
                A_t = t_adapters[module_name]
                overlap = compute_adapter_overlap(A_i, A_t)
                module_overlaps.append(overlap)
            
            if module_overlaps:
                mean_overlap = sum(module_overlaps) / len(module_overlaps)
                overlaps_with_prev.append((i_id, mean_overlap))
        
        # Mean overlap of adapter t with all previous
        if overlaps_with_prev:
            mean_overlap_t = sum(ov for _, ov in overlaps_with_prev) / len(overlaps_with_prev)
        else:
            mean_overlap_t = 0.0
        
        # Get final accuracy for fact learned at step t-1
        step_idx = t_id - 1
        fact_id = fact_order[step_idx]
        final_acc = final_accuracies.get(fact_id, 0.0)
        
        pairs.append({
            "adapter_id": t_id,
            "step_idx": step_idx,
            "fact_id": fact_id,
            "mean_overlap": mean_overlap_t,
            "final_accuracy": final_acc
        })
        
        overlap_values.append(mean_overlap_t)
        retention_values.append(final_acc)
    
    # Compute Spearman correlation
    if len(overlap_values) >= 2:
        rho, p_value = spearmanr(overlap_values, retention_values)
    else:
        rho, p_value = 0.0, 1.0
    
    n_pairs = len(pairs)
    
    return {
        "run_id": run_id,
        "num_facts": num_facts,
        "fact_order": fact_order,
        "pairs": pairs,
        "spearman_rho": rho,
        "p_value": p_value,
        "n_pairs": n_pairs
    }


def print_analysis(analysis: Dict, output_file: Path | None = None):
    """Print or write analysis report."""
    lines = []
    
    lines.append("# Overlap vs Retention Correlation Analysis")
    lines.append("")
    lines.append(f"**Run:** {analysis['run_id']}")
    lines.append(f"**Num Facts:** {analysis['num_facts']}")
    lines.append("")
    
    lines.append("## Spearman Correlation")
    lines.append("")
    lines.append(f"- **ρ (rho):** {analysis['spearman_rho']:.3f}")
    lines.append(f"- **p-value:** {analysis['p_value']:.4f}")
    lines.append(f"- **n:** {analysis['n_pairs']} pairs")
    lines.append("")
    
    # Interpret
    rho = analysis['spearman_rho']
    if analysis['n_pairs'] < 2:
        interp = "Insufficient data"
    elif abs(rho) < 0.3:
        interp = "Weak/no correlation"
    elif abs(rho) < 0.7:
        interp = "Moderate correlation"
    else:
        interp = "Strong correlation"
    
    if analysis['n_pairs'] >= 2 and rho < 0:
        interp += " (negative: higher overlap → lower retention)"
    elif analysis['n_pairs'] >= 2 and rho > 0:
        interp += " (positive: higher overlap → higher retention)"
    
    lines.append(f"**Interpretation:** {interp}")
    lines.append("")
    
    lines.append("## Pairwise Data")
    lines.append("")
    lines.append("| Adapter | Step | Fact ID | Mean Overlap | Final Accuracy |")
    lines.append("|---------|------|---------|--------------|----------------|")
    
    for pair in analysis['pairs']:
        lines.append(f"| {pair['adapter_id']} | {pair['step_idx']} | {pair['fact_id']} | {pair['mean_overlap']:.4f} | {pair['final_accuracy']:.3f} |")
    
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
        description="Analyze correlation between adapter overlap and retention"
    )
    parser.add_argument(
        "--run",
        type=str,
        required=True,
        help="Path to PerTaskOLoRA_* directory with checkpoint_step_* folders"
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
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
