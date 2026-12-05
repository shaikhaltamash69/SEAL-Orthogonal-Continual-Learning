"""
tools/measure_overlap.py

Measure actual adapter overlap from saved checkpoints.

For each C3b and C3b0 run, loads saved adapter weights and computes
the unweighted orthogonality penalty: sum_{i<t} ||A_i A_t^T||_F^2
across all adapter pairs and target modules.

Also computes baseline overlap for randomly initialized adapters
(same initialization: kaiming_uniform_ with a=sqrt(5)).

Output: docs/status/overlap_measurement.md
"""

import json
import math
import sys
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def kaiming_uniform_init(shape: Tuple[int, int], a: float = math.sqrt(5)) -> torch.Tensor:
    """Initialize tensor with kaiming_uniform like PEFT."""
    tensor = torch.empty(*shape)
    nn.init.kaiming_uniform_(tensor, a=a)
    return tensor


def compute_pairwise_overlap(A_dict: Dict[int, torch.Tensor]) -> List[float]:
    """
    Compute ||A_i A_t^T||_F^2 for all pairs i < t.
    
    Args:
        A_dict: {adapter_id: A_matrix (rank, in_features)}
    
    Returns:
        List of overlap values, one per pair
    """
    overlaps = []
    adapter_ids = sorted(A_dict.keys())
    
    for i, t_id in enumerate(adapter_ids):
        for prev_id in adapter_ids[:i]:
            A_prev = A_dict[prev_id]
            A_current = A_dict[t_id]
            
            # Compute A_i @ A_t^T (rank x rank)
            cross_product = A_prev @ A_current.T
            
            # Frobenius norm squared
            overlap = (torch.norm(cross_product, p='fro') ** 2).item()
            overlaps.append(overlap)
    
    return overlaps


def load_run_adapters(run_dir: Path) -> Dict[str, Dict[int, torch.Tensor]]:
    """
    Load all adapter A matrices from a run's checkpoints.
    
    Returns:
        {target_module_name: {adapter_id: A_matrix}}
    """
    all_A = {}
    
    # Find all checkpoint_step_* folders
    checkpoint_dirs = sorted([d for d in run_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint_step_")])
    
    if not checkpoint_dirs:
        return all_A
    
    # Use the last checkpoint (should have all adapters)
    last_checkpoint = checkpoint_dirs[-1]
    
    # Look for model.safetensors (merged model with adapters)
    model_file = last_checkpoint / "model.safetensors"
    
    if not model_file.exists():
        # Try .pt file as fallback
        model_file = last_checkpoint / "model.pt"
        if not model_file.exists():
            return all_A
    
    # Load weights
    if model_file.suffix == ".safetensors":
        from safetensors.torch import load_file
        weights = load_file(str(model_file))
    else:
        weights = torch.load(model_file, map_location="cpu")
    
    # Extract A matrices for each target module and adapter
    # Key format examples:
    # - "model.layers.0.self_attn.q_proj.adapters.1.A"
    # - "model.layers.0.self_attn.q_proj.adapter_1_A"
    for key, tensor in weights.items():
        # Look for adapter A matrices
        if "adapter" not in key or not (key.endswith("_A") or key.endswith(".A")):
            continue
        
        # Extract adapter ID and module name
        if ".adapters." in key:
            # Format: ...adapters.1.A
            adapter_id = int(key.split(".adapters.")[1].split(".")[0])
            module_name = key.split(".adapters.")[0]
        elif ".adapter_" in key and "_A" in key:
            # Format: ...adapter_1_A
            parts = key.split(".adapter_")
            module_name = parts[0]
            adapter_id = int(parts[1].split("_")[0])
        else:
            continue
        
        if module_name not in all_A:
            all_A[module_name] = {}
        
        all_A[module_name][adapter_id] = tensor.float()
    
    return all_A


def measure_run_overlap(run_dir: Path) -> Tuple[float, int]:
    """
    Measure mean overlap per pair for one run.
    
    Returns:
        (mean_overlap, num_pairs)
    """
    all_A = load_run_adapters(run_dir)
    
    if not all_A:
        return 0.0, 0
    
    # Compute overlap for all modules and all pairs
    all_overlaps = []
    for module_name, A_dict in all_A.items():
        overlaps = compute_pairwise_overlap(A_dict)
        all_overlaps.extend(overlaps)
    
    if not all_overlaps:
        return 0.0, 0
    
    return sum(all_overlaps) / len(all_overlaps), len(all_overlaps)


def measure_random_baseline(num_adapters: int = 15, rank: int = 16, in_features: int = 1536, num_modules: int = 4) -> float:
    """
    Measure overlap for randomly initialized adapters.
    
    Args:
        num_adapters: Number of adapters (15 for our experiments)
        rank: LoRA rank (16)
        in_features: Input features (1536 for Qwen 1.5B)
        num_modules: Number of target modules per layer (4: q,k,v,o)
    
    Returns:
        Mean overlap per pair
    """
    # Initialize random A matrices with same init as PEFT
    all_overlaps = []
    
    for _ in range(num_modules):
        A_dict = {}
        for i in range(1, num_adapters + 1):
            A_dict[i] = kaiming_uniform_init((rank, in_features), a=math.sqrt(5))
        
        overlaps = compute_pairwise_overlap(A_dict)
        all_overlaps.extend(overlaps)
    
    return sum(all_overlaps) / len(all_overlaps) if all_overlaps else 0.0


def main():
    """Measure overlap for all C3b and C3b0 runs."""
    
    # Find all C3b and C3b0 run directories
    c3b_runs = sorted([d for d in RESULTS_DIR.iterdir() 
                       if d.is_dir() and d.name.startswith("C3b_olora_planned_pertask_seed")])
    c3b0_runs = sorted([d for d in RESULTS_DIR.iterdir() 
                        if d.is_dir() and d.name.startswith("C3b0_pertask_lambda0_seed")])
    
    if not c3b_runs and not c3b0_runs:
        print("No C3b or C3b0 runs found in results/")
        sys.exit(1)
    
    print("Measuring adapter overlap from saved checkpoints...")
    print()
    
    # Measure C3b runs
    c3b_overlaps = []
    print("C3b (λ=0.1) runs:")
    for run_dir in c3b_runs:
        # Extract seed from directory name
        seed = run_dir.name.split("_seed")[1].split("_")[0]
        mean_overlap, num_pairs = measure_run_overlap(run_dir)
        c3b_overlaps.append(mean_overlap)
        print(f"  Seed {seed}: mean overlap = {mean_overlap:.6f} ({num_pairs} pairs)")
    
    print()
    
    # Measure C3b0 runs
    c3b0_overlaps = []
    print("C3b0 (λ=0.0) runs:")
    for run_dir in c3b0_runs:
        seed = run_dir.name.split("_seed")[1].split("_")[0]
        mean_overlap, num_pairs = measure_run_overlap(run_dir)
        c3b0_overlaps.append(mean_overlap)
        print(f"  Seed {seed}: mean overlap = {mean_overlap:.6f} ({num_pairs} pairs)")
    
    print()
    
    # Measure random baseline
    print("Random baseline (kaiming_uniform, a=sqrt(5)):")
    random_overlap = measure_random_baseline()
    print(f"  Mean overlap = {random_overlap:.6f}")
    
    print()
    
    # Compute means
    c3b_mean = sum(c3b_overlaps) / len(c3b_overlaps) if c3b_overlaps else 0.0
    c3b0_mean = sum(c3b0_overlaps) / len(c3b0_overlaps) if c3b0_overlaps else 0.0
    
    print("Summary:")
    print(f"  C3b (λ=0.1) mean: {c3b_mean:.6f} (n={len(c3b_overlaps)} seeds)")
    print(f"  C3b0 (λ=0.0) mean: {c3b0_mean:.6f} (n={len(c3b0_overlaps)} seeds)")
    print(f"  Random baseline: {random_overlap:.6f}")
    print(f"  C3b vs C3b0 difference: {c3b_mean - c3b0_mean:.6f}")
    
    # Write report
    output_path = ROOT / "docs" / "status" / "overlap_measurement.md"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Adapter Overlap Measurement\n\n")
        f.write("**Method**: Load saved adapter A matrices from checkpoints, compute unweighted ||A_i A_t^T||_F^2 for all pairs i < t, averaged over all target modules.\n\n")
        f.write("**Random baseline**: Adapters initialized with kaiming_uniform (a=sqrt(5)), same as model initialization.\n\n")
        f.write("---\n\n")
        f.write("## Per-Run Results\n\n")
        f.write("### C3b (λ=0.1, WITH orthogonality penalty)\n\n")
        for i, run_dir in enumerate(c3b_runs):
            seed = run_dir.name.split("_seed")[1].split("_")[0]
            f.write(f"- Seed {seed}: {c3b_overlaps[i]:.6f}\n")
        f.write(f"\n**Mean**: {c3b_mean:.6f}\n\n")
        
        f.write("### C3b0 (λ=0.0, WITHOUT orthogonality penalty)\n\n")
        for i, run_dir in enumerate(c3b0_runs):
            seed = run_dir.name.split("_seed")[1].split("_")[0]
            f.write(f"- Seed {seed}: {c3b0_overlaps[i]:.6f}\n")
        f.write(f"\n**Mean**: {c3b0_mean:.6f}\n\n")
        
        f.write("### Random Baseline\n\n")
        f.write(f"**Mean**: {random_overlap:.6f}\n\n")
        
        f.write("---\n\n")
        f.write("## Summary Table\n\n")
        f.write("| Configuration | Mean Overlap | n |\n")
        f.write("|---------------|-------------|---|\n")
        f.write(f"| C3b (λ=0.1) | {c3b_mean:.6f} | {len(c3b_overlaps)} |\n")
        f.write(f"| C3b0 (λ=0.0) | {c3b0_mean:.6f} | {len(c3b0_overlaps)} |\n")
        f.write(f"| Random baseline | {random_overlap:.6f} | - |\n")
        f.write(f"| C3b - C3b0 | {c3b_mean - c3b0_mean:.6f} | - |\n\n")
        
        f.write("---\n\n")
        f.write("## Interpretation\n\n")
        if abs(c3b_mean - c3b0_mean) < 0.001:
            f.write("C3b and C3b0 have nearly identical overlap. The orthogonality penalty did not measurably reduce adapter overlap in these runs.\n\n")
            f.write("The retention difference (C3b 23% vs C3b0 8%) is not explained by reduced subspace overlap. Alternative mechanisms:\n")
            f.write("- Regularization effect during training\n")
            f.write("- Improved gradient flow\n")
            f.write("- Other geometric properties not captured by pairwise overlap\n")
        elif c3b_mean < c3b0_mean:
            f.write(f"C3b has lower overlap than C3b0 (difference: {c3b0_mean - c3b_mean:.6f}). The orthogonality penalty reduced adapter overlap as intended.\n\n")
            f.write("This supports the hypothesis that reduced overlap improves retention.\n")
        else:
            f.write(f"C3b has higher overlap than C3b0 (difference: {c3b_mean - c3b0_mean:.6f}), which is unexpected.\n\n")
            f.write("This suggests the orthogonality penalty did not reduce overlap, or the measurement is confounded.\n")
    
    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
