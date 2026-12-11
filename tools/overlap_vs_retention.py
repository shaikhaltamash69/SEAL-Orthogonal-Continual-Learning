"""
tools/overlap_vs_retention.py

Analyze correlation between adapter overlap and knowledge retention.
Uses Spearman rho, correct fact ordering from run_log, real checkpoint format.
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


def load_adapter(checkpoint_dir: Path, step: int, adapter_id: int) -> Dict[str, torch.Tensor]:
    """Load adapter_{id}.pt and extract A matrices."""
    adapter_path = checkpoint_dir / f"checkpoint_step_{step:03d}" / f"adapter_{adapter_id}.pt"
    if not adapter_path.exists():
        return {}
    
    data = torch.load(adapter_path, map_location='cpu')
    state_dict = data['state_dict']
    
    A_matrices = {}
    for key, tensor in state_dict.items():
        if key.endswith('.A'):
            A_matrices[key[:-2]] = tensor.float()
    
    return A_matrices


def compute_overlap(A_i: torch.Tensor, A_t: torch.Tensor) -> float:
    """Compute ||A_i A_t^T||_F^2."""
    cross = A_i @ A_t.T
    return (torch.norm(cross, p='fro') ** 2).item()


def analyze(run_dir: Path, checkpoint_dir: Path = None) -> Dict:
    """Main analysis: load adapters, compute overlaps, correlate with retention."""
    # If no checkpoint_dir specified, use run_dir
    if checkpoint_dir is None:
        checkpoint_dir = run_dir
    
    # Load run_log from run_dir
    run_log_path = run_dir / "run_log.json"
    if not run_log_path.exists():
        raise FileNotFoundError(f"No run_log.json in {run_dir}")
    
    with open(run_log_path) as f:
        run_log = json.load(f)
    
    steps = run_log['steps']
    num_facts = len(steps)
    
    # Extract fact order
    fact_order = [steps[str(i)]['fact_id'] for i in range(num_facts)]
    
    # Final accuracies
    final_acc = steps[str(num_facts - 1)]['accuracy_matrix']
    
    # Load adapters and compute overlaps
    pairs = []
    overlap_vals = []
    retention_vals = []
    
    for t in range(2, num_facts + 1):
        A_t = load_adapter(checkpoint_dir, t-1, t)
        
        if not A_t:
            continue
        
        # Mean overlap with all previous
        overlaps = []
        for i in range(1, t):
            A_i = load_adapter(checkpoint_dir, i-1, i)
            
            if A_i:
                module_overlaps = [
                    compute_overlap(A_i[m], A_t[m])
                    for m in set(A_i.keys()) & set(A_t.keys())
                ]
                if module_overlaps:
                    overlaps.append(sum(module_overlaps) / len(module_overlaps))
        
        if overlaps:
            mean_overlap = sum(overlaps) / len(overlaps)
            fact_id = fact_order[t - 1]
            retention = final_acc.get(fact_id, 0.0)
            
            pairs.append({
                'adapter_id': t,
                'fact_id': fact_id,
                'overlap': mean_overlap,
                'retention': retention
            })
            
            overlap_vals.append(mean_overlap)
            retention_vals.append(retention)
    
    # Spearman correlation
    if len(overlap_vals) >= 2:
        rho, p = spearmanr(overlap_vals, retention_vals)
    else:
        rho, p = 0.0, 1.0
    
    return {
        'run_id': run_log['run_id'],
        'fact_order': fact_order,
        'pairs': pairs,
        'spearman_rho': rho,
        'p_value': p,
        'n': len(pairs)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, help='Path to run folder with run_log.json')
    parser.add_argument('--checkpoints', default=None, help='Path to PerTaskOLoRA_* folder with adapter checkpoints')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    
    checkpoint_dir = Path(args.checkpoints) if args.checkpoints else None
    result = analyze(Path(args.run), checkpoint_dir)
    
    print(f"# Overlap vs Retention Analysis")
    print(f"Run: {result['run_id']}")
    print(f"Spearman ρ: {result['spearman_rho']:.3f} (p={result['p_value']:.4f}, n={result['n']})")
    print(f"\nPairs:")
    for p in result['pairs']:
        print(f"  {p['adapter_id']:2d} {p['fact_id']:10s} overlap={p['overlap']:.4f} retention={p['retention']:.3f}")
    
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
