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


def load_adapter(adapter_path: Path) -> Dict[str, torch.Tensor]:
    """Load adapter_{id}.pt and extract A matrices."""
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


def analyze(run_dir: Path) -> Dict:
    """Main analysis: load adapters, compute overlaps, correlate with retention."""
    # Find run_log
    run_log_path = run_dir.parent / f"C{run_dir.name.split('_')[0][1:]}_*" / "run_log.json"
    candidates = list(run_dir.parent.glob(f"C*{run_dir.name.split('_')[1]}*/run_log.json"))
    
    if not candidates:
        raise FileNotFoundError(f"No run_log.json found for {run_dir}")
    
    run_log_path = candidates[0]
    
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
        adapter_t_path = run_dir / f"checkpoint_step_{t-1:03d}" / f"adapter_{t}.pt"
        A_t = load_adapter(adapter_t_path)
        
        if not A_t:
            continue
        
        # Mean overlap with all previous
        overlaps = []
        for i in range(1, t):
            adapter_i_path = run_dir / f"checkpoint_step_{i-1:03d}" / f"adapter_{i}.pt"
            A_i = load_adapter(adapter_i_path)
            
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
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    
    result = analyze(Path(args.run))
    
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
