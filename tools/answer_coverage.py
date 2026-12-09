"""
tools/answer_coverage.py

For each fact in a run_log, compute the fraction of QA answers that appear
(lowercase substring match) in the self_edit_raw text.

Usage:
    python tools/answer_coverage.py --run results/C13_*/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def compute_coverage(run_dir: Path) -> dict:
    """
    Compute answer coverage for each fact.
    
    Returns:
        {
            'run_id': str,
            'per_fact': [
                {
                    'fact_id': str,
                    'coverage': float,  # fraction of answers present
                    'n_present': int,
                    'n_total': int
                }
            ],
            'mean_coverage': float
        }
    """
    # Find run_log.json
    run_log_path = run_dir / "run_log.json"
    if not run_log_path.exists():
        # Try parent directory
        candidates = list(run_dir.parent.glob("C*/run_log.json"))
        if candidates:
            run_log_path = candidates[0]
        else:
            raise FileNotFoundError(f"No run_log.json found for {run_dir}")
    
    with open(run_log_path) as f:
        run_log = json.load(f)
    
    # Load fact pool
    config = run_log['config']
    fact_pool_path = ROOT / config['fact_pool_path']
    
    with open(fact_pool_path) as f:
        fact_pool = json.load(f)
    
    # Analyze each step
    per_fact = []
    steps = run_log['steps']
    
    for step_idx in range(len(steps)):
        step = steps[str(step_idx)]
        fact_id = step['fact_id']
        
        # Get self_edit_raw text
        metadata = step.get('metadata', {})
        self_edit_raw = metadata.get('self_edit_raw', '')
        
        if not self_edit_raw:
            continue
        
        # Find fact in pool
        fact = next((f for f in fact_pool if f['id'] == fact_id), None)
        if not fact:
            continue
        
        # Check which answers appear in generated text
        self_edit_lower = self_edit_raw.lower()
        
        n_present = 0
        n_total = len(fact['qa_pairs'])
        
        for qa in fact['qa_pairs']:
            answer = qa['answer'].lower()
            if answer in self_edit_lower:
                n_present += 1
        
        coverage = n_present / n_total if n_total > 0 else 0.0
        
        per_fact.append({
            'fact_id': fact_id,
            'coverage': coverage,
            'n_present': n_present,
            'n_total': n_total
        })
    
    # Compute mean
    mean_coverage = sum(f['coverage'] for f in per_fact) / len(per_fact) if per_fact else 0.0
    
    return {
        'run_id': run_log['run_id'],
        'per_fact': per_fact,
        'mean_coverage': mean_coverage
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compute answer coverage in self-edit generated text"
    )
    parser.add_argument('--run', required=True, help="Path to run directory")
    parser.add_argument('--output', default=None, help="Output JSON file")
    
    args = parser.parse_args()
    
    result = compute_coverage(Path(args.run))
    
    print(f"# Answer Coverage Analysis")
    print(f"Run: {result['run_id']}")
    print(f"Mean coverage: {result['mean_coverage']:.1%}")
    print(f"\nPer fact:")
    
    for f in result['per_fact']:
        print(f"  {f['fact_id']:12s}: {f['coverage']:.1%} ({f['n_present']}/{f['n_total']} answers present)")
    
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved to: {args.output}")


if __name__ == '__main__':
    main()
