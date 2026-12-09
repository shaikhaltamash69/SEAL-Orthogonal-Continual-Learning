"""
tools/leave_one_out.py

Leave-one-out: exclude each adapter and re-evaluate all facts.
Uses repo's evaluate_all_facts and correct field names.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import torch
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from transformers import AutoModelForCausalLM, AutoTokenizer
from src.custom_lora import MultiAdapterLoRAModel
from src.evaluator import evaluate_all_facts


def load_adapters(run_dir: Path, num_facts: int) -> Dict:
    """Load all adapter_{id}.pt files."""
    adapters = {}
    for i in range(num_facts):
        adapter_path = run_dir / f"checkpoint_step_{i:03d}" / f"adapter_{i+1}.pt"
        if adapter_path.exists():
            adapters[i + 1] = torch.load(adapter_path, map_location='cpu')
    return adapters


def rebuild_model(config: Dict, adapters: Dict, device):
    """Rebuild model with all adapters loaded."""
    model_name = config['model_name']
    
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    wrapper = MultiAdapterLoRAModel(
        model=base,
        target_modules=config.get('lora_target_modules', ['q_proj', 'k_proj', 'v_proj', 'o_proj']),
        rank=config['lora_r'],
        alpha=config['lora_alpha']
    )
    
    # Load adapters
    for aid, data in adapters.items():
        wrapper.add_adapter(aid)
        for key, tensor in data['state_dict'].items():
            module_name = key[:-2]
            param_type = key[-1]
            
            if module_name in wrapper.lora_layers:
                layer = wrapper.lora_layers[module_name]
                if aid in layer.adapters:
                    if param_type == 'A':
                        layer.adapters[aid].A.data = tensor.to(device)
                    elif param_type == 'B':
                        layer.adapters[aid].B.data = tensor.to(device)
    
    wrapper.set_excluded_adapters([])  # None excluded by default
    
    return wrapper, tokenizer


def analyze(run_dir: Path) -> Dict:
    """Perform leave-one-out analysis."""
    # Find run_log
    candidates = list(run_dir.parent.glob(f"C*{run_dir.name.split('_')[1]}*/run_log.json"))
    if not candidates:
        raise FileNotFoundError("No run_log.json found")
    
    with open(candidates[0]) as f:
        run_log = json.load(f)
    
    config = run_log['config']
    steps = run_log['steps']
    num_facts = len(steps)
    
    fact_order = [steps[str(i)]['fact_id'] for i in range(num_facts)]
    expected_final = steps[str(num_facts - 1)]['accuracy_matrix']
    
    # Load fact pool
    fact_pool_path = ROOT / config['fact_pool_path']
    with open(fact_pool_path) as f:
        fact_pool = json.load(f)
    
    # Load adapters
    adapters = load_adapters(run_dir, num_facts)
    if not adapters:
        raise ValueError(f"No adapters loaded from {run_dir}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Rebuild model
    wrapper, tokenizer = rebuild_model(config, adapters, device)
    
    # Baseline check (no exclusions)
    print("Baseline check...")
    wrapper.set_excluded_adapters([])
    baseline = evaluate_all_facts(
        wrapper.model, tokenizer, fact_pool, fact_order,
        device=str(device), eval_match=config.get('eval_match', 'strict')
    )
    
    # Check if baseline matches expected
    max_diff = max(abs(baseline.get(f, 0) - expected_final.get(f, 0)) for f in fact_order)
    if max_diff > 0.05:
        raise RuntimeError(f"Baseline check FAILED! Max diff: {max_diff:.4f}")
    
    print(f"Baseline check PASSED (max diff: {max_diff:.4f})")
    
    # Leave-one-out
    results = []
    for k in range(1, num_facts + 1):
        print(f"Excluding adapter {k}...")
        wrapper.set_excluded_adapters([k])
        
        acc_without_k = evaluate_all_facts(
            wrapper.model, tokenizer, fact_pool, fact_order,
            device=str(device), eval_match=config.get('eval_match', 'strict')
        )
        
        fact_k = fact_order[k - 1]
        acc_on_k = acc_without_k.get(fact_k, 0.0)
        
        others = [acc_without_k.get(f, 0.0) for i, f in enumerate(fact_order) if i != k - 1]
        mean_others = sum(others) / len(others) if others else 0.0
        
        results.append({
            'excluded': k,
            'fact_id': fact_k,
            'acc_on_k': acc_on_k,
            'mean_others': mean_others
        })
    
    return {
        'run_id': run_log['run_id'],
        'baseline_check': {'passed': True, 'max_diff': max_diff},
        'results': results
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    
    result = analyze(Path(args.run))
    
    print(f"\n# Leave-One-Out Analysis")
    print(f"Run: {result['run_id']}")
    print(f"Baseline: {result['baseline_check']}")
    print(f"\nResults:")
    for r in result['results']:
        print(f"  Excl {r['excluded']:2d} ({r['fact_id']:10s}): acc_on_k={r['acc_on_k']:.3f}, mean_others={r['mean_others']:.3f}")
    
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
