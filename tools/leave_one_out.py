"""
tools/leave_one_out.py

Leave-one-out validation: For each adapter k, drop it from the forward pass and re-evaluate all facts.

Requirements:
1. Load adapters from adapter_{id}.pt files in PerTaskOLoRA_* checkpoint directories
2. Rebuild model (base + MultiAdapterLoRAModel with run config, all adapters loaded)
3. For each k in 1..N, exclude adapter k from forward pass and re-evaluate all facts
4. MANDATORY self-check: with NO adapter dropped, must reproduce final accuracy_matrix exactly
5. Output per k: accuracy on fact k, mean accuracy on others

Usage:
    python tools/leave_one_out.py --run results/PerTaskOLoRA_20261209_*/
    python tools/leave_one_out.py --run results/PerTaskOLoRA_20261209_*/ --output docs/status/leave_one_out.md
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

# Import after path setup
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.custom_lora import MultiAdapterLoRAModel


def load_all_adapters(run_dir: Path, num_facts: int) -> Dict[int, Dict]:
    """
    Load all adapter_{id}.pt files from checkpoints.
    
    Returns:
        {adapter_id: {adapter_id, rank, alpha, state_dict}}
    """
    adapters = {}
    for adapter_id in range(1, num_facts + 1):
        step_idx = adapter_id - 1
        checkpoint_dir = run_dir / f"checkpoint_step_{step_idx:03d}"
        adapter_path = checkpoint_dir / f"adapter_{adapter_id}.pt"
        
        if adapter_path.exists():
            data = torch.load(adapter_path, map_location='cpu')
            adapters[adapter_id] = data
    
    return adapters


def rebuild_model_with_adapters(config: Dict, adapters: Dict[int, Dict], device: torch.device):
    """
    Rebuild the full model with all adapters loaded.
    
    Returns:
        (lora_wrapper, tokenizer)
    """
    model_name = config.get("model_name", "Qwen/Qwen2.5-1.5B-Instruct")
    
    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Wrap with MultiAdapterLoRAModel
    rank = config.get("lora_r", 16)
    alpha = config.get("lora_alpha", 32)
    target_modules = config.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
    
    lora_wrapper = MultiAdapterLoRAModel(
        model=base_model,
        target_modules=target_modules,
        rank=rank,
        alpha=alpha
    )
    
    # Load all adapters
    for adapter_id, adapter_data in adapters.items():
        lora_wrapper.add_adapter(adapter_id)
        state_dict = adapter_data['state_dict']
        
        # Load weights into adapter
        for key, tensor in state_dict.items():
            # key format: 'model.layers.X.module.A' or 'model.layers.X.module.B'
            if '.A' in key:
                module_name = key[:-2]  # Remove '.A'
                if module_name in lora_wrapper.lora_layers:
                    lora_wrapper.lora_layers[module_name].adapters[adapter_id].A.data = tensor.to(device)
            elif '.B' in key:
                module_name = key[:-2]  # Remove '.B'
                if module_name in lora_wrapper.lora_layers:
                    lora_wrapper.lora_layers[module_name].adapters[adapter_id].B.data = tensor.to(device)
    
    # Set all adapters active by default
    lora_wrapper.set_active_adapters(list(adapters.keys()))
    
    return lora_wrapper, tokenizer


def evaluate_with_exclusions(
    lora_wrapper: MultiAdapterLoRAModel,
    tokenizer,
    fact_pool: List[Dict],
    fact_order: List[str],
    exclude_adapters: List[int],
    device: torch.device
) -> Dict[str, float]:
    """
    Evaluate all facts with specified adapters excluded from forward pass.
    
    Returns:
        {fact_id: accuracy}
    """
    # Set active adapters (all except excluded)
    all_adapter_ids = list(range(1, len(fact_order) + 1))
    active_adapters = [aid for aid in all_adapter_ids if aid not in exclude_adapters]
    lora_wrapper.set_active_adapters(active_adapters)
    
    model = lora_wrapper.model
    model.eval()
    
    accuracies = {}
    
    with torch.no_grad():
        for fact_id in fact_order:
            # Find fact in pool
            fact = next((f for f in fact_pool if f['fact_id'] == fact_id), None)
            if not fact:
                accuracies[fact_id] = 0.0
                continue
            
            # Evaluate questions
            correct = 0
            total = len(fact['questions'])
            
            for qa in fact['questions']:
                question = qa['question']
                answer = qa['answer']
                
                # Generate
                inputs = tokenizer(question, return_tensors="pt").to(device)
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=50,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id
                )
                generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                # Check if answer in generated (strict substring match)
                if answer.lower() in generated.lower():
                    correct += 1
            
            accuracies[fact_id] = correct / total if total > 0 else 0.0
    
    return accuracies


def analyze_leave_one_out(run_dir: Path) -> Dict:
    """
    Perform leave-one-out analysis.
    
    Returns dict with:
        - run_id
        - num_facts
        - fact_order
        - baseline_check (with NO exclusions, should match run_log exactly)
        - leave_one_out_results (per adapter excluded)
    """
    # Find run_log.json
    run_log_path = run_dir / "run_log.json"
    if not run_log_path.exists():
        c13_dirs = list(run_dir.parent.glob("C13_*"))
        for c13_dir in c13_dirs:
            candidate = c13_dir / "run_log.json"
            if candidate.exists():
                run_log_path = candidate
                break
    
    if not run_log_path.exists():
        raise FileNotFoundError(f"No run_log.json found")
    
    with open(run_log_path) as f:
        run_log = json.load(f)
    
    run_id = run_log.get("run_id", run_dir.name)
    config = run_log.get("config", {})
    steps = run_log.get("steps", {})
    num_facts = len(steps)
    
    # Extract fact order
    fact_order = []
    for step_idx in range(num_facts):
        step_data = steps.get(str(step_idx), {})
        fact_id = step_data.get("fact_id", f"fact_{step_idx:03d}")
        fact_order.append(fact_id)
    
    # Extract expected final accuracy (from last step)
    final_step = steps.get(str(num_facts - 1), {})
    expected_final_acc = final_step.get("accuracy_matrix", {})
    
    # Load fact pool
    fact_pool_path = Path(config.get("fact_pool_path", "data/fact_pool.json"))
    with open(ROOT / fact_pool_path) as f:
        fact_pool = json.load(f)
    
    # Load all adapters
    adapters = load_all_adapters(run_dir, num_facts)
    
    if not adapters:
        raise ValueError(f"No adapters loaded from {run_dir}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Rebuild model with all adapters
    lora_wrapper, tokenizer = rebuild_model_with_adapters(config, adapters, device)
    
    # MANDATORY SELF-CHECK: Evaluate with NO exclusions (should match run_log exactly)
    print("Running baseline check (all adapters active)...")
    baseline_acc = evaluate_with_exclusions(
        lora_wrapper, tokenizer, fact_pool, fact_order, [], device
    )
    
    # Check if baseline matches expected
    baseline_match = True
    max_diff = 0.0
    for fact_id in fact_order:
        expected = expected_final_acc.get(fact_id, 0.0)
        actual = baseline_acc.get(fact_id, 0.0)
        diff = abs(expected - actual)
        max_diff = max(max_diff, diff)
        if diff > 0.01:  # Allow small floating point error
            baseline_match = False
    
    if not baseline_match:
        raise RuntimeError(
            f"Baseline check FAILED! Max diff: {max_diff:.4f}. "
            f"Expected: {expected_final_acc}, Got: {baseline_acc}"
        )
    
    print(f"Baseline check PASSED (max diff: {max_diff:.4f})")
    
    # Leave-one-out: Drop each adapter k and re-evaluate
    loo_results = []
    
    for k in range(1, num_facts + 1):
        print(f"Leave-one-out: Excluding adapter {k}...")
        
        acc_without_k = evaluate_with_exclusions(
            lora_wrapper, tokenizer, fact_pool, fact_order, [k], device
        )
        
        # Compute accuracy on fact k and mean on others
        fact_k = fact_order[k - 1]
        acc_on_k = acc_without_k.get(fact_k, 0.0)
        
        acc_on_others = [
            acc_without_k.get(fid, 0.0) 
            for i, fid in enumerate(fact_order) 
            if i != (k - 1)
        ]
        mean_on_others = sum(acc_on_others) / len(acc_on_others) if acc_on_others else 0.0
        
        loo_results.append({
            "excluded_adapter": k,
            "fact_id": fact_k,
            "acc_on_fact_k": acc_on_k,
            "mean_acc_on_others": mean_on_others,
            "all_accuracies": acc_without_k
        })
    
    return {
        "run_id": run_id,
        "num_facts": num_facts,
        "fact_order": fact_order,
        "baseline_check": {
            "passed": baseline_match,
            "max_diff": max_diff,
            "expected": expected_final_acc,
            "actual": baseline_acc
        },
        "leave_one_out_results": loo_results
    }


def print_analysis(analysis: Dict, output_file: Path | None = None):
    """Print or write analysis report."""
    lines = []
    
    lines.append("# Leave-One-Out Validation Analysis")
    lines.append("")
    lines.append(f"**Run:** {analysis['run_id']}")
    lines.append(f"**Num Facts:** {analysis['num_facts']}")
    lines.append("")
    
    # Baseline check
    baseline = analysis['baseline_check']
    lines.append("## Baseline Check")
    lines.append("")
    lines.append(f"- **Status:** {'PASSED ✅' if baseline['passed'] else 'FAILED ❌'}")
    lines.append(f"- **Max Diff:** {baseline['max_diff']:.4f}")
    lines.append("")
    
    if not baseline['passed']:
        lines.append("**ERROR:** Baseline check failed. Results may be unreliable.")
        lines.append("")
    
    # Leave-one-out results
    lines.append("## Leave-One-Out Results")
    lines.append("")
    lines.append("| Excluded Adapter | Fact ID | Acc on Fact K | Mean Acc on Others |")
    lines.append("|------------------|---------|---------------|--------------------|")
    
    for result in analysis['leave_one_out_results']:
        k = result['excluded_adapter']
        fact_id = result['fact_id']
        acc_k = result['acc_on_fact_k']
        mean_others = result['mean_acc_on_others']
        
        lines.append(f"| {k} | {fact_id} | {acc_k:.3f} | {mean_others:.3f} |")
    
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
        description="Leave-one-out validation for per-task adapter runs"
    )
    parser.add_argument(
        "--run",
        type=str,
        required=True,
        help="Path to PerTaskOLoRA_* directory"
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
        analysis = analyze_leave_one_out(run_dir)
        output_path = Path(args.output) if args.output else None
        print_analysis(analysis, output_path)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
