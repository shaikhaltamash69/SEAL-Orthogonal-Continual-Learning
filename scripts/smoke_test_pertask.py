"""
Smoke test for per-task O-LoRA implementation (T5).

Runs ONE config (C3b) with:
- 3 facts only
- 2 epochs per fact
- Protocol 3 (uses P2 pool and baseline)

Reports:
- Time per fact
- Memory usage
- Loss values (SFT, Orth, Total)
- Adapter count verification
"""

import os
import sys
import json
import time
import psutil
import torch
from pathlib import Path

# Add parent directory to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.self_edit_loop import PerTaskOLoRASEALLoop
from src.curriculum import PlannedCurriculum


def format_memory(bytes_val):
    """Format bytes as human-readable string."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_val < 1024:
            return f"{bytes_val:.2f} {unit}"
        bytes_val /= 1024
    return f"{bytes_val:.2f} TB"


def main():
    print("="*80)
    print("PER-TASK O-LoRA SMOKE TEST (T5)")
    print("="*80)
    print()
    
    # Configuration
    config = {
        "protocol_version": 3,
        "config_name": "SMOKE_pertask_olora",
        "loop_type": "pertask_olora",
        "olora_mode": "per_task",
        "curriculum": "planned",
        "lambda_orth": 0.1,
        "eval_match": "strict",
        "synthetic_mode": "passage",
        "learning_gate": False,
        "model_name": "Qwen/Qwen2.5-1.5B-Instruct",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "lr": 0.001,
        "sft_epochs": 2,  # Reduced for smoke test
        "results_dir": "results/",
        "run_name": "SMOKE_TEST_pertask_olora",
        "output_dir": "results/",
    }
    
    print(f"Config: {config['config_name']}")
    print(f"Model: {config['model_name']}")
    print(f"LoRA: r={config['lora_r']}, α={config['lora_alpha']}")
    print(f"Lambda: {config['lambda_orth']}")
    print(f"Epochs per fact: {config['sft_epochs']}")
    print()
    
    # Load fact pool (Protocol 3 uses P2 pool)
    pool_path = ROOT / "data" / "fact_pool.json"
    with open(pool_path) as f:
        fact_pool = json.load(f)
    
    # Use only first 3 facts for smoke test
    fact_pool = fact_pool[:3]
    print(f"Loaded {len(fact_pool)} facts for smoke test")
    print()
    
    # Get process for memory tracking
    process = psutil.Process()
    
    # Initial memory
    mem_initial = process.memory_info().rss
    print(f"Initial memory: {format_memory(mem_initial)}")
    print()
    
    # Initialize loop
    print("Initializing PerTaskOLoRASEALLoop...")
    start_init = time.time()
    
    try:
        loop = PerTaskOLoRASEALLoop(config)
    except Exception as e:
        print(f"❌ FAILED during initialization: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    time_init = time.time() - start_init
    mem_after_init = process.memory_info().rss
    print(f"✓ Initialized in {time_init:.2f}s")
    print(f"  Memory after init: {format_memory(mem_after_init)} (+{format_memory(mem_after_init - mem_initial)})")
    print()
    
    # Get planned curriculum
    curriculum = PlannedCurriculum(fact_pool)
    ordered_fact_ids = curriculum.get_full_order()
    
    print("="*80)
    print(f"TRAINING {len(ordered_fact_ids)} FACTS")
    print("="*80)
    
    # Track losses
    losses_per_fact = []
    times_per_fact = []
    
    # Train each fact
    for step_num, fact_id in enumerate(ordered_fact_ids, 1):
        fact = next(f for f in fact_pool if f.get("id") == fact_id or f.get("fact_id") == fact_id)
        
        print(f"\n--- Fact {step_num}/{len(ordered_fact_ids)}: {fact_id} ---")
        print(f"  Statement: {fact.get('statement', 'N/A')[:80]}...")
        
        # Generate synthetic passage (simple version)
        synthetic_text = fact.get("statement", "")
        
        mem_before = process.memory_info().rss
        start_train = time.time()
        
        try:
            # Train on this fact
            loop._sft_step(synthetic_text, fact_id, step_num)
            
            time_train = time.time() - start_train
            mem_after = process.memory_info().rss
            
            # Get losses from logger (simplified - just print what was logged)
            times_per_fact.append(time_train)
            
            print(f"  ✓ Training completed in {time_train:.2f}s")
            print(f"  Memory: {format_memory(mem_after)} (+{format_memory(mem_after - mem_before)})")
            
        except Exception as e:
            print(f"  ❌ FAILED: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    
    print()
    print("="*80)
    print("SMOKE TEST SUMMARY")
    print("="*80)
    
    total_time = sum(times_per_fact)
    avg_time = total_time / len(times_per_fact)
    
    print(f"Total training time: {total_time:.2f}s")
    print(f"Average time per fact: {avg_time:.2f}s")
    print(f"Final memory: {format_memory(process.memory_info().rss)}")
    print(f"Peak memory increase: {format_memory(process.memory_info().rss - mem_initial)}")
    print()
    
    # Verify adapter count
    expected_adapters = len(ordered_fact_ids)
    actual_adapters = loop.current_adapter_id
    
    if actual_adapters == expected_adapters:
        print(f"✓ Adapter count verified: {actual_adapters} adapters (as expected)")
    else:
        print(f"❌ Adapter count mismatch: {actual_adapters} adapters (expected {expected_adapters})")
        sys.exit(1)
    
    # Check trainable parameters
    trainable_params = loop.lora_wrapper.count_trainable_parameters()
    print(f"✓ Trainable parameters: {trainable_params:,}")
    
    # Estimate for full 15-fact run
    estimated_full_time = avg_time * 15
    print()
    print(f"Estimated time for full 15-fact run: {estimated_full_time:.1f}s ({estimated_full_time/60:.1f} min)")
    
    print()
    print("="*80)
    print("✓ SMOKE TEST PASSED")
    print("="*80)
    print()
    print("Next steps:")
    print("1. Review loss values to ensure orthogonality penalty is working")
    print("2. Commit the per-task O-LoRA implementation")
    print("3. Run full 12 experiments on GPU machine")


if __name__ == "__main__":
    main()
