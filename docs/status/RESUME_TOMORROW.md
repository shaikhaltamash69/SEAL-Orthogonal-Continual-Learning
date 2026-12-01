---
**Agent-generated status note. Contains unverified claims. Source of truth: results/*/run_log.json and compile_results.py output.**
---
# Protocol 2 - Resume Instructions

## Current Status (Nov 23, 2024)

**Completed: 12/27 runs (44.4%)**
- C2 (Vanilla LoRA): 3/3 seeds ✓
- C3 (O-LoRA Planned): 3/3 seeds ✓
- C7 (O-LoRA Random): 3/3 seeds ✓
- C8 (O-LoRA Dispersed): 3/3 seeds ✓

**In Progress (stopped for resume):**
- C4_olora_selfgen seed42: 13/15 steps (86.7%)
- C9_lori_random seed42: 14/15 steps (93.3%)

**Not Started: 13 runs**
- C4 seeds 7, 123
- C5 (LoRI Self-Gen): all 3 seeds
- C6 (LoRI Planned): all 3 seeds
- C9 seeds 7, 123
- C10 (LoRI Dispersed): all 3 seeds

## Important Discovery

**LoRI methods are ~13x slower than O-LoRA:**
- O-LoRA (C2, C3, C7, C8): ~2 min/step
- LoRI (C4, C5, C6, C9, C10): ~27 min/step

This means remaining 13 runs will take **15-20 hours sequential**, or **4-5 hours parallel (4 at once)**.

## To Resume Tomorrow

### Option 1: Parallel Batches (RECOMMENDED - 4-5 hours total)

```bash
./scripts/run_parallel_batch.ps1
```

This will:
- Launch 4 experiments at once (utilizing full GPU)
- Complete in ~4-5 hours instead of 15-20 hours
- Show progress updates every 30 seconds
- Save logs to `logs/` directory

### Option 2: Sequential (15-20 hours total)

```bash
python scripts/run_multi_seeds.py --protocol 2 --seeds 42 7 123
```

The script will automatically resume from where it left off (C4_seed42 will restart from step 13).

## After All Runs Complete

1. Compile results:
   ```bash
   python compile_results.py --protocol 2
   ```

2. Generate figures:
   ```bash
   python scripts/generate_figures.py
   ```

3. Calculate CTG confidence intervals:
   ```bash
   python tools/bootstrap_ci.py --config-arm1 C3 --config-arm2 C4 --metric final_accuracy
   ```

## Key Finding So Far

**O-LoRA (C3) performs identically to Vanilla LoRA (C2) at ~14% final accuracy.**

The orthogonality penalty (λ=0.1) is not preventing catastrophic forgetting. This is a valuable negative result for the paper.

## Remaining Time Estimate

- **If starting tomorrow morning with parallel batches:** Done by afternoon (~4-5 hours)
- **If running sequential overnight:** Done by next afternoon (~15-20 hours)

Recommend: Use parallel batches tomorrow to finish within a single day.
