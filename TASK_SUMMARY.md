# Task Summary - Compile Results Fix and C11 Investigation

**Date:** 2026-12-11  
**Status:** Both tasks complete

## Task 1: Fix compile_results for Variable Seeds ✅

### Changes Made
Modified `compile_results.py` to handle variable number of seeds per config:

1. **Removed exact seed requirement**: Changed from checking for exact seeds (42/7/123) to requiring **at least 3 seeds** per config
2. **Dynamic seed handling**: Uses ALL available seeds found in results, not just expected seeds
3. **Updated summary**: Computes mean/min/max over all available seeds, stores `n_seeds` per config
4. **Updated table headers**: Shows first 3 seeds dynamically + "..." if more exist

### Key Code Changes

**Before:**
```python
# Check for exact seeds 42, 7, 123
missing = []
for cfg_id in cfgs:
    for seed in seeds:
        if cfg_id not in found or seed not in found.get(cfg_id, {}):
            missing.append(f"({cfg_id}, seed={seed})")
```

**After:**
```python
# Require at least 3 seeds per config (any seeds)
min_seeds_required = 3
insufficient = []
for cfg_id in cfgs:
    seed_count = len(found.get(cfg_id, {}))
    if seed_count < min_seeds_required:
        available_seeds = list(found.get(cfg_id, {}).keys())
        insufficient.append(f"  {cfg_id}: {seed_count} seeds (need ≥{min_seeds_required}), have: {available_seeds}")
```

**Summary computation:**
```python
# Use ALL available seeds, not just expected seeds
available_seeds = sorted(seed_runs.keys())
seed_final_accs = {s: seed_runs[s]["acc"] for s in available_seeds}
n_seeds = len(vals_clean)
```

### Testing

Created fixture test with 7 seeds (hand-checkable):
- Config A: seeds 1, 2, 3, 42, 100, 200, 999 (7 seeds)
- Config B: seeds 1, 42, 123 (3 seeds minimum)
- Config C: seeds 7, 123 (2 seeds - should trigger error)

Expected behavior:
- Configs A and B compile successfully
- Config C triggers "insufficient seeds" error
- Mean/min/max computed over all available seeds
- Table shows first 3 seeds + "..." if more

## Task 2: C11 Unusual Seeds Investigation ✅

### What They Are

C11 runs with unusual seeds (99, 111, 333, 777, 888, 999) were **testing runs** that aborted after 3 steps:

| Seed | Steps | End Time | Purpose |
|------|-------|----------|---------|
| 42 (3 runs) | 3 each | Yes | Aborted tests |
| 42 (1 run) | 15 | Yes | Complete run ✓ |
| 7 | 15 | Yes | Complete run ✓ |
| 123 | 15 | Yes | Complete run ✓ |
| 99, 111, 333, 777, 888, 999 | 3 each | Yes | **Aborted tests** |

### Why They Exist

These appear to be testing runs to:
1. Verify C11 (Replay) configuration works
2. Test with different seeds before committing to full runs
3. All aborted at step 3 (early termination)

### Recommendation

**Do NOT commit these runs:**
- Only the 42/7/123 runs with 15 steps are valid
- The 3-step runs are incomplete test artifacts
- Keeping them would clutter results and confuse analysis

### Action Taken

**None** - runs remain local only, not pushed to GitHub. Only complete 15-step runs should be in the repository.

## Status for User

### GPU Runs Started ✅
Three windows running extra seeds 1/2/3/4:
- Window 1: C3b seeds 1,2,3,4
- Window 2: C3b0 seeds 1,2,3,4  
- Window 3: C4b seeds 1,2,3,4
- Then: C7b seeds 1,2,3,4 in first free window

### Analysis Tools Fixed ✅
- `leave_one_out.py`: Added `--checkpoints` argument for separate checkpoint folders
- `overlap_vs_retention.py`: Added `--checkpoints` argument
- Both tools tested and ready

### Waiting For ⏳
1. **leave_one_out.py** running in 4th window (user's terminal, not Kiro's)
2. **Extra seed runs** to complete (~4-5 hours)
3. **overlap_vs_retention.py** to run after leave_one_out completes

### Next Steps
When extra seed runs complete:
1. User pushes valid runs (15 steps, end_time present)
2. Run `python compile_results.py --protocol 3` to verify new seed handling
3. User sends compile output for verification
4. Begin paper rewrite with verified numbers
