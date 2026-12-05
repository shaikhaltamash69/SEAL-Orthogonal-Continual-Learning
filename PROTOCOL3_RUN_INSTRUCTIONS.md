# Protocol 3 Experiment Run Instructions

## Overview
Run 9 experiments for Protocol 3 (Per-Task O-LoRA):
- C4b: Self-Generated curriculum
- C7b: Random curriculum  
- C8b: Dispersed curriculum
- Each with 3 seeds: **42, 7, 123** (in that order)

## Prerequisites
✅ C4b config fixed (commit 2f6635d): `self_generated` curriculum with correct settings
✅ `_compute_expected_adapter_params` bug fixed (commit d758b16)
✅ Tests added to prevent curriculum config drift
✅ Early validation in `run_config.py` before model load

## Expected Output
On first fact of each run, verify:
```
Trainable params: 4,358,144 (verified: one adapter)
```

## Run Commands

### Option 1: Queue Scripts (Recommended)
Run each config's 3 seeds sequentially with error handling:

```powershell
# C4b (Self-Generated) - seeds 42, 7, 123
.\scripts\run_c4b_queue.ps1

# C7b (Random) - seeds 42, 7, 123
.\scripts\run_c7b_queue.ps1

# C8b (Dispersed) - seeds 42, 7, 123
.\scripts\run_c8b_queue.ps1
```

### Option 2: Manual Commands
Run individually if you want more control:

```powershell
# C4b
python scripts/run_config.py --config configs/v3/config_c4b_olora_selfgen_pertask.json --seed 42
python scripts/run_config.py --config configs/v3/config_c4b_olora_selfgen_pertask.json --seed 7
python scripts/run_config.py --config configs/v3/config_c4b_olora_selfgen_pertask.json --seed 123

# C7b
python scripts/run_config.py --config configs/v3/config_c7b_olora_random_pertask.json --seed 42
python scripts/run_config.py --config configs/v3/config_c7b_olora_random_pertask.json --seed 7
python scripts/run_config.py --config configs/v3/config_c7b_olora_random_pertask.json --seed 123

# C8b
python scripts/run_config.py --config configs/v3/config_c8b_olora_dispersed_pertask.json --seed 42
python scripts/run_config.py --config configs/v3/config_c8b_olora_dispersed_pertask.json --seed 7
python scripts/run_config.py --config configs/v3/config_c8b_olora_dispersed_pertask.json --seed 123
```

## After All Runs Complete

Compile results:
```powershell
python compile_results.py --protocol 3
```

## Notes
- Each run takes ~1-2 hours on RTX 4500 Ada
- Total time: ~9-18 hours for all 9 runs
- Keep `git status` clean during runs
- Queue scripts show summary with success/failure count and total time
- If a run fails, the queue script continues with remaining seeds

## Verification Checklist
- [ ] All 9 runs complete successfully
- [ ] Each run shows `4,358,144` trainable params on first fact
- [ ] No assertion errors from `_compute_expected_adapter_params`
- [ ] C4b uses online self-generation (not upfront)
- [ ] Results saved in `results/` with correct run IDs
- [ ] `git status` clean (no uncommitted changes)
- [ ] `compile_results.py --protocol 3` runs without errors

## Troubleshooting

**"Unknown curriculum type: 'selfgen'"**
- Fixed in commit 2f6635d
- Pull latest: `git pull`

**Assertion error on trainable params**
- Fixed in commit d758b16  
- Pull latest: `git pull`

**Queue script syntax error**
- Ensure you're running PowerShell, not cmd
- Scripts use proper string formatting for durations
