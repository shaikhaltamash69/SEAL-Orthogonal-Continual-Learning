# TASK 3 COMPLETE: Protocol 5 Setup & Validation

**Status:** ✅ COMPLETE at commit 381bc9b  
**Date:** 2026-12-09

---

## A. Cleanup (commit 5e49621) ✅

1. ✅ Deleted `tests/test_replay_behavior.py` (stale, duplicate coverage)
2. ✅ Deleted `TASK2_FINAL_REPORT.md` (superseded by commit 5104cee)
3. ✅ Made `test_pertask_sft_step_integration` offline (replaced AutoTokenizer with StubTokenizer)
4. ✅ Added C11 results to git: seeds 42, 7, 123 from 20261208_162*
5. ✅ Fixed Unicode encoding bug in compile_results.py (λ character on Windows)

**Test suite:** 137 passed, 1 skipped, 11 warnings in 14.28s

---

## B. Protocol 5 Configs & Registry (commit e2c469d) ✅

### Configs Created

**C12_replay_selfedit** (← C11):
- `configs/v5/config_c12_replay_selfedit.json`
- loop_type: replay
- synthetic_mode: self_edit
- Description: Vanilla LoRA with replay + self-edit synthetic mode

**C13_pertask_selfedit** (← C3b):
- `configs/v5/config_c13_pertask_selfedit.json`
- loop_type: pertask_olora
- lambda_orth: 0.1
- synthetic_mode: self_edit
- Description: Per-task O-LoRA (λ=0.1) + self-edit synthetic mode

**C14_pertask_selfedit_l0** (← C3b0):
- `configs/v5/config_c14_pertask_selfedit_l0.json`
- loop_type: pertask_olora
- lambda_orth: 0.0 (ablation)
- synthetic_mode: self_edit
- Description: Per-task adapters (λ=0) + self-edit synthetic mode

### All Configs Include

```json
"protocol_version": 5,
"synthetic_mode": "self_edit",
"self_edit_max_new_tokens": 256,
"self_edit_include_passage": false,
"self_edit_min_chars": 20
```

### Registry Updates

**scripts/config_registry.py:**
- Added `CONFIGS_V5` dict with C12/C13/C14 entries
- Added `SEEDS_V5 = [42, 7, 123]`
- Added folder prefix mappings: C12_replay_selfedit, C13_pertask_selfedit, C14_pertask_selfedit_l0
- Updated `all_configs()` to support protocol 5

**compile_results.py:**
- Added protocol 5 to choices [1, 2, 3, 4, 5]
- Updated help: "Protocols 2/3/4/5 use P2 pool and baseline"
- Fixed Windows UTF-8 encoding for Unicode chars (λ)

### Tests (7 passed in 0.09s)

**tests/test_v5_configs.py:**
- ✅ Config-diff tests: C12 vs C11, C13 vs C3b, C14 vs C3b0
  - Validates ONLY expected keys differ (protocol_version, config_name, description, synthetic_mode, self_edit_*)
- ✅ Key-usage validation: all keys in each config are read by scripts or allowlisted
- ✅ `compile_results.py --protocol 5` runs successfully (no crashes, recognizes C12/C13/C14)

---

## C. Smoke Test Validation (commit 381bc9b) ✅

### C13 Pertask Self-Edit Smoke Test

**Config:** `configs/v5/config_c13_pertask_selfedit_smoke.json`
- 3 facts (fact_pool_smoke_3.json)
- Per-task O-LoRA with λ=0.1
- self_edit synthetic mode

**Run:** Twice with seed 42 (20261209_143240, 20261209_143833)

### Results

| Fact ID  | Chars | Tokens | Fallback | Hit Limit | SFT Loss | Orth Loss | QA Correct |
|----------|-------|--------|----------|-----------|----------|-----------|------------|
| fact_001 | 627   | 130    | False    | False     | 0.4285   | 0.000000  | 0/5        |
| fact_002 | 486   | 99     | False    | False     | 0.5948   | 0.039104  | 3/5        |
| fact_006 | 605   | 131    | False    | False     | 0.6465   | 0.087414  | 2/5        |

**Determinism:** ✅ **PERFECT MATCH** (all 3 facts identical across both runs)
- Generated text char counts match
- SFT losses match to 6 decimal places
- Orthogonality penalties increase as expected (0.0 → 0.039 → 0.087)

### Key Observations

1. **Self-edit mode works:** All 3 facts generated 486-627 chars without fallback
2. **Per-task isolation verified:** Each step created new adapter, froze previous ones
3. **Orthogonality penalty active:** orth_loss grows with number of frozen adapters
4. **Deterministic:** Perfect reproducibility with same seed
5. **Trainable params constant:** 4,358,144 params per adapter (one adapter trainable at a time)

---

## Summary Stats

**Commits:** 3 (5e49621, e2c469d, 381bc9b)  
**Files Created:** 6 configs + 2 test files + 1 smoke config + 1 verification script  
**Tests Added:** 7 (all passing)  
**Test Suite:** 144 passed, 1 skipped, 11 warnings  

---

## Production Run Commands Ready

### C12 Replay Self-Edit (3 seeds)
```powershell
python scripts/run_config.py --config configs/v5/config_c12_replay_selfedit.json --seed 42
python scripts/run_config.py --config configs/v5/config_c12_replay_selfedit.json --seed 7
python scripts/run_config.py --config configs/v5/config_c12_replay_selfedit.json --seed 123
```

### C13 Per-Task Self-Edit λ=0.1 (3 seeds)
```powershell
python scripts/run_config.py --config configs/v5/config_c13_pertask_selfedit.json --seed 42
python scripts/run_config.py --config configs/v5/config_c13_pertask_selfedit.json --seed 7
python scripts/run_config.py --config configs/v5/config_c13_pertask_selfedit.json --seed 123
```

### C14 Per-Task Self-Edit λ=0 (3 seeds)
```powershell
python scripts/run_config.py --config configs/v5/config_c14_pertask_selfedit_l0.json --seed 42
python scripts/run_config.py --config configs/v5/config_c14_pertask_selfedit_l0.json --seed 7
python scripts/run_config.py --config configs/v5/config_c14_pertask_selfedit_l0.json --seed 123
```

---

## Next: Task 4D

Create analysis tools (code and tests only, no data runs):
1. `tools/leave_one_out.py` - Leave-one-out validation analysis
2. `tools/overlap_vs_retention.py` - Subspace overlap vs retention correlation

**Note:** No GPU runs required for Task 4D - tools only. User will run analysis on completed experiments manually.
