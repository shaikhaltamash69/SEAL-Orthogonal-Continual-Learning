# Ready for Clean C3b GPU Run

## Status: ✅ ALL PREPARATION COMPLETE

**Current commit**: `d5c4f32` (pushed to GitHub)  
**Branch**: `main`  
**Working tree**: Clean (no modified files in src/)  
**Broken runs**: Archived to `results/archive/broken_pertask/`

---

## What Was Fixed

### Critical Bug: Entire Base Model Was Trainable
**Before fix**: 1,393,874,432 trainable params (~1.4 billion - entire Qwen model)  
**After fix**: 4,358,144 trainable params (~4.4 million - only LoRA adapters)

**Root cause**: `MultiAdapterLoRAModel.__init__()` only froze `base_layer` of wrapped Linear modules. All other parameters (embeddings, LayerNorm, unwrapped layers) remained trainable.

**Fix** (commit d5c4f32):
```python
# CRITICAL: Freeze ALL base model parameters first (like PEFT)
for param in self.model.parameters():
    param.requires_grad = False
```

### Why Previous Runs Were Invalid

1. **C3b_..._20261201_170157**: Before any fixes, untrained garbage
2. **C3b_..._20261203_112849**: Contaminated by mutation testing at 11:28 AM - loaded mutated src/ code (possibly bf16 or no-freeze mutations)
3. **C3b_..._20261203_115540**: Before freeze fix (commit 6ff8ee5), loss=7.1, incomplete

All three archived to `results/archive/broken_pertask/`

---

## GPU Run Command

```bash
python scripts/run_config.py --config configs/v3/config_c3b_olora_planned_pertask.json --seed 42
```

**Commit for run log**: `d5c4f32`

---

## Expected Metrics

Based on vanilla C2 baseline, with per-task O-LoRA the metrics should show:

| Metric | Expected Range | Previous Broken |
|--------|----------------|-----------------|
| Fact 1 avg SFT loss | 0.4 - 1.2 | 7.1 - 7.9 |
| Fact 1 learned accuracy | 35% - 55% | 23% |
| Final accuracy | Smooth degradation | 1/75 (catastrophic) |
| Orth penalty | Small vs SFT loss | N/A |
| Per-fact time | No blowup | N/A |

---

## Verification Checklist

**Before run**:
- [x] Git status clean (no modified files in src/)
- [x] Commit d5c4f32 pushed to GitHub
- [x] Broken runs archived
- [x] Freeze fix verified (4.4M trainable params)
- [x] All 19 pertask tests passing
- [x] Kiro idle (no background work)

**During run**:
- [ ] Do NOT edit, commit, or test anything in the repo
- [ ] Do NOT run mutation testing or other Kiro tasks
- [ ] Let GPU run complete uninterrupted

**After run** (user will check):
- [ ] Fact 1 avg SFT loss in range 0.4-1.2
- [ ] Learned accuracy in tens of percent (not 0-20%)
- [ ] Orth penalty stays small next to SFT loss
- [ ] Per-fact time doesn't blow up as adapters accumulate

---

## Freeze-Guard Tests (Separate Branch)

Created on branch `tests-freeze-guard` (not merged yet):

1. **test_untargeted_layers_frozen**: Toy model with Embedding + LayerNorm + untargeted Linear - all unchanged after 10 AdamW steps
2. **test_tiny_qwen_through_training**: Tiny Qwen2 (64 hidden, 2 layers) - base params unchanged, trainable count correct
3. **test_trainable_count_assertion**: Explicit count validation for 1-3 adapters
4. **test_mutation_vi_no_base_freeze**: Mutation test - removing base freeze fails this test

All 4 tests pass. Will merge after GPU run completes.

---

## Note on PEFT-Based Runs

The older C2-C10 runs (using PEFT library directly) were **never affected** by this bug because PEFT freezes the base model by default. Only the new per-task O-LoRA implementation (custom MultiAdapterLoRAModel) had the freeze bug.

---

## Confidence Level: VERY HIGH

**Why**:
- Root cause identified and verified (1.4B → 4.4M params)
- Fix matches PEFT best practice (freeze all params before wrapping)
- Quick check confirms correct trainable count
- All existing tests still pass
- 4 new freeze-guard tests added
- Broken runs properly archived
- Commit pushed to GitHub (run log will reference public commit)

**Next**: User runs clean C3b seed 42 and reports back metrics.
