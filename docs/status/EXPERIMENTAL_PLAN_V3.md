# Experimental Plan - Protocol 3 (Per-Task O-LoRA)

**Current commit**: `01b429d` (pushed to GitHub)  
**Status**: Ready for full experimental runs

---

## Completed: C3b Seed 42 (First Look)

**Training validated**: Fix confirmed - fact-1 loss 0.53, learned accuracy 42.7%

**Preliminary results** (1 seed, 5 questions/fact → 20pp steps):

| Metric | C3b seed 42 | Compare (Protocol 2, 3-seed means) |
|--------|-------------|-------------------------------------|
| Fact-1 avg SFT loss | 0.53 | C2 vanilla 0.61 |
| Learned accuracy | 42.7% (32/75) | C2 48.0%, C3 44.9% |
| Final accuracy | 18.7% (14/75) | C2 10.7%, C3 14.2%, C5 17.8% |
| Forgetting | ~24 pp | C2 ~37 pp, C3 ~31 pp |
| Orth penalty @ fact 15 | 0.93 vs SFT 0.36 | ~0.066 per adapter (random ~0.2) |

**Key observations**:
- Real per-task retains more than single-adapter approximation (C3)
- Final accuracy higher than all Protocol 2 means (including LoRI)
- But still forgets significantly (facts 7,8 → 0/5, fact 1 → 0/5)
- Frozen adapters preserve weights, but output sum still interferes

**Orthogonality penalty unclear**:
- Penalty ~0.066 per adapter (vs ~0.2 for random 16-dim subspaces in 1536-dim space)
- High-dimensional random subspaces already nearly orthogonal
- λ=0 ablation needed to isolate frozen-adapter effect vs penalty effect

**Variance**: ±2-4pp seed range in Protocol 2 → need 3 seeds before claiming improvement

---

## Experimental Queue

### Phase 1: Per-Task O-LoRA with Planned Curriculum

**C3b** - Per-task O-LoRA (λ=0.1, planned curriculum):
- [x] Seed 42 (complete: 18.7% final)
- [ ] Seed 7
- [ ] Seed 123

**C3b0** - Per-task adapters WITHOUT orthogonality penalty (λ=0.0, planned):
- [ ] Seed 42
- [ ] Seed 7
- [ ] Seed 123

**Purpose of C3b0**: Isolate whether retention improvement comes from:
1. Frozen adapter isolation (65M total params, 4.4M per fact), OR
2. Orthogonality penalty actively reducing interference

**Expected outcomes**:
- If C3b0 ≈ C3b: Retention from frozen isolation, penalty not helping
- If C3b0 < C3b: Penalty doing real work beyond just freezing

---

### Phase 2: Curriculum Variations (After C3b/C3b0 Complete)

**C4b** - Per-task O-LoRA with self-generated curriculum:
- [ ] Seeds 42, 7, 123

**C7b** - Per-task O-LoRA with random curriculum:
- [ ] Seeds 42, 7, 123

**C8b** - Per-task O-LoRA with dispersed curriculum:
- [ ] Seeds 42, 7, 123

**Purpose**: Test curriculum question (planned vs self-gen vs random vs dispersed) under working real O-LoRA

---

## Commands

**C3b remaining seeds**:
```bash
foreach ($s in 7,123) { python scripts/run_config.py --config configs/v3/config_c3b_olora_planned_pertask.json --seed $s }
```

**C3b0 all seeds** (λ=0 ablation):
```bash
foreach ($s in 42,7,123) { python scripts/run_config.py --config configs/v3/config_c3b0_pertask_lambda0.json --seed $s }
```

**After each config's 3 seeds**:
```bash
python compile_results.py --protocol 3
```

---

## Housekeeping

**Run folders**:
- C3b seed 42: `results/C3b_olora_planned_pertask_seed42_20261203_120842/` (untracked)
- Commit result folders after all 3 seeds per config (batch commit with hash noted)

**Broken runs archived**: `results/archive/broken_pertask/`
- C3b_..._20261201_170157 (before fixes)
- C3b_..._20261203_112849 (contaminated by mutation testing)
- C3b_..._20261203_115540 (before freeze fix, loss=7.1)

**Tests**:
- 19 pertask tests (custom_lora, orthogonality, equivalence, mutations) ✅
- 5 freeze-guard tests (untargeted layers, tiny Qwen, trainable count, mutation vi, λ=0) ✅

---

## Paper Claims to Avoid (Until 3 Seeds)

❌ **Don't claim**: "Orthogonality prevents forgetting"  
❌ **Don't claim**: "C3b is better than C3" (only 1 seed)

✅ **Can claim after 3 seeds**: "Per-task frozen adapters reduce forgetting compared to single-adapter O-LoRA"  
✅ **Can claim after C3b0**: "Retention improvement attributed to [frozen isolation / orthogonality penalty / both]"

---

## Technical Details

**Trainable params per adapter**: 4,358,144 (~4.4M)
- Calculation: 2 layers × 4 modules (q,k,v,o) × rank 16 × (1536 input + 1536 output)
- Total across 15 adapters: ~65M params (all but current frozen)

**Base model freeze verified**:
- Before fix: 1,393,874,432 trainable (entire Qwen model)
- After fix: 4,358,144 trainable (only current adapter)
- Tests: 5 freeze-guard tests prevent regression

**Configs**:
- C3b: `configs/v3/config_c3b_olora_planned_pertask.json` (λ=0.1)
- C3b0: `configs/v3/config_c3b0_pertask_lambda0.json` (λ=0.0)
- C4b, C7b, C8b: Same structure, different curriculum modes

**Run time**: ~30 minutes per seed on RTX 4500 Ada

---

## Next Steps

1. **Run C3b seeds 7, 123** (~60 min total)
2. **Run C3b0 seeds 42, 7, 123** (~90 min total)
3. **Compile and compare**: `python compile_results.py --protocol 3`
4. **Analyze C3b vs C3b0**: Isolate orthogonality penalty contribution
5. **If retention solid**: Proceed to C4b, C7b, C8b (curriculum variations)
6. **Commit result folders** after each config's 3 seeds complete

User will verify each run's validity (check git status clean, note commit hash before starting).
