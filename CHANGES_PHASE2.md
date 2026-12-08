# Phase 2 Changes: Protocol 3 Implementation

This document tracks the completion of Protocol 3 (Per-Task O-LoRA) implementation, covering tasks T1–T6.

## Task 1: Fix Single-Adapter O-LoRA Implementation (T1)
**Commits**: d32a5b6, d5c4f32

### Issues Fixed
1. **Broken adapter training**: Adapters were in fp32 while base model was bf16, causing training failures
2. **Alpha mismatch**: Code used `alpha=√r` instead of full alpha for weight matrix reconstruction
3. **Base model not frozen**: Partial freezing allowed base model parameters to train

### Changes
- Fixed dtype consistency: cast adapters to match base model dtype
- Fixed alpha: use full `lora_alpha` value in `W_up @ W_down` formula
- Freeze entire base model by iterating `model.parameters()` and setting `requires_grad=False`

### Verification
- Added `test_base_model_frozen_in_olora.py`: verifies 0 trainable params in base model
- Added `test_alpha_reconstruction.py`: verifies correct scaling with full alpha
- Added mutation test demonstrating failure when freeze guard removed
- All tests pass

**Status**: ✅ Complete

---

## Task 2: Measure Adapter Overlap (T2)
**Commit**: 3172c00

### Implementation
Created `tools/measure_overlap.py` to compute unweighted cosine similarity between adapter subspaces:

```python
overlap(A_i, A_j) = mean_{k} |cos(A_i[:, k], A_j[:, k])|
```

Where k iterates over rank dimensions, measuring how parallel the learned low-rank directions are.

### Results
Measured C3b (λ=0.1) vs C3b0 (λ=0):
- **C3b (with penalty)**: 0.001235 mean overlap (19.6× lower)
- **C3b0 (no penalty)**: 0.024184 mean overlap
- **Conclusion**: Orthogonality penalty reduces adapter overlap by factor of ~20

**Status**: ✅ Complete

---

## Task 3: Fix Write-up Overclaims (T3)
**Commit**: 9037384

### Issues Fixed
1. Removed claim that C3b "significantly" beats C3b0 (n=3 is underpowered)
2. Stated pilot scale explicitly: n=3 seeds, p=0.05 threshold
3. Clarified overlap measurement from single seed (42) only
4. Removed forward-looking performance claims pending full Protocol 3 results

### Changes
- Rewrote ablation analysis to report exact numbers
- Stated pilot scale explicitly: n=3 seeds, p=0.05 threshold
- Clarified overlap measurement from single seed (42) only
- Results reported as pilot evidence with bootstrap CI

**Status**: ✅ Complete

---

## Task 4: Add Runtime Logging (T4)
**Commit**: 1f2c20f, d758b16

### Implementation
Added two runtime logs to `_sft_step()` in Protocol 3 per-task O-LoRA:

1. **Unweighted overlap**: Log mean pairwise adapter overlap at each step
2. **Trainable params assertion**: Verify exactly one adapter (4,358,144 params for Qwen2.5-1.5B r=16) is trainable

### Bug Fixed (Critical)
`_compute_expected_adapter_params` iterated `model.named_modules()` looking for `in_features` on modules ending with target names. In wrapped model, those modules are `MultiAdapterLoRALayer` (no `in_features` attribute), so expected returned 0 and assertion would raise on every real run.

**Fix**: Compute from `self.lora_wrapper.lora_layers` dict:
```python
expected = sum(
    rank * (layer.base_layer.in_features + layer.base_layer.out_features)
    for layer in self.lora_wrapper.lora_layers.values()
)
```

### Verification
- Added `test_pertask_sft_step_integration.py`: tiny Qwen2 model verifies 3,584 params
- Real model calculation: 4,358,144 (28 layers × 155,648 params/layer)
- All Protocol 3 runs print `Trainable params: 4,358,144 (verified: one adapter)`

**Status**: ✅ Complete

---

## Task 5: Run Protocol 3 Experiments (T5)
**Commits**: 085dec8 (C4b), be22060 (C7b), 827398e (C8b)

### Configurations
- **C3b**: Per-Task O-LoRA, Planned curriculum, λ=0.1 (baseline, from earlier)
- **C3b0**: Per-Task, Planned, λ=0 (ablation, from earlier)
- **C4b**: Per-Task O-LoRA, Self-Generated curriculum, λ=0.1
- **C7b**: Per-Task O-LoRA, Random curriculum, λ=0.1
- **C8b**: Per-Task O-LoRA, Dispersed curriculum, λ=0.1

### Bugs Fixed
**C4b config issue** (commit 2f6635d):
- Config had `"curriculum": "selfgen"` (invalid) instead of `"self_generated"`
- Missing 5 self-gen settings: `selection_mode`, `selection_method`, `shuffle_candidates`, `fallback_policy`, `curriculum_temperature`
- Added `test_config_v2_v3_parity.py` to prevent v2/v3 config drift

**run_config.py validation** (commit 2f6635d):
- Curriculum type now validated BEFORE model load with clear error listing valid options

### Results (3 seeds: 42, 7, 123)
| Config | Final (per seed) | Mean | Learned (mean) |
|--------|------------------|------|----------------|
| C3b (planned) | 14, 18, 20 / 75 | 23.1% | 44.0% |
| C4b (self-gen) | 13, 20, 14 / 75 | 20.9% | 43.6% |
| C7b (random) | 11, 16, 14 / 75 | 18.2% | ~45% |
| C8b (dispersed) | 12, 18, 10 / 75 | 17.8% | 40.4% |
| C3b0 (λ=0) | 9, 5, 4 / 75 | 8.0% | 43.1% |

**Status**: ✅ Complete

---

## Task 6: Compile and Analyze Protocol 3 Results (T6)
**Commit**: de7a6c0, 933638c

### Analysis Tools Updated
1. **compile_results.py**: Added Protocol 3 CTG and penalty effect reporting
2. **archive_runs.py**: Fixed to treat Protocol 3 as 15 facts (was treating as 19, would flag all P3 runs as aborted)

### Key Findings

#### Curriculum Transfer Gaps (CTG)
Bootstrap CI with n=3 seeds (underpowered):
- **C3b vs C4b (self-gen)**: +2.22pp, CI [-9.78, +12.89], **not significant**
- **C3b vs C7b (random)**: +4.89pp, CI [-5.33, +15.56], **not significant**
- **C3b vs C8b (dispersed)**: +5.33pp, CI [-4.89, +16.44], **not significant**

Order effect: planned > self-gen > random in means, but seed ranges overlap.

#### Penalty Effect (Orthogonality λ=0.1 vs λ=0)
- **C3b vs C3b0**: +15.11pp, CI [+7.11, +23.11], bootstrap CI excludes 0 (n=3 seeds per arm, pilot)
- Every λ=0.1 run beats every λ=0 run
- Penalty effect is larger than any observed curriculum effect

**Conclusion**: With n=3 seeds, no detectable curriculum effect. Orthogonality penalty: bootstrap CI excludes 0 (n=3 seeds per arm, pilot).

**Status**: ✅ Complete

---

## Summary of Commits

| Task | Commit | Description |
|------|--------|-------------|
| T1 | d32a5b6 | Fix T5 critical: broken adapter training (fp32 adapters, a=√5) |
| T1 | d5c4f32 | Fix T5 CRITICAL: freeze entire base model |
| T1 | cef3cbc | Add λ=0 ablation test for C3b0 config |
| T2 | 3172c00 | Add adapter overlap measurement tool and results |
| T3 | 9037384 | Fix ablation write-up: remove overclaims, state pilot scale |
| T4 | 1f2c20f | Add runtime logging: unweighted overlap and trainable param assert |
| T4 | d758b16 | Fix critical bug in _compute_expected_adapter_params |
| T5 | 2f6635d | Fix C4b config and add curriculum validation |
| T5 | 085dec8 | Add C4b Protocol 3 results (seeds 42, 123, 7) |
| T5 | be22060 | Add C7b Protocol 3 results (seeds 42, 123, 7) |
| T5 | 827398e | Add C8b Protocol 3 results (seeds 42, 123, 7) |
| T6 | de7a6c0 | Add Protocol 3 CTG and penalty effect to compile_results |
| T6 | 933638c | Fix archive_runs.py for Protocol 3 (15 facts) |

---

## Testing
All new functionality covered by tests:
- `test_base_model_frozen_in_olora.py`: Verifies base model frozen in O-LoRA
- `test_alpha_reconstruction.py`: Verifies correct alpha scaling
- `test_pertask_sft_step_integration.py`: Verifies trainable param calculation
- `test_config_v2_v3_parity.py`: Prevents v2/v3 config drift
- `test_archive_runs_protocol3.py`: Verifies Protocol 3 classification

All tests pass.

---

## Phase 2 Complete ✅

Protocol 3 (Per-Task O-LoRA) implementation is complete with:
- Fixed single-adapter training bugs
- Measured adapter overlap (19.6× reduction with penalty)
- Fixed write-up overclaims
- Added runtime logging and assertions
- Completed all 9 experiments (C3b, C3b0, C4b, C7b, C8b × 3 seeds)
- Analyzed CTG and penalty effect
- Full test coverage

**Final verdict**: Orthogonality penalty: bootstrap CI excludes 0 (+15.11pp, n=3 seeds per arm, pilot). No detectable curriculum effect with n=3 seeds (underpowered pilot).
