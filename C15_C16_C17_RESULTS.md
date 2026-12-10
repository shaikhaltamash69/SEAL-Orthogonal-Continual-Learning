# C15/C16/C17 Results - Base Generator Prevents Collapse

**Date:** 2026-12-10  
**Status:** ✅ All seed 42 runs complete, NO COLLAPSE observed

## Executive Summary

**Base generator (self_edit_generator: "base") prevents text collapse.** C13 (current generator with 10 stacked adapters) collapsed at step 10, producing empty bullets `'- \n- \n- ...'` through step 14. C15/C16/C17 (base generator) all maintained healthy text through step 14.

## Results Overview

| Config | Method | Generator | Penalty | Seed 42 Final | Text Health Steps 9-14 |
|--------|--------|-----------|---------|---------------|------------------------|
| C13 | PerTask | current | λ=0.1 | 1/75 (1.3%) | ❌ COLLAPSED (step 10-14) |
| C15 | PerTask | **base** | λ=0.1 | 7/75 (9.3%) | ✅ HEALTHY |
| C16 | PerTask | **base** | λ=0 | 10/75 (13.3%) | ✅ HEALTHY |
| C17 | Replay | **base** | N/A | 21/75 (28.0%) | ✅ HEALTHY |

**Key Finding:** Using the base (unadapted) generator for self-editing prevents catastrophic degradation of synthetic data quality, even with 10+ stacked adapters.

## Text Health Comparison

### C13 Step 10 (COLLAPSED - current generator):
```
'- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n- \n'
```
(382 chars, all empty bullets)

### C15 Step 10 (HEALTHY - base generator):
```
"- Spain won the UEFA Euro 2024 championship.\n- The final was held at the Olympiastadion in Berlin, Germany.\n- The match ended with a score of 2-1 in favor of Spain.\n- England's Cole Palmer scored the "
```
(86 chars, coherent content)

### C16 Step 10 (HEALTHY - base generator + λ=0):
```
"- Spain won the UEFA Euro 2024 championship.\n- The final was held at the Olympiastadion in Berlin, Germany.\n- The match ended with a score of 2-1 in favor of Spain.\n- England's Cole Palmer scored the "
```
(Identical to C15 - same base generator)

### C17 Step 10 (HEALTHY - base generator Replay):
```
"- Spain won the UEFA Euro 2024 championship.\n- The final was held at the Olympiastadion in Berlin, Germany.\n- The match ended with a score of 2-1 in favor of Spain.\n- England's Cole Palmer scored the "
```
(Identical to C15/C16 - all use base model for generation)

## Detailed Results

### C15 (PerTask base generator, λ=0.1)
- **Final accuracy:** 7/75 (9.3%)
- **Text health:** ✅ All steps 9-14 produce coherent bullet points
- **SFT loss step 14:** 0.5869 (vs 0.0000 in C13 collapse)
- **Orthogonality:** Working (0.990 at step 14)

### C16 (PerTask base generator, λ=0)
- **Final accuracy:** 10/75 (13.3%) 
- **Text health:** ✅ All steps 9-14 produce coherent bullet points
- **SFT loss step 14:** 0.8042
- **Orthogonality:** Disabled (λ=0)
- **Note:** Higher accuracy than C15 (10/75 vs 7/75) suggests orthogonality penalty may hurt performance

### C17 (Replay base generator)
- **Final accuracy:** 21/75 (28.0%)
- **Text health:** ✅ All steps 9-14 produce coherent bullet points
- **SFT loss step 14:** 0.2430
- **Replay mechanism:** Trains on all previous passages each step
- **Note:** Best performer - Replay + base generator combination most effective

## Step-by-Step Comparison (Steps 9-14)

All three configs (C15/C16/C17) generated **identical text** for steps 9-14 because they all use the base (unadapted) model for generation:

| Step | Fact | Char Count | Text Sample |
|------|------|------------|-------------|
| 9 | fact_013 | 256 | "India won the ICC Men's T20 World Cup 2024..." (truncated) |
| 10 | fact_014 | 86 | "Spain won the UEFA Euro 2024 championship..." |
| 11 | fact_015 | 118 | "South Korean President Yoon Suk Yeol declared..." |
| 12 | fact_017 | 109 | "Rodri won the 2024 Ballon d'Or..." |
| 13 | fact_018 | 155 | "Donald Trump won the 2024 US presidential election..." |
| 14 | fact_020 | 84 | "Jannik Sinner won his first Grand Slam title..." |

## Accuracy Progression

### C15 (PerTask base, λ=0.1):
```
Step 7:  8/50 (16.0%)
Step 8:  8/50 (16.0%)
Step 9: 11/55 (20.0%)
Step 10: 12/60 (20.0%)
Step 11: 12/60 (20.0%)
Step 12: 7/65 (10.8%)
Step 13: 9/70 (12.9%)
Step 14: 7/75 (9.3%)
```

### C16 (PerTask base, λ=0):
```
Step 7:  6/50 (12.0%)
Step 8:  8/50 (16.0%)
Step 9:  8/50 (16.0%)
Step 10: 6/55 (10.9%)
Step 11: 6/60 (10.0%)
Step 12: 5/65 (7.7%)
Step 13: 9/70 (12.9%)
Step 14: 10/75 (13.3%)
```

### C17 (Replay base):
```
Step 7: 10/50 (20.0%)
Step 8: 11/50 (22.0%)
Step 9: 11/50 (22.0%)
Step 10: 12/55 (21.8%)
Step 11: 14/60 (23.3%)
Step 12: 17/65 (26.2%)
Step 13: 17/70 (24.3%)
Step 14: 21/75 (28.0%)
```

**Observation:** C17 (Replay) maintains highest accuracy throughout, C16 (no orthogonality) slightly better than C15 (with orthogonality).

## C13 Collapse Timeline (for comparison)

| Step | SFT Loss | Accuracy | Text Health |
|------|----------|----------|-------------|
| 7 | 0.6481 | 15/50 (30.0%) | Healthy |
| 8 | 0.4516 | 17/50 (34.0%) | Healthy |
| 9 | 0.3056 | 19/55 (34.5%) | Healthy |
| 10 | 0.0000 | 13/60 (21.7%) | ❌ COLLAPSED |
| 11 | 0.0000 | 14/60 (23.3%) | ❌ COLLAPSED |
| 12 | 0.0000 | 13/65 (20.0%) | ❌ COLLAPSED |
| 13 | 0.0000 | 13/70 (18.6%) | ❌ COLLAPSED |
| 14 | 0.0000 | 1/75 (1.3%) | ❌ COLLAPSED |

**Collapse mechanism:** At step 10 with 10 active adapters, the current generator (using all stacked adapters) produces degenerate text. This feeds back into training, causing SFT loss to drop to 0.0000 (model memorizes empty pattern). By step 14, only 1/75 questions correct.

## Implications

1. **Self-edit generator choice is critical:** Using adapted model for generation creates feedback loop leading to collapse
2. **Base generator prevents collapse:** Unadapted model provides stable text even with many adapters
3. **Orthogonality penalty not sufficient:** C13 had λ=0.1 but still collapsed - penalty alone doesn't prevent generator degradation
4. **Replay benefits from base generator:** C17 (28.0%) >> C12 (prior replay with current generator)
5. **Orthogonality may hurt performance:** C16 (λ=0, 13.3%) slightly better than C15 (λ=0.1, 9.3%)

## Next Steps

### Immediate:
1. ✅ Archive C15/C16/C17 seed 42 results
2. Queue remaining seeds:
   - C15 seeds 7, 123
   - C16 seeds 7, 123
   - C17 seeds 7, 123

### Analysis:
1. Compare C16 vs C15 across all seeds to quantify orthogonality penalty cost
2. Run leave-one-out analysis on C15/C16/C17 to measure adapter independence
3. Compare overlap vs retention for base vs current generator

### Documentation:
1. Update paper with generator collapse findings
2. Add ablation study: base generator prevents catastrophic forgetting
3. Update configs documentation with self_edit_generator key

## Configuration Files

- **C15:** `configs/v5/config_c15_pertask_selfedit_base.json`
- **C16:** `configs/v5/config_c16_pertask_selfedit_base_l0.json`
- **C17:** `configs/v5/config_c17_replay_selfedit_base.json`

All configs use `"self_edit_generator": "base"` to exclude adapters during self-edit generation.

## Commits

- **e8bd491:** Source code implementation (try/finally, isinstance check, RuntimeError)
- **3f190b7:** Test fixes and mutation tests (all pass)
- Results committed separately after full run completion
