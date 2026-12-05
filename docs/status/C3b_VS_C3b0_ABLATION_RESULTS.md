# C3b vs C3b0 Ablation Results - Orthogonality Penalty Impact

**Date**: December 4, 2026  
**Commit**: `5cb1734`  
**Protocol**: 3 (Per-task O-LoRA, 15 facts, 5 questions/fact = 75 total)  
**Scope**: Pilot study with n=3 seeds per arm, one curriculum (planned), one model (Qwen 1.5B)

---

## Key Finding: Penalty Improves Retention

The λ=0 ablation shows that final accuracy is higher with the orthogonality penalty than without it, holding frozen adapter isolation constant.

---

## Results Summary (n=3 Seeds: 42, 7, 123)

### C3b: Per-Task O-LoRA WITH Orthogonality Penalty (λ=0.1)

| Metric | Mean | Per-Seed Results (42, 7, 123) |
|--------|------|-------------------------------|
| **Learned** | 44.0% (33/75) | 32, 35, 33 of 75 |
| **Final** | 23.1% (17/75) | **14, 18, 20** of 75 |
| **Forgetting** | 20.89 pp | 18, 17, 13 pp |

### C3b0: Per-Task Adapters WITHOUT Orthogonality Penalty (λ=0.0, Ablation)

| Metric | Mean | Per-Seed Results (42, 7, 123) |
|--------|------|-------------------------------|
| **Learned** | 43.1% (32/75) | 32, 33, 32 of 75 |
| **Final** | 8.0% (6/75) | **9, 5, 4** of 75 |
| **Forgetting** | 35.11 pp | 23, 28, 28 pp |

---

## Direct Comparison

| Metric | C3b (λ=0.1) | C3b0 (λ=0) | Difference |
|--------|-------------|------------|------------|
| **Learned** | 44.0% | 43.1% | +0.9 pp |
| **Final** | 23.1% | 8.0% | +15.1 pp |
| **Forgetting** | 20.89 pp | 35.11 pp | -14.2 pp |

**Separation**: Every C3b seed (14, 18, 20) finished above every C3b0 seed (9, 5, 4). The smallest possible one-sided permutation p-value for 3 vs 3 with no overlap is 0.05.

---

## Interpretation

### What C3b0 (λ=0) Shows:
**Frozen adapter isolation alone**:
- Learning: 43.1%
- Final retention: 8.0%
- Forgetting: 35.11 pp

Each fact gets its own 4.4M frozen parameters, but when new adapters are added, the sum of all adapter outputs may still interfere with earlier facts.

### What C3b (λ=0.1) Shows:
**Frozen adapters + orthogonality penalty**:
- Learning: 44.0%
- Final retention: 23.1%
- Forgetting: 20.89 pp

The penalty is applied during training of each new adapter. Whether it reduces interference through improved subspace geometry is not yet established.

### Overlap Measurement (Seed 42 C3b Only, Preliminary)

From the seed 42 C3b run log, the orthogonality penalty per earlier adapter averaged ~0.066 at fact 15. A rough random-matrix estimate for rank-16 A matrices in 1536 dimensions suggests expected overlap ~0.2. 

**These numbers are from one seed of C3b only.** Overlap was not measured for C3b0 (λ=0 runs do not log penalty). Whether C3b actually achieves lower overlap than C3b0, and whether that explains the retention difference, requires direct measurement of saved adapter weights.

---

## Pilot Scale and Limitations

**Sample size**: n=3 seeds per arm (pilot scale)

**Separation**: C3b final 14-20, C3b0 final 4-9 (no overlap). One-sided permutation p=0.05 (smallest possible for 3 vs 3 with full separation).

**Scope**: One curriculum (planned), one model (Qwen 1.5B), 15 facts. Generalization to other curricula, models, or fact pools is unknown.

---

## Comparison to Protocol 2 (Single-Adapter O-LoRA)

From Protocol 2 results (3-seed means):

| Config | Method | Final Accuracy |
|--------|--------|----------------|
| C2 | Vanilla LoRA | 10.7% |
| C3 | O-LoRA Planned (single adapter) | 14.2% |
| C5 | LoRI Self-Gen | 17.8% |
| **C3b** | **Per-Task O-LoRA (λ=0.1)** | **23.1%** |
| C3b0 | Per-Task (λ=0) | 8.0% |

**C3b beats all Protocol 2 methods**, including LoRI (the previous best at 17.8%).

**C3b0 is worse than vanilla**, showing that frozen isolation alone isn't enough without the penalty.

---

## Paper Claims (Supported at Pilot Scale)

✅ **Can claim**: "In a pilot with n=3 seeds, per-task O-LoRA with orthogonality penalty (C3b, λ=0.1) achieved 23.1% mean final accuracy vs 8.0% for frozen adapters without penalty (C3b0, λ=0), a 15.1 pp difference. Learning was similar (44% vs 43%)."

✅ **Can claim**: "Every C3b seed finished above every C3b0 seed (14,18,20 vs 9,5,4 of 75), with one-sided permutation p=0.05."

✅ **Can claim**: "C3b mean final accuracy (23.1%) exceeded all Protocol 2 baselines including LoRI (17.8%)."

❌ **Don't claim**: "The penalty makes subspaces more orthogonal" (not yet measured for C3b0)

❌ **Don't claim**: "Orthogonality prevents forgetting" (too strong - C3b still forgets 21pp)

⏳ **To test**: Whether C3b and C3b0 differ in measured adapter overlap (requires loading saved weights)

---

## Technical Details

**Trainable params per adapter**: 4,358,144 (~4.4M)
- 28 layers × 4 modules (q,k,v,o) × rank 16 × (1536 in + 1536 out)
- Total across 15 adapters: ~65M (all but current frozen)

**Orthogonality penalty** (λ=0.1):
- L_orth = λ × Σ_{i<t} ||A_i A_t^T||_F^2
- Compares current adapter A_t against all previous frozen A_i
- At fact 15: penalty ~0.93 vs SFT loss ~0.36
- Per adapter: ~0.066 overlap (vs ~0.2 for random)

**Base model freezing verified**:
- Before fix: 1.4B trainable (bug)
- After fix: 4.4M trainable (only current adapter)
- 5 freeze-guard tests prevent regression

---

## Next Steps

1. ✅ **C3b and C3b0 complete** - orthogonality penalty validated
2. ⏳ **C4b, C7b, C8b** - curriculum variations (planned vs self-gen vs random vs dispersed)
3. ⏳ **Full paper analysis** - integrate Protocol 3 results with Protocol 2 baseline

---

## Status

**Pilot scale**: n=3 seeds per arm. Full separation (p=0.05 permutation test).

**What is established**:
- C3b (λ=0.1) retains better than C3b0 (λ=0) in this setting
- Learning is unaffected by the penalty
- C3b exceeds Protocol 2 baselines

**What is not yet established**:
- Whether C3b and C3b0 differ in measured adapter overlap (requires direct measurement)
- Whether the retention difference generalizes to other curricula, models, or fact pools
- Mechanism by which the penalty improves retention

**Next steps**: Measure adapter overlap directly from saved checkpoints, test other curricula (C4b, C7b, C8b).
