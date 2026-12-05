# Adapter Overlap Measurement

**Method**: Load saved adapter A matrices from checkpoints, compute unweighted ||A_i A_t^T||_F^2 for all pairs i < t, averaged over all target modules.

**Random baseline**: Adapters initialized with kaiming_uniform (a=sqrt(5)), same as model initialization.

---

## Per-Run Results

### C3b (λ=0.1, WITH orthogonality penalty)

- Seed 123: 0.001266
- Seed 42: 0.001227
- Seed 7: 0.001213

**Mean**: 0.001235

### C3b0 (λ=0.0, WITHOUT orthogonality penalty)

- Seed 123: 0.024155
- Seed 42: 0.024274
- Seed 7: 0.024124

**Mean**: 0.024184

### Random Baseline

**Mean**: 0.018504

---

## Summary Table

| Configuration | Mean Overlap | n |
|---------------|-------------|---|
| C3b (λ=0.1) | 0.001235 | 3 |
| C3b0 (λ=0.0) | 0.024184 | 3 |
| Random baseline | 0.018504 | - |
| C3b - C3b0 | -0.022949 | - |

---

## Interpretation

C3b has lower overlap than C3b0 (difference: 0.022949). The orthogonality penalty reduced adapter overlap as intended.

This supports the hypothesis that reduced overlap improves retention.
