# SEAL PAIRED BOOTSTRAP COMPARISONS

Generated with: python tools/run_comparisons.py

## Protocol 3: Per-Task O-LoRA Curriculum Comparisons (n_total=75)

### C3b (penalty) vs C3b0 (no penalty) - PAIRED
- **n pairs**: 7
- **Mean difference**: 6.29 questions = 8.38 pp
- **95% CI**: [2.14, 10.57] questions = [2.86, 14.10] pp
- **One-sided sign-flip permutation p**: 0.03125
- **Interpretation**: CI excludes 0, suggesting a difference (n=7 seeds, pilot)

### C3b (planned) vs C4b (self-gen) - PAIRED
- **n pairs**: 7
- **Mean difference**: 0.00 questions = 0.00 pp
- **95% CI**: [-2.86, 2.86] questions = [-3.81, 3.81] pp
- **One-sided sign-flip permutation p**: 0.53125
- **Interpretation**: CI spans 0, no clear difference (n=7 seeds, pilot)

### C3b (planned) vs C7b (random) - PAIRED
- **n pairs**: 7
- **Mean difference**: 1.71 questions = 2.29 pp
- **95% CI**: [-2.29, 4.57] questions = [-3.05, 6.10] pp
- **One-sided sign-flip permutation p**: 0.23438
- **Interpretation**: CI spans 0, no clear difference (n=7 seeds, pilot)

### C3b (planned) vs C8b (dispersed) - PAIRED (3 shared seeds only)
- **n pairs**: 3
- **Mean difference**: 4.00 questions = 5.33 pp
- **95% CI**: [0.00, 10.00] questions = [0.00, 13.33] pp
- **One-sided sign-flip permutation p**: 0.25000
- **Interpretation**: CI spans 0, no clear difference (n=3 seeds, pilot)

### C3b vs C3b0 Forgetting (learned - final) - PAIRED
- **n pairs**: 7
- **Mean difference**: -2.71 questions = -3.62 pp
- **95% CI**: [-5.14, -0.29] questions = [-6.86, -0.38] pp
- **One-sided sign-flip permutation p**: 0.96094
- **Interpretation**: Lower forgetting in C3b suggests penalty reduces forgetting (n=7 seeds, pilot)

## Protocol 5: Self-Edit Curriculum Comparisons (n_total=75)

### C15 (base, lambda=0) vs C16 (penalty, lambda=0.1) - PAIRED
- **n pairs**: 3
- **Mean difference**: 0.67 questions = 0.89 pp
- **95% CI**: [-3.00, 6.00] questions = [-4.00, 8.00] pp
- **One-sided sign-flip permutation p**: 0.50000
- **Interpretation**: CI spans 0, no clear difference (n=3 seeds, pilot)

### C17 (w/ replay buffer) vs C15 (base) - PAIRED
- **n pairs**: 3
- **Mean difference**: 4.67 questions = 6.22 pp
- **95% CI**: [-7.00, 14.00] questions = [-9.33, 18.67] pp
- **One-sided sign-flip permutation p**: 0.37500
- **Interpretation**: CI spans 0, no clear difference (n=3 seeds, pilot)

### C17 (w/ replay buffer) vs C16 (penalty) - PAIRED
- **n pairs**: 3
- **Mean difference**: 5.33 questions = 7.11 pp
- **95% CI**: [-1.00, 11.00] questions = [-1.33, 14.67] pp
- **One-sided sign-flip permutation p**: 0.25000
- **Interpretation**: CI spans 0, no clear difference (n=3 seeds, pilot)

### C15 vs C16 Forgetting (learned - final) - PAIRED
- **n pairs**: 3
- **Mean difference**: 1.67 questions = 2.22 pp
- **95% CI**: [0.00, 5.00] questions = [0.00, 6.67] pp
- **One-sided sign-flip permutation p**: 0.50000
- **Interpretation**: Forgetting difference between base and penalty (n=3 seeds, pilot)

