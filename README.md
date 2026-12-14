# Autonomous LLM Continual Learning: O-LoRA & LoRI under Self-Generated Curricula

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PEFT 0.20](https://img.shields.io/badge/PEFT-0.20-green.svg)](https://huggingface.co/docs/peft/index)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An empirical research framework evaluating **Parameter-Efficient Continual Learning (O-LoRA & LoRI)** inside **Autonomous Self-Editing Language Models (SEAL)** across verified post-2024 factual updates.

---

## 📌 Abstract & Research Focus

While techniques like Subspace-Orthogonal LoRA (O-LoRA) and Reduced Interference LoRA (LoRI) reduce catastrophic forgetting in LLMs, existing literature evaluates them strictly on static, human-planned task sequences. In autonomous agent architectures (e.g. SEAL), models generate their own training data and self-select their edit sequence.

This repository systematically quantifies the **Curriculum Transfer Gap (CTG)**: how memory protection behaves when moving from human-planned to model-directed self-generated curricula.

> [!NOTE]
> The upstream reference repository from the original SEAL paper is included as [`SEAL/`](SEAL/) for comparative baseline reference and historical inspection; it is kept unchanged.

---

## 🔬 Key Results

### Protocol 3: Per-Task O-LoRA (Real Implementation)

**Final Accuracy** (15 facts, 75 questions, 7 seeds):

| Config | Curriculum | Final Accuracy | Learned | Forgetting |
|--------|------------|----------------|---------|------------|
| C3b | Planned | 18.9% (8-20/75) | 43.6% | +24.76pp |
| C4b | Self-Generated | 18.9% (11-20/75) | 43.6% | +24.76pp |
| C7b | Random | 16.6% (8-17/75) | 42.3% | +25.71pp |
| C8b | Dispersed | 17.8% (10-18/75) | 40.4% | +22.67pp |
| C3b0 | Planned (lambda=0) | 10.5% (4-12/75) | 47.2% | +36.76pp |
| Untrained | Baseline | 0.0% | - | - |

**Curriculum Comparisons** (paired bootstrap CI, 10000 resamples):
- **C3b vs C4b (planned vs self-gen)**: 0.00pp, 95% CI [-3.81, +3.81], not significant (n=7 pairs, pilot)
- **C3b vs C7b (planned vs random)**: +2.29pp, 95% CI [-3.05, +6.10], not significant (n=7 pairs, pilot)
- **C3b vs C8b (planned vs dispersed)**: +5.33pp, 95% CI [0.00, +13.33], not significant (n=3 pairs, pilot)

**Penalty Effect** (orthogonality lambda=0.1 vs lambda=0):
- **C3b vs C3b0**: +8.38pp, 95% CI [+2.86, +14.10], one-sided p=0.03125 (n=7 pairs, pilot)
- **Forgetting (C3b - C3b0)**: -3.62pp, 95% CI [-6.86, -0.38], penalty reduces forgetting

**Interpretation**: Paired bootstrap CI for penalty effect excludes 0 (n=7 seeds, pilot). No detectable curriculum transfer gap between planned, self-generated, and random curricula.

---

## 📁 Repository Structure

```
├── configs/               # Experimental configurations
│   ├── config_c2_vanilla.json          # Protocol 1: C2 Vanilla LoRA
│   ├── config_c3_olora_planned.json    # Protocol 1: C3 O-LoRA (Planned)
│   ├── config_c4_olora_selfgen.json    # Protocol 1: C4 O-LoRA (Self-Generated)
│   ├── config_c5_lori_selfgen.json     # Protocol 1: C5 LoRI (Self-Generated)
│   ├── config_c6_lori_planned.json     # Protocol 1: C6 LoRI (Planned)
│   ├── v2/                             # Protocol 2 configurations (C2–C10)
│   └── v3/                             # Protocol 3 configurations (C3b, C3b0, C4b, C7b, C8b)
├── data/                  # Continual learning data & baselines
│   ├── fact_pool.json     # Active 15-fact pool (Protocol 2/3)
│   ├── fact_pool_original_19.json # Original 19-fact pool (Protocol 1)
│   ├── baseline_accuracy.json  # Base model accuracy (Protocol 1)
│   ├── baseline_accuracy_qwen_qwen2.5_1.5b_instruct.json # Protocol 2/3 baseline
│   └── README.md          # Authoring guidelines
├── docs/                  # Project reports, manuscripts, and synopsis documents
├── figures/               # PDF & PNG paper figures (300 DPI)
├── results/               # Experimental run outputs
│   ├── ENVIRONMENT.md     # Auto-generated runtime environment
│   └── archive/           # Archived runs (aborted, legacy, smoke tests)
├── scripts/               # Core execution and orchestration scripts
│   ├── config_registry.py # Central registry mapping config IDs
│   ├── run_config.py      # Main CLI runner for experiments
│   ├── run_multi_seeds.py # Multi-seed orchestration
│   └── run_*_queue.ps1    # PowerShell queue scripts for Protocol 3
├── src/                   # Core library components
│   ├── curriculum.py      # Curriculum engines
│   ├── evaluator.py       # QA evaluator
│   ├── logger.py          # Structured JSON logger
│   ├── orthogonality.py   # O-LoRA projection and penalty
│   └── self_edit_loop.py  # Continual learning loops
├── tests/                 # CPU unit test suite (pytest)
├── tools/                 # Diagnostics and analysis utilities
│   ├── archive_runs.py    # Classify and archive runs
│   ├── bootstrap_ci.py    # Bootstrap confidence intervals
│   ├── measure_overlap.py # Adapter subspace overlap measurement
│   └── ...
├── verify_gpu.py          # GPU & CUDA verifier
├── verify_novelty.py      # Base model zero-shot accuracy verifier
├── compile_results.py     # Results compiler and aggregator
└── requirements.txt       # Dependencies
```

---

## ⚡ Quickstart

### 1. Environment Setup

```bash
git clone https://github.com/shaikhaltamash69/SEAL-Orthogonal-Continual-Learning.git
cd SEAL-Orthogonal-Continual-Learning

# Verify CUDA and GPU capability
python verify_gpu.py

# Install dependencies
pip install -r requirements.txt

# Inspect environment
python tools/print_env.py
```

### 2. Fact Pool Quality & Plasticity Diagnostics

```bash
# Validate fact pool schema
python tools/validate_fact_pool.py

# Check base model novelty (strict 0.0 prior accuracy)
python verify_novelty.py --model Qwen/Qwen2.5-1.5B-Instruct --max-prior-accuracy 0.0

# Sweep plasticity hyperparameters on a single fact
python tools/plasticity_probe.py --fact-id fact_001 --smoke
```

---

## 🔬 Running Continual Learning Experiments

### Protocol 1 (Baseline & Historical Replication)

**19 facts, 2 questions/fact (38 total questions), 3 seeds (42, 7, 123)**

Runs the original 5 configurations (C2–C6) with single-adapter O-LoRA and LoRI approximations.

```bash
# Run a single config
python scripts/run_config.py --config configs/config_c2_vanilla.json --seed 42

# Run all Protocol 1 configurations across 3 seeds
python scripts/run_multi_seeds.py --protocol 1
```

**Expected time per run**: ~1-2 hours on RTX 4500 Ada  
**Total time (all configs, all seeds)**: ~15-30 hours

---

### Protocol 2 (Enhanced Methodology & Control Arms)

**15 facts, 5 questions/fact (75 total questions), 3 seeds (42, 7, 123)**

Activates strict answer matching, candidate shuffling, isolated selection RNG, logprob candidate scoring. Includes seeded random (C7, C9) and topic-dispersed (C8, C10) control arms.

```bash
# Run a single Protocol 2 config
python scripts/run_config.py --config configs/v2/config_c4_olora_selfgen.json --seed 42

# Run all Protocol 2 configs across 3 seeds
python scripts/run_multi_seeds.py --protocol 2

# Or run specific configs
python scripts/run_multi_seeds.py --protocol 2 --configs C7 C8 C9 C10 --seeds 42 7
```

**Expected time per run**: ~1-2 hours on RTX 4500 Ada  
**Total time (all configs, all seeds)**: ~30-60 hours

---

### Protocol 3 (Per-Task O-LoRA - Real Implementation)

**15 facts, 5 questions/fact (75 total questions), 3 seeds (42, 7, 123)**

Real per-task O-LoRA with one frozen adapter per fact (not single-adapter approximation). Each fact gets its own trainable adapter, previous adapters frozen and kept active.

**Configurations**:
- **C3b**: Planned curriculum, lambda=0.1
- **C3b0**: Planned curriculum, lambda=0 (ablation)
- **C4b**: Self-Generated curriculum, lambda=0.1
- **C7b**: Random curriculum, lambda=0.1
- **C8b**: Dispersed curriculum, lambda=0.1

```bash
# Run individual experiments
python scripts/run_config.py --config configs/v3/config_c4b_olora_selfgen_pertask.json --seed 42

# Or use queue scripts (PowerShell, runs 3 seeds sequentially)
.\scripts\run_c4b_queue.ps1  # C4b self-generated
.\scripts\run_c7b_queue.ps1  # C7b random
.\scripts\run_c8b_queue.ps1  # C8b dispersed
```

**Expected time per run**: ~1-2 hours on RTX 4500 Ada  
**Total time (3 configs × 3 seeds)**: ~9-18 hours

**Verification**: Each run prints `Trainable params: 4,358,144 (verified: one adapter)` on first fact.

---

## 📊 Aggregating Results & Computing Metrics

Aggregate completed runs and compute learned accuracy, final accuracy, forgetting, and the Curriculum Transfer Gap:

```bash
# Compile Protocol 1 results
python compile_results.py --protocol 1

# Compile Protocol 2 results
python compile_results.py --protocol 2

# Compile Protocol 3 results
python compile_results.py --protocol 3

# Calculate 95% bootstrap confidence intervals for CTG
python tools/bootstrap_ci.py --protocol 3 --diff C3b C4b
```

**Output includes**:
- Final accuracy per seed with min/max ranges
- Learned accuracy, final accuracy, and forgetting (learned - final)
- Splits: ALL facts, NEW facts (prior acc=0), PRE-KNOWN facts (prior acc>0)
- Curriculum Transfer Gaps with seed-range overlap checks
- Penalty effect (lambda=0.1 vs lambda=0)

---

## 🧪 Unit Tests

Run the CPU-only test suite covering all work packages (runs in < 15s):

```bash
pytest -v
```

**Key test suites**:
- `test_base_model_frozen_in_olora.py`: Verifies base model frozen
- `test_alpha_reconstruction.py`: Verifies correct alpha scaling
- `test_pertask_sft_step_integration.py`: Verifies trainable param calculation
- `test_config_v2_v3_parity.py`: Prevents v2/v3 config drift
- `test_archive_runs_protocol3.py`: Verifies Protocol 3 classification

See [`tests/README.md`](tests/README.md) for details.

---

## ⚠️ Limitations

1. **Sample size**: n=3 seeds (underpowered for p<0.05 detection, pilot scale only)
2. **Model scope**: Single model (Qwen2.5-1.5B-Instruct)
3. **Fact pool**: 15 facts (Protocol 2/3), 19 facts (Protocol 1)
4. **Approximations in Protocol 1-2**: Single-adapter O-LoRA and LoRI (not true per-task)
5. **Curriculum**: Planned order fixed across seeds (variance from training noise only)
6. **Curriculum effect**: Not detectable with n=3 (seed ranges overlap)

**Statistical power**: Bootstrap CI with n=3 seeds can detect differences >~10pp at 95% confidence (underpowered for smaller effects).

---

## 📖 Phase 2 Changes

See [`CHANGES_PHASE2.md`](CHANGES_PHASE2.md) for complete implementation details of Protocol 3 (Per-Task O-LoRA):
- **T1**: Fixed single-adapter training bugs (dtype, alpha, frozen base)
- **T2**: Measured adapter overlap (19.6× reduction with penalty)
- **T3**: Fixed write-up overclaims, stated pilot scale
- **T4**: Added runtime logging (overlap, trainable params assertion)
- **T5**: Ran C4b, C7b, C8b experiments (all seeds)
- **T6**: Analyzed CTG and penalty effect

**Key commits**:
- T1: d32a5b6, d5c4f32
- T2: 3172c00
- T3: 9037384
- T4: 1f2c20f, d758b16
- T5: 2f6635d, 085dec8, be22060, 827398e
- T6: de7a6c0, 933638c

---

## 📜 Citation / Paper

For complete methodology, mathematical formulations, and qualitative reasoning analysis, see [`paper_final.tex`](paper_final.tex).

```bibtex
@article{altamash2026seal_olora,
  title={Evaluating Subspace Orthogonality and Sparse Low-Rank Adaptation under Model-Directed Curricula in Autonomous Self-Editing Language Models},
  author={Shaikh, Altamash},
  journal={Honours Research Thesis},
  year={2026}
}
```

---

## 📄 License

MIT License - See [LICENSE](LICENSE) for details.
