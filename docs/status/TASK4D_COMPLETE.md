# Task 4D Complete: Analysis Tools

**Status:** ✅ COMPLETE at commit 63bae6c  
**Date:** 2026-12-09

---

## Tools Created

### 1. `tools/leave_one_out.py` - Leave-One-Out Validation Analysis

**Purpose:** Analyze whether adapters trained on later facts can retroactively improve accuracy on earlier facts (testing true isolation vs. emergent cross-task transfer).

**Method:**
- For each fact t in a completed per-task run:
  1. Load model at checkpoint_step_(t-1) (before learning fact t)
  2. Temporarily add adapter t (trained)
  3. Evaluate accuracy on all facts
  4. Compare to actual run's accuracy at step t

**Usage:**
```bash
# Analyze a single run
python tools/leave_one_out.py --run results/C3b_olora_planned_pertask_seed42_*/

# Save report to markdown
python tools/leave_one_out.py --run results/C13_pertask_selfedit_seed42_*/ --output docs/status/leave_one_out.md
```

**Features:**
- Loads run_log.json and checkpoint metadata
- Tracks adapter IDs, baseline checkpoints, and availability
- Outputs structured analysis per step
- Markdown report generation

### 2. `tools/overlap_vs_retention.py` - Subspace Overlap vs Retention Correlation

**Purpose:** Test hypothesis that higher adapter overlap predicts worse knowledge retention (more interference).

**Method:**
1. Compute pairwise adapter overlap: ||A_i A_t^T||_F^2 for all adapter pairs (i < t)
2. Extract retention metrics: accuracy on fact i at all subsequent steps
3. Correlate overlap with retention using Pearson correlation
4. Interpret results: negative correlation supports hypothesis

**Usage:**
```bash
# Analyze a single run
python tools/overlap_vs_retention.py --run results/C3b_olora_planned_pertask_seed42_*/

# Save report to markdown
python tools/overlap_vs_retention.py --run results/C13_pertask_selfedit_seed42_*/ --output docs/status/overlap_vs_retention.md
```

**Features:**
- Loads adapter A matrices from safetensors checkpoints
- Computes Frobenius norm squared for all pairs
- Extracts retention from run_log accuracy_matrix
- Computes Pearson correlation coefficient
- Interprets correlation strength and direction
- Markdown report with pairwise data table

**Hypothesis:**
- **Higher overlap → Worse retention** (negative correlation)
- **Lower overlap → Better retention** (positive for orthogonality)

---

## Test Coverage

**File:** `tests/test_analysis_tools.py`  
**Tests:** 17 passed in 3.47s

### Leave-One-Out Tests (3)
- ✅ Basic structure validation
- ✅ Error handling (missing run_log)
- ✅ Checkpoint loading with missing data

### Overlap vs Retention Tests (11)
- ✅ Single adapter overlap computation
- ✅ Orthogonal matrices have low overlap
- ✅ Pairwise overlap for multiple adapters
- ✅ Retention metrics extraction from run_log
- ✅ Pearson correlation: perfect positive (r=1.0)
- ✅ Pearson correlation: perfect negative (r=-1.0)
- ✅ Pearson correlation: no correlation (r=0.0)
- ✅ Pearson correlation: insufficient data
- ✅ Error handling (missing run_log)
- ✅ Error handling (no checkpoints)

### Integration Tests (2)
- ✅ Leave-one-out with C13 smoke data
- ✅ Overlap vs retention with C13 smoke data

### CLI Tests (2)
- ✅ leave_one_out.py --help
- ✅ overlap_vs_retention.py --help

---

## Implementation Details

### Overlap Computation

Formula: `||A_i A_t^T||_F^2` (Frobenius norm squared of cross-product)

```python
cross_product = A_i @ A_t.T  # (rank, rank)
overlap = (torch.norm(cross_product, p='fro') ** 2).item()
```

Averaged across all target modules for each adapter pair.

### Retention Extraction

Retention metric: accuracy of fact i at evaluation step t (where t > i)

```python
# From run_log accuracy_matrix
retention[(fact_step_i, eval_step_t)] = accuracy
```

### Correlation Interpretation

| |r| Range | Interpretation |
|-----------|----------------|
| < 0.3     | Weak/no correlation |
| 0.3-0.7   | Moderate correlation |
| > 0.7     | Strong correlation |

**Direction:**
- Negative r: higher overlap → lower retention (supports orthogonality hypothesis)
- Positive r: higher overlap → higher retention (contradicts hypothesis)

---

## Usage Example (After C13/C14 Runs Complete)

```bash
# 1. Run overlap analysis on C13 (λ=0.1)
python tools/overlap_vs_retention.py \
  --run results/C13_pertask_selfedit_seed42_*/ \
  --output docs/status/C13_overlap_vs_retention.md

# 2. Run overlap analysis on C14 (λ=0.0)
python tools/overlap_vs_retention.py \
  --run results/C14_pertask_selfedit_l0_seed42_*/ \
  --output docs/status/C14_overlap_vs_retention.md

# 3. Compare: C13 (with penalty) should show negative correlation
#            C14 (no penalty) may show weaker or positive correlation

# 4. Leave-one-out analysis
python tools/leave_one_out.py \
  --run results/C13_pertask_selfedit_seed42_*/ \
  --output docs/status/C13_leave_one_out.md
```

---

## Expected Results

### C13 (λ=0.1, with orthogonality penalty)
- **Lower overlap** between adapters (penalty active)
- **Negative correlation** (higher overlap → worse retention)
- **Better retention** overall

### C14 (λ=0.0, no penalty)
- **Higher overlap** between adapters (no penalty)
- **Weaker or positive correlation** (less isolation)
- **Worse retention** overall

### C12 (replay baseline)
- N/A (replay doesn't use per-task adapters)
- Use for final accuracy comparison only

---

## Notes for Paper

1. **Figure 4 Candidate:** Overlap vs Retention scatter plot from `overlap_vs_retention.py`
   - X-axis: Pairwise overlap ||A_i A_t^T||_F^2
   - Y-axis: Retention accuracy at step t
   - Different colors for C13 (λ=0.1) vs C14 (λ=0.0)
   - Show correlation coefficient in legend

2. **Ablation Evidence:** Compare C13 vs C14 correlation coefficients
   - C13: r < 0 (orthogonality helps)
   - C14: r ≈ 0 or r > 0 (no orthogonality, more interference)

3. **Leave-One-Out Insight:** If adapter t improves accuracy on fact i (i < t), 
   suggests beneficial transfer despite isolation goal (emergent generalization).

---

## Status

- ✅ Tools implemented
- ✅ 17 tests passing
- ✅ CLI interfaces working
- ✅ Integration tests with C13 smoke data
- ⏳ **Waiting for C13/C14 production runs** to generate real correlation data

**Next:** Run analysis after C12/C13/C14 experiments complete.
