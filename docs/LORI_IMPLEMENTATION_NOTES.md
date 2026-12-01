# LoRI Implementation Notes

**Purpose:** Factual description of the `LoRISEALLoop` implementation in `src/self_edit_loop.py` (lines 385+). This is a read-only audit—no behavior changes.

**Reference:** Zhang, You, Panda & Goldstein (2025). "LoRI: Reduced-Interference Parameter-Efficient Fine-Tuning." arXiv:2504.07448 | https://github.com/juzhengz/LoRI

---

## What LoRISEALLoop Does

### 1. Parameter Training Regime

**A matrices (LoRA down-projection):**
- Frozen immediately after initialization in `_freeze_A_matrices()`
- `param.requires_grad_(False)` is called on all parameters with "lora_A" in their name
- Treated as fixed random projection bases
- Never updated during training

**B matrices (LoRA up-projection):**
- Trainable (`requires_grad=True`)
- Updated by optimizer (AdamW with lr=2e-4, weight_decay=0.01)
- Subject to sparse gradient masking (see below)

**Base model weights:**
- Not modified (standard LoRA behavior inherited from parent class)

### 2. Gradient Masking Mechanism

Implemented in `_sft_step()` method during supervised fine-tuning on synthetic passages.

**When masks are built:**
- Masks are computed **once per fact** (per self-edit step), after the **first epoch** of SFT
- Built in `_build_b_masks()` using gradients from the first backward pass

**How masks are built:**
1. For each B matrix parameter with gradients:
   - Compute gradient magnitude: `grad_mag = param.grad.abs()`
   - Flatten the gradient tensor
   - Compute sparsity quantile: `threshold = torch.quantile(grad_mag.flatten(), sparsity)`
   - Create binary mask: `mask = (grad_mag >= threshold).float()`
2. Store masks in dict keyed by parameter name

**What `lori_sparsity` controls:**
- Default: `lori_sparsity = 0.8` (from config)
- **This is a quantile threshold, NOT the fraction of gradients kept**
- With `sparsity=0.8`: threshold = 80th percentile of |grad|
- Mask retains entries where `|grad| >= Q_0.80(|grad|)`
- **Result: top 20% of gradient magnitudes are kept, 80% are zeroed**
- Higher sparsity → more aggressive pruning → fewer parameters updated

**When masks are applied:**
- After every backward pass (epochs 0 through n_epochs-1)
- In `_apply_b_masks()`: `param.grad.mul_(mask)`
- Zero out gradients for B entries below threshold
- Gradients are then clipped (norm=1.0) and optimizer steps

**Mask scope:**
- Masks are **per-parameter** (each lora_B matrix gets its own mask)
- Masks are **rebuilt for each fact** (not shared across self-edit steps)
- Masks are **static within a fact's SFT** (computed once, applied to all epochs)

### 3. Training Loop Per Fact

```
For each fact f_t (self-edit step t):
  1. Generate synthetic passage using model's current state
  2. Enter _sft_step(synthetic_text, fact_id, step_num):
     - Create optimizer (only B matrices + any trainable base params)
     - Tokenize synthetic passage
     - For epoch in [0, n_epochs):
         a. Zero gradients
         b. Forward pass: compute loss
         c. Backward pass: compute gradients
         d. If epoch == 0: build B masks from |grad_B|
         e. Apply masks: zero out low-magnitude B gradients
         f. Clip gradients (norm 1.0)
         g. Optimizer step (updates only unmasked B entries)
  3. Log loss and sparsity
  4. Continue to next fact
```

### 4. Hyperparameters

From configs (e.g., `configs/v2/config_c5_lori_selfgen.json`):
- `lori_sparsity`: 0.8 (keep top 20% of gradients)
- `sft_epochs`: 10 (Protocol 2)
- `lr`: 1e-3 (Protocol 2)
- `lora_r`: 16
- `lora_alpha`: 32

---

## Open Questions for Author Review

### 1. Mask Persistence Across Facts
**Current behavior:** Masks are rebuilt for every fact using that fact's first-epoch gradients.

**Question:** Does the LoRI paper build masks once globally, or per-task? If per-task, is "task" = "fact" in SEAL's setting, or should masks persist across multiple facts?

**Potential issue:** Each fact gets a fresh mask based on its own gradient distribution. This may differ from the paper's intent if they build masks based on a broader training signal.

### 2. Mask Timing Within Epochs
**Current behavior:** Mask is built after epoch 0's backward pass and applied to epochs 0, 1, ..., n_epochs-1.

**Question:** Should the mask be applied to epoch 0's gradients (the ones used to build it), or only to subsequent epochs?

**Current code:** Applies mask to epoch 0 after computing it, which may not match the paper's description.

### 3. Sparsity Interpretation
**Current behavior:** `sparsity=0.8` means threshold at 80th percentile → keep top 20% of gradients.

**Question:** Does the LoRI paper define sparsity as "fraction kept" or "fraction pruned"? The current code interprets it as "fraction pruned."

**Naming clarity:** Variable name `sparsity` might be misleading if it represents the prune fraction rather than the keep fraction.

### 4. Gradient vs. Parameter Sparsity
**Current behavior:** Masks zero **gradients** but do not enforce sparsity on the **parameter values** themselves.

**Question:** Does the LoRI paper prune weights (set them to 0) or only prune gradient updates? After many steps, B matrices may still be dense even if most gradient entries are masked at each step.

**Consequence:** LoRI in this implementation means "sparse gradient updates" not "sparse weight matrices."

### 5. A Matrix Freezing Justification
**Current behavior:** A matrices are frozen after random initialization.

**Question:** Does the LoRI paper provide theoretical or empirical justification for treating A as a fixed random basis? Or should A be pre-trained?

**Comparison to LoRA:** Standard LoRA trains both A and B. Freezing A is a significant departure that may affect capacity.

### 6. Interaction with Orthogonality Penalty
**Note:** LoRI configs (C5, C6) do NOT use O-LoRA's orthogonality penalty. They are separate mechanisms.

**Question:** Would combining LoRI's sparse gradients with O-LoRA's orthogonality constraint provide additional benefits? Or are they redundant/conflicting?

### 7. Mask Granularity
**Current behavior:** Masks are per-parameter (one mask per lora_B weight matrix).

**Question:** Should masks be:
- Per-parameter (current)
- Per-layer (share mask across all B matrices in a layer)
- Global (single mask for all B matrices)

**Impact:** More granular masks allow different layers to specialize differently.

### 8. Optimizer State Interaction
**Current behavior:** AdamW maintains momentum/variance for all B parameters, even masked ones.

**Question:** Should optimizer states be zeroed for masked parameters? Currently, optimizer momentum accumulates for all parameters, but only unmasked ones receive updates.

**Potential issue:** Momentum for masked parameters may become stale or large, affecting behavior if those entries become unmasked in a future fact.

---

## Summary

**What is verified:**
- A matrices are frozen (checked: `requires_grad=False` is set)
- B matrices are trainable
- Masks zero gradients for bottom 80% of |grad_B| entries
- Masks are rebuilt per fact, computed after first epoch
- Sparsity threshold is a quantile of gradient magnitudes

**What needs author verification:**
- Mask scope (per-fact vs. global vs. per-task-group)
- Mask timing (apply to epoch 0 or start at epoch 1?)
- Sparsity semantics (keep 20% or prune 20%?)
- Gradient sparsity vs. weight sparsity
- A matrix freezing rationale
- Optimizer state handling for masked parameters

**Code location:** `src/self_edit_loop.py`, class `LoRISEALLoop` (lines 385+)

**No behavior changes made:** This document is read-only analysis.
