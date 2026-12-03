# Mutation Testing Report - T5 Per-Task O-LoRA

## Overview
Real mutation testing performed by editing src/ files directly, running pytest, and reverting with git checkout.
Each mutation simulates a specific implementation bug. All 5 mutations caused appropriate test failures.

## Mutation Results

### Mutation (i): Skip frozen adapters in forward pass
**File**: `src/custom_lora.py`  
**Change**: Comment out loop that applies frozen adapters in forward()  
**Result**: **2 test failures**
- `test_forward_with_frozen_adapters_differs_from_base` - forward pass should use frozen adapters
- `test_mutation_4_weights_not_checked` - explicit mutation detector

**Command**:
```bash
python -m pytest tests/test_pertask_olora.py tests/test_pertask_equivalence.py tests/test_pertask_mutations.py -v --tb=no 2>&1 | Select-String "FAILED"
git checkout src/custom_lora.py
```

---

### Mutation (ii): Don't freeze adapters (leave adapter 1 requires_grad=True)
**File**: `src/custom_lora.py`  
**Change**: Comment out `adapter.frozen = True` and `adapter.A/B.requires_grad = False`  
**Result**: **4 test failures**
- `test_adapter_weights_unchanged_after_training_next` - frozen adapter should not change
- `test_exactly_one_adapter_trainable` - only current adapter trainable
- `test_penalty_gradient_only_to_current_adapter` - penalty gradient routing
- `test_trainable_param_count_one_adapter` - param count validation

**Command**:
```bash
python -m pytest tests/test_pertask_olora.py tests/test_pertask_equivalence.py tests/test_pertask_mutations.py -v --tb=no 2>&1 | Select-String "FAILED"
git checkout src/custom_lora.py
```

---

### Mutation (iii): Use copies of same adapter (not different adapters)
**File**: `src/orthogonality_pertask.py`  
**Change**: Replace `A_prev = adapter_dict[prev_id]` with `A_prev = A_current.clone()`  
**Result**: **4 test failures**
- `test_penalty_value_hand_computed` - penalty value incorrect
- `test_penalty_orthogonal_vs_identical` - identical vs orthogonal adapters
- `test_penalty_sums_over_multiple_previous` - sum over multiple frozen adapters
- `test_mutation_3_penalty_uses_copies` - explicit mutation detector

**Command**:
```bash
python -m pytest tests/test_pertask_olora.py tests/test_pertask_equivalence.py tests/test_pertask_mutations.py -v --tb=no 2>&1 | Select-String "FAILED"
git checkout src/orthogonality_pertask.py
```

---

### Mutation (iv): Adapters in bf16 (not fp32)
**File**: `src/custom_lora.py`  
**Change**: Replace `dtype=torch.float32` with `dtype=torch.bfloat16` in add_adapter()  
**Result**: **4 test failures**
- `test_penalty_value_hand_computed` - numerical precision loss affects penalty
- `test_penalty_orthogonal_vs_identical` - precision affects orthogonality test
- `test_penalty_sums_over_multiple_previous` - precision affects sum
- `test_mutation_3_penalty_uses_copies` - numerical tolerance exceeded

**Command**:
```bash
python -m pytest tests/test_pertask_olora.py tests/test_pertask_equivalence.py tests/test_pertask_mutations.py -v --tb=no 2>&1 | Select-String "FAILED"
git checkout src/custom_lora.py
```

**Note**: This mutation simulates the original broken C3b training (13× higher loss). The bf16 dtype with AdamW lr=1e-3 causes lossy gradient updates.

---

### Mutation (v): Penalty IDs off by one
**File**: `src/orthogonality_pertask.py`  
**Change**: Replace `range(1, current_adapter_id)` with `range(0, current_adapter_id - 1)`  
**Result**: **7 test failures**
- `test_penalty_gradient_only_to_current_adapter` - gradient routing broken
- `test_penalty_nonzero_for_second_adapter` - adapter_id=0 doesn't exist
- `test_penalty_value_hand_computed` - wrong adapter IDs in sum
- `test_penalty_orthogonal_vs_identical` - wrong IDs compared
- `test_penalty_sums_over_multiple_previous` - sum range incorrect
- `test_adapter_id_validation` - adapter_id=0 lookup fails (AttributeError)
- `test_mutation_3_penalty_uses_copies` - detector affected by ID shift

**Command**:
```bash
python -m pytest tests/test_pertask_olora.py tests/test_pertask_equivalence.py tests/test_pertask_mutations.py -v --tb=no 2>&1 | Select-String "FAILED"
git checkout src/orthogonality_pertask.py
```

---

## Summary

| Mutation | File | Test Failures | Key Detection |
|----------|------|---------------|---------------|
| (i) Skip frozen adapters | custom_lora.py | 2 | Forward pass validation |
| (ii) Don't freeze adapters | custom_lora.py | 4 | Trainable param count, weight change |
| (iii) Use copies | orthogonality_pertask.py | 4 | Penalty value validation |
| (iv) bf16 adapters | custom_lora.py | 4 | Numerical precision checks |
| (v) IDs off by one | orthogonality_pertask.py | 7 | Adapter ID validation, AttributeError |

**Total**: 5 mutations tested, 21 test failures across mutations (some tests detect multiple mutations)

All mutations reverted successfully with `git checkout`. Test suite passes with 19 passed, 1 skipped.

## Verification
Run without mutations to confirm clean state:
```bash
python -m pytest tests/test_pertask_olora.py tests/test_pertask_equivalence.py tests/test_pertask_mutations.py -v --tb=no
# Result: 19 passed, 1 skipped in 4.87s
```

## Conclusion
Mutation testing demonstrates comprehensive test coverage:
- Forward pass correctness (frozen adapters active)
- Gradient routing (only current adapter trainable)
- Penalty computation (different adapters, correct IDs)
- Numerical stability (fp32 required)
- Explicit mutation detectors (4 dedicated tests)

Each critical implementation detail has at least one test that fails when that detail is broken.
