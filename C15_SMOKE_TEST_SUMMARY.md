# C15 Smoke Test Summary

## Implementation Complete (Commit 5f018ae, Tag: protocol5-v2)

### What Was Implemented

**New Config Key: `self_edit_generator`**
- Values: `"current"` (default) | `"base"`
- **"current"**: Uses all adapters during generation (existing behavior)
- **"base"**: Excludes ALL adapters during generation (uses base model only)

**Implementation Details:**
- Modified `src/self_edit_loop.py::_self_edit_generate()`
- For PerTaskOLoRA: Uses `set_excluded_adapters()` mechanism
- For Replay LoRA: Uses `peft_model.disable_adapter_layers()`
- Exclusion state is properly restored after generation

**Tests (5 tests, all pass):**
1. `test_base_mode_excludes_all_adapters`: Verifies base mode excludes adapters
2. `test_current_mode_matches_old_behavior`: Verifies current mode unchanged
3. `test_exclusion_state_restored`: Verifies state restoration after generation
4. `test_mutation_generator_ignores_key`: Documents mutation test
5. `test_mutation_restore_removed`: Documents restore mutation test

**New Configs:**
- **C15**: Per-task O-LoRA (λ=0.1) + self-edit with base generator
- **C16**: Per-task O-LoRA (λ=0) + self-edit with base generator (ablation)
- **C17**: Replay LoRA + self-edit with base generator

**Config Registry Updated:**
- `scripts/config_registry.py`: Added C15/C16/C17 to CONFIGS_V5
- `compile_results.py`: Will automatically detect new configs

---

## C15 Smoke Test Results (3 facts, seed 42)

**Run ID:** `C15_pertask_selfedit_base_smoke_seed42_20261209_170313`

### Critical Verification: Step 0 Text Comparison

**C13 step 0 (current mode, no adapters yet):**
```
- David Baker was awarded the 2024 Nobel Prize in Chemistry for his work on computational protein design.
- Demis Hassabis and John M. Jumper were awarded the 2024 Nobel Prize in Chemistry for their development of AlphaFold2, an artificial intelligence model that solved a 50-year-old challenge in protein structure prediction.
- Rosetta is a software suite developed by David Baker that allowed him to construct entirely new kinds of proteins.
- AlphaFold2 is an artificial intelligence model that uses deep learning to predict the complex three-dimensional structure of proteins, solving a 50-year-old challenge in the field.
```

**C15 step 0 (base mode, no adapters yet):**
```
- David Baker was awarded the 2024 Nobel Prize in Chemistry for his work on computational protein design.
- Demis Hassabis and John M. Jumper were awarded the 2024 Nobel Prize in Chemistry for their development of AlphaFold2, an artificial intelligence model that solved a 50-year-old challenge in protein structure prediction.
- Rosetta is a software suite developed by David Baker that allowed him to construct entirely new kinds of proteins.
- AlphaFold2 is an artificial intelligence model that uses deep learning to predict the complex three-dimensional structure of proteins, solving a 50-year-old challenge in the field.
```

**✅ IDENTICAL** - As expected, since no adapters exist at step 0.

---

## Next Steps (Per User Instructions)

### DO NOT RUN YET:
- C13/C14 seeds 7, 123 (would show same generator collapse)
- C12 all seeds (depends on same generator)

### READY TO RUN:
1. **C15 seeds 42, 7, 123** from frozen clone at protocol5-v2 (~2.5 hours total)
   - Check step 9-14 texts in seed 42 before queuing other seeds
   - Verify no generator collapse (texts should stay meaningful)

2. **Optional: C13 seeds 7, 123** (~100 min) to measure collapse consistency
   - Only if you want n=3 evidence on the collapse itself

### GPU Queue Suggestion:
- Keep GPU busy with Protocol 3 passage-mode seeds (C3b, C3b0, C4b, C7b)
- Run from frozen `seal_run` clone at `protocol3-v1`
- Those are still the paper's base results

---

## Summary

**C15 implementation is complete and tested:**
- ✅ self_edit_generator key working
- ✅ Base mode excludes all adapters
- ✅ Current mode unchanged
- ✅ State properly restored
- ✅ Step 0 matches C13 exactly
- ✅ Tagged as protocol5-v2
- ✅ 5 tests pass

**Purpose:** Test whether orthogonality penalty helps when training text quality is preserved (generator uses base model, not stacked adapters).
