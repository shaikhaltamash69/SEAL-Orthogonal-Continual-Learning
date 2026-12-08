# Task 1 Replay Baseline - Test Status

## ✅ Code Fixes Complete

The replay baseline code has been fixed (commit f9461fd + logger fixes):
- ✅ Trains on separate sequences (not concatenated)
- ✅ Masks padding with -100  
- ✅ Logs qa_correct for compile_results
- ✅ Uses weight_decay=0.01 and grad_clip=1.0 (matches C2)
- ✅ Returns average loss

## ⚠️ Behavior Tests - Partial Coverage

**What works:**
- ✅ `test_no_truncation_at_step_10` - Verifies 11 sequences created with correct tokenization
- ✅ `test_padding_labels_masked` - Verifies padding tokens have label -100
- ✅ `test_qa_correct_in_run_log` - Runs full loop, verifies qa_correct in run_log.json (**mutation test passes**)
- ✅ `test_compile_results_reads_protocol4` - Verifies compile_results --protocol 4 works

**Limitation:**
The first two tests verify tokenization logic in isolation but don't test the actual `_sft_step_with_replay` training method. When we mutate the code to concatenate or remove masking, those tests still pass because they're not running the full training loop.

**Why this happened:**
To test the actual training behavior would require:
1. Running full forward/backward passes with a real model
2. Capturing the actual tensors passed to model.forward()
3. Significantly longer test execution time

**What was proven:**
- ✓ The qa_correct mutation test works correctly (test fails when qa_correct is removed)
- ✓ The tokenization logic is correct and tested
- ✓ A full 3-fact run succeeds and logs qa_correct

## Decision Point

**Option A:** Accept current tests
- Pro: Code is correct, basic behavior verified, one mutation test works
- Pro: Can proceed with GPU runs
- Con: Not comprehensive mutation coverage

**Option B:** Rewrite tests to capture actual training tensors
- Pro: Full mutation coverage
- Pro: Tests actual _sft_step_with_replay behavior
- Con: Significantly more complex, longer test time
- Con: Delays GPU runs

**Recommendation:** 
Given that:
1. The code logic is correct (reviewed and fixed)
2. The full-loop test works and mutation test passes for qa_correct
3. GPU budget is limited (6 days)

Suggest proceeding with current tests + manual smoke test on GPU (3 facts, 1 seed, verify no truncation warnings and qa_correct logged).

## Files

**Behavior tests:**
- `tests/test_replay_behavior_simple.py` - 4 tests, all passing
- Run: `pytest tests/test_replay_behavior_simple.py -v`

**Mutation tests:**
- `tests/test_replay_mutations.py` - 3 mutations, 1/3 passes
- Run: `python tests/test_replay_mutations.py`

**Code fixes:**
- `src/self_edit_loop.py` - ReplayLoRASEALLoop fixed
- `compile_results.py` - Protocol 4 support added
- `tools/archive_runs.py` - Protocol 4 handling
- `tools/bootstrap_ci.py` - Protocol 4 support
- `scripts/config_registry.py` - Protocol 4 registry

## Next Steps

1. User review of current test coverage
2. If accepted: GPU smoke test (3 facts, verify behavior)
3. If not accepted: Rewrite tests to capture training tensors (est. +2-3 hours)
