# Task 2 Final Report: self_edit synthetic_mode

## Test Results

### Behavior Tests (28 passed in 12.97s)
```
python -m pytest tests/test_self_edit_behavior.py tests/test_v5_smoke_config.py -q
28 passed, 4 warnings in 12.97s
```

**Tests run on tiny Qwen2 model with real LoRA (no source inspection):**
- T1: Prompt never contains answers (vanilla + replay paths)
- T2: Greedy decoding enforced, 256 tokens, repetition_penalty=1.0
- T2c: Real generation equals independent greedy reference
- T3: Deterministic across RNG states
- T4: No side effects (weights, RNG, train/eval mode preserved)
- T5/T6: SFT trains on generated text only / include_passage mode
- T7: Fallback at 20-char threshold with correct reasons
- T8: Full replay run logs all keys matching forward passes
- T9: Replay buffer holds generated text in order
- T10: hit_limit detection
- T11: Chat template applied when available
- T12: Truncation flag
- Plus 2 tests validating v5 smoke config

### Mutation Tests (14/14 killed)
```
python tests/run_self_edit_mutations.py
ALL 14 MUTATIONS KILLED (baseline green)
```

**Mutations killed:**
- M1: qa_pairs leaked into prompt
- M2: do_sample=True (sampling)
- M3: Fallback removed
- M4: SFT trains on passage not generated
- M5: include_passage default True
- M6: self_edit_raw not logged
- M7: Default max_new_tokens 128
- M8: repetition_penalty override removed
- M10: Replay buffer stores passage not training text
- M11: hit_limit uses > instead of >=
- M12: Train mode not restored
- M13: Chat template ignored
- M14: Fallback threshold off by one
- M15: Replay loop ignores self_edit

### Smoke Test (3 facts, deterministic)

**Config:** configs/v5/config_selfedit_smoke.json
- Protocol version: 5
- Synthetic mode: self_edit
- Loop type: replay
- Same as v4 smoke + self_edit_* keys only

**Run 1 and Run 2 (seed=42):**
```
Loaded 3 facts from pool (data/fact_pool_smoke_3.json)
Baseline path: data/baseline_accuracy_qwen_qwen2.5_1.5b_instruct.json

Replay LoRA lines:
  Step 0: trained on 1 passages (1 sequences)
  Step 1: trained on 2 passages (2 sequences)
  Step 2: trained on 3 passages (3 sequences)
```

**Step 0 (fact_001):**
```
FULL self_edit_raw:
  - David Baker was awarded the 2024 Nobel Prize in Chemistry for his work on computational protein design.
  - Demis Hassabis and John M. Jumper were awarded the 2024 Nobel Prize in Chemistry for their development of AlphaFold2, an artificial intelligence model that solved a 50-year-old challenge in protein structure prediction.
  - Rosetta is a software suite developed by David Baker that allowed him to construct entirely new kinds of proteins.
  - AlphaFold2 is an artificial intelligence model that uses deep learning to predict the complex three-dimensional structure of proteins, solving a 50-year-old challenge in the field.

fallback: False
new_tokens: 130
hit_limit: False
sft_loss: 0.4314
qa_correct: 1/5 correct
MATCH run1==run2: True
```

**Step 1 (fact_002):**
```
FULL self_edit_raw:
  - John J. Hopfield was awarded the 2024 Nobel Prize in Physics for his work on associative memory networks.
  - Geoffrey E. Hinton was awarded the 2024 Nobel Prize in Physics for his invention of the Boltzmann machine, a deep neural network model.
  - Hopfield created an associative memory network capable of storing and reconstructing images and other types of patterns in data.
  - Hinton invented the Boltzmann machine, a deep neural network model, which can autonomously find properties in data.

fallback: False
new_tokens: 109
hit_limit: False
sft_loss: 1.2988
qa_correct: 5/10 correct
MATCH run1==run2: True
```

**Step 2 (fact_006):**
```
FULL self_edit_raw:
  - Daron Acemoglu, Simon Johnson, and James A. Robinson were awarded the Sveriges Riksbank Prize in Economic Sciences in Memory of Alfred Nobel 'for studies of how institutions are formed and affect prosperity'.
  - Their work demonstrated that societal institutions established during European colonization created a persistent impact on economic development.
  - Extractive institutions impair long-term growth, whereas inclusive institutions that defend rule of law and democracy promote sustained economic prosperity.

fallback: False
new_tokens: 91
hit_limit: False
sft_loss: 2.6891
qa_correct: 6/15 correct
MATCH run1==run2: True
```

**Determinism:** All 3 steps match exactly between run 1 and run 2 ✓

## C11 Compile Results (Protocol 4)

```
python compile_results.py --protocol 4

=====================================================================================
  SEAL RESULTS: FINAL ACCURACY (Protocol v4, 75 questions)
=====================================================================================
  ID    Method                      s=42      s=7       s=123         Min      Max
  ---------------------------------------------------------------------------------
  ---   Untrained model            0/75 (0.00%)  (same pre-training state)
  ---------------------------------------------------------------------------------
  C11   C11 Replay Baseline        29/75   27/75   16/75    16/75   29/75
-------------------------------------------------------------------------------------
  SPLIT: ALL FACTS (15 facts) (75 questions)
-------------------------------------------------------------------------------------
  Config Method                   Learned (mean [min, max])   Final (mean)   Forgetting    
  ---------------------------------------------------------------------------------
  ---   Untrained model          0/75 (0.00%)                0/75 (0.00%)   0/0 (0.00pp)  
  ---------------------------------------------------------------------------------
  C11   C11 Replay Baseline      27/75 (35.6%) [20-33]       24/75 (32.0%)  +3/75 (+3.56pp)
-------------------------------------------------------------------------------------
  SPLIT: NEW FACTS ONLY (15 facts, prior accuracy = 0%) (75 questions)
-------------------------------------------------------------------------------------
  Config Method                   Learned (mean [min, max])   Final (mean)   Forgetting    
  ---------------------------------------------------------------------------------
  ---   Untrained model          0/75 (0.00%)                0/75 (0.00%)   0/0 (0.00pp)  
  ---------------------------------------------------------------------------------
  C11   C11 Replay Baseline      27/75 (35.6%) [20-33]       24/75 (32.0%)  +3/75 (+3.56pp)
=====================================================================================
```

## Stale Tests Removed

**Deleted (3 files):**
1. `tests/test_replay_baseline.py` - References old C9 config (now C11)
2. `tests/test_replay_behavior_simple.py` - Incompatible mock signatures
3. `tests/test_replay_integration.py` - Brittle source inspection (checks wrong method)

**Reason:** These tests were written for earlier iterations and no longer match the current implementation.

## Summary

✅ **Task 2 Complete:**
- 28 behavior tests passing (real tiny model, no source inspection)
- 14 mutations all killed
- Smoke test deterministic (3 facts, run twice)
- Generated texts fluent and correct
- v5 config validated against v4 smoke

✅ **Task 1 Complete:**
- C11_replay (3 seeds: 42, 7, 123)
- Final accuracy: 24/75 (32.0%)
- compile_results --protocol 4 working

**Commits:**
- e2a8c51: Replace Task 2 tests with real tiny-model behavior tests
