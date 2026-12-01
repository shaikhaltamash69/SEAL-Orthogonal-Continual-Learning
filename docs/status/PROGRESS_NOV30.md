---
**Agent-generated status note. Contains unverified claims. Source of truth: results/*/run_log.json and compile_results.py output.**
---
# Protocol 2 Progress - November 30, 2026

## Status: 5/8 Experiments Complete (62.5%)

### ✅ Completed Today (Nov 30):
1. **C4_olora_selfgen seed 7** - Final accuracy: 0.0933
2. **C4_olora_selfgen seed 123** - Final accuracy: 0.1467
3. **C5_lori_selfgen seed 42** - Final accuracy: 0.2000
4. **C5_lori_selfgen seed 123** - Final accuracy: 0.2000
5. **C5_lori_selfgen seed 7** - Final accuracy: 0.1333

### ⏳ Remaining (3 experiments):
- C6_lori_planned seed 42
- C6_lori_planned seed 7
- C6_lori_planned seed 123

---

## Configuration Used:
- **Hyperparameters**: epochs=10, lr=1e-3, synthetic_mode=passage
- **Evaluation**: eval_match="strict" (exact match after normalization)
- **Dataset**: 15 novel facts (75 questions total)
- **GPU**: NVIDIA RTX 4500 Ada Generation

---

## Lessons Learned:
- Running 4 experiments in parallel caused system overload and freezing
- Running 2-3 experiments at a time works reliably
- Each experiment takes ~40-50 minutes to complete
- Previous stuck experiments from Nov 25 were Protocol 1 runs (wrong hyperparameters)

---

## Next Steps (Tomorrow):
1. Run final 3 experiments (C6 seeds 42, 7, 123)
2. Run `python compile_results.py --protocol 2` to verify all 27 runs
3. Generate final results report
4. Fix compile_results.py bugs (question count /75, correct baseline file)

---

## Commands for Tomorrow:

```powershell
# Run final 3 experiments (open 3 terminals)
python scripts/run_config.py --config configs/v2/config_c6_lori_planned.json --seed 42
python scripts/run_config.py --config configs/v2/config_c6_lori_planned.json --seed 7
python scripts/run_config.py --config configs/v2/config_c6_lori_planned.json --seed 123

# After completion, verify all 27 runs
python compile_results.py --protocol 2
```

---

**Time estimate**: ~1-1.5 hours for final 3 experiments
