# Task 1: Replay Baseline - Status

## ✅ COMPLETE - Awaiting Your Review

**Commits pushed:**
- `f9461fd` - Fix Task 1 replay baseline (5 critical flaws fixed)
- `6b0e704` - Add Task 1 documentation

**What was fixed:**
1. ❌→✅ No truncation: Train on separate sequences, not concatenated
2. ❌→✅ Mask padding: Set labels[pad_token_id] = -100
3. ❌→✅ Track qa_correct: Call evaluate with return_details=True
4. ❌→✅ Match C2 optimizer: weight_decay=0.01, grad_clip=1.0
5. ❌→✅ Log loss: Track and return avg_loss

**Testing:**
- ✅ 6 integration tests pass
- ✅ 3 mutation tests confirm bugs are detected
- ✅ All tests verified on CPU with tiny Qwen2

**Documentation:**
- 📄 `docs/status/TASK1_REPLAY_FIXES.md` - Full technical details

**Protocol 4 support added to:**
- compile_results.py (15 facts, 75 questions)
- tools/bootstrap_ci.py
- tools/archive_runs.py

---

## Next: Awaiting Your Review

**Please review commit f9461fd** before I:
- Accept Task 1 as complete
- Proceed with Tasks 2-4 (full self-edit, Qwen2.5-3B, leave-one-out)
- Launch any GPU runs

**Review checklist:**
- [ ] Code changes look correct
- [ ] Tests are adequate
- [ ] Ready for GPU smoke test, or needs more work?

---

## Once Approved

**GPU smoke test** (optional):
```powershell
python scripts/run_config.py configs/v4/config_c9_replay_vanilla.json --seed 42 --max_facts 3
```
Then check:
- Loss > 0 and decreasing
- run_log.json has qa_correct field
- `python compile_results.py --protocol 4` reads it

**Production runs:**
- C9 replay × 3 seeds (42, 123, 7)
- ~3 GPU hours total
- Budget: Item 4 in 6-day plan

---

## Tasks 2-4 (Not Started)

Ready to implement after Task 1 approval:

**Task 2: Full self-edit mode**
- Gradient norm + cosine similarity for self-gen
- For C3b/C4b-style configs
- Needs tests & mutation checks

**Task 3: Qwen2.5-3B support**
- Load larger model for 6 C3b/C3b0 runs
- ~8-10 GPU hours budget

**Task 4: Leave-one-out analysis**
- tools/leave_one_out.py for mechanism ablation
- Retrain with one fact removed, measure impact

---

**Current location:** c:\Users\Admin\Desktop\seal (dev folder)  
**GPU runs in:** seal_run folder (untouched by these changes)  
**Branch:** main  
**Latest commit:** 6b0e704
