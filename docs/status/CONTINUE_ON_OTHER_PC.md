---
**Agent-generated status note. Contains unverified claims. Source of truth: results/*/run_log.json and compile_results.py output.**
---
# Continue Training on Other PC

## 🚀 Quick Start

### 1. Clone the repo (if not already)
```bash
git clone https://github.com/shaikhaltamash69/SEAL-Orthogonal-Continual-Learning.git
cd SEAL-Orthogonal-Continual-Learning
```

### 2. Pull latest changes
```bash
git pull origin main
```

### 3. Run the 8 missing experiments

**Option A: Launch all 8 at once (Windows)**
```powershell
.\run_missing_8.ps1
```

**Option B: Run manually (Linux/Mac or Windows)**

Open 8 terminals and run these commands (one per terminal):

```bash
# Terminal 1
python scripts/run_config.py --config configs/v2/config_c4_olora_selfgen.json --seed 7

# Terminal 2
python scripts/run_config.py --config configs/v2/config_c4_olora_selfgen.json --seed 123

# Terminal 3
python scripts/run_config.py --config configs/v2/config_c5_lori_selfgen.json --seed 42

# Terminal 4
python scripts/run_config.py --config configs/v2/config_c5_lori_selfgen.json --seed 7

# Terminal 5
python scripts/run_config.py --config configs/v2/config_c5_lori_selfgen.json --seed 123

# Terminal 6
python scripts/run_config.py --config configs/v2/config_c6_lori_planned.json --seed 42

# Terminal 7
python scripts/run_config.py --config configs/v2/config_c6_lori_planned.json --seed 7

# Terminal 8
python scripts/run_config.py --config configs/v2/config_c6_lori_planned.json --seed 123
```

---

## ⏱️ Expected Time
- **Each experiment**: ~40-50 minutes
- **All 8 experiments**: ~1 hour (if running in parallel)

---

## ✅ What's Already Done (19/27 runs)

✓ **C2** (Vanilla LoRA): seeds 42, 7, 123  
✓ **C3** (O-LoRA planned): seeds 42, 7, 123  
✓ **C4** (O-LoRA selfgen): seed 42 only ❌ **Need seeds 7, 123**  
✓ **C7** (O-LoRA random): seeds 42, 7, 123  
✓ **C8** (O-LoRA dispersed): seeds 42, 7, 123  
✓ **C9** (LoRI random): seeds 42, 7, 123  
✓ **C10** (LoRI dispersed): seeds 42, 7, 123  

❌ **C5** (LoRI selfgen): **Need ALL seeds 42, 7, 123**  
❌ **C6** (LoRI planned): **Need ALL seeds 42, 7, 123**  

---

## 📊 After Training Completes

### Check all runs are valid:
```bash
python compile_results.py --protocol 2
```

You should see **27 total runs** with no missing experiments.

### Generate figures:
```bash
python scripts/generate_figures.py
```

### Statistical tests:
```bash
# O-LoRA curriculum vs self-generated
python scripts/bootstrap_ci.py --diff C3 C4 --protocol 2

# LoRI curriculum vs self-generated  
python scripts/bootstrap_ci.py --diff C6 C5 --protocol 2
```

---

## 🔧 Protocol 2 Settings (Already Configured)

All configs updated with winning hyperparameters:
- **Learning rate**: 1e-3
- **Epochs**: 10
- **Synthetic mode**: passage
- **Eval mode**: strict (exact match)
- **Dataset**: 15 novel facts (75 questions)

---

## 📝 Notes

- Evaluation uses **strict matching** (normalized exact words, not semantic similarity)
- Each experiment creates checkpoints at steps 0, 5, 10
- Results saved in `results/` folder
- All previous Protocol 1 runs are archived (don't delete them)

---

## 🆘 If Something Goes Wrong

**Training crashes?**
- Check GPU memory: `nvidia-smi`
- Check CUDA availability: `python -c "import torch; print(torch.cuda.is_available())"`

**Missing dependencies?**
```bash
pip install -r requirements.txt
```

**Git issues?**
```bash
git config user.name "shaikhaltamash69"
git config user.email "1032230395@tcetmumbai.in"
```

---

Good luck! 🚀
