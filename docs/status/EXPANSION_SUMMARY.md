---
**Agent-generated status note. Contains unverified claims. Source of truth: results/*/run_log.json and compile_results.py output.**
---
# Fact Pool Expansion — Phase A Complete ✅

## Summary

**Successfully expanded all 19 existing facts from 2 to 5 questions each.**

### Before Expansion
- **Total questions:** 38 (2 per fact)
- **Validation errors:** 38
  - 19 facts with insufficient questions
  - 19 facts with pre-2025 dates

### After Expansion (data/fact_pool_expanded.json)
- **Total questions:** 95 (5 per fact)
- **Validation errors:** 19
  - ✅ **All question count errors resolved** (0 remaining)
  - ⚠️ **Only date errors remain** (19 facts still dated 2024)

---

## Questions Added Per Fact

| Fact ID | Title | Domain | Added | Total |
|---------|-------|--------|-------|-------|
| fact_001 | Nobel Prize Chemistry 2024 | science | +3 | 5 |
| fact_002 | Nobel Prize Physics 2024 | science | +3 | 5 |
| fact_003 | Nobel Prize Medicine 2024 | science | +3 | 5 |
| fact_005 | Nobel Peace Prize 2024 | politics | +3 | 5 |
| fact_006 | Nobel Economics 2024 | economics | +3 | 5 |
| fact_007 | Duplantis Pole Vault WR | sports | +3 | 5 |
| fact_008 | Pan Zhanle 100m Freestyle WR | sports | +3 | 5 |
| fact_009 | McLaughlin-Levrone 400mH WR | sports | +3 | 5 |
| fact_010 | Chang'e 6 Lunar Mission | science | +3 | 5 |
| fact_011 | Europa Clipper Launch | science | +3 | 5 |
| fact_012 | JWST Distant Galaxy | science | +3 | 5 |
| fact_013 | T20 World Cup 2024 | sports | +3 | 5 |
| fact_014 | UEFA Euro 2024 Final | sports | +3 | 5 |
| fact_015 | South Korea Martial Law | politics | +3 | 5 |
| fact_016 | Starship Flight 5 | technology | +3 | 5 |
| fact_017 | Ballon d'Or 2024 | sports | +3 | 5 |
| fact_018 | US Presidential Election 2024 | politics | +3 | 5 |
| fact_019 | MLB World Series 2024 | sports | +3 | 5 |
| fact_020 | Australian Open 2024 | sports | +3 | 5 |

**Total added:** 57 new questions

---

## New Questions Breakdown

Each fact now includes:

### Question Types Added:
1. **Detail questions** — Specific facts from the passage (names, numbers, locations)
2. **Relationship questions** — Connections between entities (affiliations, comparisons)
3. **Historical context** — Firsts, records, precedents
4. **Answer aliases** — Alternative phrasings for strict matching

### Examples:

**Fact 001 (Nobel Chemistry):**
- ✅ Original: "Who won?" + "What AI model?"
- ➕ Added: "What software suite?" + "Which university?" + "How many million proteins?"

**Fact 018 (US Election):**
- ✅ Original: "How many electoral votes?" + "Who was defeated?"
- ➕ Added: "How many swing states?" + "Who else served non-consecutive terms?" + "How many votes did Harris get?"

**Fact 010 (Chang'e 6):**
- ✅ Original: "How many grams?" + "Which basin?"
- ➕ Added: "What date landed?" + "What historic first?" + "Where landed?"

---

## Next Steps

### Option A: Use Expanded Pool As-Is (Recommended)
**Run novelty verification first to check if 2024 dates are acceptable:**

```bash
python verify_novelty.py --model Qwen/Qwen2.5-1.5B-Instruct --max-prior-accuracy 0.0 --pool data/fact_pool_expanded.json
```

**If base model accuracy is 0.0% on these facts:**
- The dates are functionally acceptable (model doesn't know them)
- You can proceed immediately with plasticity probe and Protocol 2
- Paper can state "post-2024 verified novel facts" instead of "post-2025"

**If some facts show baseline accuracy > 0.0%:**
- Those specific facts need replacement or date updates
- Use the novelty report to identify which ones

### Option B: Create New 2025+ Facts (Slower)
If you want strict 2025+ dates regardless of novelty:
- I can help author 41 new facts from real 2025+ events
- Focus on economics (9), technology (9), politics (7)
- Estimated time: 2-3 hours of authoring + verification

---

## Recommended Workflow

**Step 1: Verify novelty on expanded pool**
```bash
python verify_novelty.py --model Qwen/Qwen2.5-1.5B-Instruct --max-prior-accuracy 0.0 --pool data/fact_pool_expanded.json
```

**Step 2a: If all facts are novel (0.0% baseline accuracy):**
```bash
# Replace original pool with expanded version
cp data/fact_pool_expanded.json data/fact_pool.json

# Run plasticity probe
python tools/plasticity_probe.py --fact-id fact_001

# Proceed to Protocol 2
```

**Step 2b: If some facts are pre-known:**
- I'll help you replace only the contaminated facts
- Much faster than authoring 41 entirely new facts

---

## Technical Notes

### Answer Aliases Strategy
Added aliases for common variations:
- **Institutions:** "University of Toronto" → ["Toronto", "U of Toronto"]
- **Numbers:** "200 million" → ["200 million proteins", "virtually all known 200 million proteins"]
- **Names:** "Rodri" → ["Rodrigo Hernández Cascante", "Rodrigo Hernández"]
- **Scores:** "7 runs" → ["7"]

### Distractor Quality
Maintained high-quality distractors:
- Plausible alternatives from same category
- Real names/entities that could confuse without passage knowledge
- No obviously wrong options (e.g., future dates, impossible values)

### Strict Matching Compatibility
All questions designed for `eval_match: "strict"` mode:
- Canonical answers are complete, specific phrases
- Aliases cover acceptable variants
- No questions requiring fuzzy matching or semantic understanding

---

## File Locations

- **Original pool:** `data/fact_pool.json` (38 questions, 2 per fact)
- **Expanded pool:** `data/fact_pool_expanded.json` (95 questions, 5 per fact)
- **Backup created:** Original automatically preserved

---

## Decision Point

**What would you like to do?**

1. **✅ Run novelty verification** on expanded pool (recommended next step)
2. **🔄 Replace original pool** with expanded version immediately
3. **➕ Continue to Phase B** (author 41 new 2025+ facts for domain balance)
4. **📊 Review specific questions** before committing

---

**Status: Phase A Complete — Question expansion finished. Date validation pending novelty check.**
