"""
tests/run_self_edit_mutations.py

Real mutation check. Works in a TEMPORARY COPY of the repo (the real tree is never edited).
1. baseline: the behaviour tests must be fully green, otherwise abort.
2. each mutation edits src/self_edit_loop.py in the copy; at least one test that is green
   on the baseline must fail. Prints the failing test names per mutation.
Exit code 0 only if baseline is green and every mutation is killed.

Usage: python tests/run_self_edit_mutations.py
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = "src/self_edit_loop.py"
TESTS = "tests/test_self_edit_behavior.py"

CALL = 'self.generate_synthetic_data(fact["passage"], fact["title"])'

# (name, old, new, expected_occurrences)
# NOTE: removing the temperature/top_p/top_k=None overrides is an EQUIVALENT mutant: with
# do_sample=False transformers ignores them, so no behaviour can differ. repetition_penalty
# is different (it changes greedy output) and is covered by M8.
MUTATIONS = [
    ("M1 qa_pairs leaked into the prompt", CALL,
     'self.generate_synthetic_data(fact["passage"] + " " + str(fact["qa_pairs"]), fact["title"])', 2),
    ("M2 do_sample=True", "do_sample=False,  # greedy", "do_sample=True,", 1),
    ("M3 fallback removed", "if len(raw_text) < min_chars:", "if False:", 1),
    ("M4 SFT trains on passage, not generated text",
     'return result["training_text"]', 'return f"Title: {title}\\n\\n{passage}"', 1),
    ("M5 include_passage default True",
     'self.config.get("self_edit_include_passage", False)',
     'self.config.get("self_edit_include_passage", True)', 1),
    ("M6 self_edit_raw not logged", '"self_edit_raw": result["raw_text"],',
     '"self_edit_raw": "",', 1),
    ("M7 default max_new_tokens 128",
     'self.config.get("self_edit_max_new_tokens", 256)',
     'self.config.get("self_edit_max_new_tokens", 128)', 1),
    ("M8 repetition_penalty override removed", "repetition_penalty=1.0,\n", "", 1),
    ("M10 replay buffer stores passage, not training text",
     "self.replay_buffer.append(synthetic_text)",
     "self.replay_buffer.append(f\"Title: {fact['title']}\\n\\n{fact['passage']}\")", 1),
    ("M11 hit_limit uses > instead of >=", "hit_limit = (new_tokens >= max_new_tokens)",
     "hit_limit = (new_tokens > max_new_tokens)", 1),
    ("M12 train mode not restored", "if was_training:", "if False:", 1),
    ("M13 chat template ignored", "if hasattr(self.tokenizer, 'chat_template') and self.tokenizer.chat_template is not None:",
     "if False:", 1),
    ("M14 fallback threshold off by one", "if len(raw_text) < min_chars:",
     "if len(raw_text) <= min_chars:", 1),
    ("M15 replay loop ignores self_edit (always passage)",
     CALL, 'f"Title: {fact[\'title\']}\\n\\n{fact[\'passage\']}"', 2),
]


def run_pytest(cwd, extra=()):
    p = subprocess.run([sys.executable, "-m", "pytest", TESTS, "-q", "--tb=no", "-rf", *extra],
                       cwd=cwd, capture_output=True, text=True)
    failed = re.findall(r"^FAILED\s+\S+::(\S+)", p.stdout, flags=re.M)
    return p.returncode, failed, p.stdout


def main():
    work = Path(tempfile.mkdtemp(prefix="selfedit_mut_"))
    copy = work / "repo"
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", "results", "__pycache__",
                                                               ".pytest_cache"))
    (copy / "results").mkdir(exist_ok=True)
    original = (copy / TARGET).read_text(encoding="utf-8")

    code, failed, out = run_pytest(copy)
    print("BASELINE:", out.strip().splitlines()[-1])
    if code != 0:
        print("ABORT: baseline is not green.\n", out)
        shutil.rmtree(work, ignore_errors=True)
        return 2

    survived = []
    for name, old, new, n in MUTATIONS:
        count = original.count(old)
        if count != n:
            print(f"[BAD MUTATION] {name}: pattern found {count}x, expected {n}x")
            survived.append(name + " (pattern mismatch)")
            continue
        (copy / TARGET).write_text(original.replace(old, new), encoding="utf-8")
        code, failed, _ = run_pytest(copy)
        if code == 0:
            print(f"[SURVIVED] {name}")
            survived.append(name)
        else:
            print(f"[KILLED]   {name}  <- {', '.join(failed[:4])}{' ...' if len(failed) > 4 else ''}")
    (copy / TARGET).write_text(original, encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)

    print()
    if survived:
        print("MUTATIONS NOT KILLED:", survived)
        return 1
    print(f"ALL {len(MUTATIONS)} MUTATIONS KILLED (baseline green)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
