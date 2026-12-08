"""
tests/run_mutation_tests.py

Mutation tests: inject bugs in temp repo copies, verify tests fail.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_tests_in_copy(repo_copy: Path) -> tuple:
    """Run real behavior tests in a repo copy."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", 
         str(repo_copy / "tests" / "test_replay_real_behavior.py"),
         "-v", "--tb=no"],
        capture_output=True,
        text=True,
        cwd=str(repo_copy),
    )
    
    # Parse results
    results = {}
    for line in result.stdout.split("\n"):
        if "PASSED" in line or "FAILED" in line:
            if "::" in line:
                parts = line.split("::")
                if len(parts) >= 2:
                    test_name = parts[1].split()[0]
                    results[test_name] = "PASSED" if "PASSED" in line else "FAILED"
    
    return results, result.returncode, result.stdout


def mutation_1_concatenation():
    """
    MUTATION 1: Replace _build_replay_batch to concatenate passages.
    Expect: test_build_replay_batch_11_passages or test_sft_step_with_replay_captures_forward FAILS.
    """
    print("\n" + "="*70)
    print("MUTATION 1: Concatenation (causes truncation)")
    print("="*70)
    
    repo_copy = ROOT.parent / "seal_mutation_concat"
    if repo_copy.exists():
        shutil.rmtree(repo_copy)
    
    print(f"Creating repo copy...")
    shutil.copytree(ROOT, repo_copy, ignore=shutil.ignore_patterns(
        '__pycache__', '*.pyc', '.git', 'results', '.pytest_cache', 'venv', 'env', '*.egg-info'
    ))
    
    try:
        # Inject concatenation bug into _build_replay_batch
        target_file = repo_copy / "src" / "self_edit_loop.py"
        content = target_file.read_text(encoding='utf-8')
        
        # Replace the loop with concatenation
        original = '''        for passage in passages:
            inputs = self.tokenizer(
                passage,
                return_tensors="pt",
                truncation=True,
                max_length=max_len,
                padding="max_length",
            )
            # Mask padding tokens in labels
            labels = inputs["input_ids"].clone()
            labels[labels == self.tokenizer.pad_token_id] = -100
            
            all_inputs.append({
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"],
                "labels": labels,
            })'''
        
        mutated = '''        # MUTATION: Concatenate all passages (causes truncation!)
        concatenated = "\\n\\n".join(passages)
        inputs = self.tokenizer(
            concatenated,
            return_tensors="pt",
            truncation=True,
            max_length=max_len,
            padding="max_length",
        )
        labels = inputs["input_ids"].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        all_inputs.append({
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "labels": labels,
        })'''
        
        if original in content:
            content = content.replace(original, mutated)
            target_file.write_text(content, encoding='utf-8')
            print("[OK] Injected concatenation bug")
        else:
            print("[FAIL] Could not find original code")
            return False, []
        
        # Run tests
        print("Running tests...")
        results, returncode, output = run_tests_in_copy(repo_copy)
        
        # Check that at least one test failed
        failed_tests = [name for name, status in results.items() if status == "FAILED"]
        
        if failed_tests:
            print(f"[OK] Tests correctly FAILED: {failed_tests}")
            return True, failed_tests
        else:
            print(f"[FAIL] No tests failed. Results: {results}")
            print("Test output:")
            print(output[-1000:])
            return False, []
            
    finally:
        if repo_copy.exists():
            shutil.rmtree(repo_copy)
            print(f"[OK] Cleaned up")


def mutation_2_unmasked_padding():
    """
    MUTATION 2: Remove padding masking (-100).
    Expect: test_build_replay_batch_11_passages or test_sft_step_with_replay_captures_forward FAILS.
    """
    print("\n" + "="*70)
    print("MUTATION 2: Unmasked Padding")
    print("="*70)
    
    repo_copy = ROOT.parent / "seal_mutation_padding"
    if repo_copy.exists():
        shutil.rmtree(repo_copy)
    
    print(f"Creating repo copy...")
    shutil.copytree(ROOT, repo_copy, ignore=shutil.ignore_patterns(
        '__pycache__', '*.pyc', '.git', 'results', '.pytest_cache', 'venv', 'env', '*.egg-info'
    ))
    
    try:
        # Remove padding masking from _build_replay_batch
        target_file = repo_copy / "src" / "self_edit_loop.py"
        content = target_file.read_text(encoding='utf-8')
        
        # Remove the masking line
        original = "            labels[labels == self.tokenizer.pad_token_id] = -100"
        mutated = "            # MUTATION: Don't mask padding (bug!)"
        
        if original in content:
            content = content.replace(original, mutated)
            target_file.write_text(content, encoding='utf-8')
            print("[OK] Injected unmasked padding bug")
        else:
            print("[FAIL] Could not find original masking line")
            return False, []
        
        # Run tests
        print("Running tests...")
        results, returncode, output = run_tests_in_copy(repo_copy)
        
        failed_tests = [name for name, status in results.items() if status == "FAILED"]
        
        if failed_tests:
            print(f"[OK] Tests correctly FAILED: {failed_tests}")
            return True, failed_tests
        else:
            print(f"[FAIL] No tests failed. Results: {results}")
            return False, []
            
    finally:
        if repo_copy.exists():
            shutil.rmtree(repo_copy)
            print(f"[OK] Cleaned up")


def mutation_3_no_qa_correct():
    """
    MUTATION 3: Don't pass qa_correct to logger.
    Expect: test_qa_correct_in_run_log FAILS.
    """
    print("\n" + "="*70)
    print("MUTATION 3: Missing qa_correct")
    print("="*70)
    
    repo_copy = ROOT.parent / "seal_mutation_qa"
    if repo_copy.exists():
        shutil.rmtree(repo_copy)
    
    print(f"Creating repo copy...")
    shutil.copytree(ROOT, repo_copy, ignore=shutil.ignore_patterns(
        '__pycache__', '*.pyc', '.git', 'results', '.pytest_cache', 'venv', 'env', '*.egg-info'
    ))
    
    try:
        # Remove qa_correct from log_accuracy_matrix
        target_file = repo_copy / "src" / "self_edit_loop.py"
        content = target_file.read_text(encoding='utf-8')
        
        original = "            self.logger.log_accuracy_matrix(step_num, accuracy_matrix, qa_correct=qa_correct)"
        mutated = "            self.logger.log_accuracy_matrix(step_num, accuracy_matrix)  # MUTATION: no qa_correct"
        
        if original in content:
            content = content.replace(original, mutated)
            target_file.write_text(content, encoding='utf-8')
            print("[OK] Injected missing qa_correct bug")
        else:
            print("[FAIL] Could not find original log_accuracy_matrix line")
            return False, []
        
        # Run tests
        print("Running tests...")
        results, returncode, output = run_tests_in_copy(repo_copy)
        
        failed_tests = [name for name, status in results.items() if status == "FAILED"]
        
        if failed_tests:
            print(f"[OK] Tests correctly FAILED: {failed_tests}")
            return True, failed_tests
        else:
            print(f"[FAIL] No tests failed. Results: {results}")
            return False, []
            
    finally:
        if repo_copy.exists():
            shutil.rmtree(repo_copy)
            print(f"[OK] Cleaned up")


def mutation_4_no_qa_correct_in_logger():
    """
    MUTATION 4: Drop qa_correct inside logger.log_accuracy_matrix implementation.
    Expect: test_qa_correct_in_run_log FAILS.
    """
    print("\n" + "="*70)
    print("MUTATION 4: Missing qa_correct inside logger")
    print("="*70)
    
    repo_copy = ROOT.parent / "seal_mutation_logger_qa"
    if repo_copy.exists():
        shutil.rmtree(repo_copy)
    
    print(f"Creating repo copy...")
    shutil.copytree(ROOT, repo_copy, ignore=shutil.ignore_patterns(
        '__pycache__', '*.pyc', '.git', 'results', '.pytest_cache', 'venv', 'env', '*.egg-info'
    ))
    
    try:
        # Remove qa_correct logging inside logger.py
        target_file = repo_copy / "src" / "logger.py"
        content = target_file.read_text(encoding='utf-8')
        
        # Find and comment out the qa_correct storage
        original = "        if qa_correct is not None:\n            step[\"qa_correct\"] = qa_correct"
        mutated = "        # MUTATION: Don't store qa_correct\n        # if qa_correct is not None:\n        #     step[\"qa_correct\"] = qa_correct"
        
        if original in content:
            content = content.replace(original, mutated)
            target_file.write_text(content, encoding='utf-8')
            print("[OK] Injected missing qa_correct in logger bug")
        else:
            print("[FAIL] Could not find original qa_correct storage in logger")
            return False, []
        
        # Run tests
        print("Running tests...")
        results, returncode, output = run_tests_in_copy(repo_copy)
        
        failed_tests = [name for name, status in results.items() if status == "FAILED"]
        
        if failed_tests:
            print(f"[OK] Tests correctly FAILED: {failed_tests}")
            return True, failed_tests
        else:
            print(f"[FAIL] No tests failed. Results: {results}")
            return False, []
            
    finally:
        if repo_copy.exists():
            shutil.rmtree(repo_copy)
            print(f"[OK] Cleaned up")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("REPLAY BASELINE MUTATION TESTS")
    print("="*70)
    print("Injecting bugs in temp repo copies, verifying tests fail.")
    
    # FIRST: Verify baseline (unmutated) tests are all green
    print("\n" + "="*70)
    print("BASELINE: Running tests on unmutated code")
    print("="*70)
    
    result = subprocess.run(
        [sys.executable, "-m", "pytest",
         "tests/test_replay_real_behavior.py",
         "tests/test_compile_results_p4.py",
         "-v", "--tb=no"],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    
    if "4 passed" not in result.stdout:
        print("[FAIL] Baseline tests are not all green!")
        print(result.stdout)
        print(result.stderr)
        sys.exit(1)
    
    print("[OK] Baseline: 4 passed")
    
    # Now run mutations
    print("\n" + "="*70)
    print("MUTATIONS: Testing bug detection")
    print("="*70)
    
    results = []
    all_failed_tests = {}
    
    success, failed = mutation_1_concatenation()
    results.append(("Concatenation bug detection", success))
    all_failed_tests["mutation_1"] = failed
    
    success, failed = mutation_2_unmasked_padding()
    results.append(("Unmasked padding bug detection", success))
    all_failed_tests["mutation_2"] = failed
    
    success, failed = mutation_3_no_qa_correct()
    results.append(("Missing qa_correct bug detection", success))
    all_failed_tests["mutation_3"] = failed
    
    success, failed = mutation_4_no_qa_correct_in_logger()
    results.append(("Missing qa_correct in logger bug detection", success))
    all_failed_tests["mutation_4"] = failed
    
    print("\n" + "="*70)
    print("MUTATION TEST SUMMARY")
    print("="*70)
    
    all_passed = True
    for name, passed in results:
        status = "[OK] PASS" if passed else "[FAIL] FAIL"
        print(f"{status}: {name}")
        if not passed:
            all_passed = False
    
    print("\n" + "="*70)
    print("FAILING TESTS BY MUTATION")
    print("="*70)
    for mutation, failed_tests in all_failed_tests.items():
        if failed_tests:
            print(f"{mutation}: {', '.join(failed_tests)}")
        else:
            print(f"{mutation}: (no tests failed)")
    
    print("="*70)
    
    if all_passed:
        print("\n[OK] ALL MUTATION TESTS PASSED")
        print("Behavior tests correctly detect all bugs.")
        sys.exit(0)
    else:
        print("\n[FAIL] SOME MUTATION TESTS FAILED")
        sys.exit(1)
