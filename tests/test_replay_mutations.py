"""
tests/test_replay_mutations.py

REAL mutation tests for replay baseline.
Temporarily mutate the code in a copy, verify behavior tests fail, clean up.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_behavior_tests_in_copy(repo_copy: Path) -> dict:
    """Run behavior tests in a repo copy, return results."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", 
         str(repo_copy / "tests" / "test_replay_behavior_simple.py"),
         "-v", "--tb=no"],
        capture_output=True,
        text=True,
        cwd=str(repo_copy),
    )
    
    # Parse which tests passed/failed
    results = {}
    for line in result.stdout.split("\n"):
        if "PASSED" in line:
            test_name = line.split("::")[1].split()[0] if "::" in line else None
            if test_name:
                results[test_name] = "PASSED"
        elif "FAILED" in line:
            test_name = line.split("::")[1].split()[0] if "::" in line else None
            if test_name:
                results[test_name] = "FAILED"
    
    return results, result.returncode


def test_mutation_concatenation():
    """
    MUTATION TEST: Replace separate tokenization with concatenation.
    Expect: test_no_truncation_at_step_10 FAILS.
    """
    print("\n" + "="*70)
    print("MUTATION TEST: Concatenation (causes truncation)")
    print("="*70)
    
    # Create temporary copy of repo
    repo_copy = ROOT.parent / "seal_mutation_test_concat"
    if repo_copy.exists():
        shutil.rmtree(repo_copy)
    
    print(f"Creating repo copy at {repo_copy}...")
    shutil.copytree(ROOT, repo_copy, ignore=shutil.ignore_patterns(
        '__pycache__', '*.pyc', '.git', 'results', '.pytest_cache', 'venv', 'env'
    ))
    
    try:
        # Inject concatenation bug
        target_file = repo_copy / "src" / "self_edit_loop.py"
        content = target_file.read_text(encoding='utf-8')
        
        # Find and replace the separate tokenization loop with concatenation
        original_code = '''    # Tokenize each passage separately (no concatenation)
        all_inputs = []
        max_len = self.config.get("max_length", 512)
        
        for passage in passages:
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
        
        mutated_code = '''    # === MUTATION: CONCATENATE (causes truncation) ===
        concatenated = "\\n\\n".join(passages)
        max_len = self.config.get("max_length", 512)
        
        inputs = self.tokenizer(
            concatenated,
            return_tensors="pt",
            truncation=True,
            max_length=max_len,
            padding="max_length",
        )
        labels = inputs["input_ids"].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        all_inputs = [{
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "labels": labels,
        }]
        # === END MUTATION ==='''
        
        if original_code in content:
            content = content.replace(original_code, mutated_code)
            target_file.write_text(content, encoding='utf-8')
            print("✓ Injected concatenation bug")
        else:
            print("❌ Could not find original code to mutate")
            return False
        
        # Run tests in the mutated copy
        print("Running behavior tests in mutated copy...")
        results, returncode = run_behavior_tests_in_copy(repo_copy)
        
        # Check that test_no_truncation_at_step_10 FAILED
        if "test_no_truncation_at_step_10" in results:
            if results["test_no_truncation_at_step_10"] == "FAILED":
                print(f"✓ test_no_truncation_at_step_10 correctly FAILED with concatenation bug")
                return True
            else:
                print(f"❌ test_no_truncation_at_step_10 did not fail (got {results['test_no_truncation_at_step_10']})")
                return False
        else:
            print(f"❌ test_no_truncation_at_step_10 not found in results: {results}")
            return False
            
    finally:
        # Clean up
        if repo_copy.exists():
            shutil.rmtree(repo_copy)
            print(f"✓ Cleaned up {repo_copy}")


def test_mutation_unmasked_padding():
    """
    MUTATION TEST: Remove padding masking (-100).
    Expect: test_padding_labels_masked FAILS.
    """
    print("\n" + "="*70)
    print("MUTATION TEST: Unmasked Padding")
    print("="*70)
    
    # Create temporary copy of repo
    repo_copy = ROOT.parent / "seal_mutation_test_padding"
    if repo_copy.exists():
        shutil.rmtree(repo_copy)
    
    print(f"Creating repo copy at {repo_copy}...")
    shutil.copytree(ROOT, repo_copy, ignore=shutil.ignore_patterns(
        '__pycache__', '*.pyc', '.git', 'results', '.pytest_cache', 'venv', 'env'
    ))
    
    try:
        # Inject unmasked padding bug
        target_file = repo_copy / "src" / "self_edit_loop.py"
        content = target_file.read_text(encoding='utf-8')
        
        # Remove the line that masks padding
        original_line = "            labels[labels == self.tokenizer.pad_token_id] = -100"
        mutated_line = "            # MUTATION: Don't mask padding (bug!)"
        
        if original_line in content:
            content = content.replace(original_line, mutated_line)
            target_file.write_text(content, encoding='utf-8')
            print("✓ Injected unmasked padding bug")
        else:
            print("❌ Could not find original padding mask line")
            return False
        
        # Run tests in the mutated copy
        print("Running behavior tests in mutated copy...")
        results, returncode = run_behavior_tests_in_copy(repo_copy)
        
        # Check that test_padding_labels_masked FAILED
        if "test_padding_labels_masked" in results:
            if results["test_padding_labels_masked"] == "FAILED":
                print(f"✓ test_padding_labels_masked correctly FAILED without masking")
                return True
            else:
                print(f"❌ test_padding_labels_masked did not fail (got {results['test_padding_labels_masked']})")
                return False
        else:
            print(f"❌ test_padding_labels_masked not found in results: {results}")
            return False
            
    finally:
        # Clean up
        if repo_copy.exists():
            shutil.rmtree(repo_copy)
            print(f"✓ Cleaned up {repo_copy}")


def test_mutation_no_qa_correct():
    """
    MUTATION TEST: Don't pass qa_correct to logger.
    Expect: test_qa_correct_in_run_log FAILS.
    """
    print("\n" + "="*70)
    print("MUTATION TEST: Missing qa_correct")
    print("="*70)
    
    # Create temporary copy of repo
    repo_copy = ROOT.parent / "seal_mutation_test_qa"
    if repo_copy.exists():
        shutil.rmtree(repo_copy)
    
    print(f"Creating repo copy at {repo_copy}...")
    shutil.copytree(ROOT, repo_copy, ignore=shutil.ignore_patterns(
        '__pycache__', '*.pyc', '.git', 'results', '.pytest_cache', 'venv', 'env'
    ))
    
    try:
        # Inject missing qa_correct bug
        target_file = repo_copy / "src" / "self_edit_loop.py"
        content = target_file.read_text(encoding='utf-8')
        
        # Remove qa_correct from log_accuracy_matrix call
        original_line = "            self.logger.log_accuracy_matrix(step_num, accuracy_matrix, qa_correct=qa_correct)"
        mutated_line = "            self.logger.log_accuracy_matrix(step_num, accuracy_matrix)  # MUTATION: no qa_correct"
        
        if original_line in content:
            content = content.replace(original_line, mutated_line)
            target_file.write_text(content, encoding='utf-8')
            print("✓ Injected missing qa_correct bug")
        else:
            print("❌ Could not find original log_accuracy_matrix line")
            return False
        
        # Run tests in the mutated copy
        print("Running behavior tests in mutated copy...")
        results, returncode = run_behavior_tests_in_copy(repo_copy)
        
        # Check that test_qa_correct_in_run_log FAILED
        if "test_qa_correct_in_run_log" in results:
            if results["test_qa_correct_in_run_log"] == "FAILED":
                print(f"✓ test_qa_correct_in_run_log correctly FAILED without qa_correct")
                return True
            else:
                print(f"❌ test_qa_correct_in_run_log did not fail (got {results['test_qa_correct_in_run_log']})")
                return False
        else:
            print(f"❌ test_qa_correct_in_run_log not found in results: {results}")
            return False
            
    finally:
        # Clean up
        if repo_copy.exists():
            shutil.rmtree(repo_copy)
            print(f"✓ Cleaned up {repo_copy}")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("REPLAY BASELINE MUTATION TESTS")
    print("="*70)
    print("Testing that behavior tests actually catch bugs by injecting them.")
    print()
    
    results = []
    results.append(("Concatenation bug detection", test_mutation_concatenation()))
    results.append(("Unmasked padding bug detection", test_mutation_unmasked_padding()))
    results.append(("Missing qa_correct bug detection", test_mutation_no_qa_correct()))
    
    print("\n" + "="*70)
    print("MUTATION TEST SUMMARY")
    print("="*70)
    
    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "❌ FAIL"
        print(f"{status}: {name}")
        if not passed:
            all_passed = False
    
    print("="*70)
    
    if all_passed:
        print("\n✓ ALL MUTATION TESTS PASSED")
        print("Behavior tests correctly detect the bugs we fixed.")
        sys.exit(0)
    else:
        print("\n❌ SOME MUTATION TESTS FAILED")
        print("Behavior tests may not be catching all bugs!")
        sys.exit(1)
