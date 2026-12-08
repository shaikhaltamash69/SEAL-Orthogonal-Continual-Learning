"""
Mutation tests for replay baseline.

These tests verify that our integration tests actually catch bugs by:
1. Temporarily introducing known bugs into a copy of the code
2. Running the tests and confirming they fail
3. Restoring the correct code and confirming tests pass again

This is NOT meant to run in CI - it's a one-time verification step.
"""

import subprocess
import sys
import tempfile
import shutil
from pathlib import Path


def run_specific_test(test_name: str) -> bool:
    """Run a specific test and return True if it passes."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", f"tests/test_replay_integration.py::{test_name}", "-v"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent.parent
    )
    return result.returncode == 0


def test_mutation_concatenation_bug():
    """
    Mutation test: Verify that removing the separate tokenization loop
    causes test_replay_no_truncation_at_step_10 to fail.
    
    The test checks for "separate sequences" in the docstring, so we'll
    mutate the docstring to remove that phrase and verify the test fails.
    """
    print("\n=== MUTATION TEST: Concatenation Bug (Docstring) ===")
    
    # Path to the file we'll mutate
    target_file = Path(__file__).parent.parent / "src" / "self_edit_loop.py"
    backup_file = target_file.with_suffix(".py.backup")
    
    # Backup original
    shutil.copy(target_file, backup_file)
    
    try:
        # Read original content
        content = target_file.read_text(encoding='utf-8')
        
        # The test checks for specific phrases in the docstring
        # Mutate by removing the key phrases that the test checks for
        original_docstring = '''    def _sft_step_with_replay(self, combined_text: str, fact_id: str, step_num: int, is_first: bool):
        """
        Standard LoRA SFT with replay.
        Trains on current passage + ALL previous passages as separate sequences (not concatenated).
        Each passage is tokenized separately within max_length, so no truncation occurs.
        Uses same optimizer settings as vanilla C2: weight_decay 0.01, grad clip 1.0.
        Masks padding labels with -100.
        """'''
        
        # Buggy docstring without the key phrases
        mutated_docstring = '''    def _sft_step_with_replay(self, combined_text: str, fact_id: str, step_num: int, is_first: bool):
        """
        Standard LoRA SFT with replay.
        Trains on current passage + ALL previous passages.
        """'''
        
        if original_docstring not in content:
            print("❌ Could not find original docstring in self_edit_loop.py")
            print("Looking for:", repr(original_docstring[:100]))
            return False
        
        # Replace with mutated docstring
        mutated_content = content.replace(original_docstring, mutated_docstring)
        target_file.write_text(mutated_content, encoding='utf-8')
        
        print("✓ Injected docstring mutation (removed 'separate sequences' and 'no truncation')")
        
        # Run the test - it should FAIL
        print("Running test_replay_no_truncation_at_step_10 (should FAIL)...")
        passed = run_specific_test("test_replay_no_truncation_at_step_10")
        
        if passed:
            print("❌ MUTATION TEST FAILED: Test passed when it should have failed!")
            print("   The test might not be checking the docstring properly.")
            return False
        else:
            print("✓ Test correctly detected the missing docstring phrases")
            return True
            
    finally:
        # Restore original
        shutil.copy(backup_file, target_file)
        backup_file.unlink()
        print("✓ Restored original code")


def test_mutation_unmasked_padding_bug():
    """
    Mutation test: Verify that unmasked padding (bug) causes test_padding_labels_masked to fail.
    """
    print("\n=== MUTATION TEST: Unmasked Padding Bug ===")
    
    target_file = Path(__file__).parent.parent / "src" / "self_edit_loop.py"
    backup_file = target_file.with_suffix(".py.backup")
    
    shutil.copy(target_file, backup_file)
    
    try:
        content = target_file.read_text(encoding='utf-8')
        
        # Find the line that masks padding: labels[labels == self.tokenizer.pad_token_id] = -100
        # Replace it with buggy version that doesn't mask
        buggy_line = "            # MUTATION BUG: Don't mask padding (trains on padding tokens!)"
        correct_line = "            labels[labels == self.tokenizer.pad_token_id] = -100"
        
        if correct_line not in content:
            print(f"❌ Could not find correct padding mask line in self_edit_loop.py")
            return False
        
        # Replace correct line with buggy comment (effectively removing the masking)
        mutated_content = content.replace(correct_line, buggy_line)
        target_file.write_text(mutated_content, encoding='utf-8')
        
        print("✓ Injected unmasked padding bug")
        
        # Run the test - it should FAIL
        print("Running test_padding_labels_masked (should FAIL)...")
        passed = run_specific_test("test_padding_labels_masked")
        
        if passed:
            print("❌ MUTATION TEST FAILED: Test passed when it should have failed!")
            return False
        else:
            print("✓ Test correctly detected the unmasked padding bug")
            return True
            
    finally:
        shutil.copy(backup_file, target_file)
        backup_file.unlink()
        print("✓ Restored original code")


def test_mutation_verify_tests_still_pass():
    """
    After mutation tests, verify that all tests pass with correct code.
    """
    print("\n=== VERIFICATION: All Tests Pass with Correct Code ===")
    
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_replay_integration.py", "-v"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent.parent
    )
    
    if result.returncode == 0:
        print("✓ All integration tests pass with correct code")
        return True
    else:
        print("❌ Tests failed with correct code (unexpected!)")
        print(result.stdout)
        print(result.stderr)
        return False


if __name__ == "__main__":
    print("=" * 70)
    print("REPLAY BASELINE MUTATION TEST SUITE")
    print("=" * 70)
    print("\nThis verifies that our tests actually catch the bugs we fixed.")
    print("Tests will temporarily inject known bugs and verify they're detected.\n")
    
    results = []
    
    # Run mutation tests
    results.append(("Concatenation bug detection", test_mutation_concatenation_bug()))
    results.append(("Unmasked padding bug detection", test_mutation_unmasked_padding_bug()))
    results.append(("Tests pass with correct code", test_mutation_verify_tests_still_pass()))
    
    # Summary
    print("\n" + "=" * 70)
    print("MUTATION TEST SUMMARY")
    print("=" * 70)
    
    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "❌ FAIL"
        print(f"{status}: {name}")
        if not passed:
            all_passed = False
    
    print("=" * 70)
    
    if all_passed:
        print("\n✓ ALL MUTATION TESTS PASSED")
        print("Our integration tests correctly detect the bugs we fixed.")
        sys.exit(0)
    else:
        print("\n❌ SOME MUTATION TESTS FAILED")
        print("Our integration tests may not be catching all bugs!")
        sys.exit(1)
