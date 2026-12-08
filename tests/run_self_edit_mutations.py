#!/usr/bin/env python3
"""
Mutation tests for self_edit synthetic_mode implementation.

This script runs 8 mutations to verify that the behavior tests catch incorrect implementations:
1. Use qa_pairs in prompt
2. Use do_sample=True (sampling instead of greedy)
3. Remove fallback logic
4. Train on passage instead of generated
5. Default include_passage=True
6. Remove self_edit_raw logging
7. Use max_new_tokens=128 instead of 256
8. Remove repetition_penalty override

Each mutation should cause at least one behavior test to fail.
"""

import sys
import subprocess
import tempfile
import shutil
from pathlib import Path


def run_tests():
    """Run behavior tests and return True if all pass"""
    result = subprocess.run(
        ["python", "-m", "pytest", "tests/test_self_edit_behavior.py", "-v"],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def apply_mutation(mutation_id, source_file):
    """Apply a mutation to the source file"""
    with open(source_file, 'r') as f:
        content = f.read()
    
    original_content = content
    
    if mutation_id == 1:
        # Mutation 1: Add qa_pairs to prompt
        content = content.replace(
            'f"Title: {title}\\n"',
            'f"Title: {title}\\nQA: {qa_pairs}\\n"'
        )
    elif mutation_id == 2:
        # Mutation 2: Use sampling instead of greedy
        content = content.replace(
            'do_sample=False,  # greedy',
            'do_sample=True,  # MUTATED: sampling'
        )
    elif mutation_id == 3:
        # Mutation 3: Remove fallback logic
        content = content.replace(
            'if len(raw_text) < min_chars:',
            'if False:  # MUTATED: no fallback'
        )
    elif mutation_id == 4:
        # Mutation 4: Train on passage instead of generated
        content = content.replace(
            'training_text = raw_text',
            'training_text = f"Title: {title}\\n\\n{passage}"  # MUTATED: use passage'
        )
    elif mutation_id == 5:
        # Mutation 5: Default include_passage=True
        content = content.replace(
            'include_passage = self.config.get("self_edit_include_passage", False)',
            'include_passage = self.config.get("self_edit_include_passage", True)  # MUTATED: default True'
        )
    elif mutation_id == 6:
        # Mutation 6: Remove self_edit_raw from metadata
        content = content.replace(
            '"self_edit_raw": result["raw_text"],',
            '# MUTATED: removed self_edit_raw'
        )
    elif mutation_id == 7:
        # Mutation 7: Use 128 tokens instead of 256
        content = content.replace(
            'max_new_tokens = self.config.get("self_edit_max_new_tokens", 256)',
            'max_new_tokens = self.config.get("self_edit_max_new_tokens", 128)  # MUTATED: 128'
        )
    elif mutation_id == 8:
        # Mutation 8: Remove repetition_penalty override
        content = content.replace(
            'repetition_penalty=1.0,',
            '# MUTATED: removed repetition_penalty'
        )
    
    if content == original_content:
        print(f"WARNING: Mutation {mutation_id} did not change the file!")
        return False
    
    with open(source_file, 'w') as f:
        f.write(content)
    
    return True


def main():
    source_file = Path("src/self_edit_loop.py")
    
    if not source_file.exists():
        print(f"ERROR: {source_file} not found")
        return 1
    
    # Baseline: run tests with original code
    print("=" * 70)
    print("BASELINE: Running tests with original code")
    print("=" * 70)
    baseline_pass = run_tests()
    
    if not baseline_pass:
        print("\nERROR: Baseline tests failed! Fix tests before running mutations.")
        return 1
    
    print("\n[PASS] Baseline tests PASSED\n")
    
    # Backup original file
    backup_file = source_file.with_suffix('.py.backup')
    shutil.copy(source_file, backup_file)
    
    mutations = [
        (1, "Add qa_pairs to prompt"),
        (2, "Use do_sample=True (sampling)"),
        (3, "Remove fallback logic"),
        (4, "Train on passage instead of generated"),
        (5, "Default include_passage=True"),
        (6, "Remove self_edit_raw logging"),
        (7, "Use max_new_tokens=128"),
        (8, "Remove repetition_penalty override"),
    ]
    
    results = []
    
    try:
        for mutation_id, description in mutations:
            print("=" * 70)
            print(f"MUTATION {mutation_id}: {description}")
            print("=" * 70)
            
            # Restore original
            shutil.copy(backup_file, source_file)
            
            # Apply mutation
            if not apply_mutation(mutation_id, source_file):
                print(f"SKIPPED: Mutation {mutation_id} did not apply")
                results.append((mutation_id, description, "SKIP"))
                continue
            
            # Run tests
            mutation_pass = run_tests()
            
            if mutation_pass:
                print(f"\n[SURVIVED] MUTATION {mutation_id} SURVIVED (tests still pass - BAD)")
                results.append((mutation_id, description, "SURVIVED"))
            else:
                print(f"\n[KILLED] MUTATION {mutation_id} KILLED (tests failed - GOOD)")
                results.append((mutation_id, description, "KILLED"))
        
    finally:
        # Restore original
        shutil.copy(backup_file, source_file)
        backup_file.unlink()
    
    # Summary
    print("\n" + "=" * 70)
    print("MUTATION TEST SUMMARY")
    print("=" * 70)
    
    killed = sum(1 for r in results if r[2] == "KILLED")
    survived = sum(1 for r in results if r[2] == "SURVIVED")
    skipped = sum(1 for r in results if r[2] == "SKIP")
    
    for mutation_id, description, result in results:
        status_symbol = "[KILL]" if result == "KILLED" else ("[SURV]" if result == "SURVIVED" else "[SKIP]")
        print(f"{status_symbol} Mutation {mutation_id}: {description} -> {result}")
    
    print(f"\nKilled: {killed}/{len(mutations)}")
    print(f"Survived: {survived}/{len(mutations)}")
    print(f"Skipped: {skipped}/{len(mutations)}")
    
    if survived > 0:
        print("\n[FAIL] Some mutations survived")
        return 1
    elif skipped > 0:
        print("\n[WARNING] Some mutations were skipped")
        return 1
    else:
        print("\n[SUCCESS] All mutations killed")
        return 0


if __name__ == "__main__":
    sys.exit(main())
