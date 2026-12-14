"""
test_mutations.py

Run mutations on temp copies to verify tests catch regressions.
Each mutation should cause at least one test to fail.
"""
import subprocess
import sys
import tempfile
import shutil
from pathlib import Path

def run_tests():
    """Run the generator mode tests and return True if any fail."""
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', 'tests/test_selfedit_generator_modes.py', '-v'],
        capture_output=True,
        text=True
    )
    return result.returncode != 0

def mutation_1_ignore_generator_key():
    """Mutation: Ignore self_edit_generator key in _self_edit_generate."""
    path = Path('src/self_edit_loop.py')
    content = path.read_text(encoding='utf-8')
    
    # Replace the check that reads self_edit_generator
    original = 'generator_mode = self.config.get("self_edit_generator", "current")'
    mutated = 'generator_mode = "current"  # MUTATION: always use current'
    
    if original not in content:
        print("ERROR: Could not find target string for mutation 1")
        return False
    
    path.write_text(content.replace(original, mutated), encoding='utf-8')
    return True

def mutation_2_remove_restore_from_finally():
    """Mutation: Remove restore call from finally block."""
    path = Path('src/self_edit_loop.py')
    content = path.read_text(encoding='utf-8')
    
    # Find and comment out the restore in finally block
    # Look for the PerTask restore line
    lines = content.split('\n')
    mutated_lines = []
    for i, line in enumerate(lines):
        if 'self.lora_wrapper.set_excluded_adapters(original_excluded)' in line:
            # Comment it out
            mutated_lines.append(line.replace('self.lora_wrapper.set_excluded_adapters(original_excluded)', 
                                              '# MUTATION: removed restore'))
        elif 'self.model.enable_adapter_layers()' in line:
            # Comment out Replay restore
            mutated_lines.append(line.replace('self.model.enable_adapter_layers()', 
                                              '# MUTATION: removed restore'))
        else:
            mutated_lines.append(line)
    
    path.write_text('\n'.join(mutated_lines), encoding='utf-8')
    return True

def mutation_3_wrong_isinstance_check():
    """Mutation: Replace isinstance with wrong hasattr check."""
    path = Path('src/self_edit_loop.py')
    content = path.read_text(encoding='utf-8')
    
    # Replace isinstance check
    original = 'isinstance(self.model, PeftModel)'
    mutated = "hasattr(self, 'peft_model')  # MUTATION: wrong attribute"
    
    if original not in content:
        print("ERROR: Could not find target string for mutation 3")
        return False
    
    path.write_text(content.replace(original, mutated), encoding='utf-8')
    return True

def test_mutation(mutation_name, mutation_func):
    """Test a single mutation."""
    print(f"\n{'='*60}")
    print(f"Testing mutation: {mutation_name}")
    print('='*60)
    
    # Create temp directory
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        
        # Copy only necessary files
        (tmpdir / 'src').mkdir()
        (tmpdir / 'tests').mkdir()
        
        shutil.copy('src/self_edit_loop.py', tmpdir / 'src/self_edit_loop.py')
        shutil.copy('src/custom_lora.py', tmpdir / 'src/custom_lora.py')
        shutil.copy('tests/test_selfedit_generator_modes.py', tmpdir / 'tests/test_selfedit_generator_modes.py')
        
        # Change to temp directory
        import os
        original_cwd = os.getcwd()
        os.chdir(tmpdir)
        
        try:
            # Apply mutation
            if not mutation_func():
                print(f"FAILED: Could not apply mutation")
                return False
            
            # Run tests
            failed = run_tests()
            
            if failed:
                print(f"✓ PASS: Mutation caught by tests (tests failed as expected)")
                return True
            else:
                print(f"✗ FAIL: Mutation NOT caught (tests still pass)")
                return False
        
        finally:
            os.chdir(original_cwd)

def main():
    mutations = [
        ("Ignore generator key", mutation_1_ignore_generator_key),
        ("Remove restore from finally", mutation_2_remove_restore_from_finally),
        ("Wrong isinstance check", mutation_3_wrong_isinstance_check),
    ]
    
    results = []
    for name, func in mutations:
        passed = test_mutation(name, func)
        results.append((name, passed))
    
    print(f"\n{'='*60}")
    print("MUTATION TEST SUMMARY")
    print('='*60)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")
    
    all_passed = all(passed for _, passed in results)
    
    if all_passed:
        print("\n✓ All mutations were caught by tests!")
        return 0
    else:
        print("\n✗ Some mutations were NOT caught by tests")
        return 1

if __name__ == '__main__':
    sys.exit(main())
