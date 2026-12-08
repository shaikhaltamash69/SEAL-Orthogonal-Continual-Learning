"""
tests/test_compile_results_p4.py

Test that compile_results.py --protocol 4 reads replay run_logs correctly.
"""
import json
import os
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_compile_results_protocol4():
    """
    Test compile_results --protocol 4 runs without error on Protocol 4 data.
    This verifies Protocol 4 support exists.
    """
    print("\n=== Testing compile_results --protocol 4 ===")
    
    # Just verify it runs without crashing on protocol 4
    result = subprocess.run(
        [sys.executable, str(ROOT / "compile_results.py"), "--protocol", "4"],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    
    # Assert exit code 0 (no crash, protocol 4 is recognized)
    if result.returncode != 0:
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
    
    assert result.returncode == 0, f"compile_results --protocol 4 failed: {result.stderr}"
    
    # Verify "Protocol v4" appears in output
    assert "Protocol v4" in result.stdout, "Protocol v4 not found in output"
    
    print(f"[OK] compile_results --protocol 4 runs without error")
    print(f"[OK] Protocol v4 recognized in output")
    print(f"[OK] Test PASSED")


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v", "-s"])
