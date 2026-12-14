"""
tests/test_compile_results.py

Tests for compile_results.py question counting and output validation.
"""
import pytest
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPILE_RESULTS = ROOT / "compile_results.py"


@pytest.mark.skip(reason="Protocol 1 runs removed, only Protocol 2+ runs remain")
def test_protocol_1_question_count():
    """Test that Protocol 1 output shows 38 questions (19 facts × 2 questions)."""
    result = subprocess.run(
        [sys.executable, str(COMPILE_RESULTS), "--protocol", "1"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, f"compile_results.py --protocol 1 failed:\n{result.stderr}"
    
    # Check header shows "38 questions"
    assert "38 questions" in result.stdout, (
        "Protocol 1 header should show '38 questions', "
        f"but output was:\n{result.stdout[:500]}"
    )
    
    # Check that question counts in table are out of 38
    assert "/38" in result.stdout, (
        "Protocol 1 should show question counts as 'N/38', "
        f"but output was:\n{result.stdout[:500]}"
    )


def test_protocol_2_question_count():
    """Test that Protocol 2 output shows 75 questions (15 facts × 5 questions)."""
    result = subprocess.run(
        [sys.executable, str(COMPILE_RESULTS), "--protocol", "2"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, f"compile_results.py --protocol 2 failed:\n{result.stderr}"
    
    # Check header shows "75 questions"
    assert "75 questions" in result.stdout, (
        "Protocol 2 header should show '75 questions', "
        f"but output was:\n{result.stdout[:500]}"
    )
    
    # Check that question counts in table are out of 75
    assert "/75" in result.stdout, (
        "Protocol 2 should show question counts as 'N/75', "
        f"but output was:\n{result.stdout[:500]}"
    )
    
    # Verify no incorrect counts like /30 or /32
    # (Allow /32 in a warning context, but not in the main tables)
    lines_with_30 = [line for line in result.stdout.split('\n') if '/30' in line and 'SPLIT:' in line]
    assert len(lines_with_30) == 0, (
        f"Protocol 2 should NOT show '/30' in split tables, "
        f"but found:\n{chr(10).join(lines_with_30)}"
    )


def test_protocol_2_no_preknown_facts_table():
    """Test that Protocol 2 does not print a PRE-KNOWN FACTS table (all facts are novel)."""
    result = subprocess.run(
        [sys.executable, str(COMPILE_RESULTS), "--protocol", "2"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, f"compile_results.py --protocol 2 failed:\n{result.stderr}"
    
    # Protocol 2 should NOT have a "PRE-KNOWN FACTS" section
    assert "PRE-KNOWN FACTS" not in result.stdout, (
        "Protocol 2 should not show PRE-KNOWN FACTS table (all 15 facts are novel), "
        f"but output contained it:\n{result.stdout}"
    )


@pytest.mark.skip(reason="Protocol 1 runs removed, only Protocol 2+ runs remain")
def test_protocol_1_has_preknown_facts_table():
    """Test that Protocol 1 DOES print a PRE-KNOWN FACTS table (3 facts with prior accuracy > 0)."""
    result = subprocess.run(
        [sys.executable, str(COMPILE_RESULTS), "--protocol", "1"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, f"compile_results.py --protocol 1 failed:\n{result.stderr}"
    
    # Protocol 1 should have a "PRE-KNOWN FACTS" section
    assert "PRE-KNOWN FACTS" in result.stdout, (
        "Protocol 1 should show PRE-KNOWN FACTS table (3 facts with prior knowledge), "
        f"but it was missing from output"
    )
    
    # Should show 3 facts, 6 questions
    assert "PRE-KNOWN FACTS (3 facts, prior accuracy > 0%) (6 questions)" in result.stdout, (
        "Protocol 1 PRE-KNOWN FACTS header should show '3 facts' and '6 questions'"
    )


def test_protocol_3_question_count():
    """Test that Protocol 3 uses P2 pool: 75 questions (15 facts × 5 questions)."""
    result = subprocess.run(
        [sys.executable, str(COMPILE_RESULTS), "--protocol", "3"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, f"compile_results.py --protocol 3 failed:\n{result.stderr}"
    
    # Protocol 3 uses P2 pool, so should show "75 questions"
    assert "75 questions" in result.stdout, (
        "Protocol 3 (using P2 pool) should show '75 questions', "
        f"but output was:\n{result.stdout[:500]}"
    )
    
    # Check that question counts in table are out of 75
    assert "/75" in result.stdout, (
        "Protocol 3 should show question counts as 'N/75', "
        f"but output was:\n{result.stdout[:500]}"
    )


if __name__ == "__main__":
    test_protocol_1_question_count()
    test_protocol_2_question_count()
    test_protocol_2_no_preknown_facts_table()
    test_protocol_1_has_preknown_facts_table()
    test_protocol_3_question_count()
    print("All tests passed!")
