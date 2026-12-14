"""
tests/test_make_manifest.py

Test manifest generation with 3-folder fixture.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_manifest_with_incomplete(tmp_path):
    """
    Test manifest with 3 runs: 2 complete, 1 incomplete.
    """
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    
    # Complete run 1
    run1 = results_dir / "C3b_seed42_20261203"
    run1.mkdir()
    (run1 / "run_log.json").write_text(json.dumps({
        "run_id": "C3b_seed42",
        "config": {"seed": 42, "protocol_version": 3},
        "steps": {str(i): {"qa_correct": {"fact_001": [1, 1, 1, 1, 1]}} for i in range(15)},
        "end_time": "2026-12-03T12:00:00"
    }))
    
    # Complete run 2
    run2 = results_dir / "C4b_seed7_20261204"
    run2.mkdir()
    (run2 / "run_log.json").write_text(json.dumps({
        "run_id": "C4b_seed7",
        "config": {"seed": 7, "protocol_version": 3},
        "steps": {str(i): {"qa_correct": {"fact_001": [1, 0, 1, 0, 1]}} for i in range(15)},
        "end_time": "2026-12-04T12:00:00"
    }))
    
    # Incomplete run (no end_time)
    run3 = results_dir / "C7b_seed123_20261205"
    run3.mkdir()
    (run3 / "run_log.json").write_text(json.dumps({
        "run_id": "C7b_seed123",
        "config": {"seed": 123, "protocol_version": 3},
        "steps": {str(i): {"qa_correct": {"fact_001": [0, 0, 0, 0, 0]}} for i in range(10)}
    }))
    
    # Run manifest generation
    import tools.make_manifest as mm
    original_root = mm.ROOT
    mm.ROOT = tmp_path
    
    try:
        mm.main()
        
        manifest_path = tmp_path / "docs" / "RESULTS_MANIFEST.md"
        assert manifest_path.exists(), "Manifest file not created"
        
        content = manifest_path.read_text()
        
        # Check headers
        assert "Config" in content
        assert "Seed" in content
        assert "EXCLUDED" in content
        
        # Check run 1 (complete, 15 steps)
        assert "C3b_seed42" in content or "C3b" in content
        assert "42" in content
        
        # Check run 3 (incomplete, marked EXCLUDED)
        lines = content.split("\n")
        c7b_line = [l for l in lines if "C7b" in l and "123" in l]
        assert len(c7b_line) > 0, "C7b run not found in manifest"
        assert "EXCLUDED" in c7b_line[0], "Incomplete run not marked EXCLUDED"
        
        print("✓ Manifest generation test passed")
        print(f"  Generated {len([l for l in lines if '|' in l and 'Config' not in l])} rows")
        
    finally:
        mm.ROOT = original_root


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        test_manifest_with_incomplete(Path(tmpdir))
    print("\nManifest test passed!")
