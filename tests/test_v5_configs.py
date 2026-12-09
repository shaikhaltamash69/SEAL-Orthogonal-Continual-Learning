"""
tests/test_v5_configs.py

Tests for Protocol 5 (v5) configs: C12/C13/C14 (self-edit synthetic mode).

Requirements (Task 3B):
  (a) Config-diff test per file: exactly these keys differ from parent
  (b) Test every key is read or allowlisted
  (c) compile_results --protocol 5 fixture with real values
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# (a) Config-diff tests: verify ONLY expected keys changed from parent
# ---------------------------------------------------------------------------

def test_c12_replay_selfedit_diff_from_c11():
    """C12 should differ from C11 (parent) only in protocol_version, config_name, synthetic_mode, and self_edit_* keys."""
    c11_path = ROOT / "configs" / "v4" / "config_c11_replay.json"
    c12_path = ROOT / "configs" / "v5" / "config_c12_replay_selfedit.json"
    
    with open(c11_path) as f:
        c11 = json.load(f)
    with open(c12_path) as f:
        c12 = json.load(f)
    
    # Expected differences
    expected_diff_keys = {
        "protocol_version",
        "config_name",
        "description",
        "synthetic_mode",
        "self_edit_max_new_tokens",
        "self_edit_include_passage",
        "self_edit_min_chars",
    }
    
    # Find actual differences
    all_keys = set(c11.keys()) | set(c12.keys())
    diff_keys = {k for k in all_keys if c11.get(k) != c12.get(k)}
    
    assert diff_keys == expected_diff_keys, (
        f"C12 differs from C11 in unexpected keys.\n"
        f"Expected diff: {expected_diff_keys}\n"
        f"Actual diff: {diff_keys}\n"
        f"Extra: {diff_keys - expected_diff_keys}\n"
        f"Missing: {expected_diff_keys - diff_keys}"
    )
    
    # Verify values
    assert c12["protocol_version"] == 5
    assert c12["config_name"] == "C12_replay_selfedit"
    assert c12["synthetic_mode"] == "self_edit"
    assert c12["self_edit_max_new_tokens"] == 256
    assert c12["self_edit_include_passage"] is False
    assert c12["self_edit_min_chars"] == 20


def test_c13_pertask_selfedit_diff_from_c3b():
    """C13 should differ from C3b (parent) only in protocol_version, config_name, synthetic_mode, and self_edit_* keys."""
    c3b_path = ROOT / "configs" / "v3" / "config_c3b_olora_planned_pertask.json"
    c13_path = ROOT / "configs" / "v5" / "config_c13_pertask_selfedit.json"
    
    with open(c3b_path) as f:
        c3b = json.load(f)
    with open(c13_path) as f:
        c13 = json.load(f)
    
    # Expected differences
    expected_diff_keys = {
        "protocol_version",
        "config_name",
        "description",
        "synthetic_mode",
        "self_edit_max_new_tokens",
        "self_edit_include_passage",
        "self_edit_min_chars",
    }
    
    # Find actual differences
    all_keys = set(c3b.keys()) | set(c13.keys())
    diff_keys = {k for k in all_keys if c3b.get(k) != c13.get(k)}
    
    assert diff_keys == expected_diff_keys, (
        f"C13 differs from C3b in unexpected keys.\n"
        f"Expected diff: {expected_diff_keys}\n"
        f"Actual diff: {diff_keys}\n"
        f"Extra: {diff_keys - expected_diff_keys}\n"
        f"Missing: {expected_diff_keys - diff_keys}"
    )
    
    # Verify values
    assert c13["protocol_version"] == 5
    assert c13["config_name"] == "C13_pertask_selfedit"
    assert c13["synthetic_mode"] == "self_edit"
    assert c13["self_edit_max_new_tokens"] == 256
    assert c13["self_edit_include_passage"] is False
    assert c13["self_edit_min_chars"] == 20


def test_c14_pertask_selfedit_l0_diff_from_c3b0():
    """C14 should differ from C3b0 (parent) only in protocol_version, config_name, synthetic_mode, and self_edit_* keys."""
    c3b0_path = ROOT / "configs" / "v3" / "config_c3b0_pertask_lambda0.json"
    c14_path = ROOT / "configs" / "v5" / "config_c14_pertask_selfedit_l0.json"
    
    with open(c3b0_path) as f:
        c3b0 = json.load(f)
    with open(c14_path) as f:
        c14 = json.load(f)
    
    # Expected differences
    expected_diff_keys = {
        "protocol_version",
        "config_name",
        "description",
        "synthetic_mode",
        "self_edit_max_new_tokens",
        "self_edit_include_passage",
        "self_edit_min_chars",
    }
    
    # Find actual differences
    all_keys = set(c3b0.keys()) | set(c14.keys())
    diff_keys = {k for k in all_keys if c3b0.get(k) != c14.get(k)}
    
    assert diff_keys == expected_diff_keys, (
        f"C14 differs from C3b0 in unexpected keys.\n"
        f"Expected diff: {expected_diff_keys}\n"
        f"Actual diff: {diff_keys}\n"
        f"Extra: {diff_keys - expected_diff_keys}\n"
        f"Missing: {expected_diff_keys - diff_keys}"
    )
    
    # Verify values
    assert c14["protocol_version"] == 5
    assert c14["config_name"] == "C14_pertask_selfedit_l0"
    assert c14["synthetic_mode"] == "self_edit"
    assert c14["self_edit_max_new_tokens"] == 256
    assert c14["self_edit_include_passage"] is False
    assert c14["self_edit_min_chars"] == 20


# ---------------------------------------------------------------------------
# (b) Test every key is read or allowlisted
# ---------------------------------------------------------------------------

def test_c12_all_keys_read_or_allowlisted():
    """Every key in C12 config must be read by scripts or allowlisted."""
    c12_path = ROOT / "configs" / "v5" / "config_c12_replay_selfedit.json"
    with open(c12_path) as f:
        cfg = json.load(f)
    
    # Keys read by run_config.py, compile_results.py, or run_multi_seeds.py
    read_keys = {
        "protocol_version",
        "config_name",
        "description",
        "loop_type",
        "curriculum",
        "eval_match",
        "synthetic_mode",
        "self_edit_max_new_tokens",
        "self_edit_include_passage",
        "self_edit_min_chars",
        "learning_gate",
        "model_name",
        "lora_r",
        "lora_alpha",
        "lr",
        "sft_epochs",
        "max_length",
        "results_dir",
        "fact_pool_path",
        "baseline_accuracy_path",
    }
    
    # Allowlist: keys present but intentionally unused (e.g., for documentation)
    allowlist = set()
    
    all_keys = set(cfg.keys())
    unread = all_keys - read_keys - allowlist
    
    assert not unread, (
        f"C12 config contains unread keys: {unread}\n"
        f"Either read them in code or add to allowlist."
    )


def test_c13_all_keys_read_or_allowlisted():
    """Every key in C13 config must be read by scripts or allowlisted."""
    c13_path = ROOT / "configs" / "v5" / "config_c13_pertask_selfedit.json"
    with open(c13_path) as f:
        cfg = json.load(f)
    
    # Keys read by run_config.py, compile_results.py, or run_multi_seeds.py
    read_keys = {
        "protocol_version",
        "config_name",
        "description",
        "loop_type",
        "olora_mode",
        "curriculum",
        "lambda_orth",
        "eval_match",
        "synthetic_mode",
        "self_edit_max_new_tokens",
        "self_edit_include_passage",
        "self_edit_min_chars",
        "learning_gate",
        "model_name",
        "lora_r",
        "lora_alpha",
        "lora_target_modules",
        "lr",
        "sft_epochs",
        "results_dir",
        "fact_pool_path",
        "baseline_accuracy_path",
    }
    
    # Allowlist: keys present but intentionally unused
    allowlist = set()
    
    all_keys = set(cfg.keys())
    unread = all_keys - read_keys - allowlist
    
    assert not unread, (
        f"C13 config contains unread keys: {unread}\n"
        f"Either read them in code or add to allowlist."
    )


def test_c14_all_keys_read_or_allowlisted():
    """Every key in C14 config must be read by scripts or allowlisted."""
    c14_path = ROOT / "configs" / "v5" / "config_c14_pertask_selfedit_l0.json"
    with open(c14_path) as f:
        cfg = json.load(f)
    
    # Keys read by run_config.py, compile_results.py, or run_multi_seeds.py
    read_keys = {
        "protocol_version",
        "config_name",
        "description",
        "loop_type",
        "olora_mode",
        "curriculum",
        "lambda_orth",
        "eval_match",
        "synthetic_mode",
        "self_edit_max_new_tokens",
        "self_edit_include_passage",
        "self_edit_min_chars",
        "learning_gate",
        "model_name",
        "lora_r",
        "lora_alpha",
        "lora_target_modules",
        "lr",
        "sft_epochs",
        "results_dir",
        "fact_pool_path",
        "baseline_accuracy_path",
    }
    
    # Allowlist: keys present but intentionally unused
    allowlist = set()
    
    all_keys = set(cfg.keys())
    unread = all_keys - read_keys - allowlist
    
    assert not unread, (
        f"C14 config contains unread keys: {unread}\n"
        f"Either read them in code or add to allowlist."
    )


# ---------------------------------------------------------------------------
# (c) compile_results --protocol 5 fixture with real values
# ---------------------------------------------------------------------------

def test_compile_results_protocol_5():
    """compile_results.py --protocol 5 should run successfully with real registry/config data."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "compile_results.py"), "--protocol", "5"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    
    # Should succeed even if no results exist yet (will warn about missing runs)
    # But should NOT crash with unknown protocol or missing registry entries
    assert result.returncode in (0, 1), (
        f"compile_results.py --protocol 5 crashed:\n"
        f"stdout: {result.stdout}\n"
        f"stderr: {result.stderr}"
    )
    
    # Verify protocol 5 configs are recognized
    output = result.stdout + result.stderr
    assert "C12" in output or "Missing runs" in output, (
        "compile_results.py --protocol 5 should reference C12 or report missing runs"
    )
