"""
tests/test_c11_config.py

Test that C11_replay config has protocol_version 4 and matches C4b training settings.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_c11_config_protocol_and_settings():
    """
    Verify C11_replay config:
    1. Has protocol_version == 4
    2. Matches C4b training settings (lr, epochs, lora_r, lora_alpha, eval_match, model)
    """
    # Load C11 config
    c11_path = ROOT / "configs" / "v4" / "config_c11_replay.json"
    assert c11_path.exists(), f"C11 config not found at {c11_path}"
    
    with open(c11_path) as f:
        c11 = json.load(f)
    
    # Load C4b config for comparison
    c4b_path = ROOT / "configs" / "v3" / "config_c4b_olora_selfgen_pertask.json"
    assert c4b_path.exists(), f"C4b config not found at {c4b_path}"
    
    with open(c4b_path) as f:
        c4b = json.load(f)
    
    print("\n=== Testing C11_replay config ===")
    
    # 1. Verify protocol_version == 4
    assert "protocol_version" in c11, "protocol_version missing from C11 config"
    assert c11["protocol_version"] == 4, f"Expected protocol_version 4, got {c11['protocol_version']}"
    print(f"[OK] protocol_version: {c11['protocol_version']}")
    
    # 2. Verify training settings match C4b
    training_keys = {
        "lr": 0.001,
        "sft_epochs": 10,
        "lora_r": 16,
        "lora_alpha": 32,
        "eval_match": "strict",
        "model_name": "Qwen/Qwen2.5-1.5B-Instruct",
    }
    
    for key, expected_value in training_keys.items():
        assert key in c11, f"{key} missing from C11 config"
        assert key in c4b, f"{key} missing from C4b config (reference)"
        
        c11_value = c11[key]
        c4b_value = c4b[key]
        
        # Both must match expected value
        assert c11_value == expected_value, \
            f"C11 {key}: expected {expected_value}, got {c11_value}"
        assert c4b_value == expected_value, \
            f"C4b {key}: expected {expected_value}, got {c4b_value}"
        
        print(f"[OK] {key}: {c11_value} (matches C4b)")
    
    # Verify max_length separately (C4b may not have it)
    assert "max_length" in c11, "max_length missing from C11 config"
    assert c11["max_length"] == 512, f"Expected max_length 512, got {c11['max_length']}"
    print(f"[OK] max_length: {c11['max_length']}")
    
    # 3. Verify other required keys
    required_keys = [
        "config_name",
        "loop_type",
        "curriculum",
        "fact_pool_path",
        "baseline_accuracy_path",
        "synthetic_mode",
        "learning_gate",
    ]
    
    for key in required_keys:
        assert key in c11, f"{key} missing from C11 config"
        print(f"[OK] {key}: {c11[key]}")
    
    # Verify config_name
    assert c11["config_name"] == "C11_replay", \
        f"Expected config_name 'C11_replay', got '{c11['config_name']}'"
    
    # Verify loop_type
    assert c11["loop_type"] == "replay", \
        f"Expected loop_type 'replay', got '{c11['loop_type']}'"
    
    print(f"\n[OK] All settings verified")


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v", "-s"])
