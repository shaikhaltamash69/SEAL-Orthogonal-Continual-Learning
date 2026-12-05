"""
tests/test_config_v2_v3_parity.py

Ensures v3 configs preserve curriculum settings from their v2 counterparts.
"""
import json
import os
import pytest


# Allowed differences between v2 and v3 configs
ALLOWED_DIFFS = {
    "protocol_version",      # v2 -> v3
    "config_name",           # C4 -> C4b, etc.
    "description",           # text changes
    "loop_type",             # olora -> pertask_olora
    "olora_mode",            # new in v3
    "fact_pool_path",        # path changes
    "baseline_accuracy_path",  # path changes
    "lora_target_modules",   # may be added in v3
    "max_candidates",        # may be dropped in v3 if default
}


def load_config(path):
    """Load a JSON config file."""
    with open(path) as f:
        return json.load(f)


def test_c4b_matches_c4_curriculum():
    """C4b (v3) must preserve C4 (v2) self-generated curriculum settings."""
    v2_path = "configs/v2/config_c4_olora_selfgen.json"
    v3_path = "configs/v3/config_c4b_olora_selfgen_pertask.json"
    
    if not os.path.exists(v2_path):
        pytest.skip(f"{v2_path} not found")
    if not os.path.exists(v3_path):
        pytest.skip(f"{v3_path} not found")
    
    v2 = load_config(v2_path)
    v3 = load_config(v3_path)
    
    # Check curriculum type
    assert v3.get("curriculum") == "self_generated", \
        f"C4b curriculum must be 'self_generated', got '{v3.get('curriculum')}'"
    
    # Check all self-gen settings match
    selfgen_keys = [
        "selection_mode",
        "selection_method", 
        "shuffle_candidates",
        "fallback_policy",
        "curriculum_temperature",
    ]
    
    for key in selfgen_keys:
        v2_val = v2.get(key)
        v3_val = v3.get(key)
        assert v3_val == v2_val, \
            f"C4b '{key}' mismatch: v2={v2_val}, v3={v3_val}"
    
    # Check other curriculum-agnostic settings match (excluding allowed diffs)
    for key in v2:
        if key in ALLOWED_DIFFS or key in selfgen_keys:
            continue
        assert v3.get(key) == v2[key], \
            f"C4b non-curriculum setting '{key}' differs: v2={v2[key]}, v3={v3.get(key)}"


def test_c7b_matches_c7_curriculum():
    """C7b (v3) must preserve C7 (v2) random curriculum settings."""
    v2_path = "configs/v2/config_c7_olora_random.json"
    v3_path = "configs/v3/config_c7b_olora_random_pertask.json"
    
    if not os.path.exists(v2_path):
        pytest.skip(f"{v2_path} not found")
    if not os.path.exists(v3_path):
        pytest.skip(f"{v3_path} not found")
    
    v2 = load_config(v2_path)
    v3 = load_config(v3_path)
    
    # Check curriculum type
    assert v3.get("curriculum") == "random", \
        f"C7b curriculum must be 'random', got '{v3.get('curriculum')}'"
    
    # Random curriculum has no extra settings, check core settings match
    for key in v2:
        if key in ALLOWED_DIFFS:
            continue
        assert v3.get(key) == v2[key], \
            f"C7b setting '{key}' differs: v2={v2[key]}, v3={v3.get(key)}"


def test_c8b_matches_c8_curriculum():
    """C8b (v3) must preserve C8 (v2) dispersed curriculum settings."""
    v2_path = "configs/v2/config_c8_olora_dispersed.json"
    v3_path = "configs/v3/config_c8b_olora_dispersed_pertask.json"
    
    if not os.path.exists(v2_path):
        pytest.skip(f"{v2_path} not found")
    if not os.path.exists(v3_path):
        pytest.skip(f"{v3_path} not found")
    
    v2 = load_config(v2_path)
    v3 = load_config(v3_path)
    
    # Check curriculum type
    assert v3.get("curriculum") == "dispersed", \
        f"C8b curriculum must be 'dispersed', got '{v3.get('curriculum')}'"
    
    # Dispersed curriculum has no extra settings, check core settings match
    for key in v2:
        if key in ALLOWED_DIFFS:
            continue
        assert v3.get(key) == v2[key], \
            f"C8b setting '{key}' differs: v2={v2[key]}, v3={v3.get(key)}"


def test_all_v3_configs_have_valid_curriculum():
    """Every v3 config must use a curriculum type accepted by run_config.py."""
    v3_dir = "configs/v3"
    if not os.path.exists(v3_dir):
        pytest.skip(f"{v3_dir} not found")
    
    VALID_CURRICULUM_TYPES = ["planned", "random", "dispersed", "self_generated"]
    
    v3_configs = [f for f in os.listdir(v3_dir) if f.endswith(".json")]
    assert len(v3_configs) > 0, "No v3 configs found"
    
    for config_file in v3_configs:
        config_path = os.path.join(v3_dir, config_file)
        config = load_config(config_path)
        curriculum = config.get("curriculum")
        
        assert curriculum in VALID_CURRICULUM_TYPES, \
            f"{config_file}: invalid curriculum '{curriculum}'. " \
            f"Valid: {VALID_CURRICULUM_TYPES}"


def test_c4b_curriculum_name_is_valid():
    """Explicit test: C4b uses 'self_generated', not 'selfgen'."""
    v3_path = "configs/v3/config_c4b_olora_selfgen_pertask.json"
    
    if not os.path.exists(v3_path):
        pytest.skip(f"{v3_path} not found")
    
    config = load_config(v3_path)
    assert config.get("curriculum") == "self_generated", \
        f"C4b must use 'self_generated', not '{config.get('curriculum')}'"
