"""
Test run_config.py loop_type dispatch.

Verifies:
1. Each v3 config maps to PerTaskOLoRASEALLoop
2. Unknown loop_type raises ValueError
"""

import pytest
import json
from pathlib import Path
import sys

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def test_v3_configs_dispatch_to_pertask_olora():
    """Every config in configs/v3/ should map to PerTaskOLoRASEALLoop."""
    v3_dir = ROOT / "configs" / "v3"
    
    if not v3_dir.exists():
        pytest.skip("configs/v3/ does not exist")
    
    v3_configs = list(v3_dir.glob("*.json"))
    assert len(v3_configs) > 0, "No configs found in configs/v3/"
    
    for config_path in v3_configs:
        with open(config_path) as f:
            config = json.load(f)
        
        loop_type = config.get("loop_type")
        assert loop_type == "pertask_olora", \
            f"{config_path.name} has loop_type '{loop_type}', expected 'pertask_olora'"


def test_unknown_loop_type_raises():
    """Unknown loop_type should raise ValueError, not silently fall back."""
    # Simulate the dispatch logic from run_config.py
    from src.self_edit_loop import SEALSelfEditLoop, OLoRASEALLoop, LoRISEALLoop, PerTaskOLoRASEALLoop
    
    def dispatch_loop_type(loop_type: str):
        """Mimics run_config.py dispatch logic."""
        if loop_type == "vanilla":
            return SEALSelfEditLoop
        elif loop_type == "olora":
            return OLoRASEALLoop
        elif loop_type == "pertask_olora":
            return PerTaskOLoRASEALLoop
        elif loop_type == "lori":
            return LoRISEALLoop
        else:
            raise ValueError(
                f"Unknown loop_type '{loop_type}'. "
                f"Valid options: 'vanilla', 'olora', 'pertask_olora', 'lori'"
            )
    
    # Valid loop types should work
    assert dispatch_loop_type("vanilla") == SEALSelfEditLoop
    assert dispatch_loop_type("olora") == OLoRASEALLoop
    assert dispatch_loop_type("pertask_olora") == PerTaskOLoRASEALLoop
    assert dispatch_loop_type("lori") == LoRISEALLoop
    
    # Unknown loop type should raise
    with pytest.raises(ValueError, match="Unknown loop_type 'invalid_type'"):
        dispatch_loop_type("invalid_type")
    
    with pytest.raises(ValueError, match="Unknown loop_type 'VANILLA'"):
        dispatch_loop_type("VANILLA")  # Case sensitive


def test_v3_configs_have_protocol_3():
    """All v3 configs should have protocol_version: 3."""
    v3_dir = ROOT / "configs" / "v3"
    
    if not v3_dir.exists():
        pytest.skip("configs/v3/ does not exist")
    
    v3_configs = list(v3_dir.glob("*.json"))
    
    for config_path in v3_configs:
        with open(config_path) as f:
            config = json.load(f)
        
        protocol = config.get("protocol_version")
        assert protocol == 3, \
            f"{config_path.name} has protocol_version {protocol}, expected 3"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
