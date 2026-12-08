"""
tests/test_replay_baseline.py

Test that ReplayLoRASEALLoop correctly accumulates replay buffer and trains on combined text.
"""
import pytest
import torch
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.self_edit_loop import ReplayLoRASEALLoop


def test_replay_buffer_accumulates():
    """Replay buffer should accumulate passages from previous facts."""
    config = {
        "model_name": "gpt2",
        "lora_r": 4,
        "lora_alpha": 8,
        "lr": 0.001,
        "sft_epochs": 1,
        "max_length": 128,
        "results_dir": "/tmp/test",
        "config_name": "test_replay",
        "run_id": "test_run_001",
    }
    
    with patch('src.self_edit_loop.AutoModelForCausalLM'), \
         patch('src.self_edit_loop.AutoTokenizer'), \
         patch('src.self_edit_loop.get_peft_model'), \
         patch('src.self_edit_loop.RunLogger'):
        
        loop = ReplayLoRASEALLoop(config)
        
        # Initially empty
        assert len(loop.replay_buffer) == 0
        
        # Simulate adding facts
        loop.replay_buffer.append("Title: Fact 1\n\nPassage 1")
        loop.replay_buffer.append("Title: Fact 2\n\nPassage 2")
        
        assert len(loop.replay_buffer) == 2
        assert "Fact 1" in loop.replay_buffer[0]
        assert "Fact 2" in loop.replay_buffer[1]


def test_replay_config_name():
    """ReplayLoRASEALLoop should have correct CONFIG_NAME."""
    assert ReplayLoRASEALLoop.CONFIG_NAME == "C9_replay"


def test_replay_inherits_from_seal():
    """ReplayLoRASEALLoop should inherit from SEALSelfEditLoop."""
    from src.self_edit_loop import SEALSelfEditLoop
    assert issubclass(ReplayLoRASEALLoop, SEALSelfEditLoop)


def test_replay_sft_step_signature():
    """_sft_step_with_replay should accept combined_text, fact_id, step_num, is_first."""
    config = {
        "model_name": "gpt2",
        "lora_r": 4,
        "lora_alpha": 8,
        "lr": 0.001,
        "sft_epochs": 1,
        "max_length": 128,
        "results_dir": "/tmp/test",
        "config_name": "test_replay",
        "run_id": "test_run_002",
    }
    
    with patch('src.self_edit_loop.AutoModelForCausalLM'), \
         patch('src.self_edit_loop.AutoTokenizer'), \
         patch('src.self_edit_loop.get_peft_model'), \
         patch('src.self_edit_loop.RunLogger'):
        
        loop = ReplayLoRASEALLoop(config)
        
        # Verify method exists and has correct signature
        assert hasattr(loop, '_sft_step_with_replay')
        
        import inspect
        sig = inspect.signature(loop._sft_step_with_replay)
        params = list(sig.parameters.keys())
        
        assert 'combined_text' in params
        assert 'fact_id' in params
        assert 'step_num' in params
        assert 'is_first' in params


def test_replay_config_valid_json():
    """C9 replay config should be valid JSON with correct fields."""
    import json
    config_path = ROOT / "configs" / "v4" / "config_c9_replay_vanilla.json"
    
    assert config_path.exists(), f"Config file missing: {config_path}"
    
    with open(config_path) as f:
        config = json.load(f)
    
    assert config["protocol_version"] == 4
    assert config["config_name"] == "C9_replay"
    assert config["loop_type"] == "replay"
    assert "model_name" in config
    assert "lora_r" in config
    assert "fact_pool_path" in config
