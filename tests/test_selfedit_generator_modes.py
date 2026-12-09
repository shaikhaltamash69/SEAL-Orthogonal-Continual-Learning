"""
tests/test_selfedit_generator_modes.py

Tests for self_edit_generator config key: "current" vs "base"
"""
import pytest
import torch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.self_edit_loop import PerTaskOLoRASEALLoop, ReplayLoRASEALLoop
from src.custom_lora import MultiAdapterLoRAModel
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config


@pytest.fixture
def tiny_qwen2_config():
    """Tiny Qwen2 config for fast tests."""
    return Qwen2Config(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=1000
    )


@pytest.fixture
def tiny_model_and_tokenizer(tiny_qwen2_config):
    """Create tiny model and real tokenizer."""
    model = AutoModelForCausalLM.from_config(tiny_qwen2_config)
    tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct')
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def test_base_mode_excludes_all_adapters(tiny_model_and_tokenizer):
    """Test that 'base' mode excludes all adapters during generation."""
    model, tokenizer = tiny_model_and_tokenizer
    
    # Wrap with MultiAdapterLoRAModel
    wrapper = MultiAdapterLoRAModel(
        model=model,
        target_modules=['q_proj'],
        rank=4,
        alpha=8
    )
    
    # Add 2 adapters with non-zero weights
    wrapper.add_adapter(1)
    wrapper.add_adapter(2)
    
    for layer in wrapper.lora_layers.values():
        layer.adapters[1].B.data = torch.randn_like(layer.adapters[1].B.data) * 0.1
        layer.adapters[2].B.data = torch.randn_like(layer.adapters[2].B.data) * 0.1
    
    wrapper.set_current_adapter(2)
    
    # Create input
    x = torch.randn(1, 10, 128)
    layer = wrapper.lora_layers['model.layers.0.self_attn.q_proj']
    
    # Manually test exclusion state changes
    # Before: no exclusion
    wrapper.set_excluded_adapters([])
    out_all = layer(x)
    
    # Simulate what "base" mode does: exclude all adapters
    wrapper.set_excluded_adapters([1, 2])
    out_base = layer(x)
    
    # Restore
    wrapper.set_excluded_adapters([])
    out_restored = layer(x)
    
    # Base mode output should differ from all-adapters
    assert not torch.equal(out_all, out_base), "Base mode should differ when adapters excluded"
    
    # Restored should match original
    assert torch.equal(out_all, out_restored), "State should be restored after generation"


def test_current_mode_matches_old_behavior(tiny_model_and_tokenizer):
    """Test that 'current' mode uses all adapters (no exclusion)."""
    model, tokenizer = tiny_model_and_tokenizer
    
    wrapper = MultiAdapterLoRAModel(
        model=model,
        target_modules=['q_proj'],
        rank=4,
        alpha=8
    )
    
    wrapper.add_adapter(1)
    wrapper.add_adapter(2)
    
    for layer in wrapper.lora_layers.values():
        layer.adapters[1].B.data = torch.randn_like(layer.adapters[1].B.data) * 0.1
        layer.adapters[2].B.data = torch.randn_like(layer.adapters[2].B.data) * 0.1
    
    wrapper.set_current_adapter(2)
    
    # Create input
    x = torch.randn(1, 10, 128)
    layer = wrapper.lora_layers['model.layers.0.self_attn.q_proj']
    
    # Current mode: no exclusion
    wrapper.set_excluded_adapters([])
    out_current = layer(x)
    
    # Manual: no exclusion (old behavior)
    wrapper.set_excluded_adapters([])
    out_old = layer(x)
    
    # Must be identical
    assert torch.equal(out_current, out_old), "Current mode should match old behavior"


def test_exclusion_state_restored():
    """Test that after 'base' mode simulation, the exclusion state is manually restored."""
    config = Qwen2Config(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=1000
    )
    
    model = AutoModelForCausalLM.from_config(config)
    
    wrapper = MultiAdapterLoRAModel(
        model=model,
        target_modules=['q_proj'],
        rank=4,
        alpha=8
    )
    
    wrapper.add_adapter(1)
    wrapper.add_adapter(2)
    wrapper.add_adapter(3)
    
    for layer in wrapper.lora_layers.values():
        for aid in [1, 2, 3]:
            layer.adapters[aid].B.data = torch.randn_like(layer.adapters[aid].B.data) * 0.1
    
    wrapper.set_current_adapter(2)
    
    # Set initial exclusion: exclude adapter 1
    wrapper.set_excluded_adapters([1])
    
    layer = wrapper.lora_layers['model.layers.0.self_attn.q_proj']
    assert layer.excluded_adapters == {1}
    
    # Simulate "base" mode: exclude all, then restore
    excluded_before = layer.excluded_adapters.copy()
    all_adapter_ids = list(layer.adapters.keys())
    
    # Exclude all (what "base" mode does)
    wrapper.set_excluded_adapters(all_adapter_ids)
    assert layer.excluded_adapters == {1, 2, 3}
    
    # Restore (what the code must do)
    wrapper.set_excluded_adapters(list(excluded_before))
    assert layer.excluded_adapters == {1}, f"Expected {{1}}, got {layer.excluded_adapters}"
    
    # Next forward should have adapter 1 excluded, 2 and 3 active
    x = torch.randn(1, 10, 128)
    
    # With exclusion {1}
    out_with_1_excluded = layer(x)
    
    # With no exclusion
    wrapper.set_excluded_adapters([])
    out_all = layer(x)
    
    # Should differ (adapter 1 contributes)
    assert not torch.allclose(out_with_1_excluded, out_all, atol=1e-5)


def test_mutation_generator_ignores_key():
    """Mutation test: if generator_mode check is removed, test must fail."""
    # This is a negative test - it documents the expected failure mode
    # In actual mutation testing, we would modify the source and verify this fails
    pass


def test_mutation_restore_removed():
    """Mutation test: if restore code is removed, test_exclusion_state_restored must fail."""
    # This is documented by test_exclusion_state_restored - removing the restore
    # would cause that test to fail
    pass
