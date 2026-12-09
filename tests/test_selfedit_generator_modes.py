"""
tests/test_selfedit_generator_modes.py

Tests for self_edit_generator config key: "current" vs "base"
Real tests that call the actual _self_edit_generate method.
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
from peft import get_peft_model, LoraConfig, TaskType


@pytest.fixture
def tiny_qwen2_model():
    """Tiny Qwen2 model for fast tests."""
    config = Qwen2Config(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=1000
    )
    return AutoModelForCausalLM.from_config(config)


@pytest.fixture
def tokenizer():
    """Real tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct')
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def test_pertask_base_mode_uses_unadapted_model(tiny_qwen2_model, tokenizer):
    """PerTask: 'base' mode excludes all adapters, 'current' doesn't."""
    model = tiny_qwen2_model
    
    # Create wrapper with 2 adapters
    wrapper = MultiAdapterLoRAModel(
        model=model,
        target_modules=['q_proj'],
        rank=4,
        alpha=8
    )
    
    wrapper.add_adapter(1)
    wrapper.add_adapter(2)
    
    # Set non-zero weights so adapters actually affect output
    for layer in wrapper.lora_layers.values():
        layer.adapters[1].B.data = torch.randn_like(layer.adapters[1].B.data) * 0.1
        layer.adapters[2].B.data = torch.randn_like(layer.adapters[2].B.data) * 0.1
    
    wrapper.set_current_adapter(2)
    
    # Build PerTaskOLoRASEALLoop object manually
    loop = object.__new__(PerTaskOLoRASEALLoop)
    loop.model = model
    loop.tokenizer = tokenizer
    loop.lora_wrapper = wrapper
    loop.device = "cpu"
    
    # Test that "base" mode excludes all adapters
    loop.config = {"self_edit_generator": "base"}
    
    # Before calling _self_edit_generate, no exclusion
    wrapper.set_excluded_adapters([])
    layer = wrapper.lora_layers['model.layers.0.self_attn.q_proj']
    assert layer.excluded_adapters == set()
    
    # Mock generate to avoid tokenizer issues and check exclusion state inside try block
    exclusion_during_generate = None
    def mock_generate(*args, **kwargs):
        nonlocal exclusion_during_generate
        exclusion_during_generate = layer.excluded_adapters.copy()
        # Return minimal output
        input_ids = kwargs.get('input_ids', args[0] if args else None)
        if input_ids is None:
            # Fallback for different call signatures
            for k,v in kwargs.items():
                if isinstance(v, torch.Tensor) and v.dim() == 2:
                    input_ids = v
                    break
        if input_ids is None:
            input_ids = torch.zeros((1, 10), dtype=torch.long)
        # Return same input (minimal valid output)
        return input_ids
    
    original_generate = model.generate
    model.generate = mock_generate
    
    try:
        loop._self_edit_generate("Test passage.", "Test Title")
    finally:
        model.generate = original_generate
    
    # During generation with "base", all adapters should have been excluded
    assert exclusion_during_generate == {1, 2}, f"Expected {{1, 2}}, got {exclusion_during_generate}"
    
    # After generation, exclusion should be restored (was empty)
    assert layer.excluded_adapters == set(), f"Expected empty set after restore, got {layer.excluded_adapters}"
    
    # Now test "current" mode doesn't exclude
    loop.config = {"self_edit_generator": "current"}
    wrapper.set_excluded_adapters([])
    
    exclusion_during_generate = None
    model.generate = mock_generate
    
    try:
        loop._self_edit_generate("Test passage.", "Test Title")
    finally:
        model.generate = original_generate
    
    # During generation with "current", no adapters should be excluded
    assert exclusion_during_generate == set(), f"Expected empty set with current mode, got {exclusion_during_generate}"


def test_replay_base_mode_uses_unadapted_model(tiny_qwen2_model, tokenizer):
    """Replay: 'base' mode output equals model with LoRA weights zeroed, 'current' differs."""
    base_model = tiny_qwen2_model
    
    # Create PEFT model with LoRA
    lora_config = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj"],
        lora_dropout=0.05,
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )
    peft_model = get_peft_model(base_model, lora_config)
    
    # Set non-zero LoRA weights with fixed seed
    torch.manual_seed(42)
    for name, param in peft_model.named_parameters():
        if 'lora_B' in name:
            param.data = torch.randn_like(param.data) * 0.1
        if 'lora_A' in name:
            param.data = torch.randn_like(param.data) * 0.1
    
    # Build ReplayLoRASEALLoop object manually
    loop = object.__new__(ReplayLoRASEALLoop)
    loop.model = peft_model
    loop.base_model = base_model
    loop.tokenizer = tokenizer
    loop.device = "cpu"
    
    # Fixed test input
    torch.manual_seed(100)
    x_test_fixed = torch.randn(1, 10, 128)
    
    # Test that "base" mode disables adapters during generation
    loop.config = {"self_edit_generator": "base"}
    
    forward_output_during_base = None
    def mock_generate_base(*args, **kwargs):
        nonlocal forward_output_during_base
        # Find q_proj and capture its output during generation
        for name, module in peft_model.named_modules():
            if 'q_proj' in name and hasattr(module, 'forward'):
                forward_output_during_base = module(x_test_fixed.clone()).detach()
                break
        
        # Return minimal valid output
        input_ids = kwargs.get('input_ids', args[0] if args else None)
        if input_ids is None:
            for k,v in kwargs.items():
                if isinstance(v, torch.Tensor) and v.dim() == 2:
                    input_ids = v
                    break
        if input_ids is None:
            input_ids = torch.zeros((1, 10), dtype=torch.long)
        return input_ids
    
    original_generate = peft_model.generate
    peft_model.generate = mock_generate_base
    
    try:
        loop._self_edit_generate("Test passage.", "Test Title")
    finally:
        peft_model.generate = original_generate
    
    assert forward_output_during_base is not None, "Forward not recorded during base mode"
    
    # Now test "current" mode uses adapters
    loop.config = {"self_edit_generator": "current"}
    
    forward_output_during_current = None
    def mock_generate_current(*args, **kwargs):
        nonlocal forward_output_during_current
        for name, module in peft_model.named_modules():
            if 'q_proj' in name and hasattr(module, 'forward'):
                forward_output_during_current = module(x_test_fixed.clone()).detach()
                break
        
        input_ids = kwargs.get('input_ids', args[0] if args else None)
        if input_ids is None:
            for k,v in kwargs.items():
                if isinstance(v, torch.Tensor) and v.dim() == 2:
                    input_ids = v
                    break
        if input_ids is None:
            input_ids = torch.zeros((1, 10), dtype=torch.long)
        return input_ids
    
    peft_model.generate = mock_generate_current
    
    try:
        loop._self_edit_generate("Test passage.", "Test Title")
    finally:
        peft_model.generate = original_generate
    
    assert forward_output_during_current is not None, "Forward not recorded during current mode"
    
    # Base and current should differ (adapters disabled vs enabled)
    assert not torch.allclose(forward_output_during_base, forward_output_during_current, atol=1e-5), \
        "Base mode output should differ from current mode (adapters should have effect)"
    
    # Manually zero adapter weights and verify base mode output matches
    saved_lora_weights = {}
    for name, param in peft_model.named_parameters():
        if 'lora_A' in name or 'lora_B' in name:
            saved_lora_weights[name] = param.data.clone()
            param.data.zero_()
    
    # Forward with zeroed adapters
    peft_model.eval()
    with torch.no_grad():
        for name, module in peft_model.named_modules():
            if 'q_proj' in name and hasattr(module, 'forward'):
                zeroed_output = module(x_test_fixed.clone()).detach()
                break
    
    # Restore adapter weights
    for name, param in peft_model.named_parameters():
        if name in saved_lora_weights:
            param.data.copy_(saved_lora_weights[name])
    
    # Base mode should equal zeroed adapters
    assert torch.allclose(forward_output_during_base, zeroed_output, atol=1e-5), \
        "Base mode output should equal output with manually zeroed adapter weights"
    
    # After generation, next forward should match current mode (adapters restored)
    with torch.no_grad():
        for name, module in peft_model.named_modules():
            if 'q_proj' in name and hasattr(module, 'forward'):
                out_after_restore = module(x_test_fixed.clone()).detach()
                break
    
    assert torch.allclose(out_after_restore, forward_output_during_current, atol=1e-5), \
        "State not properly restored after base mode generation"


def test_pertask_state_restored_after_generation(tiny_qwen2_model, tokenizer):
    """PerTask: After generation, next forward pass matches never-excluded model."""
    model = tiny_qwen2_model
    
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
    
    # Set initial exclusion
    wrapper.set_excluded_adapters([1])
    
    loop = object.__new__(PerTaskOLoRASEALLoop)
    loop.model = model
    loop.tokenizer = tokenizer
    loop.lora_wrapper = wrapper
    loop.device = "cpu"
    loop.config = {"self_edit_generator": "base"}
    
    # Mock generate
    def mock_generate(*args, **kwargs):
        input_ids = kwargs.get('input_ids', args[0] if args else None)
        if input_ids is None:
            for k,v in kwargs.items():
                if isinstance(v, torch.Tensor) and v.dim() == 2:
                    input_ids = v
                    break
        if input_ids is None:
            input_ids = torch.zeros((1, 10), dtype=torch.long)
        return input_ids
    
    original_generate = model.generate
    model.generate = mock_generate
    
    try:
        # Generate (should exclude all, then restore to [1])
        loop._self_edit_generate("Test passage.", "Test Title")
    finally:
        model.generate = original_generate
    
    # Check exclusion state restored
    layer = wrapper.lora_layers['model.layers.0.self_attn.q_proj']
    assert layer.excluded_adapters == {1}, f"Expected {{1}}, got {layer.excluded_adapters}"
    
    # Next forward should match never-excluded with [1] excluded
    x = torch.randn(1, 10, 128)
    out_after = layer(x)
    
    # Compare with fresh model that never had base mode
    wrapper2 = MultiAdapterLoRAModel(
        model=AutoModelForCausalLM.from_config(model.config),
        target_modules=['q_proj'],
        rank=4,
        alpha=8
    )
    wrapper2.add_adapter(1)
    wrapper2.add_adapter(2)
    
    # Copy weights
    layer2 = wrapper2.lora_layers['model.layers.0.self_attn.q_proj']
    layer2.adapters[1].A.data = layer.adapters[1].A.data.clone()
    layer2.adapters[1].B.data = layer.adapters[1].B.data.clone()
    layer2.adapters[2].A.data = layer.adapters[2].A.data.clone()
    layer2.adapters[2].B.data = layer.adapters[2].B.data.clone()
    layer2.base_layer.weight.data = layer.base_layer.weight.data.clone()
    if layer.base_layer.bias is not None:
        layer2.base_layer.bias.data = layer.base_layer.bias.data.clone()
    
    wrapper2.set_current_adapter(2)
    wrapper2.set_excluded_adapters([1])
    
    out_never = layer2(x)
    
    assert torch.allclose(out_after, out_never, atol=1e-5), "State not properly restored"


def test_exception_during_generation_restores_state(tiny_qwen2_model, tokenizer):
    """PerTask: Exception during generation still restores adapter state."""
    model = tiny_qwen2_model
    
    wrapper = MultiAdapterLoRAModel(
        model=model,
        target_modules=['q_proj'],
        rank=4,
        alpha=8
    )
    
    wrapper.add_adapter(1)
    wrapper.set_current_adapter(1)
    
    loop = object.__new__(PerTaskOLoRASEALLoop)
    loop.model = model
    loop.tokenizer = tokenizer
    loop.lora_wrapper = wrapper
    loop.device = "cpu"
    loop.config = {"self_edit_generator": "base", "self_edit_max_new_tokens": 10}
    
    # Set initial exclusion
    wrapper.set_excluded_adapters([])
    
    # Monkey-patch generate to raise an exception
    original_generate = model.generate
    def raise_error(*args, **kwargs):
        raise RuntimeError("Test exception")
    model.generate = raise_error
    
    try:
        loop._self_edit_generate("Test passage.", "Test Title")
        assert False, "Should have raised RuntimeError"
    except RuntimeError as e:
        assert str(e) == "Test exception"
    
    # Restore generate
    model.generate = original_generate
    
    # Check state was restored (should be empty set)
    layer = wrapper.lora_layers['model.layers.0.self_attn.q_proj']
    assert layer.excluded_adapters == set(), f"Expected empty set, got {layer.excluded_adapters}"


def test_unsupported_model_raises_error(tokenizer):
    """Base mode with neither wrapper nor PEFT model raises descriptive error."""
    # Create a plain model (no wrapper, not PEFT)
    config = Qwen2Config(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=1000
    )
    model = AutoModelForCausalLM.from_config(config)
    
    loop = object.__new__(PerTaskOLoRASEALLoop)
    loop.model = model
    loop.tokenizer = tokenizer
    loop.device = "cpu"
    loop.config = {"self_edit_generator": "base", "self_edit_max_new_tokens": 10}
    
    with pytest.raises(RuntimeError) as exc_info:
        loop._self_edit_generate("Test passage.", "Test Title")
    
    assert "self_edit_generator='base' requires either lora_wrapper" in str(exc_info.value)
