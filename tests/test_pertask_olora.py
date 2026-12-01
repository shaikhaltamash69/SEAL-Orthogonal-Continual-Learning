"""
Test suite for per-task O-LoRA implementation (T5).

Tests verify that:
1. Adapters 1..t-1 weights unchanged after training adapter t
2. Base model weights unchanged
3. Exactly one adapter has requires_grad=True
4. Forward pass with frozen adapters differs from base model
5. Orthogonality penalty gradient only flows to current adapter
6. Penalty = 0 when t = 1 (first adapter)
7. Trainable parameter count = one adapter's parameters
"""

import pytest
import torch
import torch.nn as nn
from src.custom_lora import MultiAdapterLoRAModel, MultiAdapterLoRALayer, LoRAAdapter
from src.orthogonality_pertask import PerTaskOLoRAPenalty


@pytest.fixture
def simple_model():
    """Create a simple model with two linear layers."""
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = nn.Linear(10, 20)
            self.layer2 = nn.Linear(20, 10)
        
        def forward(self, x):
            return self.layer2(self.layer1(x))
    
    return SimpleModel()


@pytest.fixture
def lora_model(simple_model):
    """Wrap simple model with MultiAdapterLoRAModel."""
    return MultiAdapterLoRAModel(
        model=simple_model,
        target_modules=["layer1", "layer2"],
        rank=4,
        alpha=8.0
    )


def test_adapter_weights_unchanged_after_training_next(lora_model):
    """Test 1: Adapters 1..t-1 weights unchanged after training adapter t."""
    # Add adapter 1
    lora_model.add_adapter(adapter_id=1)
    lora_model.set_current_adapter(1)
    
    # Save initial weights of adapter 1
    adapter1_weights_initial = {}
    for name, layer in lora_model.lora_layers.items():
        adapter = layer.adapters[1]
        adapter1_weights_initial[f"{name}_A"] = adapter.A.data.clone()
        adapter1_weights_initial[f"{name}_B"] = adapter.B.data.clone()
    
    # Add adapter 2 and train it
    lora_model.add_adapter(adapter_id=2)
    lora_model.set_current_adapter(2)
    
    # Simulate training on adapter 2
    x = torch.randn(2, 10)
    optimizer = torch.optim.SGD([p for p in lora_model.model.parameters() if p.requires_grad], lr=0.01)
    
    for _ in range(5):
        optimizer.zero_grad()
        output = lora_model.model(x)
        loss = output.sum()
        loss.backward()
        optimizer.step()
    
    # Check adapter 1 weights are unchanged
    for name, layer in lora_model.lora_layers.items():
        adapter = layer.adapters[1]
        assert torch.equal(adapter.A.data, adapter1_weights_initial[f"{name}_A"]), \
            f"Adapter 1 A matrix changed in {name}"
        assert torch.equal(adapter.B.data, adapter1_weights_initial[f"{name}_B"]), \
            f"Adapter 1 B matrix changed in {name}"
    
    print("✓ Test 1 passed: Adapter 1 weights unchanged after training adapter 2")


def test_base_model_unchanged(lora_model):
    """Test 2: Base model weights unchanged during adapter training."""
    # Save initial base model weights
    base_weights_initial = {}
    for name, layer in lora_model.lora_layers.items():
        base_weights_initial[name] = layer.base_layer.weight.data.clone()
    
    # Add and train adapter
    lora_model.add_adapter(adapter_id=1)
    lora_model.set_current_adapter(1)
    
    x = torch.randn(2, 10)
    optimizer = torch.optim.SGD([p for p in lora_model.model.parameters() if p.requires_grad], lr=0.01)
    
    for _ in range(5):
        optimizer.zero_grad()
        output = lora_model.model(x)
        loss = output.sum()
        loss.backward()
        optimizer.step()
    
    # Check base model weights unchanged
    for name, layer in lora_model.lora_layers.items():
        assert torch.equal(layer.base_layer.weight.data, base_weights_initial[name]), \
            f"Base model weight changed in {name}"
    
    print("✓ Test 2 passed: Base model weights unchanged")


def test_exactly_one_adapter_trainable(lora_model):
    """Test 3: Exactly one adapter has requires_grad=True."""
    # Add three adapters
    for i in range(1, 4):
        lora_model.add_adapter(adapter_id=i)
    
    # Set adapter 2 as current
    lora_model.set_current_adapter(2)
    
    # Check requires_grad status
    for name, layer in lora_model.lora_layers.items():
        for adapter_id, adapter in layer.adapters.items():
            if adapter_id == 2:
                assert adapter.A.requires_grad, f"Adapter 2 A should be trainable in {name}"
                assert adapter.B.requires_grad, f"Adapter 2 B should be trainable in {name}"
            else:
                assert not adapter.A.requires_grad, f"Adapter {adapter_id} A should be frozen in {name}"
                assert not adapter.B.requires_grad, f"Adapter {adapter_id} B should be frozen in {name}"
    
    print("✓ Test 3 passed: Exactly one adapter trainable")


def test_forward_with_frozen_adapters_differs_from_base(lora_model):
    """Test 4: Forward pass with frozen adapters differs from base model."""
    # Add two adapters
    lora_model.add_adapter(adapter_id=1)
    lora_model.add_adapter(adapter_id=2)
    lora_model.set_current_adapter(2)
    
    # Train adapters (randomize their weights away from zero)
    x = torch.randn(2, 10)
    optimizer = torch.optim.SGD([p for p in lora_model.model.parameters() if p.requires_grad], lr=0.1)
    
    for _ in range(10):
        optimizer.zero_grad()
        output = lora_model.model(x)
        loss = output.sum()
        loss.backward()
        optimizer.step()
    
    # Get output with adapters
    with torch.no_grad():
        output_with_adapters = lora_model.model(x)
    
    # Get base model output (temporarily disable adapters)
    # We'll compute base output by directly calling base layers
    with torch.no_grad():
        base_output = x
        for name, layer in lora_model.lora_layers.items():
            if 'layer1' in name:
                base_output = layer.base_layer(base_output)
        for name, layer in lora_model.lora_layers.items():
            if 'layer2' in name:
                base_output = layer.base_layer(base_output)
    
    # Outputs should differ (adapters contribute)
    assert not torch.allclose(output_with_adapters, base_output, atol=1e-6), \
        "Output with adapters should differ from base model"
    
    print("✓ Test 4 passed: Forward with frozen adapters differs from base")


def test_penalty_gradient_only_to_current_adapter(lora_model):
    """Test 5: Orthogonality penalty gradient only flows to current adapter."""
    # Add two adapters
    lora_model.add_adapter(adapter_id=1)
    lora_model.add_adapter(adapter_id=2)
    lora_model.set_current_adapter(2)
    
    # Compute penalty
    penalty_fn = PerTaskOLoRAPenalty(lam=1.0)
    all_A_matrices = lora_model.get_all_adapter_A_matrices()
    penalty = penalty_fn.compute_penalty(
        current_adapter_id=2,
        all_A_matrices=all_A_matrices
    )
    
    # Zero all gradients
    for param in lora_model.model.parameters():
        if param.grad is not None:
            param.grad.zero_()
    
    # Backward through penalty
    penalty.backward()
    
    # Check gradients
    for name, layer in lora_model.lora_layers.items():
        # Adapter 1 should have no gradient (frozen)
        adapter1 = layer.adapters[1]
        if adapter1.A.grad is not None:
            assert torch.all(adapter1.A.grad == 0), f"Adapter 1 A has non-zero gradient in {name}"
        if adapter1.B.grad is not None:
            assert torch.all(adapter1.B.grad == 0), f"Adapter 1 B has non-zero gradient in {name}"
        
        # Adapter 2 should have gradient (current)
        adapter2 = layer.adapters[2]
        assert adapter2.A.grad is not None, f"Adapter 2 A has no gradient in {name}"
        assert torch.any(adapter2.A.grad != 0), f"Adapter 2 A gradient is all zeros in {name}"
    
    print("✓ Test 5 passed: Penalty gradient only to current adapter")


def test_penalty_zero_for_first_adapter():
    """Test 6: Penalty = 0 when t = 1 (first adapter)."""
    # Create simple penalty function
    penalty_fn = PerTaskOLoRAPenalty(lam=1.0)
    
    # Mock A matrices for first adapter
    all_A_matrices = {
        "layer1": {1: torch.randn(4, 10)},
        "layer2": {1: torch.randn(4, 20)}
    }
    
    penalty = penalty_fn.compute_penalty(
        current_adapter_id=1,
        all_A_matrices=all_A_matrices
    )
    
    assert penalty.item() == 0.0, f"Penalty should be 0 for first adapter, got {penalty.item()}"
    print("✓ Test 6 passed: Penalty = 0 for first adapter")


def test_trainable_param_count_one_adapter(lora_model):
    """Test 7: Trainable parameter count = one adapter's parameters."""
    # Add two adapters
    lora_model.add_adapter(adapter_id=1)
    lora_model.add_adapter(adapter_id=2)
    lora_model.set_current_adapter(2)
    
    # Count trainable parameters
    trainable_params = lora_model.count_trainable_parameters()
    
    # Expected: one adapter per target module
    # Each adapter has A (rank x in_features) + B (out_features x rank)
    # For layer1 (10 -> 20): A = 4*10=40, B = 20*4=80 → 120
    # For layer2 (20 -> 10): A = 4*20=80, B = 10*4=40 → 120
    # Total: 240
    expected_params = 2 * (4 * 10 + 20 * 4 + 4 * 20 + 10 * 4)  # Wait, let me recalculate
    
    # layer1: in=10, out=20, rank=4 → A: 4×10=40, B: 20×4=80 → 120 params
    # layer2: in=20, out=10, rank=4 → A: 4×20=80, B: 10×4=40 → 120 params
    # Total for one adapter: 240 params
    expected_params = 240
    
    assert trainable_params == expected_params, \
        f"Expected {expected_params} trainable params, got {trainable_params}"
    
    print("✓ Test 7 passed: Trainable params = one adapter")


def test_penalty_nonzero_for_second_adapter(lora_model):
    """Additional test: Penalty > 0 when t = 2 (second adapter)."""
    # Add two adapters
    lora_model.add_adapter(adapter_id=1)
    lora_model.add_adapter(adapter_id=2)
    lora_model.set_current_adapter(2)
    
    # Compute penalty
    penalty_fn = PerTaskOLoRAPenalty(lam=1.0)
    all_A_matrices = lora_model.get_all_adapter_A_matrices()
    penalty = penalty_fn.compute_penalty(
        current_adapter_id=2,
        all_A_matrices=all_A_matrices
    )
    
    # Penalty should be non-zero (unless by extreme chance A1 ⊥ A2)
    assert penalty.item() > 0, f"Penalty should be > 0 for second adapter, got {penalty.item()}"
    print(f"✓ Additional test passed: Penalty = {penalty.item():.6f} for second adapter")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
