"""
Equivalence tests: verify one adapter trains like normal PEFT LoRA.

Tests:
1. Forward outputs match between custom and PEFT (same A/B)
2. Loss trajectories match over 10 training steps
3. Single adapter actually learns (loss decreases)
"""

import pytest
import torch
import torch.nn as nn
import math
from src.custom_lora import MultiAdapterLoRAModel


@pytest.fixture
def seed_everything():
    """Seed for deterministic tests."""
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)


@pytest.fixture
def tiny_model():
    """Create a fresh tiny regression model."""
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(8, 16)
            self.fc2 = nn.Linear(16, 4)
        
        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))
    
    # Return the class, not an instance, so each test gets a fresh model
    return TinyModel


def test_forward_matches_peft(seed_everything, tiny_model):
    """Test 2a: Forward outputs match PEFT with same A/B."""
    pytest.importorskip("peft")
    from peft import LoraConfig, inject_adapter_in_model
    
    torch.manual_seed(42)
    
    # Create two separate model instances
    custom_base = tiny_model()
    peft_base = tiny_model()
    
    # Copy base weights to ensure same starting point
    peft_base.load_state_dict(custom_base.state_dict())
    
    # Custom adapter
    custom_model = MultiAdapterLoRAModel(
        model=custom_base,
        target_modules=["fc1", "fc2"],
        rank=4,
        alpha=8.0
    )
    custom_model.add_adapter(1)
    custom_model.set_current_adapter(1)
    
    # PEFT model using inject_adapter_in_model (keeps plain forward)
    peft_config = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["fc1", "fc2"],
        lora_dropout=0.0,
    )
    
    inject_adapter_in_model(peft_config, peft_base, adapter_name="default")
    
    # Copy A and B from custom to PEFT
    for name, layer in custom_model.lora_layers.items():
        custom_adapter = layer.adapters[1]
        
        # Find corresponding PEFT layer
        if 'fc1' in name:
            peft_layer = peft_base.fc1
        elif 'fc2' in name:
            peft_layer = peft_base.fc2
        else:
            continue
        
        # Copy weights (PEFT uses lora_A and lora_B ParameterDicts)
        peft_layer.lora_A['default'].weight.data.copy_(custom_adapter.A.data)
        peft_layer.lora_B['default'].weight.data.copy_(custom_adapter.B.data)
    
    # Test forward pass
    x = torch.randn(2, 8)
    
    with torch.no_grad():
        custom_out = custom_model.model(x)
        peft_out = peft_base(x)
    
    # Outputs should match within tolerance
    max_diff = (custom_out - peft_out).abs().max().item()
    assert max_diff < 1e-5, \
        f"Forward mismatch: max diff = {max_diff:.6e}"
    
    print(f"✓ Test 2a passed: Forward outputs match PEFT (max diff = {max_diff:.6e})")


def test_training_matches_peft(seed_everything, tiny_model):
    """Test 2b: Loss trajectories match PEFT over 10 steps."""
    pytest.importorskip("peft")
    from peft import LoraConfig, inject_adapter_in_model
    
    torch.manual_seed(42)
    
    # Create two separate model instances  
    custom_base = tiny_model()
    peft_base = tiny_model()
    
    # Copy base weights to ensure same starting point
    peft_base.load_state_dict(custom_base.state_dict())
    
    # Custom adapter
    custom_model = MultiAdapterLoRAModel(
        model=custom_base,
        target_modules=["fc1", "fc2"],
        rank=4,
        alpha=8.0
    )
    custom_model.add_adapter(1)
    custom_model.set_current_adapter(1)
    
    # PEFT model using inject_adapter_in_model
    peft_config = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["fc1", "fc2"],
        lora_dropout=0.0,
    )
    
    inject_adapter_in_model(peft_config, peft_base, adapter_name="default")
    
    # Copy A and B to ensure same starting point
    for name, layer in custom_model.lora_layers.items():
        custom_adapter = layer.adapters[1]
        
        if 'fc1' in name:
            peft_layer = peft_base.fc1
        elif 'fc2' in name:
            peft_layer = peft_base.fc2
        else:
            continue
        
        peft_layer.lora_A['default'].weight.data.copy_(custom_adapter.A.data)
        peft_layer.lora_B['default'].weight.data.copy_(custom_adapter.B.data)
    
    # Same optimizer settings
    custom_opt = torch.optim.AdamW(
        [p for p in custom_model.model.parameters() if p.requires_grad],
        lr=1e-3,
        weight_decay=0.01
    )
    
    peft_opt = torch.optim.AdamW(
        [p for p in peft_base.parameters() if p.requires_grad],
        lr=1e-3,
        weight_decay=0.01
    )
    
    # Same data
    torch.manual_seed(42)
    x = torch.randn(4, 8)
    y = torch.randn(4, 4)
    
    custom_losses = []
    peft_losses = []
    
    for step in range(10):
        # Custom model step
        custom_opt.zero_grad()
        custom_out = custom_model.model(x)
        custom_loss = ((custom_out - y) ** 2).mean()
        custom_loss.backward()
        custom_opt.step()
        custom_losses.append(custom_loss.item())
        
        # PEFT model step
        peft_opt.zero_grad()
        peft_out = peft_base(x)
        peft_loss = ((peft_out - y) ** 2).mean()
        peft_loss.backward()
        peft_opt.step()
        peft_losses.append(peft_loss.item())
    
    # Losses should match within tolerance
    custom_losses = torch.tensor(custom_losses)
    peft_losses = torch.tensor(peft_losses)
    max_diff = (custom_losses - peft_losses).abs().max().item()
    
    assert max_diff < 1e-4, \
        f"Loss trajectory mismatch: max diff = {max_diff:.6e}\nCustom: {custom_losses}\nPEFT: {peft_losses}"
    
    print(f"✓ Test 2b passed: Training trajectories match PEFT (max diff = {max_diff:.6e})")


def test_single_adapter_learns(seed_everything, tiny_model):
    """Test 2c: Single adapter reduces loss on toy regression."""
    torch.manual_seed(42)
    
    custom_base = tiny_model()
    custom_model = MultiAdapterLoRAModel(
        model=custom_base,
        target_modules=["fc1", "fc2"],
        rank=4,
        alpha=8.0
    )
    custom_model.add_adapter(1)
    custom_model.set_current_adapter(1)
    
    optimizer = torch.optim.AdamW(
        [p for p in custom_model.model.parameters() if p.requires_grad],
        lr=5e-3,  # Higher LR for tiny model
        weight_decay=0.01
    )
    
    # Toy regression task
    torch.manual_seed(42)
    x = torch.randn(8, 8)
    y = torch.randn(8, 4)
    
    # Initial loss
    with torch.no_grad():
        out = custom_model.model(x)
        loss_initial = ((out - y) ** 2).mean().item()
    
    # Train for 50 steps (more steps for tiny model)
    for step in range(50):
        optimizer.zero_grad()
        out = custom_model.model(x)
        loss = ((out - y) ** 2).mean()
        loss.backward()
        optimizer.step()
    
    # Final loss
    with torch.no_grad():
        out = custom_model.model(x)
        loss_final = ((out - y) ** 2).mean().item()
    
    # Loss should decrease
    assert loss_final < loss_initial, \
        f"Adapter did not learn: loss_initial={loss_initial:.4f}, loss_final={loss_final:.4f}"
    
    # Should decrease by at least 20% with more steps
    reduction = (loss_initial - loss_final) / loss_initial
    assert reduction > 0.2, \
        f"Adapter learned too slowly: reduction={reduction:.2%} (expected > 20%)"
    
    print(f"✓ Test 2c passed: Single adapter learns (loss {loss_initial:.4f} → {loss_final:.4f}, reduction {reduction:.2%})")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
