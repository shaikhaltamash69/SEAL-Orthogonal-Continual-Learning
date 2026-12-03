"""
Freeze-guard tests to prevent regression of base model freezing bug.

These tests ensure that ONLY the current adapter's parameters are trainable,
and that all base model parameters (including untargeted layers, embeddings,
LayerNorm, etc.) remain frozen and unchanged during training.
"""

import pytest
import torch
import torch.nn as nn
from src.custom_lora import MultiAdapterLoRAModel


class ToyModelWithUntargeted(nn.Module):
    """Toy model with both targeted and untargeted components."""
    def __init__(self, hidden_size=64):
        super().__init__()
        self.embedding = nn.Embedding(100, hidden_size)
        self.ln1 = nn.LayerNorm(hidden_size)
        
        # Targeted layers (will be wrapped with LoRA)
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        
        # Untargeted layer (should remain frozen)
        self.o_proj = nn.Linear(hidden_size, hidden_size)
        
        self.ln2 = nn.LayerNorm(hidden_size)
        self.out = nn.Linear(hidden_size, 100)
    
    def forward(self, x):
        x = self.embedding(x)
        x = self.ln1(x)
        q = self.q_proj(x)
        k = self.k_proj(x)
        x = q + k
        x = self.o_proj(x)
        x = self.ln2(x)
        return self.out(x)


def test_untargeted_layers_frozen():
    """
    Test 1: Untargeted Linear + Embedding + LayerNorm remain frozen.
    
    Only current-adapter params require grad; untargeted params unchanged
    after 10 AdamW steps.
    """
    torch.manual_seed(42)
    
    model = ToyModelWithUntargeted(hidden_size=64)
    
    # Wrap with LoRA (only q_proj and k_proj targeted)
    lora_model = MultiAdapterLoRAModel(
        model=model,
        target_modules=["q_proj", "k_proj"],
        rank=4,
        alpha=8.0
    )
    
    lora_model.add_adapter(1)
    lora_model.set_current_adapter(1)
    
    # Save initial untargeted parameters
    initial_embedding = model.embedding.weight.data.clone()
    initial_ln1_weight = model.ln1.weight.data.clone()
    initial_ln1_bias = model.ln1.bias.data.clone()
    initial_o_proj_weight = model.o_proj.weight.data.clone()
    initial_o_proj_bias = model.o_proj.bias.data.clone()
    initial_ln2_weight = model.ln2.weight.data.clone()
    initial_ln2_bias = model.ln2.bias.data.clone()
    initial_out_weight = model.out.weight.data.clone()
    initial_out_bias = model.out.bias.data.clone()
    
    # Check requires_grad status
    assert not model.embedding.weight.requires_grad, "Embedding should be frozen"
    assert not model.ln1.weight.requires_grad, "LayerNorm1 should be frozen"
    assert not model.o_proj.weight.requires_grad, "Untargeted o_proj should be frozen"
    assert not model.ln2.weight.requires_grad, "LayerNorm2 should be frozen"
    assert not model.out.weight.requires_grad, "Output layer should be frozen"
    
    # Count trainable params (should be only one adapter: 2 layers × rank × (hidden + hidden))
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    expected_count = 2 * 4 * (64 + 64)  # 2 layers, rank 4, (A: rank×hidden) + (B: hidden×rank)
    assert trainable_count == expected_count, \
        f"Expected {expected_count} trainable params, got {trainable_count}"
    
    # Train for 10 steps with AdamW
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-3
    )
    
    for step in range(10):
        optimizer.zero_grad()
        
        # Forward pass
        input_ids = torch.randint(0, 100, (2, 10))
        logits = model(input_ids)
        
        # Dummy loss
        target = torch.randint(0, 100, (2, 10))
        loss = nn.functional.cross_entropy(
            logits.view(-1, 100),
            target.view(-1)
        )
        
        # Backward
        loss.backward()
        optimizer.step()
    
    # Verify untargeted parameters unchanged (bit-for-bit)
    assert torch.equal(model.embedding.weight.data, initial_embedding), \
        "Embedding changed after training"
    assert torch.equal(model.ln1.weight.data, initial_ln1_weight), \
        "LayerNorm1 weight changed after training"
    assert torch.equal(model.ln1.bias.data, initial_ln1_bias), \
        "LayerNorm1 bias changed after training"
    assert torch.equal(model.o_proj.weight.data, initial_o_proj_weight), \
        "Untargeted o_proj weight changed after training"
    assert torch.equal(model.o_proj.bias.data, initial_o_proj_bias), \
        "Untargeted o_proj bias changed after training"
    assert torch.equal(model.ln2.weight.data, initial_ln2_weight), \
        "LayerNorm2 weight changed after training"
    assert torch.equal(model.ln2.bias.data, initial_ln2_bias), \
        "LayerNorm2 bias changed after training"
    assert torch.equal(model.out.weight.data, initial_out_weight), \
        "Output layer weight changed after training"
    assert torch.equal(model.out.bias.data, initial_out_bias), \
        "Output layer bias changed after training"


def test_tiny_qwen_through_training():
    """
    Test 2: Tiny random Qwen2 (hidden 64, 2 layers) trained with LoRA wrapper.
    
    Non-adapter params torch.equal before/after, trainable count == one adapter.
    Core test: verifies base model parameters don't change during training.
    """
    torch.manual_seed(42)
    
    # Import here to avoid circular dependency during collection
    from transformers import Qwen2Config, Qwen2ForCausalLM
    
    # Create tiny Qwen2 config
    config = Qwen2Config(
        vocab_size=1000,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
        torch_dtype="float32"
    )
    
    # Create tiny model
    model = Qwen2ForCausalLM(config)
    
    # Wrap with LoRA
    lora_wrapper = MultiAdapterLoRAModel(
        model=model,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        rank=4,
        alpha=8.0
    )
    
    lora_wrapper.add_adapter(1)
    lora_wrapper.set_current_adapter(1)
    
    # Save initial non-adapter parameters (embeddings, norms, MLP layers)
    initial_params = {}
    for name, param in model.named_parameters():
        # Skip adapter parameters (contain 'adapter_' in name)
        if 'adapter_' not in name:
            initial_params[name] = param.data.clone()
    
    # Count trainable params
    trainable_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Expected: 4 target modules × 2 layers × rank × (A + B params)
    # For Qwen2: each layer has q_proj, k_proj, v_proj, o_proj
    # Each proj: A is (rank, hidden), B is (hidden, rank)
    expected_trainable = 2 * 4 * 4 * (64 + 64)  # 2 layers, 4 modules, rank 4, (A+B params)
    
    assert trainable_before == expected_trainable, \
        f"Expected {expected_trainable} trainable params before, got {trainable_before}"
    
    # Train for a few steps
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-3
    )
    
    for step in range(10):
        optimizer.zero_grad()
        
        # Create dummy input
        input_ids = torch.randint(1, 1000, (2, 20))
        
        # Forward pass
        outputs = model(input_ids, labels=input_ids)
        loss = outputs.loss
        
        # Backward
        loss.backward()
        optimizer.step()
    
    # CORE TEST: Verify non-adapter parameters unchanged (bit-for-bit)
    unchanged_count = 0
    for name, initial_param in initial_params.items():
        current_param = dict(model.named_parameters())[name]
        if torch.equal(current_param.data, initial_param):
            unchanged_count += 1
        else:
            # If any base param changed, the freeze is broken
            pytest.fail(f"Non-adapter param {name} changed after training (freeze broken)")
    
    # All non-adapter params should be unchanged
    assert unchanged_count == len(initial_params), \
        f"Only {unchanged_count}/{len(initial_params)} non-adapter params unchanged"
    
    # Verify trainable count still correct
    trainable_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable_after == expected_trainable, \
        f"Trainable count changed: before={trainable_before}, after={trainable_after}"


def test_trainable_count_assertion():
    """
    Test 3: Assert in test that trainable params == current adapter's count.
    
    This test verifies the calculation is correct and would catch if the
    base model became trainable.
    """
    torch.manual_seed(42)
    
    model = ToyModelWithUntargeted(hidden_size=64)
    
    # Wrap with LoRA
    lora_model = MultiAdapterLoRAModel(
        model=model,
        target_modules=["q_proj", "k_proj"],
        rank=4,
        alpha=8.0
    )
    
    # Add first adapter
    lora_model.add_adapter(1)
    lora_model.set_current_adapter(1)
    
    # Calculate expected count for one adapter
    # 2 target layers × rank × (in_features + out_features)
    # For each layer: A is (rank, in_features), B is (out_features, rank)
    hidden_size = 64
    rank = 4
    num_target_layers = 2
    expected_per_adapter = num_target_layers * rank * (hidden_size + hidden_size)
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == expected_per_adapter, \
        f"First adapter: expected {expected_per_adapter}, got {trainable}"
    
    # Add second adapter
    lora_model.add_adapter(2)
    lora_model.set_current_adapter(2)
    
    # Still only current adapter trainable
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == expected_per_adapter, \
        f"Second adapter: expected {expected_per_adapter}, got {trainable}"
    
    # Add third adapter
    lora_model.add_adapter(3)
    lora_model.set_current_adapter(3)
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == expected_per_adapter, \
        f"Third adapter: expected {expected_per_adapter}, got {trainable}"


def test_mutation_vi_no_base_freeze():
    """
    Test 4: Mutation (vi) - removing base freeze should fail this test.
    
    This test explicitly checks that the base model freeze is applied.
    If someone removes the freeze loop in __init__, this test will fail.
    """
    torch.manual_seed(42)
    
    model = ToyModelWithUntargeted(hidden_size=64)
    
    # Count total params before wrapping
    total_params_before = sum(p.numel() for p in model.parameters())
    
    # All should be trainable before wrapping
    trainable_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable_before == total_params_before, \
        "Before wrapping, all params should be trainable"
    
    # Wrap with LoRA (this MUST freeze base model)
    lora_model = MultiAdapterLoRAModel(
        model=model,
        target_modules=["q_proj", "k_proj"],
        rank=4,
        alpha=8.0
    )
    
    # After wrapping (before adding adapters), ALL params should be frozen
    trainable_after_wrap = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable_after_wrap == 0, \
        f"After wrapping, all base params should be frozen, but {trainable_after_wrap} are trainable"
    
    # Add adapter
    lora_model.add_adapter(1)
    lora_model.set_current_adapter(1)
    
    # Now ONLY adapter params should be trainable
    trainable_after_adapter = sum(p.numel() for p in model.parameters() if p.requires_grad)
    expected_adapter_params = 2 * 4 * (64 + 64)  # 2 layers, rank 4
    
    assert trainable_after_adapter == expected_adapter_params, \
        f"Only adapter params should be trainable: expected {expected_adapter_params}, got {trainable_after_adapter}"
    
    # Critically: trainable count should be MUCH less than total
    ratio = trainable_after_adapter / total_params_before
    assert ratio < 0.1, \
        f"Trainable params should be <10% of total. Got {ratio*100:.1f}% ({trainable_after_adapter}/{total_params_before})"
    
    # If the base freeze is removed (mutation vi), this test will fail because
    # trainable_after_wrap will equal total_params_before instead of 0


if __name__ == "__main__":
    # Can run directly for quick validation
    test_untargeted_layers_frozen()
    test_tiny_qwen_through_training()
    test_trainable_count_assertion()
    test_mutation_vi_no_base_freeze()
    print("✓ All freeze-guard tests pass")



def test_lambda_zero_ablation():
    """
    Test 5: λ=0 ablation config produces exactly zero penalty.
    
    This test validates the C3b0_pertask_lambda0 config where the orthogonality
    penalty should be disabled (λ=0.0). Used to isolate whether retention
    improvements come from frozen adapter isolation vs orthogonality penalty.
    """
    torch.manual_seed(42)
    
    from src.orthogonality_pertask import PerTaskOLoRAPenalty
    
    # Create penalty with λ=0
    penalty_zero = PerTaskOLoRAPenalty(lam=0.0)
    
    # Create dummy adapter matrices
    all_A_matrices = {
        "layer1": {
            1: torch.randn(16, 64),  # adapter 1
            2: torch.randn(16, 64),  # adapter 2
            3: torch.randn(16, 64),  # adapter 3 (current)
        },
        "layer2": {
            1: torch.randn(16, 64),
            2: torch.randn(16, 64),
            3: torch.randn(16, 64),
        }
    }
    
    # Compute penalty for adapter 3 (should sum over adapters 1 and 2)
    penalty = penalty_zero.compute_penalty(
        current_adapter_id=3,
        all_A_matrices=all_A_matrices
    )
    
    # With λ=0, penalty MUST be exactly 0, regardless of A matrices
    assert penalty.item() == 0.0, \
        f"λ=0 should produce exactly 0 penalty, got {penalty.item()}"
    
    # Also test with different adapter counts
    penalty_adapter2 = penalty_zero.compute_penalty(
        current_adapter_id=2,
        all_A_matrices=all_A_matrices
    )
    assert penalty_adapter2.item() == 0.0, \
        f"λ=0 should produce exactly 0 penalty for adapter 2, got {penalty_adapter2.item()}"
    
    # Contrast with λ=0.1 (should be non-zero)
    penalty_nonzero = PerTaskOLoRAPenalty(lam=0.1)
    penalty_with_lambda = penalty_nonzero.compute_penalty(
        current_adapter_id=3,
        all_A_matrices=all_A_matrices
    )
    
    assert penalty_with_lambda.item() > 0.0, \
        f"λ=0.1 should produce non-zero penalty, got {penalty_with_lambda.item()}"
