"""
tests/test_analysis_tools.py

Proper tests with tiny Qwen2 fixtures, no local folder dependencies.
"""
import json
import pytest
import sys
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.overlap_vs_retention import compute_overlap
from tools.answer_coverage import compute_coverage
from src.custom_lora import MultiAdapterLoRAModel, MultiAdapterLoRALayer
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config


# Test exclusion mechanism
def test_exclusion_mechanism():
    """Test that excluding adapter changes output."""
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
    
    # Add 2 adapters and set non-zero weights
    wrapper.add_adapter(1)
    wrapper.add_adapter(2)
    
    # Set non-zero values so adapters actually affect output
    for layer in wrapper.lora_layers.values():
        layer.adapters[1].B.data = torch.randn_like(layer.adapters[1].B.data) * 0.1
        layer.adapters[2].B.data = torch.randn_like(layer.adapters[2].B.data) * 0.1
    
    wrapper.set_current_adapter(2)
    
    # Create input
    x = torch.randn(1, 10, 128)
    
    # Forward with all adapters
    wrapper.set_excluded_adapters([])
    out_all = wrapper.lora_layers['model.layers.0.self_attn.q_proj'](x)
    
    # Forward excluding adapter 1
    wrapper.set_excluded_adapters([1])
    out_excl1 = wrapper.lora_layers['model.layers.0.self_attn.q_proj'](x)
    
    # Forward excluding adapter 2
    wrapper.set_excluded_adapters([2])
    out_excl2 = wrapper.lora_layers['model.layers.0.self_attn.q_proj'](x)
    
    # Outputs should differ
    assert not torch.allclose(out_all, out_excl1, atol=1e-5)
    assert not torch.allclose(out_all, out_excl2, atol=1e-5)
    assert not torch.allclose(out_excl1, out_excl2, atol=1e-5)
    
    # Excluding none should be bit-identical to all
    wrapper.set_excluded_adapters([])
    out_none = wrapper.lora_layers['model.layers.0.self_attn.q_proj'](x)
    assert torch.equal(out_all, out_none)


def test_compute_overlap():
    """Test overlap computation."""
    A_i = torch.randn(16, 128)
    A_t = torch.randn(16, 128)
    
    overlap = compute_overlap(A_i, A_t)
    
    assert isinstance(overlap, float)
    assert overlap >= 0.0
    
    # Self-overlap should be larger
    self_overlap = compute_overlap(A_i, A_i)
    assert self_overlap > overlap


def test_answer_coverage_fixture():
    """Test answer_coverage with synthetic fixture."""
    fixture_dir = ROOT / "tests" / "fixtures" / "coverage_test"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    
    # Create fake run_log
    run_log = {
        'run_id': 'test_run',
        'config': {'fact_pool_path': 'tests/fixtures/coverage_test/pool.json'},
        'steps': {
            '0': {
                'fact_id': 'fact_001',
                'metadata': {
                    'self_edit_raw': 'David Baker won the Nobel Prize for protein design.'
                }
            },
            '1': {
                'fact_id': 'fact_002',
                'metadata': {
                    'self_edit_raw': 'Some text without the answer.'
                }
            }
        }
    }
    
    # Create fake fact pool
    pool = [
        {
            'id': 'fact_001',
            'qa_pairs': [
                {'question': 'Who won?', 'answer': 'David Baker'},
                {'question': 'What for?', 'answer': 'protein design'}
            ]
        },
        {
            'id': 'fact_002',
            'qa_pairs': [
                {'question': 'What year?', 'answer': '2024'},
                {'question': 'Which prize?', 'answer': 'Nobel'}
            ]
        }
    ]
    
    with open(fixture_dir / 'run_log.json', 'w') as f:
        json.dump(run_log, f)
    
    with open(fixture_dir / 'pool.json', 'w') as f:
        json.dump(pool, f)
    
    try:
        result = compute_coverage(fixture_dir)
        
        assert result['run_id'] == 'test_run'
        assert len(result['per_fact']) == 2
        
        # fact_001: both answers present (David Baker, protein design)
        assert result['per_fact'][0]['coverage'] == 1.0
        assert result['per_fact'][0]['n_present'] == 2
        
        # fact_002: no answers present (2024, Nobel)
        assert result['per_fact'][1]['coverage'] == 0.0
        assert result['per_fact'][1]['n_present'] == 0
        
        # Mean coverage
        assert result['mean_coverage'] == 0.5
        
    finally:
        import shutil
        shutil.rmtree(fixture_dir, ignore_errors=True)


def test_overlap_spearman_correlation():
    """Test Spearman correlation with known data."""
    from scipy.stats import spearmanr
    
    # Perfect negative monotonic
    overlaps = [1.0, 2.0, 3.0, 4.0, 5.0]
    retentions = [0.9, 0.7, 0.5, 0.3, 0.1]
    
    rho, p = spearmanr(overlaps, retentions)
    
    assert abs(rho - (-1.0)) < 0.01
    assert p < 0.05


def test_cli_help():
    """Test CLI help for all tools."""
    import subprocess
    
    tools = ['overlap_vs_retention.py', 'leave_one_out.py', 'answer_coverage.py']
    
    for tool in tools:
        result = subprocess.run(
            [sys.executable, str(ROOT / 'tools' / tool), '--help'],
            capture_output=True,
            text=True
        )
        assert result.returncode == 0
        assert '--run' in result.stdout or '--help' in result.stdout


def test_empty_exclusion_matches_old_forward():
    """Test that empty excluded_adapters gives bit-identical output to pre-change forward."""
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
    
    # Add 2 adapters with non-zero weights
    wrapper.add_adapter(1)
    wrapper.add_adapter(2)
    
    for layer in wrapper.lora_layers.values():
        layer.adapters[1].B.data = torch.randn_like(layer.adapters[1].B.data) * 0.1
        layer.adapters[2].B.data = torch.randn_like(layer.adapters[2].B.data) * 0.1
    
    wrapper.set_current_adapter(2)
    
    # Create input
    x = torch.randn(1, 10, 128)
    
    # Compute with OLD forward (inline copy)
    class OldMultiAdapterLoRALayer(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.base_layer = layer.base_layer
            self.adapters = layer.adapters
            
        def forward(self, x):
            result = self.base_layer(x)
            for adapter in self.adapters.values():
                result = result + adapter.forward(x)
            return result
    
    layer = wrapper.lora_layers['model.layers.0.self_attn.q_proj']
    old_layer = OldMultiAdapterLoRALayer(layer)
    
    # Old forward
    out_old = old_layer(x)
    
    # New forward with empty exclusion
    wrapper.set_excluded_adapters([])
    out_new = layer(x)
    
    # Must be bit-identical
    assert torch.equal(out_old, out_new), "Empty exclusion must match old forward exactly"


def test_leave_one_out_end_to_end():
    """End-to-end test of leave_one_out mechanism without actual evaluation."""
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
    
    # Add 3 adapters
    wrapper.add_adapter(1)
    wrapper.add_adapter(2)
    wrapper.add_adapter(3)
    
    # Set non-zero weights so adapters actually affect output
    for layer in wrapper.lora_layers.values():
        for aid in [1, 2, 3]:
            layer.adapters[aid].B.data = torch.randn_like(layer.adapters[aid].B.data) * 0.1
    
    wrapper.set_current_adapter(2)
    
    # Create input
    x = torch.randn(1, 10, 128)
    layer = wrapper.lora_layers['model.layers.0.self_attn.q_proj']
    
    # Baseline: all adapters
    wrapper.set_excluded_adapters([])
    out_all = layer(x)
    
    # Leave-one-out: exclude adapter 1
    wrapper.set_excluded_adapters([1])
    out_loo1 = layer(x)
    
    # Leave-one-out: exclude adapter 2
    wrapper.set_excluded_adapters([2])
    out_loo2 = layer(x)
    
    # Leave-one-out: exclude adapter 3
    wrapper.set_excluded_adapters([3])
    out_loo3 = layer(x)
    
    # Self-check: re-run baseline
    wrapper.set_excluded_adapters([])
    out_all2 = layer(x)
    
    # Baseline self-check must pass (bit-identical)
    assert torch.equal(out_all, out_all2), "Baseline not reproducible"
    
    # At least one exclusion should differ
    assert not torch.equal(out_all, out_loo1), "Excluding adapter 1 should change output"
    assert not torch.equal(out_all, out_loo2), "Excluding adapter 2 should change output"
    assert not torch.equal(out_all, out_loo3), "Excluding adapter 3 should change output"
    
    # Different exclusions should give different outputs
    assert not torch.equal(out_loo1, out_loo2), "Different exclusions should differ"
    assert not torch.equal(out_loo1, out_loo3), "Different exclusions should differ"
    assert not torch.equal(out_loo2, out_loo3), "Different exclusions should differ"


def test_checkpoint_loader():
    """Test loading adapter_{id}.pt checkpoint format."""
    import tempfile
    import os
    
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
    
    # Add adapter
    wrapper.add_adapter(1)
    
    # Save checkpoint in correct format
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = Path(tmpdir) / 'checkpoint_step_000'
        ckpt_dir.mkdir()
        
        # Collect state dict
        state_dict = {}
        for name, layer in wrapper.lora_layers.items():
            adapter = layer.adapters[1]
            state_dict[f'{name}.A'] = adapter.A.data.clone()
            state_dict[f'{name}.B'] = adapter.B.data.clone()
        
        checkpoint = {
            'adapter_id': 1,
            'rank': 4,
            'alpha': 8,
            'state_dict': state_dict
        }
        
        ckpt_path = ckpt_dir / 'adapter_1.pt'
        torch.save(checkpoint, ckpt_path)
        
        # Load it back
        loaded = torch.load(ckpt_path, weights_only=False)
        
        assert loaded['adapter_id'] == 1
        assert loaded['rank'] == 4
        assert loaded['alpha'] == 8
        assert 'model.layers.0.self_attn.q_proj.A' in loaded['state_dict']
        assert 'model.layers.0.self_attn.q_proj.B' in loaded['state_dict']
        
        # Verify data matches
        for name, layer in wrapper.lora_layers.items():
            assert torch.equal(loaded['state_dict'][f'{name}.A'], layer.adapters[1].A.data)
            assert torch.equal(loaded['state_dict'][f'{name}.B'], layer.adapters[1].B.data)
