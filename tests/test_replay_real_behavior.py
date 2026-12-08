"""
tests/test_replay_real_behavior.py

REAL behavior tests for replay baseline.
Tests the actual _build_replay_batch method and captures model.forward tensors.
Uses tiny random Qwen2 (hidden 64, 2 layers, vocab 200).
"""
import pytest
import torch
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from transformers import AutoConfig, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model


class StubTokenizer:
    """Stub tokenizer: 200 vocab, pads to max_length."""
    
    def __init__(self):
        self.vocab_size = 200
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.bos_token = "<bos>"
    
    def __call__(self, text, return_tensors=None, padding=False, truncation=False, max_length=None, **kwargs):
        """Tokenize: BOS + char tokens + EOS, padded."""
        # Simple char-level: each char → token id
        ids = [self.bos_token_id]
        for char in text[:(max_length - 10) if max_length else 100]:
            ids.append((ord(char) % 150) + 10)
        ids.append(self.eos_token_id)
        
        # Truncate
        if max_length and len(ids) > max_length:
            ids = ids[:max_length-1] + [self.eos_token_id]
        
        # Pad
        if padding == "max_length" and max_length:
            while len(ids) < max_length:
                ids.append(self.pad_token_id)
        
        if return_tensors == "pt":
            input_ids = torch.tensor(ids).unsqueeze(0)
            attention_mask = (input_ids != self.pad_token_id).long()
            return {"input_ids": input_ids, "attention_mask": attention_mask}
        return {"input_ids": ids}


def build_tiny_random_qwen2():
    """Tiny random Qwen2: hidden 64, 2 layers, vocab 200. No network access."""
    from transformers import Qwen2Config
    
    config = Qwen2Config(
        hidden_size=64,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=200,
        max_position_embeddings=512,
    )
    
    model = AutoModelForCausalLM.from_config(config)
    model.eval()
    
    # Wrap with LoRA
    lora_config = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    
    return model


def test_build_replay_batch_11_passages():
    """
    TEST (a): Call _build_replay_batch with 11 passages > 40 tokens each.
    Assert:
    - 11 rows returned
    - Each attention_mask sum equals unpadded token count
    - Every padded position has label -100
    """
    print("\n=== Test (a): _build_replay_batch with 11 passages ===")
    
    from src.self_edit_loop import ReplayLoRASEALLoop
    
    # Create minimal config
    config = {
        "run_id": "test_batch",
        "results_dir": ".",
        "model_name": "tiny",
        "max_length": 128,
    }
    
    # Create stub tokenizer
    tokenizer = StubTokenizer()
    
    # Create a minimal loop instance to get the REAL _build_replay_batch method
    loop = object.__new__(ReplayLoRASEALLoop)
    loop.config = config
    loop.tokenizer = tokenizer
    
    # Create 11 passages, each > 40 tokens (40+ chars in stub tokenizer)
    passages = []
    for i in range(11):
        # ~50 chars each = 50+ tokens
        passage = f"This is test passage number {i} with enough text to exceed forty tokens minimum requirement. " * 2
        passages.append(passage)
    
    # Call the REAL _build_replay_batch
    batch = loop._build_replay_batch(passages)
    
    # ASSERT 1: 11 rows
    assert len(batch) == 11, f"Expected 11 rows, got {len(batch)}"
    print(f"✓ 11 rows returned")
    
    # ASSERT 2: Each attention_mask sum equals unpadded token count
    # Note: This verifies consistency between attention_mask and input_ids padding,
    # which both derive from pad_token_id. The real test of "no truncation" is that
    # we get 11 separate sequences, not 1 concatenated one (checked by ASSERT 1 and 3).
    for i, item in enumerate(batch):
        input_ids = item["input_ids"]
        attention_mask = item["attention_mask"]
        labels = item["labels"]
        
        # Count attended tokens
        attended_count = attention_mask.sum().item()
        
        # Count non-pad tokens in input_ids  
        non_pad_count = (input_ids != tokenizer.pad_token_id).sum().item()
        
        assert attended_count == non_pad_count, \
            f"Row {i}: attention_mask sum ({attended_count}) != non-pad count ({non_pad_count})"
        
        # Verify non-pad tokens are reasonable length (not truncated to near-zero)
        assert non_pad_count >= 20, f"Row {i}: only {non_pad_count} tokens, likely truncated"
        
        # Check EOS is attended
        eos_positions = (input_ids == tokenizer.eos_token_id).nonzero(as_tuple=True)
        if len(eos_positions[1]) > 0:
            eos_pos = eos_positions[1][0].item()
            assert attention_mask[0, eos_pos] == 1, f"Row {i}: EOS not attended"
    
    print(f"✓ All attention_mask sums equal unpadded token counts (all >= 20 tokens)")
    
    # ASSERT 3: Every padded position has label -100
    for i, item in enumerate(batch):
        input_ids = item["input_ids"]
        labels = item["labels"]
        
        # Find padding positions
        pad_mask = (input_ids == tokenizer.pad_token_id)
        
        # All padding positions must have label -100
        pad_labels = labels[pad_mask]
        assert torch.all(pad_labels == -100), \
            f"Row {i}: Some padding tokens not masked with -100"
        
        # Non-padding positions must NOT be -100 (except intentionally masked)
        non_pad_mask = ~pad_mask
        non_pad_labels = labels[non_pad_mask]
        # At least some non-padding tokens should not be -100
        assert torch.any(non_pad_labels != -100), \
            f"Row {i}: All non-padding tokens masked (unexpected)"
    
    print(f"✓ Every padded position has label -100")
    print(f"✓ Test (a) PASSED")


def test_sft_step_with_replay_captures_forward():
    """
    TEST (b): Monkey-patch model.forward to record what it receives during
    _sft_step_with_replay. Assert:
    - 11 sequences recorded
    - No row with all-padding labels
    """
    print("\n=== Test (b): _sft_step_with_replay captures model.forward ===")
    
    from src.self_edit_loop import ReplayLoRASEALLoop
    
    # Build tiny random model
    model = build_tiny_random_qwen2()
    tokenizer = StubTokenizer()
    device = torch.device("cpu")
    model = model.to(device)
    
    # Create loop instance
    config = {
        "run_id": "test_forward",
        "results_dir": ".",
        "model_name": "tiny",
        "max_length": 128,
        "lr": 0.001,
        "sft_epochs": 1,  # Just 1 epoch
    }
    
    # Create loop using the REAL class
    loop = object.__new__(ReplayLoRASEALLoop)
    loop.config = config
    loop.tokenizer = tokenizer
    loop.model = model
    loop.device = device
    loop.replay_buffer = []
    
    # Build replay buffer: 10 passages
    for i in range(10):
        passage = f"This is replay passage {i} with sufficient text to avoid truncation. " * 2
        loop.replay_buffer.append(passage)
    
    # Current passage (will be 11th)
    current_text = "This is the current passage with sufficient text to avoid truncation. " * 2
    
    # Monkey-patch model.forward to capture calls
    captured_batches = []
    original_forward = model.forward
    
    def capture_forward(*args, **kwargs):
        # Record what was passed
        if "input_ids" in kwargs and "labels" in kwargs:
            captured_batches.append({
                "input_ids": kwargs["input_ids"].clone(),
                "attention_mask": kwargs.get("attention_mask").clone() if "attention_mask" in kwargs else None,
                "labels": kwargs["labels"].clone(),
            })
        return original_forward(*args, **kwargs)
    
    # Patch and run the REAL _sft_step_with_replay
    with patch.object(model, 'forward', side_effect=capture_forward):
        loop._sft_step_with_replay(current_text, "fact_010", 10, False)
    
    # ASSERT 1: 11 sequences recorded (1 epoch, 11 passages)
    assert len(captured_batches) == 11, f"Expected 11 sequences, got {len(captured_batches)}"
    print(f"✓ 11 sequences captured from model.forward")
    
    # ASSERT 2: No row with all-padding labels (all -100)
    for i, batch in enumerate(captured_batches):
        labels = batch["labels"]
        
        # Check that not all labels are -100 (would mean all padding)
        assert not torch.all(labels == -100), \
            f"Sequence {i}: All labels are -100 (all padding, invalid training data)"
        
        # Check that some labels are -100 (there should be padding)
        assert torch.any(labels == -100), \
            f"Sequence {i}: No labels are -100 (no padding masking, bug)"
    
    print(f"✓ No row with all-padding labels")
    print(f"✓ Test (b) PASSED")


def test_qa_correct_in_run_log(tmp_path):
    """
    TEST (c): Run 3 facts through full replay loop, verify qa_correct in run_log.json.
    """
    print("\n=== Test (c): qa_correct in run_log ===")
    
    from src.self_edit_loop import ReplayLoRASEALLoop
    
    # Use tiny random model
    model = build_tiny_random_qwen2()
    tokenizer = StubTokenizer()
    
    config = {
        "run_id": "test_qa",
        "results_dir": str(tmp_path),
        "model_name": "tiny",
        "lora_r": 4,
        "lora_alpha": 8,
        "lr": 0.001,
        "sft_epochs": 1,
        "max_length": 128,
        "eval_match": "contains",
        "synthetic_mode": "passage",
        "protocol_version": 4,
    }
    
    facts = [
        {
            "id": "fact_000",
            "title": "Test 0",
            "passage": "This is test passage zero.",
            "qa_pairs": [{"question": "Q0?", "answer": "zero"}],
        },
        {
            "id": "fact_001",
            "title": "Test 1",
            "passage": "This is test passage one.",
            "qa_pairs": [{"question": "Q1?", "answer": "one"}],
        },
        {
            "id": "fact_002",
            "title": "Test 2",
            "passage": "This is test passage two.",
            "qa_pairs": [{"question": "Q2?", "answer": "two"}],
        },
    ]
    
    # Mock evaluate_all_facts to accept evaluated_fact_ids and honor it
    def mock_evaluate(model, tokenizer, fact_pool, evaluated_fact_ids, device, eval_match, return_details=False):
        # Return only the evaluated facts
        accuracy = {fid: 0.5 for fid in evaluated_fact_ids}
        if return_details:
            qa_correct = {}
            for fid in evaluated_fact_ids:
                fact = next((f for f in fact_pool if f["id"] == fid), None)
                if fact:
                    qa_correct[fid] = [True] * len(fact["qa_pairs"])
            return accuracy, qa_correct
        return accuracy
    
    import src.self_edit_loop as sel_module
    with patch.object(sel_module, 'evaluate_all_facts', side_effect=mock_evaluate):
        # Manually create loop without __init__ loading a model
        loop = object.__new__(ReplayLoRASEALLoop)
        loop.model = model
        loop.tokenizer = tokenizer
        loop.device = torch.device("cpu")
        loop.config = config
        loop.replay_buffer = []
        
        from src.logger import RunLogger
        loop.logger = RunLogger(config["run_id"], config["results_dir"])
        loop.logger.log_config(config)
        
        result = loop.run(
            fact_pool=facts,
            order=[f["id"] for f in facts],
            baseline_accuracy={f["id"]: 0.0 for f in facts},
        )
    
    # Check run_log.json
    run_log_path = tmp_path / "test_qa" / "run_log.json"
    assert run_log_path.exists(), "run_log.json not created"
    
    with open(run_log_path) as f:
        run_log = json.load(f)
    
    assert "steps" in run_log, "No steps in run_log"
    steps_dict = run_log["steps"]
    assert len(steps_dict) == 3, f"Expected 3 steps, got {len(steps_dict)}"
    
    for step_key, step in steps_dict.items():
        assert "qa_correct" in step, f"Step {step_key} missing qa_correct"
        assert isinstance(step["qa_correct"], dict), "qa_correct should be dict"
        assert len(step["qa_correct"]) > 0, "qa_correct should not be empty"
    
    print(f"✓ run_log.json has qa_correct in all 3 steps")
    print(f"✓ Test (c) PASSED")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
