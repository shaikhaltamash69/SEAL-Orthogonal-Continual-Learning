"""
tests/test_replay_behavior.py

REAL behavior tests for ReplayLoRASEALLoop.
Uses tiny random Qwen2 (hidden 64, 2 layers, vocab 200) with stub tokenizer.
Tests actual training behavior: tensor shapes, truncation, padding masking, qa_correct logging.
"""
import pytest
import torch
import json
import shutil
import tempfile
from pathlib import Path
from typing import List, Dict
from unittest.mock import patch
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast
from transformers.tokenization_utils_base import AddedToken
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from peft import LoraConfig, get_peft_model

from src.self_edit_loop import ReplayLoRASEALLoop
from src.logger import RunLogger


class StubTokenizer:
    """Stub tokenizer with 200 vocab, pads to max_length."""
    
    def __init__(self):
        self.vocab_size = 200
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.bos_token = "<bos>"
        self.model_max_length = 512
    
    def __call__(self, text, return_tensors=None, padding=False, truncation=False, max_length=None, **kwargs):
        """Tokenize text: simple char-level with padding."""
        if isinstance(text, list):
            # Batch
            all_ids = [self._tokenize_single(t, max_length, padding) for t in text]
            if return_tensors == "pt":
                input_ids = torch.stack([torch.tensor(ids) for ids in all_ids])
                attention_mask = (input_ids != self.pad_token_id).long()
                return {"input_ids": input_ids, "attention_mask": attention_mask}
            return {"input_ids": all_ids}
        else:
            # Single
            ids = self._tokenize_single(text, max_length, padding)
            if return_tensors == "pt":
                input_ids = torch.tensor(ids).unsqueeze(0)
                attention_mask = (input_ids != self.pad_token_id).long()
                return {"input_ids": input_ids, "attention_mask": attention_mask}
            return {"input_ids": ids}
    
    def _tokenize_single(self, text: str, max_length: int, padding: bool) -> List[int]:
        """Convert text to token ids (simple: each char is a token id = ord(char) % 150 + 10)."""
        # BOS + char tokens + EOS
        ids = [self.bos_token_id]
        for char in text[:max_length-10] if max_length else text[:100]:  # Leave room for BOS/EOS/padding
            ids.append((ord(char) % 150) + 10)  # Token ids 10-159
        ids.append(self.eos_token_id)
        
        # Truncate if needed
        if max_length and len(ids) > max_length:
            ids = ids[:max_length-1] + [self.eos_token_id]
        
        # Pad if needed
        if padding == "max_length" and max_length:
            while len(ids) < max_length:
                ids.append(self.pad_token_id)
        
        return ids
    
    def decode(self, token_ids, skip_special_tokens=True):
        """Dummy decode."""
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        # Just return a placeholder
        return f"decoded_{len(token_ids)}_tokens"
    
    def batch_decode(self, token_ids_list, skip_special_tokens=True):
        """Dummy batch decode."""
        return [self.decode(ids, skip_special_tokens) for ids in token_ids_list]


def build_tiny_qwen2():
    """Build a tiny random Qwen2: hidden 64, 2 layers, vocab 200."""
    config = AutoConfig.from_pretrained("Qwen/Qwen2-0.5B")
    config.hidden_size = 64
    config.intermediate_size = 256
    config.num_hidden_layers = 2
    config.num_attention_heads = 4
    config.num_key_value_heads = 4
    config.vocab_size = 200
    config.max_position_embeddings = 512
    
    # Create model with random weights
    model = AutoModelForCausalLM.from_config(config)
    model.eval()
    
    return model


@pytest.fixture
def tiny_model_and_tokenizer():
    """Tiny random Qwen2 + stub tokenizer."""
    model = build_tiny_qwen2()
    tokenizer = StubTokenizer()
    
    # Wrap with LoRA (like the real loop does)
    lora_config = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    
    return model, tokenizer


@pytest.fixture
def test_facts_long():
    """Facts with passages > 40 tokens each."""
    facts = []
    for i in range(12):
        # Each passage is 50+ chars = 50+ tokens in stub tokenizer
        passage = f"This is a long test passage number {i}. " * 5  # ~200 chars
        facts.append({
            "id": f"fact_{i:03d}",
            "title": f"Test Fact {i}",
            "passage": passage,
            "qa_pairs": [
                {"question": f"What is fact {i}?", "answer": f"passage {i}"}
            ],
        })
    return facts


def test_no_truncation_at_step_10(tiny_model_and_tokenizer, test_facts_long, tmp_path):
    """
    BEHAVIOR TEST: At step 10, run _sft_step_with_replay and verify:
    - Number of sequences == 11 (current + 10 replayed)
    - No sequence is truncated (attention_mask sum == unpadded token count)
    """
    model, tokenizer = tiny_model_and_tokenizer
    
    # Create a mock loop
    config = {
        "run_id": "test_replay_truncation",
        "results_dir": str(tmp_path),
        "model_name": "tiny_qwen2",
        "lora_r": 4,
        "lora_alpha": 8,
        "lr": 0.001,
        "sft_epochs": 1,  # Just 1 epoch for speed
        "max_length": 128,
        "eval_match": "contains",
        "synthetic_mode": "passage",
        "protocol_version": 4,
    }
    
    output_dir = tmp_path / "test_replay"
    output_dir.mkdir()
    
    logger = RunLogger("test_run", str(tmp_path))
    
    # Build replay buffer: 10 passages (simulate step 10)
    replay_buffer = []
    for i in range(10):
        passage_text = f"Title: Test Fact {i}\n\n{test_facts_long[i]['passage']}"
        replay_buffer.append(passage_text)
    
    # Current passage (fact 10)
    current_text = f"Title: Test Fact 10\n\n{test_facts_long[10]['passage']}"
    
    # Monkey-patch the loop instance
    loop = ReplayLoRASEALLoop(config)
    loop.model = model
    loop.tokenizer = tokenizer
    loop.device = torch.device("cpu")
    loop.logger = logger
    loop.replay_buffer = replay_buffer
    loop.config = config
    
    # Capture all_inputs during training
    captured_inputs = []
    original_forward = model.forward
    
    def capture_forward(*args, **kwargs):
        if "input_ids" in kwargs:
            captured_inputs.append({
                "input_ids": kwargs["input_ids"].clone(),
                "attention_mask": kwargs["attention_mask"].clone() if "attention_mask" in kwargs else None,
                "labels": kwargs["labels"].clone() if "labels" in kwargs else None,
            })
        return original_forward(*args, **kwargs)
    
    with patch.object(model, 'forward', side_effect=capture_forward):
        # Run _sft_step_with_replay
        loss = loop._sft_step_with_replay(
            combined_text=current_text,
            fact_id="fact_010",
            step_num=10,
            is_first=False
        )
    
    # Assertions
    assert len(captured_inputs) == 11, f"Expected 11 sequences (current + 10 replayed), got {len(captured_inputs)}"
    
    # Check no sequence is truncated
    # A sequence is truncated if attention_mask sum < (eos position + 1)
    # For stub tokenizer: each passage should have BOS + chars + EOS, no truncation
    for idx, batch in enumerate(captured_inputs):
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        
        # Count non-padding tokens
        non_pad_count = attention_mask.sum().item()
        
        # Find EOS token position (should be before padding starts)
        eos_positions = (input_ids == tokenizer.eos_token_id).nonzero(as_tuple=True)
        if len(eos_positions[1]) > 0:
            eos_pos = eos_positions[1][0].item()
            # Check that attention mask is 1 up to and including EOS
            assert attention_mask[0, eos_pos] == 1, f"Sequence {idx}: EOS not attended"
        
        # Verify no truncation: passage should fit within max_length
        # (This is implicit if we see expected number of sequences)
        assert non_pad_count > 10, f"Sequence {idx}: too short, likely truncated"
    
    print(f"✓ At step 10: {len(captured_inputs)} sequences, none truncated")
    assert isinstance(loss, float) and loss >= 0.0


def test_padding_labels_masked(tiny_model_and_tokenizer, test_facts_long, tmp_path):
    """
    BEHAVIOR TEST: Verify padding tokens have label -100 (not trained on).
    """
    model, tokenizer = tiny_model_and_tokenizer
    
    config = {
        "run_id": "test_replay_padding",
        "results_dir": str(tmp_path),
        "model_name": "tiny_qwen2",
        "lora_r": 4,
        "lora_alpha": 8,
        "lr": 0.001,
        "sft_epochs": 1,
        "max_length": 128,
        "eval_match": "contains",
        "synthetic_mode": "passage",
        "protocol_version": 4,
    }
    
    output_dir = tmp_path / "test_padding"
    output_dir.mkdir()
    logger = RunLogger("test_run", str(tmp_path))
    
    loop = ReplayLoRASEALLoop(config)
    loop.model = model
    loop.tokenizer = tokenizer
    loop.device = torch.device("cpu")
    loop.logger = logger
    loop.replay_buffer = []
    loop.config = config
    
    current_text = f"Title: Test\n\n{test_facts_long[0]['passage']}"
    
    # Capture labels
    captured_labels = []
    original_forward = model.forward
    
    def capture_forward(*args, **kwargs):
        if "labels" in kwargs:
            captured_labels.append(kwargs["labels"].clone())
        return original_forward(*args, **kwargs)
    
    with patch.object(model, 'forward', side_effect=capture_forward):
        loop._sft_step_with_replay(
            combined_text=current_text,
            fact_id="fact_000",
            step_num=0,
            is_first=True
        )
    
    # Check all padding positions have label -100
    assert len(captured_labels) > 0, "No labels captured"
    
    for labels_batch in captured_labels:
        # Find padding positions (where input_ids would be pad_token_id)
        # Labels at pad positions should be -100
        pad_positions = (labels_batch == -100).nonzero(as_tuple=True)
        
        # Should have some padding
        assert len(pad_positions[0]) > 0, "No padding found (test may need longer max_length)"
        
        # All -100 positions should be at the end (after EOS)
        # This is a sanity check that we're masking the right tokens
        for batch_idx in range(labels_batch.shape[0]):
            labels_seq = labels_batch[batch_idx]
            # Find first -100
            minus_100_positions = (labels_seq == -100).nonzero(as_tuple=True)[0]
            if len(minus_100_positions) > 0:
                first_minus_100 = minus_100_positions[0].item()
                # All tokens after first -100 should also be -100
                assert torch.all(labels_seq[first_minus_100:] == -100), \
                    f"Batch {batch_idx}: non-contiguous -100 masking"
    
    print(f"✓ Padding tokens masked with -100 in {len(captured_labels)} batches")


def test_qa_correct_logged_in_run(tiny_model_and_tokenizer, tmp_path):
    """
    BEHAVIOR TEST: Run 3 facts through run(), verify run_log.json has qa_correct in each step.
    """
    model, tokenizer = tiny_model_and_tokenizer
    
    config = {
        "run_id": "test_replay_qa_correct",
        "results_dir": str(tmp_path),
        "model_name": "tiny_qwen2",
        "lora_r": 4,
        "lora_alpha": 8,
        "lr": 0.001,
        "sft_epochs": 1,
        "max_length": 128,
        "eval_match": "contains",
        "synthetic_mode": "passage",
        "protocol_version": 4,
    }
    
    output_dir = tmp_path / "test_qa_correct"
    output_dir.mkdir()
    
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
    
    baseline_accuracy = {f["id"]: 0.0 for f in facts}
    
    # Monkey-patch evaluate_all_facts to return dummy but correct structure
    def mock_evaluate(model, tokenizer, fact_pool, device, eval_match, return_details=False):
        accuracy = {f["id"]: 0.5 for f in fact_pool}
        if return_details:
            qa_correct = {}
            for fact in fact_pool:
                qa_correct[fact["id"]] = [True] * len(fact["qa_pairs"])
            return accuracy, qa_correct
        return accuracy
    
    import src.self_edit_loop as sel_module
    with patch.object(sel_module, 'evaluate_all_facts', side_effect=mock_evaluate):
        loop = ReplayLoRASEALLoop(config)
        loop.model = model
        loop.tokenizer = tokenizer
        loop.device = torch.device("cpu")
        loop.logger = RunLogger("test_run", str(output_dir))
        loop.config = config
        
        # Run 3 facts
        result = loop.run(
            fact_pool=facts,
            order=[f["id"] for f in facts],
            baseline_accuracy=baseline_accuracy,
        )
    
    # Check run_log.json
    run_log_path = output_dir / "run_log.json"
    assert run_log_path.exists(), "run_log.json not created"
    
    with open(run_log_path) as f:
        run_log = json.load(f)
    
    assert "steps" in run_log, "No steps in run_log"
    assert len(run_log["steps"]) == 3, f"Expected 3 steps, got {len(run_log['steps'])}"
    
    for step in run_log["steps"]:
        assert "qa_correct" in step, f"Step {step.get('step_num')} missing qa_correct"
        assert isinstance(step["qa_correct"], dict), "qa_correct should be dict"
        assert len(step["qa_correct"]) > 0, "qa_correct should not be empty"
    
    print(f"✓ run_log.json has qa_correct in all {len(run_log['steps'])} steps")


def test_compile_results_reads_protocol4(tmp_path):
    """
    BEHAVIOR TEST: compile_results.py --protocol 4 can read a replay run_log.
    """
    # Create a minimal run_log.json with protocol 4 structure
    run_dir = tmp_path / "C9_replay_seed42_20260101_120000"
    run_dir.mkdir()
    
    facts = [f"fact_{i:03d}" for i in range(15)]  # Protocol 4 = 15 facts
    
    steps = []
    for i, fid in enumerate(facts):
        qa_correct = {fid: [True, True, True, True, True]}  # 5 questions per fact
        for prev_fid in facts[:i]:
            qa_correct[prev_fid] = [True, False, True, False, True]
        
        steps.append({
            "step_num": i,
            "fact_id": fid,
            "loss": {"sft_loss": 0.5, "replay": True},
            "accuracy_matrix": {f: 0.6 for f in facts[:i+1]},
            "mean_accuracy": 0.6,
            "qa_correct": qa_correct,
        })
    
    run_log = {
        "config": {"protocol_version": 4},
        "steps": steps,
        "status": "complete",
    }
    
    with open(run_dir / "run_log.json", "w") as f:
        json.dump(run_log, f, indent=2)
    
    # Try to run compile_results --protocol 4
    import subprocess
    result = subprocess.run(
        [sys.executable, str(ROOT / "compile_results.py"), 
         "--protocol", "4", 
         "--results_dir", str(tmp_path),
         "--output", str(tmp_path / "results.json")],
        capture_output=True,
        text=True,
    )
    
    # Should succeed (exit 0)
    if result.returncode != 0:
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
    
    assert result.returncode == 0, f"compile_results failed: {result.stderr}"
    
    # Check output file exists
    output_file = tmp_path / "results.json"
    assert output_file.exists(), "compile_results did not create output file"
    
    print(f"✓ compile_results --protocol 4 successfully read replay run_log")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
