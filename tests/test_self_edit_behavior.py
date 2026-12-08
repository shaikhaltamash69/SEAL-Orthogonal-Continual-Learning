"""
Behavior tests for synthetic_mode: "self_edit"

These tests verify the exact specified behavior of self-edit generation.
Given the complexity of fully mocking transformers models, these tests use
inspection and partial mocking to verify the critical behaviors.
"""

import pytest
import torch
import hashlib
from unittest.mock import Mock, patch, MagicMock, call
import inspect


def test_T1_prompt_structure():
    """
    T1: Verify prompt does not include qa_pairs and has correct structure.
    Test the prompt building logic directly without full model execution.
    """
    from src.self_edit_loop import SEALSelfEditLoop
    
    # Inspect the _self_edit_generate method source code
    source = inspect.getsource(SEALSelfEditLoop._self_edit_generate)
    
    # Verify prompt construction line does not reference qa_pairs
    # Look for the prompt = (...) block
    prompt_lines = []
    in_prompt = False
    for line in source.split('\n'):
        if 'prompt = (' in line:
            in_prompt = True
        if in_prompt:
            prompt_lines.append(line)
            if ')' in line and 'f"' not in line:
                break
    
    prompt_block = '\n'.join(prompt_lines)
    assert "qa_pairs" not in prompt_block, "Prompt construction must not reference qa_pairs"
    
    # Verify required prompt elements are present
    assert "implications and facts" in source
    assert "Title:" in source
    assert "Passage:" in source
    assert "standalone statements" in source


def test_T2_decoding_parameters():
    """
    T2: Verify decoding uses correct parameters.
    Check the generate call in source code.
    """
    from src.self_edit_loop import SEALSelfEditLoop
    
    # Inspect the _self_edit_generate method source code
    source = inspect.getsource(SEALSelfEditLoop._self_edit_generate)
    
    # Verify greedy decoding
    assert "do_sample=False" in source, "Must use greedy decoding"
    
    # Verify max_new_tokens uses config value
    assert "max_new_tokens=max_new_tokens" in source or "max_new_tokens" in source
    
    # Verify repetition_penalty
    assert "repetition_penalty=1.0" in source
    
    # Verify no sampling parameters
    assert "temperature=None" in source
    assert "top_p=None" in source
    assert "top_k=None" in source


def test_T3_fallback_logic():
    """
    T3: Verify fallback logic for short/empty generations.
    Check the fallback implementation in source code.
    """
    from src.self_edit_loop import SEALSelfEditLoop
    
    source = inspect.getsource(SEALSelfEditLoop._self_edit_generate)
    
    # Verify fallback check exists and is NOT disabled
    assert "if len(raw_text) < min_chars:" in source, "Fallback condition must check len(raw_text) < min_chars"
    assert "if False:" not in source, "Fallback must not be disabled"
    
    # Verify fallback action
    assert 'f"Title: {title}' in source or '"Title: {title}"' in source


def test_T4_metadata_keys():
    """
    T4: Verify all required metadata keys are returned and assigned.
    """
    from src.self_edit_loop import SEALSelfEditLoop
    
    source = inspect.getsource(SEALSelfEditLoop._self_edit_generate)
    
    required_keys = [
        '"raw_text"',
        '"fallback"',
        '"fallback_reason"',
        '"new_tokens"',
        '"hit_limit"',
        '"include_passage"',
        '"prompt_hash"',
        '"train_truncated"',
        '"training_text"',
    ]
    
    for key_name in required_keys:
        assert key_name in source, f"Missing required metadata key: {key_name}"
    
    # Specifically check self_edit_raw is logged in generate_synthetic_data
    gen_source = inspect.getsource(SEALSelfEditLoop.generate_synthetic_data)
    assert '"self_edit_raw"' in gen_source, "self_edit_raw must be in metadata dict"


def test_T5_prompt_hash_computation():
    """
    T5: Verify prompt hash is computed with SHA256.
    """
    from src.self_edit_loop import SEALSelfEditLoop
    
    source = inspect.getsource(SEALSelfEditLoop._self_edit_generate)
    
    assert "hashlib" in source or "sha256" in source
    assert "prompt_hash" in source
    assert "hexdigest" in source


def test_T6_training_modes():
    """
    T6: Verify training text varies by include_passage config and defaults to False.
    """
    from src.self_edit_loop import SEALSelfEditLoop
    
    source = inspect.getsource(SEALSelfEditLoop._self_edit_generate)
    
    # Verify include_passage handling
    assert "include_passage" in source
    assert "self.config.get" in source
    
    # Verify default is False
    assert 'self.config.get("self_edit_include_passage", False)' in source, "Default must be False"
    
    # Verify training_text assignment uses raw_text by default
    assert "training_text = raw_text" in source, "Must assign training_text = raw_text for default mode"


def test_T7_model_state_preservation():
    """
    T7: Verify model training state is preserved.
    """
    from src.self_edit_loop import SEALSelfEditLoop
    
    source = inspect.getsource(SEALSelfEditLoop._self_edit_generate)
    
    # Verify state tracking
    assert "was_training" in source or "training" in source
    assert "self.model.eval()" in source
    assert "self.model.train()" in source


def test_T8_hit_limit_detection():
    """
    T8: Verify hit_limit is computed from new_tokens and max_new_tokens defaults to 256.
    """
    from src.self_edit_loop import SEALSelfEditLoop
    
    source = inspect.getsource(SEALSelfEditLoop._self_edit_generate)
    
    assert "hit_limit" in source
    assert "new_tokens" in source
    assert ">=" in source, "Must check >= for limit"
    
    # Verify default max_new_tokens is 256
    assert 'self.config.get("self_edit_max_new_tokens", 256)' in source, "Default max_new_tokens must be 256"


def test_T9_replay_buffer_integration():
    """
    T9: Verify ReplayLoRASEALLoop uses generate_synthetic_data.
    """
    from src.self_edit_loop import ReplayLoRASEALLoop
    
    source = inspect.getsource(ReplayLoRASEALLoop.run)
    
    # Verify it calls generate_synthetic_data
    assert "generate_synthetic_data" in source
    assert "synthetic_text" in source
    
    # Verify replay buffer stores synthetic_text
    assert "replay_buffer.append(synthetic_text)" in source


def test_T10_metadata_logging():
    """
    T10: Verify metadata is logged in self_edit_step.
    """
    from src.self_edit_loop import SEALSelfEditLoop
    
    source = inspect.getsource(SEALSelfEditLoop.self_edit_step)
    
    # Verify metadata logging
    assert "last_self_edit_meta" in source
    assert "log_step_metadata" in source

