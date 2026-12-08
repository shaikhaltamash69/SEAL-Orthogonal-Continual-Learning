from unittest.mock import Mock, patch
import torch

class MockBatchEncoding(dict):
    def __init__(self, data):
        super().__init__(data)
    
    def to(self, device):
        return self

tokenizer = Mock()
tokenizer.chat_template = "mock_template"
tokenizer.eos_token_id = 2

def mock_call(text, **kwargs):
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
    encoding = MockBatchEncoding({
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    })
    return encoding

tokenizer.__call__ = mock_call

def mock_apply_chat_template(messages, tokenize=False, add_generation_prompt=True):
    content = messages[0]["content"]
    return f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"

tokenizer.apply_chat_template = mock_apply_chat_template

# Test tokenizer
result = tokenizer("test text", return_tensors="pt")
print("Tokenizer result type:", type(result))
print("Tokenizer result keys:", list(result.keys()))

# Test unpacking
def test_generate(**kwargs):
    print("Generate received:", list(kwargs.keys()))
    input_ids = kwargs.get("input_ids")
    input_len = input_ids.shape[1] if hasattr(input_ids, "shape") else 10
    new_tokens = kwargs.get("max_new_tokens", 256)
    all_tokens = list(range(input_len + new_tokens))
    return torch.tensor([all_tokens])

outputs = test_generate(**result, max_new_tokens=256, do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None, pad_token_id=2)
print("Generate success! Output shape:", outputs.shape)
