from unittest.mock import Mock
import torch

class MockBatchEncoding(dict):
    def __init__(self, data):
        super().__init__(data)
    
    def to(self, device):
        return self

m = MockBatchEncoding({'input_ids': torch.tensor([[1, 2, 3]]), 'attention_mask': torch.tensor([[1, 1, 1]])})
print("Type:", type(m))
print("Keys:", list(m.keys()))
print("Can unpack:", {**m})

# Try what model.generate does
def test_gen(**kwargs):
    print("Received kwargs:", kwargs.keys())
    return torch.tensor([[1, 2, 3, 4, 5]])

result = test_gen(**m, max_new_tokens=256)
print("Success!")
