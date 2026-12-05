"""
tests/test_overlap_measurement.py

Unit test for adapter overlap measurement with hand-made matrices.
"""

import torch
import pytest
from tools.measure_overlap import compute_pairwise_overlap, kaiming_uniform_init


def test_overlap_orthogonal_matrices():
    """Test overlap for truly orthogonal A matrices (should be ~0)."""
    torch.manual_seed(42)
    
    rank = 4
    in_features = 8
    
    # Create two A matrices
    A1 = torch.randn(rank, in_features)
    A2 = torch.randn(rank, in_features)
    
    # Orthogonalize them in the row space using Gram-Schmidt
    # Normalize A1
    for i in range(rank):
        A1[i] = A1[i] / torch.norm(A1[i])
    
    # Orthogonalize A2 against A1
    for i in range(rank):
        for j in range(rank):
            A2[i] = A2[i] - (torch.dot(A2[i], A1[j]) / torch.dot(A1[j], A1[j])) * A1[j]
        A2[i] = A2[i] / torch.norm(A2[i])
    
    A_dict = {1: A1, 2: A2}
    
    overlaps = compute_pairwise_overlap(A_dict)
    
    assert len(overlaps) == 1  # One pair: (1, 2)
    # With orthogonal rows, A1 @ A2.T should be small
    assert overlaps[0] < 10.0, f"Orthogonalized matrices should have small overlap, got {overlaps[0]}"


def test_overlap_identical_matrices():
    """Test overlap for identical A matrices (should be large)."""
    torch.manual_seed(42)
    
    rank = 4
    in_features = 8
    
    A1 = torch.randn(rank, in_features)
    A2 = A1.clone()  # Identical
    
    A_dict = {1: A1, 2: A2}
    
    overlaps = compute_pairwise_overlap(A_dict)
    
    assert len(overlaps) == 1
    
    # For identical matrices: ||A A^T||_F^2 = ||I||_F^2 * ||A||_F^4 (approximately)
    # Should be large (> 1.0 at minimum)
    expected = (torch.norm(A1 @ A1.T, p='fro') ** 2).item()
    assert overlaps[0] == pytest.approx(expected, rel=1e-5)
    assert overlaps[0] > 1.0, f"Identical matrices should have large overlap, got {overlaps[0]}"


def test_overlap_multiple_pairs():
    """Test overlap computation with 3 adapters (3 pairs)."""
    torch.manual_seed(42)
    
    rank = 4
    in_features = 8
    
    A1 = torch.randn(rank, in_features)
    A2 = torch.randn(rank, in_features)
    A3 = torch.randn(rank, in_features)
    
    A_dict = {1: A1, 2: A2, 3: A3}
    
    overlaps = compute_pairwise_overlap(A_dict)
    
    # Should have 3 pairs: (1,2), (1,3), (2,3)
    assert len(overlaps) == 3
    
    # Verify each overlap is computed correctly
    expected_12 = (torch.norm(A1 @ A2.T, p='fro') ** 2).item()
    expected_13 = (torch.norm(A1 @ A3.T, p='fro') ** 2).item()
    expected_23 = (torch.norm(A2 @ A3.T, p='fro') ** 2).item()
    
    assert overlaps[0] == pytest.approx(expected_12, rel=1e-5)
    assert overlaps[1] == pytest.approx(expected_13, rel=1e-5)
    assert overlaps[2] == pytest.approx(expected_23, rel=1e-5)


def test_kaiming_init_shape():
    """Test kaiming_uniform initialization produces correct shape."""
    rank = 16
    in_features = 1536
    
    A = kaiming_uniform_init((rank, in_features))
    
    assert A.shape == (rank, in_features)
    assert A.dtype == torch.float32


def test_overlap_zero_for_single_adapter():
    """Test overlap is empty list for single adapter (no pairs)."""
    A1 = torch.randn(4, 8)
    A_dict = {1: A1}
    
    overlaps = compute_pairwise_overlap(A_dict)
    
    assert len(overlaps) == 0, "Single adapter should have no pairs"


if __name__ == "__main__":
    test_overlap_orthogonal_matrices()
    test_overlap_identical_matrices()
    test_overlap_multiple_pairs()
    test_kaiming_init_shape()
    test_overlap_zero_for_single_adapter()
    print("✓ All overlap measurement tests pass")
