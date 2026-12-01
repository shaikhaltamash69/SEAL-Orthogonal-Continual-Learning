"""
Per-task orthogonality penalty for real multi-adapter O-LoRA.

Computes L_orth = λ * Σ_{i<t} ||A_i A_t^T||_F^2
where A_i comes from DIFFERENT, frozen adapters.
"""

import torch
from typing import Dict


class PerTaskOLoRAPenalty:
    """
    Orthogonality penalty between different LoRA adapters.
    
    Key difference from OLoRAOrthogonalityPenalty:
    - Compares current adapter A_t against DIFFERENT frozen adapters A_i
    - Not comparing copies of the same adapter
    """
    
    def __init__(self, lam: float = 0.1):
        """
        Args:
            lam: Penalty coefficient (λ)
        """
        self.lam = lam
    
    def compute_penalty(
        self,
        current_adapter_id: int,
        all_A_matrices: Dict[str, Dict[int, torch.Tensor]]
    ) -> torch.Tensor:
        """
        Compute orthogonality penalty for current adapter against all previous.
        
        Args:
            current_adapter_id: ID of adapter being trained (t)
            all_A_matrices: Dict[target_name][adapter_id] = A_matrix
        
        Returns:
            penalty: Scalar tensor L_orth = λ * Σ_{i<t} Σ_modules ||A_i A_t^T||_F^2
        """
        # If this is the first adapter, no penalty
        if current_adapter_id == 1:
            return torch.tensor(0.0, device=self._get_device(all_A_matrices))
        
        total_penalty = 0.0
        
        # Iterate over all target modules
        for target_name, adapter_dict in all_A_matrices.items():
            if current_adapter_id not in adapter_dict:
                continue
            
            A_current = adapter_dict[current_adapter_id]  # shape (rank, in_features)
            
            # Sum penalty against all previous adapters i < t
            for prev_id in range(1, current_adapter_id):
                if prev_id not in adapter_dict:
                    continue
                
                A_prev = adapter_dict[prev_id]  # shape (rank, in_features)
                
                # Compute A_i @ A_t^T (rank x rank matrix)
                # Note: A_prev and A_current are both (rank, in_features)
                # So A_prev @ A_current.T gives (rank, rank)
                cross_product = A_prev @ A_current.T  # (rank, rank)
                
                # Frobenius norm squared
                penalty_term = torch.norm(cross_product, p='fro') ** 2
                total_penalty = total_penalty + penalty_term
        
        return self.lam * total_penalty
    
    def _get_device(self, all_A_matrices: Dict[str, Dict[int, torch.Tensor]]) -> torch.device:
        """Get device from first available A matrix."""
        for adapter_dict in all_A_matrices.values():
            for A in adapter_dict.values():
                return A.device
        return torch.device('cpu')
