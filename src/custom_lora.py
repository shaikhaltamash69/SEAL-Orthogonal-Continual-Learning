"""
Custom LoRA implementation supporting multiple simultaneously active adapters.

This module provides a lightweight LoRA wrapper that allows:
- Multiple adapters active in forward pass (earlier frozen, current trainable)
- Cross-adapter orthogonality penalty computation
- Compatible interface with PEFT-based training loops
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class LoRAAdapter:
    """Single LoRA adapter with A and B matrices."""
    A: nn.Parameter  # shape (rank, in_features)
    B: nn.Parameter  # shape (out_features, rank)
    rank: int
    alpha: float
    frozen: bool = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute LoRA output: B @ A @ x, scaled by alpha/rank."""
        scaling = self.alpha / self.rank
        return (x @ self.A.T @ self.B.T) * scaling
    
    def freeze(self):
        """Freeze this adapter's parameters."""
        self.A.requires_grad = False
        self.B.requires_grad = False
        self.frozen = True
    
    def unfreeze(self):
        """Unfreeze this adapter's parameters."""
        self.A.requires_grad = True
        self.B.requires_grad = True
        self.frozen = False


class MultiAdapterLoRALayer(nn.Module):
    """
    LoRA layer supporting multiple simultaneously active adapters.
    
    Wraps a base linear layer and applies sum of all active adapters.
    """
    
    def __init__(self, base_layer: nn.Linear, rank: int, alpha: float, 
                 target_name: str):
        super().__init__()
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.target_name = target_name
        
        # Freeze base layer
        for param in self.base_layer.parameters():
            param.requires_grad = False
        
        # Dictionary of adapters: {adapter_id: LoRAAdapter}
        self.adapters: Dict[int, LoRAAdapter] = {}
        self.current_adapter_id: Optional[int] = None
    
    def add_adapter(self, adapter_id: int) -> LoRAAdapter:
        """
        Create and register a new LoRA adapter with standard initialization.
        
        A is initialized with Kaiming uniform (like nn.Linear.reset_parameters)
        B is initialized to zero (so adapter output is initially zero)
        """
        in_features = self.base_layer.in_features
        out_features = self.base_layer.out_features
        
        # Get device and dtype from base layer
        device = self.base_layer.weight.device
        dtype = self.base_layer.weight.dtype
        
        # Initialize A with Kaiming uniform (standard LoRA init)
        # Note: Using gain=1.0, while PEFT uses gain=√5 ≈ 2.236
        # This results in slightly smaller initial A values, which is acceptable
        # and documented here for reproducibility
        A = nn.Parameter(torch.empty(self.rank, in_features, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(A, a=torch.nn.init.calculate_gain('linear'))
        
        # Initialize B to zero
        B = nn.Parameter(torch.zeros(out_features, self.rank, device=device, dtype=dtype))
        
        adapter = LoRAAdapter(
            A=A,
            B=B,
            rank=self.rank,
            alpha=self.alpha,
            frozen=False
        )
        
        self.adapters[adapter_id] = adapter
        
        # Register parameters with module
        self.register_parameter(f'adapter_{adapter_id}_A', A)
        self.register_parameter(f'adapter_{adapter_id}_B', B)
        
        return adapter
    
    def set_current_adapter(self, adapter_id: int):
        """Set which adapter is currently being trained (unfrozen)."""
        if adapter_id not in self.adapters:
            raise ValueError(f"Adapter {adapter_id} not found")
        
        # Freeze all adapters
        for aid, adapter in self.adapters.items():
            adapter.freeze()
        
        # Unfreeze only the current adapter
        self.adapters[adapter_id].unfreeze()
        self.current_adapter_id = adapter_id
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: base output + sum of all adapter outputs.
        
        All adapters are active (contribute to output), but only current
        adapter has requires_grad=True.
        """
        result = self.base_layer(x)
        
        # Add contributions from all adapters
        for adapter in self.adapters.values():
            result = result + adapter.forward(x)
        
        return result
    
    def get_adapter_A_matrices(self) -> Dict[int, torch.Tensor]:
        """Return A matrices for all adapters (for orthogonality penalty)."""
        return {aid: adapter.A for aid, adapter in self.adapters.items()}


class MultiAdapterLoRAModel:
    """
    Manages multiple LoRA adapters across all target modules in a model.
    
    This is a minimal replacement for PeftModel that supports multiple
    simultaneously active adapters.
    """
    
    def __init__(self, model: nn.Module, target_modules: List[str], 
                 rank: int, alpha: float):
        self.model = model
        self.target_modules = target_modules
        self.rank = rank
        self.alpha = alpha
        
        # Dictionary mapping target_name -> MultiAdapterLoRALayer
        self.lora_layers: Dict[str, MultiAdapterLoRALayer] = {}
        
        # Wrap target modules
        self._wrap_target_modules()
    
    def _wrap_target_modules(self):
        """Replace target Linear layers with MultiAdapterLoRALayer wrappers."""
        for name, module in self.model.named_modules():
            # Check if this module name ends with any target module name
            if any(name.endswith(target) for target in self.target_modules):
                if isinstance(module, nn.Linear):
                    # Get parent module and attribute name
                    *parent_path, attr_name = name.split('.')
                    parent = self.model
                    for p in parent_path:
                        parent = getattr(parent, p)
                    
                    # Create wrapped layer
                    wrapped = MultiAdapterLoRALayer(
                        base_layer=module,
                        rank=self.rank,
                        alpha=self.alpha,
                        target_name=name
                    )
                    
                    # Replace in parent
                    setattr(parent, attr_name, wrapped)
                    self.lora_layers[name] = wrapped
    
    def add_adapter(self, adapter_id: int):
        """Add a new adapter to all target modules."""
        for layer in self.lora_layers.values():
            layer.add_adapter(adapter_id)
    
    def set_current_adapter(self, adapter_id: int):
        """Set which adapter is trainable (others frozen but active)."""
        for layer in self.lora_layers.values():
            layer.set_current_adapter(adapter_id)
    
    def get_all_adapter_A_matrices(self) -> Dict[str, Dict[int, torch.Tensor]]:
        """
        Get A matrices for orthogonality penalty computation.
        
        Returns:
            Dict mapping target_name -> {adapter_id: A_matrix}
        """
        return {
            name: layer.get_adapter_A_matrices()
            for name, layer in self.lora_layers.items()
        }
    
    def save_adapter(self, adapter_id: int, save_path: str):
        """Save a specific adapter's weights to disk."""
        state_dict = {}
        for name, layer in self.lora_layers.items():
            if adapter_id in layer.adapters:
                adapter = layer.adapters[adapter_id]
                state_dict[f'{name}.A'] = adapter.A.data
                state_dict[f'{name}.B'] = adapter.B.data
        
        torch.save({
            'adapter_id': adapter_id,
            'rank': self.rank,
            'alpha': self.alpha,
            'state_dict': state_dict
        }, save_path)
    
    def count_trainable_parameters(self) -> int:
        """Count number of trainable parameters."""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
