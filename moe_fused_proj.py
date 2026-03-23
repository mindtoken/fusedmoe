"""Fused MoE up and gate projection for efficient computation.

This module provides a fused implementation of the two linear projections
used in MoE (Mixture of Experts) feed-forward networks with SwiGLU activation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


def fused_up_gate_proj(hidden_states: torch.Tensor, fused_weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute up and gate projections in a single operation.

    Uses a concatenated weight matrix to compute both projections with one GEMM,
    then splits the result. This is more efficient than two separate linear layers
    due to better memory bandwidth utilization and kernel fusion.

    Args:
        hidden_states: Input tensor of shape [..., hidden_size].
        fused_weight: Weight matrix of shape [2 * intermediate_size, hidden_size].
            Contains concatenated [up_proj_weight; gate_proj_weight].

    Returns:
        A tuple of (up_proj, gate_proj), each of shape [..., intermediate_size].

    Example:
        >>> batch_size, seq_len, hidden_size = 2, 128, 4096
        >>> intermediate_size = 11008
        >>> hidden = torch.randn(batch_size, seq_len, hidden_size)
        >>> weight = torch.randn(2 * intermediate_size, hidden_size)
        >>> up, gate = fused_up_gate_proj(hidden, weight)
        >>> up.shape, gate.shape
        (torch.Size([2, 128, 11008]), torch.Size([2, 128, 11008]))
    """
    # Single GEMM: [..., hidden_size] @ [hidden_size, 2 * intermediate_size]
    output = F.linear(hidden_states, fused_weight)

    # Split into up and gate projections along the last dimension
    up_proj, gate_proj = output.chunk(2, dim=-1)

    return up_proj, gate_proj


class FusedUpGateLinear(nn.Module):
    """Linear layer that computes fused up and gate projections for MoE.

    This module combines the up_proj and gate_proj linear layers into a single
    weight matrix for efficient computation. The output can be directly used
    with SwiGLU activation: swiglu(up, gate) = up * silu(gate).

    Attributes:
        hidden_size: Input dimension.
        intermediate_size: Output dimension for each projection.
        weight: Learnable weight of shape [2 * intermediate_size, hidden_size].
        bias: Optional learnable bias of shape [2 * intermediate_size].

    Example:
        >>> layer = FusedUpGateLinear(hidden_size=4096, intermediate_size=11008)
        >>> hidden = torch.randn(2, 128, 4096)
        >>> up, gate = layer(hidden)
        >>> # Apply SwiGLU: output = up * F.silu(gate)
        >>> output = up * F.silu(gate)
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        bias: bool = False,
        dtype: torch.dtype = None,
        device: torch.device = None,
    ):
        """Initialize the fused up/gate linear layer.

        Args:
            hidden_size: Input feature dimension.
            intermediate_size: Output feature dimension for each projection.
            bias: Whether to include bias terms. Default: False.
            dtype: Data type for parameters. Default: None (uses default dtype).
            device: Device for parameters. Default: None (uses default device).
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(
            torch.empty((2 * intermediate_size, hidden_size), **factory_kwargs)
        )

        if bias:
            self.bias = nn.Parameter(torch.empty(2 * intermediate_size, **factory_kwargs))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize weights using Xavier uniform initialization."""
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass computing both up and gate projections.

        Args:
            hidden_states: Input tensor of shape [..., hidden_size].

        Returns:
            Tuple of (up_proj, gate_proj), each of shape [..., intermediate_size].
        """
        output = F.linear(hidden_states, self.weight, self.bias)
        up_proj, gate_proj = output.chunk(2, dim=-1)
        return up_proj, gate_proj

    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, "
            f"intermediate_size={self.intermediate_size}, "
            f"bias={self.bias is not None}"
        )


@torch.compile(mode="reduce-overhead", fullgraph=False)
def compiled_fused_up_gate_proj(
    hidden_states: torch.Tensor, fused_weight: torch.Tensor, fused_bias: torch.Tensor = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compiled version of fused_up_gate_proj for repeated calls.

    This function is decorated with @torch.compile for additional optimization
    on repeated calls. Use this when the function will be called many times
    with the same tensor shapes.

    Args:
        hidden_states: Input tensor of shape [..., hidden_size].
        fused_weight: Weight matrix of shape [2 * intermediate_size, hidden_size].
        fused_bias: Optional bias of shape [2 * intermediate_size].

    Returns:
        Tuple of (up_proj, gate_proj), each of shape [..., intermediate_size].
    """
    output = F.linear(hidden_states, fused_weight, fused_bias)
    up_proj, gate_proj = output.chunk(2, dim=-1)
    return up_proj, gate_proj


if __name__ == "__main__":
    # Simple test
    print("Testing fused MoE projection...")

    # Test parameters
    batch_size, seq_len = 2, 128
    hidden_size = 4096
    intermediate_size = 11008

    # Create test tensors
    hidden = torch.randn(batch_size, seq_len, hidden_size)
    weight = torch.randn(2 * intermediate_size, hidden_size)

    # Test functional version
    up, gate = fused_up_gate_proj(hidden, weight)
    print(f"Input shape: {hidden.shape}")
    print(f"Weight shape: {weight.shape}")
    print(f"Up projection shape: {up.shape}")
    print(f"Gate projection shape: {gate.shape}")
    assert up.shape == (batch_size, seq_len, intermediate_size)
    assert gate.shape == (batch_size, seq_len, intermediate_size)

    # Test module version
    layer = FusedUpGateLinear(hidden_size, intermediate_size)
    up2, gate2 = layer(hidden)
    print(f"\nModule version output shapes: {up2.shape}, {gate2.shape}")

    # Test compiled version
    bias = torch.randn(2 * intermediate_size)
    up3, gate3 = compiled_fused_up_gate_proj(hidden, weight, bias)
    print(f"Compiled version output shapes: {up3.shape}, {gate3.shape}")

    # Verify SwiGLU can be applied
    swiglu_output = up * torch.nn.functional.silu(gate)
    print(f"\nSwiGLU output shape: {swiglu_output.shape}")

    print("\nAll tests passed!")
