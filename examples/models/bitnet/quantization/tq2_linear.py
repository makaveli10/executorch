#!/usr/bin/env python3
"""
TQ2Linear: Custom linear layer using TQ2 quantized weights.
This module can be used as a drop-in replacement for nn.Linear.
"""

import torch
import torch.nn as nn
import sys
import os

# Add path to TQ2 custom ops (from examples/models/bitnet/quantization/ to kernels/optimized/cpu/)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../../kernels/optimized/cpu'))

import tq2_custom_ops_lib


class TQ2Linear(nn.Module):
    """
    Linear layer with TQ2 quantized weights.

    TQ2 format (matching llama.cpp):
    - 256 values packed into 66 bytes (NO padding!)
    - 64 bytes for quantized values (2 bits per element)
    - 2 bytes for fp16 scale
    - NO padding (this matches llama.cpp's block_tq2_0)

    Args:
        in_features: Size of input features
        out_features: Size of output features
        weight_tq2: Quantized weights of shape [out_features, num_blocks * 66] as uint8
                    where num_blocks = in_features // 256
        bias: Optional bias tensor (typically None for BitNet)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_tq2: torch.Tensor,
        bias: torch.Tensor = None,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features

        assert in_features % 256 == 0, f"in_features must be divisible by 256, got {in_features}"
        num_blocks = in_features // 256
        expected_weight_shape = (out_features, num_blocks * 66)

        assert weight_tq2.shape == expected_weight_shape, (
            f"Expected weight_tq2 shape {expected_weight_shape}, got {weight_tq2.shape}"
        )

        if weight_tq2.dtype != torch.uint8:
            raise TypeError(f"weight_tq2 must be uint8, got {weight_tq2.dtype}")

        self.register_buffer('weight_tq2', weight_tq2)

        if bias is not None:
            self.register_buffer('bias', bias)
        else:
            self.register_buffer('bias', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass using TQ2 quantized weights.
        """
        return torch.ops.executorch_custom.linear_tq2_0(x, self.weight_tq2, self.bias)

    def extra_repr(self) -> str:
        """String representation for debugging."""
        return (
            f'in_features={self.in_features}, '
            f'out_features={self.out_features}, '
            f'bias={self.bias is not None}, '
            f'quantization=TQ2'
        )


def replace_linear_with_tq2(
    module: nn.Module,
    tq2_weights_dict: dict,
    prefix: str = "",
) -> nn.Module:
    """
    Recursively replace all nn.Linear layers with TQ2Linear layers.
    """
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name

        if isinstance(child, nn.Linear):
            if full_name in tq2_weights_dict:
                weight_tq2 = tq2_weights_dict[full_name]

                bias = child.bias if hasattr(child, 'bias') else None

                tq2_layer = TQ2Linear(
                    in_features=child.in_features,
                    out_features=child.out_features,
                    weight_tq2=weight_tq2,
                    bias=bias,
                )

                setattr(module, name, tq2_layer)
                print(f"Replaced {full_name} with TQ2Linear")
            else:
                print(f"Skipping {full_name} (no TQ2 weights found)")
        else:
            replace_linear_with_tq2(child, tq2_weights_dict, full_name)

    return module


if __name__ == "__main__":

    in_features = 256
    out_features = 128

    num_blocks = in_features // 256
    weight_tq2 = torch.randint(0, 256, (out_features, num_blocks * 66), dtype=torch.uint8)

    layer = TQ2Linear(in_features, out_features, weight_tq2)

    print(f"\nCreated TQ2Linear layer:")
    print(f"  {layer}")
    print(f"  Weight shape: {layer.weight_tq2.shape}")

    x = torch.ones(1, in_features)
    output = layer(x)

    print(f"\nForward pass test:")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Output range: [{output.min().item():.3f}, {output.max().item():.3f}]")
