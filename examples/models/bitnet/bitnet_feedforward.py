"""
BitNet-specific feed-forward layer with sub-layer normalization.
"""

import torch
import torch.nn as nn

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../llama'))

from feed_forward import FeedForward
from norm import RMSNorm


class BitNetFeedForward(FeedForward):
    """
    BitNet feed-forward with additional sub-layer norm.
    """

    def __init__(self, args):
        super().__init__(dim=args.dim, hidden_dim=args.hidden_dim)
        self.ffn_layernorm = RMSNorm(args.hidden_dim, eps=args.norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with BitNet sub-layer norm.
        """
        gate_output = self.w1(x)
        up_output = self.w3(x)

        gate_activated = torch.nn.functional.silu(gate_output)

        ffn_intermediate = gate_activated * up_output

        ffn_intermediate = self.ffn_layernorm(ffn_intermediate)

        output = self.w2(ffn_intermediate)

        return output
