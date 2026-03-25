"""
BitNet-specific attention layer with sub-layer normalization.

"""

import torch
import torch.nn as nn
from typing import Optional

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../llama'))

from attention import Attention
from norm import RMSNorm


class BitNetAttention(Attention):
    """
    BitNet attention with additional sub-layer norm.
    """

    def __init__(self, args, layer_id: int, rope, **kwargs):
        super().__init__()

        self.n_heads = args.n_heads
        self.n_kv_heads = args.n_kv_heads if args.n_kv_heads is not None else args.n_heads
        self.head_dim = args.head_dim
        self.dim = args.dim
        self.layer_id = layer_id
        self.rope = rope

        self.wq = nn.Linear(args.dim, args.n_heads * args.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, self.n_kv_heads * args.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, self.n_kv_heads * args.head_dim, bias=False)
        self.wo = nn.Linear(args.n_heads * args.head_dim, args.dim, bias=False)

        self.inner_attn_ln = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        **kwargs,
    ):
        """
        Forward pass with BitNet sub-layer norm.
        """
        bsz, seqlen, _ = x.shape
        input_pos = kwargs.get('input_pos')

        xq = self.wq(x)
        xk = self.wk(x)
        xv = self.wv(x)

        xq = xq.view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_kv_heads, self.head_dim)

        xq, xk = self.rope.forward(xq, xk, freqs_cos, freqs_sin)

        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        n_rep = self.n_heads // self.n_kv_heads
        if n_rep > 1:
            xk = xk.repeat_interleave(n_rep, dim=1)
            xv = xv.repeat_interleave(n_rep, dim=1)

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            xq, xk, xv,
            dropout_p=0.0,
            is_causal=True,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(bsz, seqlen, self.dim)

        attn_output = self.inner_attn_ln(attn_output)

        output = self.wo(attn_output)

        return output, None
