#!/usr/bin/env python3
"""
Python schema definition for TQ2 CPU custom operator.
Fixed for ExecuTorch / EXIR tracing compatibility.
"""

import torch
from torch.library import Library, impl

lib = Library("executorch_custom", "DEF")

lib.define("linear_tq2_0(Tensor x, Tensor weight_tq2, Tensor? bias = None) -> Tensor")
lib.define("linear_tq2_0.out(Tensor x, Tensor weight_tq2, Tensor? bias = None, *, Tensor(a!) out) -> Tensor(a!)")

@impl(lib, "linear_tq2_0", "Meta")
def linear_tq2_0_meta(x: torch.Tensor, weight_tq2: torch.Tensor, bias: torch.Tensor = None):
    """
    Shape inference for tracing. This tells EXIR how big the output tensor
    will be without actually doing the math or baking 'zeros' into the graph.

    Input can be 2D [batch, in_features] or 3D [batch, seq_len, in_features]
    weight_tq2 has shape [out_features, num_blocks * 66]
    """
    if x.dim() == 2:
        out_shape = (x.size(0), weight_tq2.size(0))
    elif x.dim() == 3:
        out_shape = (x.size(0), x.size(1), weight_tq2.size(0))
    else:
        raise ValueError(f"Input must be 2D or 3D, got {x.dim()}D")

    return x.new_empty(out_shape)

@impl(lib, "linear_tq2_0.out", "Meta")
def linear_tq2_0_out_meta(
    x: torch.Tensor,
    weight_tq2: torch.Tensor,
    bias: torch.Tensor = None,
    *,
    out: torch.Tensor
):
    """
    Meta shape inference for the out variant.
    EXIR already knows the shape of 'out', so we just return it.
    """
    return out

