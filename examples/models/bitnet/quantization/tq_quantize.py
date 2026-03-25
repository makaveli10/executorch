#!/usr/bin/env python3
"""
TQ2_0 Quantization - BitNet b1.58
Matches llama.cpp's `convert_hf_to_gguf.py` specific integration for BitNet!

"""

import numpy as np
import struct

QK_K = 256  # Block size

def fp32_to_fp16_bytes(value: float) -> bytes:
    """Convert float32 to float16 and return as 2 bytes."""
    fp16_val = np.float16(value)
    return struct.pack('<e', fp16_val)


def quantize_row_tq2_0(weights: np.ndarray) -> np.ndarray:
    """
    Quantize a full weight tensor to TQ2_0 format
    """
    N, K = weights.shape
    assert K % QK_K == 0, f"K dimension must be divisible by {QK_K}, got {K}"

    num_blocks_K = K // QK_K

    global_mean = np.mean(np.abs(weights))
    if global_mean < 1e-5:
        global_mean = 1e-5

    # print(f"  Global mean: {global_mean:.6f}")

    # Quantize to ternary {-1, 0, 1}, then scale back to F32 ternary values
    id_global = 1.0 / global_mean
    weights_ternary = np.round(weights * id_global).clip(-1, 1) * global_mean

    # Check sparsity
    # sparsity = np.sum(weights_ternary == 0) / weights_ternary.size * 100
    # print(f"  Sparsity after Stage 1: {sparsity:.2f}% zeros")

    packed_data = []

    for n in range(N):
        row_packed = bytearray()
        for block_idx in range(num_blocks_K):
            start = block_idx * QK_K
            end = start + QK_K
            x_block = weights_ternary[n, start:end]

            # Per-block max
            amax = np.max(np.abs(x_block))
            d = amax if amax > 1e-5 else 1e-5
            id_scale = 1.0 / d

            x_normalized = x_block * id_scale
            x_rounded = np.round(x_normalized).clip(-1, 1)

            # Map from {-1, 0, 1} to {0, 1, 2}
            x_quant = (x_rounded + 1).astype(np.uint8)

            # Fast vectorized bitpacking mapping exactly to 64 bytes
            x_quant_reshaped = x_quant.reshape(2, 4, 32)
            q0 = x_quant_reshaped[:, 0, :] & 3
            q1 = (x_quant_reshaped[:, 1, :] & 3) << 2
            q2 = (x_quant_reshaped[:, 2, :] & 3) << 4
            q3 = (x_quant_reshaped[:, 3, :] & 3) << 6
            qs = (q0 | q1 | q2 | q3).astype(np.uint8).flatten()

            # Convert THIS block's scale to fp16
            d_bytes = fp32_to_fp16_bytes(d)

            # Pack: qs (64) + d (2) = 66 bytes
            row_packed.extend(qs)
            row_packed.extend(d_bytes)

        packed_data.append(row_packed)

    # print(f"  Total blocks quantized: {N * num_blocks_K}")
    return np.array(packed_data, dtype=np.uint8)


if __name__ == "__main__":

    test_weights = np.random.randn(4, 512).astype(np.float32)
    quantized = quantize_row_tq2_0(test_weights)
    print(f"\nFull matrix test:")
    print(f"  Input shape: {test_weights.shape}")
    print(f"  Output shape: {quantized.shape}")
    print(f"  Expected: (4, 132) [512/256*66*2=132] -> {quantized.shape == (4, 132)}")
    print(f"  Compression: {test_weights.nbytes / quantized.nbytes:.2f}x")

    print("BitNet TQ2_0 quantization complete!")
