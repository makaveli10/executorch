#!/usr/bin/env python3
"""
Quantize all linear layers in BitNet model to TQ2 format using FIXED quantization.
"""

import torch
import numpy as np
from quantization.tq_quantize import quantize_row_tq2_0
import os
from tqdm import tqdm
from safetensors import safe_open
from transformers import AutoConfig


model_name = "1bitLLM/bitnet_b1_58-large"
print(f"\nLoading {model_name} configuration...")

try:
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    print(f"Config loaded")
    print(f"Layers: {config.num_hidden_layers}")
    print(f"Hidden size: {config.hidden_size}")
    print(f"Intermediate size: {config.intermediate_size}")
    print(f"Vocab size: {config.vocab_size}")
except Exception as e:
    print(f"\nFailed to load config: {e}")
    exit(1)

print(f"\nFinding safetensors file...")
model_cache_dir = os.path.expanduser("~/.cache/huggingface/hub/models--1bitLLM--bitnet_b1_58-large")
safetensors_path = None

for root, dirs, files in os.walk(model_cache_dir):
    for f in files:
        if f == "model.safetensors":
            safetensors_path = os.path.join(root, f)
            break
    if safetensors_path:
        break

print(f"Found safetensors: {safetensors_path}")

state_dict = {}
with safe_open(safetensors_path, framework="pt", device="cpu") as f:
    keys = f.keys()
    print(f"Found {len(keys)} tensors in safetensors")

    for key in tqdm(keys, desc="Loading weights"):
        state_dict[key] = f.get_tensor(key)

inner_attn_ln_count = len([k for k in state_dict.keys() if 'inner_attn_ln' in k])
ffn_layernorm_count = len([k for k in state_dict.keys() if 'ffn_layernorm' in k])
print(f"Sub-layer norms present:")
print(f"  inner_attn_ln: {inner_attn_ln_count} (expected: 24)")
print(f"  ffn_layernorm: {ffn_layernorm_count} (expected: 24)")

weight_keys = [k for k in state_dict.keys() if 'weight' in k and len(state_dict[k].shape) == 2]
print(f"\nFound {len(weight_keys)} 2D weight tensors")

linear_layer_patterns = [
    'self_attn.q_proj',
    'self_attn.k_proj',
    'self_attn.v_proj',
    'self_attn.o_proj',
    'mlp.gate_proj',
    'mlp.up_proj',
    'mlp.down_proj',
]

def should_quantize(key: str) -> bool:
    for pattern in linear_layer_patterns:
        if pattern in key:
            return True
    return False

layers_to_quantize = [k for k in weight_keys if should_quantize(k)]
layers_to_keep = [k for k in weight_keys if not should_quantize(k)]
print(f"Layers to quantize (TQ2): {len(layers_to_quantize)}")
print(f"Layers to keep (FP32): {len(layers_to_keep)}")

# Validate dimensions
print(f"\nValidating dimensions...")
invalid_layers = []
for key in layers_to_quantize:
    tensor = state_dict[key]
    out_features, in_features = tensor.shape
    if in_features % 256 != 0:
        invalid_layers.append(key)

if invalid_layers:
    print(f"\n{len(invalid_layers)} layers have in_features not divisible by 256")
    layers_to_quantize = [k for k in layers_to_quantize if k not in invalid_layers]
    layers_to_keep.extend(invalid_layers)
else:
    print("All layers have valid dimensions for TQ2")

print(f"\nFinal count:")
print(f"  TQ2 quantized: {len(layers_to_quantize)}")
print(f"  FP32: {len(layers_to_keep)}")

print(f"Quantizing {len(layers_to_quantize)} layers to TQ2...")

tq2_weights = {}
quantization_stats = {}

for key in tqdm(layers_to_quantize, desc="Quantizing layers"):
    fp_weight = state_dict[key]
    out_features, in_features = fp_weight.shape

    fp_weight_np = fp_weight.cpu().float().numpy()

    tq2_weight = quantize_row_tq2_0(fp_weight_np)

    tq2_weights[key] = torch.from_numpy(tq2_weight)

    original_size = fp_weight.numel() * fp_weight.element_size()
    tq2_size = tq2_weight.nbytes
    compression = original_size / tq2_size

    quantization_stats[key] = {
        'shape': (out_features, in_features),
        'original_size_mb': original_size / 1024 / 1024,
        'tq2_size_mb': tq2_size / 1024 / 1024,
        'compression_ratio': compression
    }

total_original_size = sum(s['original_size_mb'] for s in quantization_stats.values())
total_tq2_size = sum(s['tq2_size_mb'] for s in quantization_stats.values())
overall_compression = total_original_size / total_tq2_size

print(f"\nTotal size:")
print(f"  Original (FP16): {total_original_size:.2f} MB")
print(f"  TQ2 quantized: {total_tq2_size:.2f} MB")
print(f"  Overall compression: {overall_compression:.2f}x")

output_dir = "bitnet_quantized"
os.makedirs(output_dir, exist_ok=True)
output_file = f"{output_dir}/bitnet_tq2.pt"

print(f"\nSaving quantized weights to {output_file}...")

save_dict = {
    'tq2_weights': tq2_weights,
    '_meta': {
        'model': model_name,
        'num_layers': config.num_hidden_layers,
        'hidden_size': config.hidden_size,
        'intermediate_size': config.intermediate_size,
        'vocab_size': config.vocab_size,
        'num_quantized_layers': len(tq2_weights),
    }
}

torch.save(save_dict, output_file)

file_size = os.path.getsize(output_file)
print(f"Saved ({file_size / 1024 / 1024:.2f} MB)")
print(f"\nNext step:")
print(f"  python build_model.py")
