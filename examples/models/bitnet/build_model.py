#!/usr/bin/env python3
"""
Build full BitNet model with TQ2 quantized layers.
This creates a model compatible with ExecuTorch's LLaMA structure.
"""

import torch
import torch.nn as nn
from typing import Optional
import sys
import os
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../llama'))

from model_args import ModelArgs
from llama_transformer import Transformer, TransformerBlock
from attention import Attention
from feed_forward import FeedForward
from norm import RMSNorm
from rope import Rope

# Import BitNet-specific layers with sub-layer norms
from bitnet_attention import BitNetAttention
from bitnet_feedforward import BitNetFeedForward

from quantization.tq2_linear import TQ2Linear, replace_linear_with_tq2

print("Build BitNet Model with TQ2 Quantization")

weights_file = 'bitnet_quantized/bitnet_tq2.pt'
print(f"\nLoading TQ2 quantized weights from {weights_file}...")

if not os.path.exists(weights_file):
    print(f"File not found: {weights_file}")
    print(f"Run: python quantize_bitnet_full_tq2.py")
    sys.exit(1)

saved_dict = torch.load(weights_file)
tq2_weights = saved_dict['tq2_weights']
meta = saved_dict['_meta']

print(f"Loaded {meta['num_quantized_layers']} quantized layers")
print(f"Model: {meta['model']}")
print(f"Layers: {meta['num_layers']}")
print(f"Hidden size: {meta['hidden_size']}")
print(f"Intermediate size: {meta['intermediate_size']}")
print(f"Vocab size: {meta['vocab_size']}")

print(f"\nCreating model configuration...")
model_args = ModelArgs(
    dim=meta['hidden_size'],
    n_layers=meta['num_layers'],
    n_heads=16,
    n_kv_heads=16,
    vocab_size=meta['vocab_size'],
    hidden_dim=meta['intermediate_size'],
    norm_eps=1e-5,
    rope_theta=10000.0,
    head_dim=meta['hidden_size'] // 16,  # 1536 / 16 = 96
    use_kv_cache=True,
    use_sdpa_with_kv_cache_op=False,
    max_seq_len=128,
    max_context_len=128,
    apply_embedding=True,
    apply_output=True,
    attention_type="mha",
    attention_kwargs={},
    enable_dynamic_shape=False,
    use_hf_rope=True,
)


try:
    from transformers import AutoModelForCausalLM

    bitnet_model = AutoModelForCausalLM.from_pretrained(
        meta['model'],
        trust_remote_code=True,
        torch_dtype=torch.float32,
    )

except Exception as e:
    print(f"Failed to load original model: {e}")
    sys.exit(1)

print(f"\nBuilding ExecuTorch-compatible model...")

rope = Rope(
    params=model_args,
)

layers = nn.ModuleList()
for layer_idx in range(model_args.n_layers):
    print(f"  Creating BitNet layer {layer_idx}...")

    # Create standard TransformerBlock first
    block = TransformerBlock.from_type(layer_idx, model_args, rope)

    # Replace attention with BitNet attention (includes inner_attn_ln)
    block.attention = BitNetAttention(model_args, layer_idx, rope)

    # Replace feed_forward with BitNet feed_forward (includes ffn_layernorm)
    block.feed_forward = BitNetFeedForward(model_args)

    layers.append(block)

model = Transformer(
    params=model_args,
    layers=layers,
    rope=rope,
)


print(f"\nReplacing linear layers with TQ2Linear...")
print(f"  Mapping BitNet keys to ExecuTorch structure...")

# Create mapping from BitNet keys to ExecuTorch keys
# BitNet: "model.layers.0.self_attn.q_proj.weight"
# ExecuTorch: "layers.0.attention.wq"
key_mapping = {}

for key in tq2_weights.keys():
    if 'model.layers.' in key:
        parts = key.split('.')
        layer_idx = parts[2]

        if 'self_attn' in key:
            if 'q_proj' in key:
                new_key = f"layers.{layer_idx}.attention.wq"
            elif 'k_proj' in key:
                new_key = f"layers.{layer_idx}.attention.wk"
            elif 'v_proj' in key:
                new_key = f"layers.{layer_idx}.attention.wv"
            elif 'o_proj' in key:
                new_key = f"layers.{layer_idx}.attention.wo"
            else:
                continue
        elif 'mlp' in key:
            if 'gate_proj' in key:
                new_key = f"layers.{layer_idx}.feed_forward.w1"
            elif 'up_proj' in key:
                new_key = f"layers.{layer_idx}.feed_forward.w3"
            elif 'down_proj' in key:
                new_key = f"layers.{layer_idx}.feed_forward.w2"
            else:
                continue
        else:
            continue

        key_mapping[new_key] = key

print(f"Created mapping for {len(key_mapping)} layers")

tq2_weights_mapped = {
    new_key: tq2_weights[old_key]
    for new_key, old_key in key_mapping.items()
}

replace_linear_with_tq2(model, tq2_weights_mapped)

bitnet_state_dict = bitnet_model.state_dict()

if model.tok_embeddings is not None:
    model.tok_embeddings.weight.data.copy_(
        bitnet_model.model.embed_tokens.weight.data
    )
    print(f"Loaded embeddings")

print(f"\nFinding safetensors file for sub-layer norm weights...")
model_cache_dir = os.path.expanduser("~/.cache/huggingface/hub/models--1bitLLM--bitnet_b1_58-large")
safetensors_path = None

for root, dirs, files in os.walk(model_cache_dir):
    for f in files:
        if f == "model.safetensors":
            safetensors_path = os.path.join(root, f)
            break
    if safetensors_path:
        break

if not safetensors_path:
    print(f"Could not find model.safetensors in {model_cache_dir}")
    print(f"Please ensure the model is downloaded from HuggingFace")
    sys.exit(1)

print(f"Found safetensors: {safetensors_path}")

print(f"\nLoading sub-layer norms from safetensors...")
with safe_open(safetensors_path, framework="pt", device="cpu") as f:
    for layer_idx in range(model_args.n_layers):
        # Attention norm (pre-norm) - from HF model
        model.layers[layer_idx].attention_norm.weight.data.copy_(
            bitnet_model.model.layers[layer_idx].input_layernorm.weight.data
        )

        # Attention sub-layer norm (post-attention, pre-wo) - from safetensors
        inner_attn_ln_key = f"model.layers.{layer_idx}.self_attn.inner_attn_ln.weight"
        inner_attn_ln_weight = f.get_tensor(inner_attn_ln_key)
        model.layers[layer_idx].attention.inner_attn_ln.weight.data.copy_(
            inner_attn_ln_weight
        )

        # FFN norm (pre-norm) - from HF model
        model.layers[layer_idx].ffn_norm.weight.data.copy_(
            bitnet_model.model.layers[layer_idx].post_attention_layernorm.weight.data
        )

        # FFN sub-layer norm (post-gate/up, pre-down) - from safetensors
        ffn_layernorm_key = f"model.layers.{layer_idx}.mlp.ffn_layernorm.weight"
        ffn_layernorm_weight = f.get_tensor(ffn_layernorm_key)
        model.layers[layer_idx].feed_forward.ffn_layernorm.weight.data.copy_(
            ffn_layernorm_weight
        )

print(f"Loaded all sub-layer norms from safetensors (24 inner_attn_ln + 24 ffn_layernorm)")

model.norm.weight.data.copy_(
    bitnet_model.model.norm.weight.data
)

if model.output is not None:
    model.output.weight.data.copy_(
        bitnet_model.lm_head.weight.data
    )


output_file = 'bitnet_tq2_model.pt'
print(f"\nSaving model to {output_file}...")

save_dict = {
    'model_state_dict': model.state_dict(),
    'model_args': model_args,
    'key_mapping': key_mapping,
}

torch.save(save_dict, output_file)

file_size = os.path.getsize(output_file)
print(f"Saved ({file_size / 1024 / 1024:.2f} MB)")

print(f"\nModel summary:")
print(f"  Layers: {model_args.n_layers}")
print(f"  Hidden size: {model_args.dim}")
print(f"  Quantized linear layers: {len(key_mapping)}")
print(f"  KV cache enabled: {model_args.use_kv_cache}")
print(f"  Max sequence length: {model_args.max_seq_len}")

print(f"\nNext step:")
print(f"  python export_model.py  # Export to .pte format")
