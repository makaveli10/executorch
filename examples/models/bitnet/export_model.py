#!/usr/bin/env python3
"""
Export BitNet TQ2 model using the proper LLMEdgeManager approach with metadata.
"""

import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../llama'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../kernels/optimized/cpu'))

import tq2_custom_ops_lib

from executorch.extension.llm.export.builder import LLMEdgeManager, DType

model_file = 'bitnet_tq2_model.pt'
print(f"\nLoading model from {model_file}...")

if not os.path.exists(model_file):
    print(f"File not found: {model_file}")
    sys.exit(1)

saved_dict = torch.load(model_file, weights_only=False)
model_state_dict = saved_dict['model_state_dict']
model_args = saved_dict['model_args']

print(f"Loaded model")
print(f"Layers: {model_args.n_layers}")
print(f"Vocab size: {model_args.vocab_size}")
print(f"Max seq len: {model_args.max_seq_len}")

print(f"\nRecreating model...")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../llama'))
from llama_transformer import Transformer, TransformerBlock
from rope import Rope
from quantization.tq2_linear import TQ2Linear, replace_linear_with_tq2
from bitnet_attention import BitNetAttention
from bitnet_feedforward import BitNetFeedForward
import torch.nn as nn

rope = Rope(params=model_args)
layers = nn.ModuleList()
for layer_idx in range(model_args.n_layers):
    # Create standard TransformerBlock first
    block = TransformerBlock.from_type(layer_idx, model_args, rope)

    # Replace attention with BitNet attention (includes inner_attn_ln)
    block.attention = BitNetAttention(model_args, layer_idx, rope)

    # Replace feed_forward with BitNet feed_forward (includes ffn_layernorm)
    block.feed_forward = BitNetFeedForward(model_args)

    layers.append(block)

model = Transformer(params=model_args, layers=layers, rope=rope)

tq2_weights = {k.replace('.weight_tq2', ''): v for k, v in model_state_dict.items() if 'weight_tq2' in k}
replace_linear_with_tq2(model, tq2_weights)
model.load_state_dict(model_state_dict, strict=False)
model.eval()

for param in model.parameters():
    param.requires_grad = False
for buffer in model.buffers():
    buffer.requires_grad = False


# Create LLMEdgeManager with proper metadata
print(f"\nCreating LLMEdgeManager with metadata...")

# Example inputs - following the pattern from export_llama_lib.py
# use_kv_cache=True: the runner calls with single token + input_pos for decode steps.
# For export we trace with a single decode step (tokens shape [1,1], input_pos=[0]).
# The prefill is handled by calling forward N times (once per prompt token) with
# incrementing input_pos, which is the standard ExecuTorch LLaMA KV-cache pattern.
example_inputs = (
    torch.randint(0, model_args.vocab_size, (1, 1), dtype=torch.long),  # 1 token per step
)

example_kwarg_inputs = {
    "attn_options": {
        "input_pos": torch.tensor([0], dtype=torch.long)  # single decode position
    }
}

try:
    metadata = {
        "get_max_seq_len": model_args.max_seq_len,
        "get_max_context_len": model_args.max_seq_len,
        "get_n_layers": model_args.n_layers,
        "get_vocab_size": model_args.vocab_size,
        "use_kv_cache": model_args.use_kv_cache,
        "use_sdpa_with_kv_cache": False,
        "enable_dynamic_shape": False,
    }
    print(f"\nMetadata: {metadata}")

    # Create edge manager with the model
    edge_manager = LLMEdgeManager(
        model=model,
        modelname="bitnet_tq2",
        max_seq_len=model_args.max_seq_len,
        dtype=DType.fp32,
        use_kv_cache=model_args.use_kv_cache,
        example_inputs=example_inputs,
        example_kwarg_inputs=example_kwarg_inputs,
        enable_dynamic_shape=False,
        metadata=metadata,
        verbose=True,
    )

    print(f"LLMEdgeManager created")

    print(f"\nRunning pre-autograd export...")
    edge_manager = edge_manager.export()
    print(f"\nExporting to Edge dialect...")
    edge_manager = edge_manager.export_to_edge()
    print(f"\nConverting to ExecuTorch...")
    edge_manager = edge_manager.to_executorch()
    
    # Save the program
    output_file = "bitnet_tq2_llm.pte"
    print(f"\nSaving to {output_file}...")
    edge_manager.save_to_pte(output_file)
    
    file_size = os.path.getsize(output_file)
    print(f"Saved to {output_file} ({file_size / 1024 / 1024:.2f} MB)")
    
    print(f"\nNow run inference:")
    print(f"  ./cmake-out/examples/models/llama/llama_main \\")
    print(f"    --model_path={output_file} \\")
    print(f"    --tokenizer_path=bitnet_tokenizer.model \\")
    print(f"    --prompt=\"Hello, my name is\"")
    
except Exception as e:
    print(f"\nExport failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
