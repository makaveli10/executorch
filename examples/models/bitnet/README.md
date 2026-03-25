# BitNet with TQ2 Quantization

Support for running BitNet b1.58 models with TQ2 (ternary 2-bit) quantization on ExecuTorch.

## Overview

BitNet uses 1.58-bit quantization for weights (ternary values: {-1, 0, 1}). This implementation uses:

- **TQ2 format**: 2-bit per-weight storage with FP16 per-block scales (256 weights per block)
- **Two-stage quantization**: Matches llama.cpp's approach
  1. **Stage 1**: Global mean quantization (BitNet methodology) - creates F32 ternary values
  2. **Stage 2**: Per-block max quantization (TQ2 packing) - each 256-element block gets its own scale

## Quick Start

Make sure executorch is installed in a venv or conda setup.

```bash
cd examples/models/bitnet

python3 quantize_bitnet.py

python3 build_model.py

python3 export_model.py

cd ../../..
cmake \
    -DCMAKE_INSTALL_PREFIX=cmake-out \
    -DCMAKE_BUILD_TYPE=Release \
    -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
    -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
    -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
    -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON \
    -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON \
    -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
    -Bcmake-out .

cmake --build cmake-out -j8
cd cmake-out
make install
cd ..

cd examples/models/llama
rm -rf cmake-out-llama
cmake \
    -DCMAKE_INSTALL_PREFIX=/home/makaveli/workspace/executorch/cmake-out \
    -DCMAKE_BUILD_TYPE=Release \
    -Bcmake-out-llama .

cmake --build cmake-out-llama --target llama_main -j8

./cmake-out-llama/llama_main \
    --model_path=../bitnet/bitnet_tq2_llm.pte \
    --tokenizer_path=../bitnet/bitnet_tokenizer.model \
    --prompt="Hello, my name is"
```

## Getting the Tokenizer

The tokenizer is automatically downloaded with the model from HuggingFace:

```bash
huggingface-cli download 1bitLLM/bitnet_b1_58-large

cp ~/.cache/huggingface/hub/models--1bitLLM--bitnet_b1_58-large/snapshots/*/tokenizer.model \
   examples/models/bitnet/bitnet_tokenizer.model
```


## Custom Kernels

TQ2 dequantization kernels are located in:
- **C++ implementation**: `kernels/optimized/cpu/op_linear_tq2_0.cpp`
- **Header**: `kernels/optimized/cpu/op_linear_tq2_0.h`
- **Registration**: `kernels/optimized/cpu/tq2_custom_ops_lib.py`

The kernel performs matrix multiplication with on-the-fly dequantization:
```cpp
for each output neuron:
    for each 256-weight block:
        dequantize_block_tq2_0(block, weights_fp32)
        dot_product(input, weights_fp32)
```

## Requirements

```bash
pip install torch transformers safetensors tqdm
huggingface-cli download 1bitLLM/bitnet_b1_58-large
```


## Troubleshooting

### Token Repetition
If generation repeats tokens, verify:
1. Quantization uses two-stage approach (check `tq_quantize.py`)
2. Per-block scales vary (not all identical)
3. Dequantization kernel matches llama.cpp layout

### Debug Mode
Enable TQ2 debug logging:
```bash
DEBUG_TQ2=1 ./cmake-out-llama/llama_main --model_path=... --prompt="..."
```

## References

- **BitNet paper**: [The Era of 1-bit LLMs](https://arxiv.org/abs/2402.17764)
