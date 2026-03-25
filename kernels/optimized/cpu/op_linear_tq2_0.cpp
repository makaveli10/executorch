#include <executorch/kernels/optimized/cpu/op_linear_tq2_0.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cmath>

namespace torch {
namespace executor {
namespace native {

using Tensor = exec_aten::Tensor;
using ScalarType = exec_aten::ScalarType;

// TQ2_0 block structure - MUST match llama.cpp exactly!
// Each block quantizes 256 float values
// Stored as 66 bytes total (NOT 68!):
//   - 64 bytes for qs (quantized values, 2 bits per element) - FIRST!
//   - 2 bytes for d (fp16 scale) - SECOND!
// NO padding - this matches llama.cpp's block_tq2_0 structure
struct block_tq2_0 {
  uint8_t qs[64];  // 2 bits per element, 4 elements per byte - FIRST to match llama.cpp!
  uint16_t d;      // fp16 scale - SECOND to match llama.cpp!
} __attribute__((packed));  // Force no padding for exact 66-byte size

static_assert(sizeof(block_tq2_0) == 66, "block_tq2_0 must be 66 bytes to match llama.cpp");

// Convert fp16 to fp32 using ExecuTorch's Half type (from PyTorch c10)
inline float fp16_to_fp32(uint16_t h) {
  // Use c10::Half for proper IEEE 754 fp16 conversion
  torch::executor::Half half_val;
  // Copy the raw bits
  std::memcpy(&half_val, &h, sizeof(uint16_t));
  // Convert to float using c10's operator
  return static_cast<float>(half_val);
}

// Dequantize a single TQ2_0 block
// Based on llama.cpp implementation
void dequantize_block_tq2_0(const block_tq2_0* block, float* y) {
  const float d = fp16_to_fp32(block->d);

  // Iterate over 64 bytes in qs
  // Each byte contains 4 values (2 bits each)
  // Layout: for j in [0,1], for m in [0,31], byte at j*32+m contains:
  //   - element m + 0*32 + j*128 at bits 0-1
  //   - element m + 1*32 + j*128 at bits 2-3
  //   - element m + 2*32 + j*128 at bits 4-5
  //   - element m + 3*32 + j*128 at bits 6-7
  for (size_t j = 0; j < 2; ++j) {        // 2 halves of 128 elements each
    for (size_t l = 0; l < 4; ++l) {      // 4 values per byte
      for (size_t m = 0; m < 32; ++m) {   // 32 bytes per half
        uint8_t byte_val = block->qs[j * 32 + m];
        int8_t q = (byte_val >> (l * 2)) & 3;
        y[m + l * 32 + j * 128] = (float)(q - 1) * d;
      }
    }
  }
}

// Linear layer with TQ2_0 quantized weights
// input: [batch, in_features]
// weight_tq2: [out_features, (in_features / 256) * 66] as uint8
//   Each block of 256 weights is packed into 66 bytes:
//     - 64 bytes for qs (quantized values)
//     - 2 bytes for d (fp16 scale)
// bias: [out_features] (optional)
// output: [batch, out_features]
Tensor& linear_tq2_0_out(
    RuntimeContext& ctx,
    const Tensor& input,
    const Tensor& weight_tq2,
    exec_aten::optional<Tensor> bias,
    Tensor& out) {

  (void)ctx;

  // Handle both 2D and 3D inputs
  // 2D: [batch, in_features]
  // 3D: [batch, seq_len, in_features]
  const bool is_3d = (input.dim() == 3);
  const auto batch_size = input.size(0);
  const auto seq_len = is_3d ? input.size(1) : 1;
  const auto in_features = is_3d ? input.size(2) : input.size(1);
  const auto out_features = is_3d ? out.size(2) : out.size(1);
  const auto num_blocks = in_features / 256;

  // Debug logging (enable with DEBUG_TQ2=1)
  static bool debug_enabled = (std::getenv("DEBUG_TQ2") != nullptr);
  static int call_count = 0;
  call_count++;

  if (debug_enabled && call_count <= 3) {  // Only log first 3 calls
    fprintf(stderr, "\n[TQ2 DEBUG] Call #%d:\n", call_count);
    if (is_3d) {
      fprintf(stderr, "  Input shape: [%lld, %lld, %lld] (3D)\n", (long long)batch_size, (long long)seq_len, (long long)in_features);
    } else {
      fprintf(stderr, "  Input shape: [%lld, %lld] (2D)\n", (long long)batch_size, (long long)in_features);
    }
    fprintf(stderr, "  Weight shape: [%lld, %lld]\n", (long long)weight_tq2.size(0), (long long)weight_tq2.size(1));
    if (is_3d) {
      fprintf(stderr, "  Output shape: [%lld, %lld, %lld]\n", (long long)out.size(0), (long long)out.size(1), (long long)out_features);
    } else {
      fprintf(stderr, "  Output shape: [%lld, %lld]\n", (long long)out.size(0), (long long)out_features);
    }
    fprintf(stderr, "  Num blocks: %lld\n", (long long)num_blocks);
  }

  ET_KERNEL_CHECK(
      ctx,
      in_features % 256 == 0,
      InvalidArgument,
      out);

  // Each block is 66 bytes, weights should be stored as uint8
  ET_KERNEL_CHECK(
      ctx,
      weight_tq2.size(1) == num_blocks * 66,
      InvalidArgument,
      out);

  // Get data pointers
  const float* input_data = input.const_data_ptr<float>();
  const uint8_t* weight_data = weight_tq2.const_data_ptr<uint8_t>();
  float* out_data = out.mutable_data_ptr<float>();

  // Temporary buffer for dequantized weights (stack allocation for performance)
  float weight_deq[256];

  // Get bias pointer if present
  const float* bias_data = bias.has_value() ? bias.value().const_data_ptr<float>() : nullptr;

  // Compute matrix multiplication
  // For 3D input: process each position in sequence separately
  const int64_t total_positions = batch_size * seq_len;

  for (int64_t pos = 0; pos < total_positions; ++pos) {
    for (int64_t n = 0; n < out_features; ++n) {
      float sum = bias_data ? bias_data[n] : 0.0f;

      for (int64_t kb = 0; kb < num_blocks; ++kb) {
        // Get block pointer - each block is 66 bytes
        const int64_t block_idx = n * num_blocks + kb;
        const uint8_t* block_bytes = weight_data + block_idx * 66;
        const block_tq2_0* block =
            reinterpret_cast<const block_tq2_0*>(block_bytes);

        // Dequantize block
        dequantize_block_tq2_0(block, weight_deq);

        // Debug: Log first block of first output neuron
        if (debug_enabled && call_count <= 3 && pos == 0 && n == 0 && kb == 0) {
          float scale = fp16_to_fp32(block->d);
          fprintf(stderr, "  First weight block (neuron 0, block 0):\n");
          fprintf(stderr, "    Scale: %f\n", scale);
          fprintf(stderr, "    First 8 quantized bytes: ");
          for (int i = 0; i < 8; i++) {
            fprintf(stderr, "%02x ", block->qs[i]);
          }
          fprintf(stderr, "\n    First 8 dequantized weights: ");
          for (int i = 0; i < 8; i++) {
            fprintf(stderr, "%.3f ", weight_deq[i]);
          }
          fprintf(stderr, "\n    First 8 inputs: ");
          const float* input_block = input_data + pos * in_features + kb * 256;
          for (int i = 0; i < 8; i++) {
            fprintf(stderr, "%.3f ", input_block[i]);
          }
          fprintf(stderr, "\n");
        }

        // Compute dot product for this block
        const float* input_block = input_data + pos * in_features + kb * 256;
        for (int64_t k = 0; k < 256; ++k) {
          sum += input_block[k] * weight_deq[k];
        }
      }

      out_data[pos * out_features + n] = sum;

      // Debug: Log output statistics for first few neurons
      if (debug_enabled && call_count <= 3 && pos == 0 && n < 4) {
        fprintf(stderr, "  Output neuron %lld: %.6f\n", (long long)n, sum);
      }
    }
  }

  // Debug: Log output statistics
  if (debug_enabled && call_count <= 3) {
    const int64_t total_elements = total_positions * out_features;
    float out_min = out_data[0];
    float out_max = out_data[0];
    float out_sum = 0.0f;
    int nan_count = 0;
    int inf_count = 0;

    for (int64_t i = 0; i < total_elements; ++i) {
      float val = out_data[i];
      if (std::isnan(val)) {
        nan_count++;
      } else if (std::isinf(val)) {
        inf_count++;
      } else {
        out_min = std::min(out_min, val);
        out_max = std::max(out_max, val);
        out_sum += val;
      }
    }

    fprintf(stderr, "  Output stats:\n");
    fprintf(stderr, "    Range: [%.6f, %.6f]\n", out_min, out_max);
    fprintf(stderr, "    Mean: %.6f\n", out_sum / total_elements);
    if (nan_count > 0 || inf_count > 0) {
      fprintf(stderr, "    ⚠️  NaN count: %d, Inf count: %d\n", nan_count, inf_count);
    }
  }

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch
