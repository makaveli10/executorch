#pragma once

#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {

// Linear layer with TQ2_0 quantized weights
Tensor& linear_tq2_0_out(
    RuntimeContext& ctx,
    const Tensor& input,
    const Tensor& weight_tq2,
    exec_aten::optional<Tensor> bias,
    Tensor& out);

} // namespace native
} // namespace executor
} // namespace torch
