#include <executorch/kernels/optimized/cpu/op_linear_tq2_0.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/extension/kernel_util/make_boxed_from_unboxed_functor.h>

// Register the operator with ExecuTorch
EXECUTORCH_LIBRARY(executorch_custom, "linear_tq2_0.out", torch::executor::native::linear_tq2_0_out);
