#pragma once

#include "common-context.cuh"

// Fuse an MXFP8 decode and its sole matrix multiplication consumer when supported.
bool ggml_cuda_mul_mat_mxfp8(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_mul_mat_fp8(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * weight_scale = nullptr);
