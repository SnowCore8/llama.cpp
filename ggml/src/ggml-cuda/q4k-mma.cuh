#pragma once

#include "common-context.cuh"

// Opt-in Volta (sm_70) tensor-core path for the dense "down" q4_K matmul:
//   dst[M,N] = dequantize_q4_K(src0)[M,K] * src1[K,N]
// src0 is ggml q4_K [K,M], src1 is ggml F32 [K,N] (column-major), dst is ggml
// F32 [M,N] (column-major). src1 is converted to F16 and consumed as [N,K]
// (the transpose of the ggml layout, same memory); WMMA uses a col-major B
// operand and stores C with mem_col_major/ld=M. Returns true if handled.
bool ggml_cuda_q4k_mma_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                           const ggml_tensor * src1, ggml_tensor * dst, cudaStream_t stream, int cc);
