#include "q4k-mma.cuh"

#include <mma.h>

using namespace nvcuda;

static __device__ __forceinline__ uint32_t q4k_mma_h2_as_u32(const half2 h) {
    return *reinterpret_cast<const uint32_t *>(&h);
}

// Q4_K x F16 GEMM for Volta: 128x256 block tile, 8 warps with 64x64 warp tiles,
// BK = 32, double-buffered shared memory. The next A tile is dequantized into
// the other buffer between the two kk steps so unpacking overlaps the MMA.
//
// ggml layouts: src0 is q4_K [K,M] (row-major M x K over blocks), src1 is F32
// [K,N] column-major and dst is F32 [M,N] column-major. The F16 copy of src1
// keeps the same linear layout, which is the transpose [N,K] row-major; it is
// staged per K-tile as Bs[n][k] and loaded as a WMMA col-major B operand.
static constexpr int Q4K_MMA_TBM = 128;
static constexpr int Q4K_MMA_TBN = 256;
static constexpr int Q4K_MMA_BK  = 32;
static constexpr int Q4K_MMA_AS_LD = 40;   // 32 + pad
static constexpr int Q4K_MMA_BS_LD = 272;  // 256 + pad, layout [k][n]
static constexpr int Q4K_MMA_SMEM = 2 * (Q4K_MMA_TBM * Q4K_MMA_AS_LD + Q4K_MMA_BK * Q4K_MMA_BS_LD) * 2;

// F32 -> F16 conversion plus transpose: ggml src1 is [K,N] column-major with
// element (k,n) at k + n*K; the WMMA B operand needs [K,N] row-major with
// element (k,n) at k*N + n. 32x32 shared-memory tiles keep both sides coalesced.
static __global__ void q4k_mma_convert_transpose(const float * __restrict__ src,
                                                 half * __restrict__ dst,
                                                 int K, int N) {
    // 32 (n) x 32 (k) tile: 16-byte F32 loads and 8-byte F16 stores.
    __shared__ half tile[32][36];
    const int k0 = blockIdx.x * 32;
    const int n0 = blockIdx.y * 32;
    const int tx = threadIdx.x; // 0..7, k/4 within the tile
    const int ty = threadIdx.y; // 0..31, n within the tile
    {
        const int n = n0 + ty;
        const int k = k0 + 4 * tx;
        if (n < N && k + 3 < K) {
            const float4 v = *reinterpret_cast<const float4 *>(src + (size_t) n * K + k);
            const half2 a = __floats2half2_rn(v.x, v.y);
            const half2 b = __floats2half2_rn(v.z, v.w);
            *reinterpret_cast<uint2 *>(&tile[ty][4 * tx]) = make_uint2(q4k_mma_h2_as_u32(a), q4k_mma_h2_as_u32(b));
        }
    }
    __syncthreads();
    {
        const int k = k0 + ty;
        const int n = n0 + 4 * tx;
        if (k < K && n + 3 < N) {
            half h[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) h[j] = tile[4 * tx + j][ty];
            *reinterpret_cast<uint2 *>(dst + (size_t) k * N + n) =
                make_uint2(q4k_mma_h2_as_u32(__halves2half2(h[0], h[1])), q4k_mma_h2_as_u32(__halves2half2(h[2], h[3])));
        }
    }
}

static __global__ void __launch_bounds__(256, 1)
q4k_mma_gemm_kernel(const block_q4_K * __restrict__ A_q4, const half * __restrict__ B,
                    float * __restrict__ C, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    constexpr int TBM = Q4K_MMA_TBM;
    constexpr int TBN = Q4K_MMA_TBN;
    constexpr int BK = Q4K_MMA_BK;
    constexpr int AS_LD = Q4K_MMA_AS_LD;
    constexpr int BS_LD = Q4K_MMA_BS_LD;
    constexpr int NT = 256;
    constexpr int WMI = 4, WNJ = 4, WNN = 4;
    constexpr int APT = 16, ANCHUNK = 2, NCH = TBN / 8, BCPT = (BK * NCH) / NT;
    constexpr int AS_TILE = TBM * AS_LD;
    constexpr int BS_TILE = BK * BS_LD;

    extern __shared__ __align__(16) unsigned char smem[];
    half * As0 = reinterpret_cast<half *>(smem);
    half * As1 = As0 + AS_TILE;
    half * Bs0 = As1 + AS_TILE;
    half * Bs1 = Bs0 + BS_TILE;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = (warp / WNN) * 64;
    const int wn = (warp % WNN) * 64;
    const int arow = tid >> 1;
    const int apart = tid & 1;
    const int m0 = blockIdx.y * TBM;
    const int n0 = blockIdx.x * TBN;
    const int T = K / BK;

    struct Raw {
        uint4 hdr;
        uint32_t qw[4];
        uint4 b[4];
    };
    Raw r;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[WMI][WNJ];
    #pragma unroll
    for (int i = 0; i < WMI; ++i)
        #pragma unroll
        for (int j = 0; j < WNJ; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    auto load_raw = [&](int k0) {
        const int sblk = (k0 & 255) >> 5;
        const int kb = k0 >> 8;
        const block_q4_K * blk = A_q4 + (size_t)(m0 + arow) * (K / QK_K) + kb;
        r.hdr = __ldg(reinterpret_cast<const uint4 *>(blk));
        const uint4 * qp = reinterpret_cast<const uint4 *>(blk->qs + 32 * (sblk >> 1) + apart * APT);
        const uint4 qv = __ldg(qp);
        r.qw[0] = qv.x; r.qw[1] = qv.y; r.qw[2] = qv.z; r.qw[3] = qv.w;
        #pragma unroll
        for (int c = 0; c < BCPT; ++c) {
            const int slot = tid + c * NT;
            const int brow = slot / NCH;
            const int bch = slot % NCH;
            r.b[c] = __ldg(reinterpret_cast<const uint4 *>(B + (size_t)(k0 + brow) * N + n0 + bch * 8));
        }
    };

    auto dequant_all = [&](int k0, half * AsD, half * BsD) {
        const int sblk = (k0 & 255) >> 5;
        const int sh4 = (sblk & 1) * 4;
        const half2 dm2 = *reinterpret_cast<const half2 *>(&r.hdr.x);
        const float dbase = __low2float(dm2);
        const float mbase = __high2float(dm2);
        const uint32_t sw0 = r.hdr.y, sw1 = r.hdr.z, sw2 = r.hdr.w;
        uint32_t sc, mn;
        if (sblk < 4) {
            const uint32_t u = (uint32_t) sblk * 8;
            sc = (sw0 >> u) & 63; mn = (sw1 >> u) & 63;
        } else {
            const uint32_t u = (uint32_t)(sblk - 4) * 8;
            const uint32_t b2 = (sw2 >> u) & 0xFF, b0 = (sw0 >> u) & 0xFF, b1 = (sw1 >> u) & 0xFF;
            sc = (b2 & 0xF) | ((b0 >> 6) << 4);
            mn = (b2 >> 4) | ((b1 >> 6) << 4);
        }
        const float dsc = dbase * (float) sc;
        const float nmm = -mbase * (float) mn;
        uint32_t out[8];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t wv = r.qw[w];
            const uint32_t v0 = (wv >> (sh4 + 0)) & 0xF;
            const uint32_t v1 = (wv >> (sh4 + 8)) & 0xF;
            const uint32_t v2 = (wv >> (sh4 + 16)) & 0xF;
            const uint32_t v3 = (wv >> (sh4 + 24)) & 0xF;
            out[2 * w + 0] = q4k_mma_h2_as_u32(__floats2half2_rn(fmaf((float) v0, dsc, nmm), fmaf((float) v1, dsc, nmm)));
            out[2 * w + 1] = q4k_mma_h2_as_u32(__floats2half2_rn(fmaf((float) v2, dsc, nmm), fmaf((float) v3, dsc, nmm)));
        }
        half * dst = AsD + arow * AS_LD + apart * APT;
        #pragma unroll
        for (int c = 0; c < ANCHUNK; ++c) {
            *reinterpret_cast<uint4 *>(dst + 8 * c) = make_uint4(out[4 * c + 0], out[4 * c + 1], out[4 * c + 2], out[4 * c + 3]);
        }
        #pragma unroll
        for (int c = 0; c < BCPT; ++c) {
            const int slot = tid + c * NT;
            const int brow = slot / NCH;
            const int bch = slot % NCH;
            *reinterpret_cast<uint4 *>(BsD + brow * BS_LD + bch * 8) = r.b[c];
        }
    };

    auto compute_step = [&](int kk, half * As_, half * Bs_) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[WMI];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb[WNJ];
        #pragma unroll
        for (int i = 0; i < WMI; ++i) wmma::load_matrix_sync(fa[i], As_ + (wm + 16 * i) * AS_LD + kk * 16, AS_LD);
        #pragma unroll
        for (int j = 0; j < WNJ; ++j) wmma::load_matrix_sync(fb[j], Bs_ + (kk * 16) * BS_LD + wn + 16 * j, BS_LD);
        #pragma unroll
        for (int i = 0; i < WMI; ++i)
            #pragma unroll
            for (int j = 0; j < WNJ; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
    };

    load_raw(0);
    dequant_all(0, As0, Bs0);
    __syncthreads();

    for (int t = 0; t < T; t += 2) {
        if (t + 1 < T) load_raw((t + 1) * BK);
        compute_step(0, As0, Bs0);
        if (t + 1 < T) dequant_all((t + 1) * BK, As1, Bs1);
        compute_step(1, As0, Bs0);
        __syncthreads();

        if (t + 2 < T) load_raw((t + 2) * BK);
        compute_step(0, As1, Bs1);
        if (t + 2 < T) dequant_all((t + 2) * BK, As0, Bs0);
        compute_step(1, As1, Bs1);
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < WMI; ++i)
        #pragma unroll
        for (int j = 0; j < WNJ; ++j)
            wmma::store_matrix_sync(C + (size_t)(m0 + wm + 16 * i) + (size_t)(n0 + wn + 16 * j) * M,
                                    acc[i][j], M, wmma::mem_col_major);
#endif
}

bool ggml_cuda_q4k_mma_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                           const ggml_tensor * src1, ggml_tensor * dst, cudaStream_t stream, int cc) {
    // Opt-in and limited to the "down" projection: M is the weight rows. The
    // gate/up shape has M = 4 * M_down and is intentionally excluded.
    static const bool enabled = getenv("GGML_CUDA_Q4K_MMA_DOWN") != nullptr;
    if (!enabled) {
        return false;
    }
    if (cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q4_K || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (K <= 0 || M <= 0 || N <= 0) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N) {
        return false;
    }
    // Only the "down" projection: gate/up have M = 4*M_down (12288 vs 4096) and
    // the wide K = intermediate dimension. Restricting K also keeps the narrow
    // attention projections (K <= 4096) on their existing path: letting those
    // dispatch to this kernel costs ~9% on the 35B pp512 benchmark.
    if (M > 4096 || K < 8192 || M % Q4K_MMA_TBM != 0 || N % Q4K_MMA_TBN != 0 || K % QK_K != 0) {
        return false;
    }
    // Avoid the F16 src1 conversion for small matmuls where it cannot pay off.
    if (M < 512 || K < 1024 || (double) M * N * K < (double)(1LL << 27)) {
        return false;
    }
    if ((int64_t) src0->nb[0] != (int64_t) sizeof(block_q4_K) ||
        (int64_t) src0->nb[1] != (int64_t) ggml_row_size(GGML_TYPE_Q4_K, K)) {
        return false;
    }
    if ((int64_t) src1->nb[0] != (int64_t) sizeof(float) || (int64_t) src1->nb[1] != (int64_t) K * (int64_t) sizeof(float)) {
        return false;
    }
    if ((int64_t) dst->nb[0] != (int64_t) sizeof(float) || (int64_t) dst->nb[1] != (int64_t) M * (int64_t) sizeof(float)) {
        return false;
    }

    static bool logged = false;
    if (!logged) {
        GGML_LOG_INFO("%s: using opt-in Volta q4_K down tensor-core path (M=%lld, N=%lld, K=%lld)\n",
                      __func__, (long long) M, (long long) N, (long long) K);
        logged = true;
    }

    const long nB = (long) K * (long) N;
    ggml_cuda_pool_alloc<half> b_half(ctx.pool(), (size_t) nB);
    {
        const dim3 grid_conv((unsigned)(K / 32), (unsigned)(N / 32));
        const dim3 block_conv(8, 32);
        q4k_mma_convert_transpose<<<grid_conv, block_conv, 0, stream>>>((const float *) src1->data, b_half.get(), (int) K, (int) N);
        CUDA_CHECK(cudaGetLastError());
    }

    static bool inited = false;
    if (!inited) {
        CUDA_CHECK(cudaFuncSetAttribute(q4k_mma_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Q4K_MMA_SMEM));
        inited = true;
    }
    const dim3 grid((unsigned)(N / Q4K_MMA_TBN), (unsigned)(M / Q4K_MMA_TBM));
    q4k_mma_gemm_kernel<<<grid, 256, Q4K_MMA_SMEM, stream>>>(
        (const block_q4_K *) src0->data, b_half.get(), (float *) dst->data,
        (int) M, (int) N, (int) K);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
