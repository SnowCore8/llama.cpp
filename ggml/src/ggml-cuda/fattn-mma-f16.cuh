#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "q4-f16.cuh"

// Experimental fused q4/q8 Volta multi-stage staging. The measured single-stage
// path is faster for the current shapes, so keep the multi-stage path opt-in.
#ifndef GGML_CUDA_FA_FUSED_2STAGE
#define GGML_CUDA_FA_FUSED_2STAGE 1
#endif
// Stage both K and V raw chunks when K is q8; q4 keeps the fused K loader.
#ifndef GGML_CUDA_FA_FUSED_BOTH_RAW
#define GGML_CUDA_FA_FUSED_BOTH_RAW 1
#endif

// Test variant: prefetch only the next K tile, load V in one stage.
#ifndef GGML_CUDA_FA_FUSED_K_ONLY
#define GGML_CUDA_FA_FUSED_K_ONLY 0
#endif

#ifndef GGML_CUDA_FA_FUSED_V_ONLY
#define GGML_CUDA_FA_FUSED_V_ONLY 1
#endif
#include "fattn-common.cuh"

using namespace ggml_cuda_mma;

// Config options for the MMA kernel.
// Should not affect results, only speed/register pressure/shared memory use.
struct fattn_mma_config {
    int  nthreads;       // Number of threads per CUDA block.
    int  occupancy;      // Targeted occupancy for the MMA kernel.
    int  nbatch_fa;      // Number of KV rows per softmax rescaling of KQ rowsums and VKQ accumulators.
    int  nbatch_K2;      // Number of K half2 values in direction of DKQ to load in parallel.
    int  nbatch_V2;      // Number of V half2 values in direction of DV to load in parallel.
    int  nbatch_combine; // Number of VKQ half2 values in direction of DV to combine in parallel.
    int  nstages_target; // Number of pipeline stages to use ideally, 1 == always load data synchronously, 2 == preload data if there is hardware support.
    bool Q_in_reg;       // Whether the Q values should be kept permanently in registers.

    constexpr __host__ __device__ fattn_mma_config(
            int nthreads, int occupancy, int nbatch_fa, int nbatch_K2, int nbatch_V2, int nbatch_combine, int nstages_target, bool Q_in_reg) :
        nthreads(nthreads), occupancy(occupancy), nbatch_fa(nbatch_fa), nbatch_K2(nbatch_K2), nbatch_V2(nbatch_V2), nbatch_combine(nbatch_combine),
        nstages_target(nstages_target), Q_in_reg(Q_in_reg) {}
};

// Volta 2-stage: use a smaller KV tile so the register-staged pipeline fits without spilling.
static constexpr int GGML_CUDA_FATTN_MMA_VOLTA_STAGE_NBATCH_FA = 32;

#define GGML_CUDA_FATTN_MMA_CONFIG_CASE(DKQ_, DV_, ncols_, nthreads_, occupancy_, nbatch_fa_, nbatch_K2_, nbatch_V2_, nbatch_combine_, nstages_target_, Q_in_reg_) \
    if (DKQ == (DKQ_) && DV == (DV_) && ncols == (ncols_)) {                                                                                                       \
        static_assert((nthreads_)       % 32 == 0 && (nthreads_)       <= 512, "bad nthreads");                                                                    \
        static_assert(                               (occupancy_)      <=   8, "bad occupancy");                                                                   \
        static_assert((nbatch_fa_)      % 32 == 0 && (nbatch_fa_)      <= 256, "bad nbatch_fa");                                                                   \
        static_assert((nbatch_K2_)      %  4 == 0 && (nbatch_K2_)      <= 512, "bad nbatch_K2");                                                                   \
        static_assert((nbatch_V2_)      %  4 == 0 && (nbatch_V2_)      <= 256, "bad nbatch_V2");                                                                   \
        static_assert((nbatch_combine_) %  4 == 0 && (nbatch_combine_) <= 128, "bad nbatch_combine");                                                              \
        static_assert((nstages_target_)      >= 1 && (nstages_target_) <=   2, "bad nstages_target");                                                              \
        return fattn_mma_config{(nthreads_), (occupancy_), (nbatch_fa_), (nbatch_K2_), (nbatch_V2_), (nbatch_combine_), (nstages_target_), (Q_in_reg_)};           \
    }                                                                                                                                                              \

static constexpr __host__ __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config_ampere(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 40,  40,  8, 128, 2, 128,  24,  24,  24, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 40,  40, 16, 128, 2,  64,  24,  24,  24, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 40,  40, 32, 128, 2,  64,  24,  24,  24, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 40,  40, 64, 128, 2,  64,  24,  24,  24, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64,  8, 128, 2, 128,  32,  32,  32, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 16, 128, 2,  64,  32,  32,  32, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 32, 128, 2,  64,  32,  32,  32, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 64, 128, 2,  64,  32,  32,  32, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 72,  72,  8, 128, 2, 128,  40,  40,  40, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 72,  72, 16, 128, 2,  64,  40,  40,  40, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 72,  72, 32, 128, 2,  64,  40,  40,  40, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 72,  72, 64, 128, 2,  64,  40,  40,  40, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80,  8, 128, 2, 128,  40,  40,  40, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 16, 128, 2,  64,  40,  40,  40, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 32, 128, 2,  64,  40,  40,  40, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 64, 128, 2,  64,  40,  40,  40, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96,  8, 128, 2, 128,  48,  48,  48, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 16, 128, 2,  64,  48,  48,  48, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 32, 128, 2,  64,  48,  48,  48, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 64, 128, 2,  64,  48,  48,  48, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112,  8, 128, 2, 128,  56,  56,  56, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 16, 128, 2,  64,  56,  56,  56, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 32, 128, 2,  64,  56,  56,  56, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 64, 128, 2,  64,  56,  56,  56, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128,  8, 128, 2, 128,  64,  64,  64, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 16, 128, 2,  64,  64,  64,  64, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 32, 128, 2,  64,  64,  64,  64, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 64, 128, 2,  64,  64,  64,  64, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128,  8,  64, 4,  64,  96,  64,  64, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 16,  64, 4,  32,  96,  64,  64, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 32, 128, 2,  32,  96,  64,  64, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 64, 128, 2,  32,  96,  64,  64, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256,  8, 128, 2,  64, 128, 128, 128, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 16, 256, 1,  64, 128, 128, 128, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 32, 128, 2,  32, 128, 128, 128, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, 128, 2,  32, 128, 128, 128, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 32, 128, 2,  32, 128, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 64, 256, 1,  32, 128, 128, 128, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512,  8, 128, 2,  64, 128, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 16, 256, 1,  64, 128, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 32, 256, 1,  32, 128, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 64, 256, 1,  32, 128, 128, 128, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512,  8,  64, 4,  32, 288, 256, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 16,  64, 4,  32, 288, 256, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 32, 128, 2,  32, 160, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 64, 256, 1,  32, 160, 128, 128, 1, false);

    return fattn_mma_config(32, 1, 0, 0, 0, 0, 0, false);
}

static constexpr __host__ __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config_turing(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256,  8, 128, 2,  64, 128, 128, 128, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 16, 128, 2,  64, 128, 128, 128, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 32, 128, 2,  64, 128, 128,  64, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, 128, 2,  64, 128, 128,  64, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 32, 128, 2,  32, 128, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 64, 256, 1,  32, 128, 128, 128, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512,  8,  64, 4,  32,  96,  64, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 16,  64, 4,  32,  96,  64, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 32, 128, 2,  32, 128, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 64, 256, 1,  32, 128, 128, 128, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512,  8,  64, 4,  32,  96,  64, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 16,  64, 4,  32,  96,  64, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 32, 128, 2,  32, 160, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 64, 256, 1,  32, 160, 128, 128, 1, false);

    return ggml_cuda_fattn_mma_get_config_ampere(DKQ, DV, ncols);
}

static constexpr __host__ __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config_volta(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 32, 128, 2,  32, 128, 128,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 64, 256, 1,  32, 128, 128,  64, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512,  8,  64, 4,  32, 256, 256,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 16,  64, 4,  32, 256, 256,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 32, 128, 2,  32, 128, 128,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 64, 256, 1,  32, 128, 128,  64, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512,  8,  64, 4,  32, 288, 256,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 16,  64, 4,  32, 288, 256,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 32, 128, 2,  32, 160, 128,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 64, 256, 1,  32, 160, 128,  64, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 32, 128, 2,  32, 128, 128,  64, 1, false);
    // 256/256: keep Q in SMEM, Q_in_reg makes the kernel spill at 255 registers per thread.
    // Full-head K/V tiles so the 2-stage pipeline can stage them; the combine tile stays small.
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, 256, 1,  32, 128, 128,  64, 2, false);

    // TODO tune specifically for Volta
    return ggml_cuda_fattn_mma_get_config_ampere(DKQ, DV, ncols);
}

static constexpr __host__ __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config_rdna(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 40,  40,  8, 128, 2,  64,  24,  24,  24, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 40,  40, 16, 128, 2,  64,  24,  24,  24, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 40,  40, 32, 128, 2,  64,  24,  24,  24, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 40,  40, 64, 128, 2,  64,  24,  24,  24, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64,  8, 128, 2,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 16, 128, 2,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 32, 128, 2,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 64, 128, 2,  64,  32,  32,  32, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 72,  72,  8,  64, 2,  32,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 72,  72, 16,  64, 2,  32,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 72,  72, 32, 128, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 72,  72, 64, 128, 2,  64,  40,  40,  40, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80,  8,  64, 2,  32,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 16,  64, 2,  32,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 32, 128, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 64, 128, 2,  64,  40,  40,  40, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96,  8,  64, 2,  32,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 16,  64, 2,  32,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 32, 128, 2,  64,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 64, 128, 2,  64,  48,  48,  48, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112,  8,  64, 2,  32,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 16,  64, 2,  32,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 32, 128, 2,  64,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 64, 128, 2,  64,  56,  56,  56, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128,  8,  64, 2,  32,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 16,  64, 2,  32,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 32, 128, 2,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 64, 128, 2,  64,  64,  64,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128,  8,  64, 2,  32,  96,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 16,  64, 2,  32,  96,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 32, 128, 2,  64,  96,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 64, 128, 2,  64,  96,  64,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256,  8,  64, 2,  32, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 16,  64, 2,  32, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 32, 256, 2,  64, 128, 128,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, 256, 2,  64, 128, 128,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 32, 128, 2,  32, 160, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 64, 128, 2,  32, 160, 128, 128, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512,  8, 128, 3,  64,  96,  64, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 16, 128, 3,  64,  96,  64, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 32, 128, 2,  32, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 64, 128, 2,  32, 128, 128, 128, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512,  8, 128, 3,  64,  96,  64, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 16, 128, 3,  64,  96,  64, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 32, 128, 2,  32, 160, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 64, 128, 2,  32, 160, 128, 128, 1, true);

    return fattn_mma_config(32, 1, 0, 0, 0, 0, 0, false);
}

static constexpr __host__ __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config_cdna(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 40,  40,  8, 256, 2,  64,  24,  24,  24, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 40,  40, 16, 256, 2,  64,  24,  24,  24, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 40,  40, 32, 256, 2,  64,  24,  24,  24, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 40,  40, 64, 256, 2,  64,  24,  24,  24, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64,  8, 128, 1,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 16, 256, 2,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 32, 256, 2,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 64, 256, 3,  64,  32,  32,  32, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 72,  72,  8, 256, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 72,  72, 16, 256, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 72,  72, 32, 256, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 72,  72, 64, 256, 2,  64,  40,  40,  40, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80,  8, 256, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 16, 256, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 32, 256, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 64, 256, 2,  64,  40,  40,  40, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96,  8, 256, 2,  64,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 16, 256, 2,  64,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 32, 256, 2,  64,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 64, 256, 2,  64,  48,  48,  48, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112,  8, 256, 2,  64,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 16, 256, 2,  64,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 32, 256, 2,  64,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 64, 256, 2,  64,  56,  56,  56, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128,  8, 256, 2,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 16, 256, 2,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 32, 256, 2,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 64, 256, 2,  64,  64,  64,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128,  8, 256, 1,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 16, 256, 1,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 32, 256, 1,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 64, 512, 1,  64,  64,  64,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256,  8, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 16, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 32, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, 512, 1,  64, 128, 128,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 32, 256, 1,  64, 160, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 64, 256, 1,  64, 160, 128, 128, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512,  8, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 16, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 32, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 64, 256, 1,  64, 128, 128, 128, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512,  8, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 16, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 32, 256, 1,  64, 160, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 64, 256, 1,  64, 160, 128, 128, 1, true);

    return fattn_mma_config(32, 1, 0, 0, 0, 0, 0, false);
}

static __host__ fattn_mma_config ggml_cuda_fattn_mma_get_config(const int DKQ, const int DV, const int ncols, const int cc) {
    if (ampere_mma_available(cc)) {
        return ggml_cuda_fattn_mma_get_config_ampere(DKQ, DV, ncols);
    }
    if (turing_mma_available(cc)) {
        return ggml_cuda_fattn_mma_get_config_turing(DKQ, DV, ncols);
    }
    if (amd_mfma_available(cc)) {
        return ggml_cuda_fattn_mma_get_config_cdna(DKQ, DV, ncols);
    }
    if (amd_wmma_available(cc)) {
        return ggml_cuda_fattn_mma_get_config_rdna(DKQ, DV, ncols);
    }
    GGML_ASSERT(volta_mma_available(cc));
    return ggml_cuda_fattn_mma_get_config_volta(DKQ, DV, ncols);
}

static constexpr __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config(const int DKQ, const int DV, const int ncols) {
#if defined(AMPERE_MMA_AVAILABLE)
    return ggml_cuda_fattn_mma_get_config_ampere(DKQ, DV, ncols);
#elif defined(TURING_MMA_AVAILABLE)
    return ggml_cuda_fattn_mma_get_config_turing(DKQ, DV, ncols);
#elif defined(AMD_MFMA_AVAILABLE)
    return ggml_cuda_fattn_mma_get_config_cdna(DKQ, DV, ncols);
#elif defined(VOLTA_MMA_AVAILABLE)
    return ggml_cuda_fattn_mma_get_config_volta(DKQ, DV, ncols);
#elif defined(AMD_WMMA_AVAILABLE)
    return ggml_cuda_fattn_mma_get_config_rdna(DKQ, DV, ncols);
#else
    GGML_UNUSED_VARS(DKQ, DV, ncols);
    return fattn_mma_config(32, 1, 0, 0, 0, 0, 0, false);
#endif // defined(AMPERE_MMA_AVAILABLE)
}

static __host__ int ggml_cuda_fattn_mma_get_nthreads(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).nthreads;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_nthreads(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).nthreads;
}

static __host__ int ggml_cuda_fattn_mma_get_occupancy(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).occupancy;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_occupancy(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).occupancy;
}

static __host__ int ggml_cuda_fattn_mma_get_nbatch_fa(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).nbatch_fa;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_nbatch_fa(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).nbatch_fa;
}

static __host__ int ggml_cuda_fattn_mma_get_nbatch_K2(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).nbatch_K2;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_nbatch_K2(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).nbatch_K2;
}

static __host__ int ggml_cuda_fattn_mma_get_nbatch_V2(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).nbatch_V2;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_nbatch_V2(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).nbatch_V2;
}

static __host__ int ggml_cuda_fattn_mma_get_nbatch_combine(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).nbatch_combine;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_nbatch_combine(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).nbatch_combine;
}

static __host__ int ggml_cuda_fattn_mma_get_nstages_target(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).nstages_target;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_nstages_target(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).nstages_target;
}

static __host__ bool ggml_cuda_fattn_mma_get_Q_in_reg(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).Q_in_reg;
}

static constexpr __device__ bool ggml_cuda_fattn_mma_get_Q_in_reg(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).Q_in_reg;
}

static constexpr __device__ int get_cols_per_thread() {
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    return 1; // AMD has a single column per thread.
#else
    return 2; // This is specifically KQ columns, Volta only has a single VKQ column.
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
}

static __host__ int get_cols_per_warp(const int cc) {
    if (turing_mma_available(cc) || amd_wmma_available(cc) || amd_mfma_available(cc)) {
        return 16;
    } else {
        // Volta
        return 32;
    }
}

static __host__ bool ggml_cuda_fattn_mma_get_swizzled(const int DKQ, const int DV, const int ncols, const int cc) {
    return turing_mma_available(cc) &&
        ggml_cuda_fattn_mma_get_nbatch_K2(DKQ, DV, ncols, cc) % 32 == 0 && ggml_cuda_fattn_mma_get_nbatch_V2(DKQ, DV, ncols, cc) % 32 == 0;
}

static constexpr __device__ bool ggml_cuda_fattn_mma_get_swizzled(const int DKQ, const int DV, const int ncols) {
#ifdef TURING_MMA_AVAILABLE
    return ggml_cuda_fattn_mma_get_nbatch_K2(DKQ, DV, ncols) % 32 == 0 && ggml_cuda_fattn_mma_get_nbatch_V2(DKQ, DV, ncols) % 32 == 0;
#else
    GGML_UNUSED_VARS(DKQ, DV, ncols);
    return false;
#endif // TURING_MMA_AVAILABLE
}

// ------------------------------------------------------------------------------------------------------------------

static __host__ int ggml_cuda_fattn_mma_get_nstages(const int DKQ, const int DV, const int ncols1, const int ncols2, const int cc, const bool use_sparse) {
    if (ncols2 < 2) {
        return 0;
    }
    const int ncols = ncols1*ncols2;
    if (cp_async_available(cc)) {
        const int nstages_target = ggml_cuda_fattn_mma_get_nstages_target(DKQ, DV, ncols, cc);
        // sparse gather is not implemented for multi-stage loading
        return use_sparse && nstages_target > 1 ? 1 : nstages_target;
    }
    // Volta has no cp.async, its 2-stage pipeline stages the loads in registers. Only use it where the SMEM budget
    // and the tile sizes allow it, otherwise the 2nd stage buffer would halve the occupancy.
    if (use_sparse || !volta_mma_available(cc) || (DKQ != 128 && !(DKQ == 256 && ncols == 64)) ||
            ggml_cuda_fattn_mma_get_nstages_target(DKQ, DV, ncols, cc) < 2 ||
            ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, ncols, cc) > 64 ||
            ggml_cuda_fattn_mma_get_nbatch_K2(DKQ, DV, ncols, cc) != GGML_PAD(DKQ, 16)/2 ||
            ggml_cuda_fattn_mma_get_nbatch_V2(DKQ, DV, ncols, cc) != GGML_PAD(DV, 16)/2) {
        return 0;
    }
    return 2;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_nstages(
        const int DKQ, const int DV, const int ncols1, const int ncols2, const bool use_sparse) {
#ifdef CP_ASYNC_AVAILABLE
    const int nstages_target = ncols2 >= 2 ? ggml_cuda_fattn_mma_get_nstages_target(DKQ, DV, ncols1*ncols2) : 0;
    // sparse gather is not implemented for multi-stage loading
    return use_sparse && nstages_target > 1 ? 1 : nstages_target;
#elif defined(VOLTA_MMA_AVAILABLE)
    // Volta has no cp.async, the 2-stage pipeline stages the loads in registers instead. Keep the eligibility
    // check in sync with the host side to guarantee the same SMEM layout.
    if (use_sparse || ncols2 < 2 || (DKQ != 128 && !(DKQ == 256 && ncols1*ncols2 == 64))) {
        return 0;
    }
    const int ncols = ncols1*ncols2;
    if (ggml_cuda_fattn_mma_get_nstages_target(DKQ, DV, ncols) < 2 ||
            ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, ncols) > 64 ||
            ggml_cuda_fattn_mma_get_nbatch_K2(DKQ, DV, ncols) != GGML_PAD(DKQ, 16)/2 ||
            ggml_cuda_fattn_mma_get_nbatch_V2(DKQ, DV, ncols) != GGML_PAD(DV, 16)/2) {
        return 0;
    }
    return 2;
#else
    GGML_UNUSED_VARS(DKQ, DV, ncols1, ncols2, use_sparse);
    return 0;
#endif // CP_ASYNC_AVAILABLE
}

// ------------------------------------------------------------------------------------------------------------------

// Fused quantized KV load for the Volta single-stage path. The raw q8_0/q4_0
// blocks are dequantized straight into the f16 tile instead of an f16 copy.
constexpr int FATTN_MMA_FUSED_NONE      = 0;
constexpr int FATTN_MMA_FUSED_Q8_0      = 1;
constexpr int FATTN_MMA_FUSED_Q4_0      = 2;
constexpr int FATTN_MMA_FUSED_Q8K_Q4V   = 3;
constexpr int FATTN_MMA_FUSED_Q4K_Q8V   = 4;

static __device__ __host__ constexpr int ggml_cuda_fused_k_type(const int fused) {
    return (fused == FATTN_MMA_FUSED_Q4_0 || fused == FATTN_MMA_FUSED_Q4K_Q8V) ?
        FATTN_MMA_FUSED_Q4_0 : FATTN_MMA_FUSED_Q8_0;
}

static __device__ __host__ constexpr int ggml_cuda_fused_v_type(const int fused) {
    return (fused == FATTN_MMA_FUSED_Q4_0 || fused == FATTN_MMA_FUSED_Q8K_Q4V) ?
        FATTN_MMA_FUSED_Q4_0 : FATTN_MMA_FUSED_Q8_0;
}

template<int fused, int stride_tile, int nwarps, int nbatch_fa>
static __device__ __forceinline__ void flash_attn_ext_f16_load_tile_fused(
        const char * KV, half2 * tile_KV, const int D2, const int64_t stride_KV,
        const int k_VKQ_0, const int blk_off, const int i_sup,
        const int32_t * const __restrict__ indices, const bool oob_check) {
    static_assert(fused == FATTN_MMA_FUSED_Q8_0 || fused == FATTN_MMA_FUSED_Q4_0, "bad fused type");
    static_assert(ggml_cuda_get_physical_warp_size() == 32, "fused Volta path needs 32-lane warps");
    constexpr int block_bytes = fused == FATTN_MMA_FUSED_Q8_0 ? sizeof(block_q8_0) : sizeof(block_q4_0);
    const int nblk = D2 / 16;
    const int total = nbatch_fa * nblk;

    for (int u = threadIdx.y*32 + threadIdx.x; u < total; u += nwarps*32) {
        const int i = u / nblk;
        const int j = u % nblk;
        const int64_t i_KV = indices ? max(indices[k_VKQ_0 + i], 0) : int64_t(k_VKQ_0 + i);
        const bool  valid  = !oob_check || i < i_sup;
        const char * b = KV + i_KV*stride_KV + (blk_off + j)*block_bytes;

#pragma unroll
        for (int q = 0; q < 4; ++q) {
            alignas(16) half vals[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (valid) {
                if constexpr (fused == FATTN_MMA_FUSED_Q8_0) {
                    const block_q8_0 * x = (const block_q8_0 *) b;
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const half2 h = ggml_cuda_q4_f16::cvt_q8_0_to_f16x2(*x, 4*q + l);
                        vals[2*l + 0] = h.x;
                        vals[2*l + 1] = h.y;
                    }
                } else {
                    const block_q4_0 * x = (const block_q4_0 *) b;
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const half2 h = ggml_cuda_q4_f16::cvt_q4_0_to_f16x2(*x, 4*q + l);
                        vals[2*l + 0] = h.x;
                        vals[2*l + 1] = h.y;
                    }
                }
            }
            ggml_cuda_memcpy_1<16>(swizzle<stride_tile>(tile_KV, i*stride_tile + (4*j + q)*4, i), vals);
        }
    }
}

struct fused_raw_chunk {
    uint32_t w0;
    uint32_t w1;
    half d;
};

template<int fused>
static __device__ __forceinline__ fused_raw_chunk flash_attn_ext_f16_load_raw_chunk(
        const char * KV, const int64_t stride_KV, const int i_KV, const int kv) {
    constexpr int block_bytes = fused == FATTN_MMA_FUSED_Q8_0 ? sizeof(block_q8_0) : sizeof(block_q4_0);
    const int b = kv / 4;
    const int q = kv & 3;
    const char * base = KV + i_KV*stride_KV + b*block_bytes;
    fused_raw_chunk r;
    ggml_cuda_memcpy_1<2>(&r.d, base);
    const char * src = base + 2 + 8*(fused == FATTN_MMA_FUSED_Q8_0 ? q : (q & 1));
    uint16_t s0, s1, s2, s3;
    ggml_cuda_memcpy_1<2>(&s0, src + 0);
    ggml_cuda_memcpy_1<2>(&s1, src + 2);
    ggml_cuda_memcpy_1<2>(&s2, src + 4);
    ggml_cuda_memcpy_1<2>(&s3, src + 6);
    r.w0 = uint32_t(s0) | (uint32_t(s1) << 16);
    r.w1 = uint32_t(s2) | (uint32_t(s3) << 16);
    return r;
}

template<int fused>
static __device__ __forceinline__ void flash_attn_ext_f16_dequant_raw_chunk(
        const fused_raw_chunk & r, const int kv, half * vals) {
    const bool high = fused == FATTN_MMA_FUSED_Q4_0 && (kv & 2) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = i < 2 ? r.w0 : r.w1;
        const int s = 16*(i & 1);
        int n0;
        int n1;
        if constexpr (fused == FATTN_MMA_FUSED_Q8_0) {
            n0 = (int) (int8_t) ((w >> s) & 0xFF);
            n1 = (int) (int8_t) ((w >> (s + 8)) & 0xFF);
        } else {
            const int shift = high ? 4 : 0;
            n0 = (int) ((w >> (s + shift)) & 0xF) - 8;
            n1 = (int) ((w >> (s + 8 + shift)) & 0xF) - 8;
        }
        const half2 h = __hmul2(__halves2half2(__int2half_rn(n0), __int2half_rn(n1)), __half2half2(r.d));
        vals[2*i + 0] = h.x;
        vals[2*i + 1] = h.y;
    }
}

template<int fused, int nwarps, int nbatch_fa, int D2>
static __device__ __forceinline__ void flash_attn_ext_f16_stage_tile_fused(
        const char * KV, char * stage, const int64_t stride_KV, const int k_VKQ_0,
        const int i_sup, const int32_t * const __restrict__ indices, const bool oob_check) {
    static_assert(fused == FATTN_MMA_FUSED_Q8_0 || fused == FATTN_MMA_FUSED_Q4_0, "bad fused type");
    constexpr int block_bytes = fused == FATTN_MMA_FUSED_Q8_0 ? sizeof(block_q8_0) : sizeof(block_q4_0);
    constexpr int nblk = D2 / 16;
    constexpr int row_bytes = nblk * block_bytes;
    static_assert(row_bytes % 8 == 0, "raw q4/q8 rows must be 8 B aligned");
    constexpr int units_per_row = row_bytes / 8;
    const int total = nbatch_fa * units_per_row;

    for (int u = threadIdx.y*32 + threadIdx.x; u < total; u += nwarps*32) {
        const int i   = u / units_per_row;
        const int off = 8 * (u % units_per_row);
        const int64_t i_KV = indices ? max(indices[k_VKQ_0 + i], 0) : int64_t(k_VKQ_0 + i);
        uint2 v = make_uint2(0, 0);
        if (!oob_check || i < i_sup) {
            v = *reinterpret_cast<const uint2 *>(KV + i_KV*stride_KV + off);
        }
        *reinterpret_cast<uint2 *>(stage + i*row_bytes + off) = v;
    }
}
template<int ncols1, int nwarps, int nbatch_fa, bool use_cp_async, bool oob_check, bool use_sparse>
static __device__ __forceinline__ void flash_attn_ext_f16_load_mask(
        const half * const __restrict__ mask_h, half * const __restrict__ tile_mask,
        const int stride_mask, const int k_VKQ_0, const int i_sup, const int j0, const uint3 ne01,
        const int32_t * const __restrict__ indices) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if constexpr (use_cp_async) {
        static_assert(nbatch_fa <= 8*warp_size && nbatch_fa % 8 == 0, "bad nbatch_fa");
        static_assert(!oob_check, "OOB check incompatible with cp_async");
        static_assert(!use_sparse, "sparse gather incompatible with cp_async");
        constexpr int preload = nbatch_fa >= 32 ? nbatch_fa * sizeof(half) : 64;
        constexpr int cols_per_warp = 8*warp_size/nbatch_fa;
        constexpr int stride_j = nwarps * cols_per_warp;

        const unsigned int tile_mask_32 = ggml_cuda_cvta_generic_to_shared(tile_mask);

#pragma unroll
        for (int j1 = 0; j1 < ncols1; j1 += stride_j) {
            const int j_sram = j1 + threadIdx.y*cols_per_warp + threadIdx.x / (warp_size/cols_per_warp);
            const int j_vram = fastmodulo(j0 + j_sram, ne01);

            if (j1 + stride_j > ncols1 && j_sram >= ncols1) {
                break;
            }

            const int i = 8 * (threadIdx.x % (nbatch_fa/8));

            cp_async_cg_16<preload>(tile_mask_32 + j_sram*(nbatch_fa*sizeof(half) + 16) + i*sizeof(half), mask_h + int64_t(j_vram)*stride_mask + k_VKQ_0 + i);
        }
    } else if constexpr (oob_check || use_sparse) {
#pragma unroll
        for (int j1 = 0; j1 < ncols1; j1 += nwarps) {
            const int j_sram = j1 + threadIdx.y;
            const int j_vram = fastmodulo(j0 + j_sram, ne01);

            if (j1 + nwarps > ncols1 && j_sram >= ncols1) {
                break;
            }

#pragma unroll
            for (int i0 = 0; i0 < nbatch_fa; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                if constexpr (use_sparse) {
                    const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : -1;
                    tile_mask[j_sram*(nbatch_fa + 8) + i] = index >= 0 ? mask_h[int64_t(j_vram)*stride_mask + index] : half(-INFINITY);
                } else {
                    tile_mask[j_sram*(nbatch_fa + 8) + i] = i < i_sup ? mask_h[int64_t(j_vram)*stride_mask + k_VKQ_0 + i] : half(0.0f);
                }
            }
        }
    } else if constexpr (nbatch_fa < 2*warp_size) {
        constexpr int cols_per_warp = 2*warp_size/nbatch_fa;
        constexpr int stride_j = nwarps * cols_per_warp;
#pragma unroll
        for (int j1 = 0; j1 < ncols1; j1 += stride_j) {
            const int j_sram = j1 + threadIdx.y*cols_per_warp + threadIdx.x / (warp_size/cols_per_warp);
            const int j_vram = fastmodulo(j0 + j_sram, ne01);

            if (j1 + stride_j > ncols1 && j_sram >= ncols1) {
                break;
            }

            const int i = threadIdx.x % (warp_size/cols_per_warp);

            ggml_cuda_memcpy_1<sizeof(half2)>(tile_mask + j_sram*(nbatch_fa + 8) + 2*i, mask_h + int64_t(j_vram)*stride_mask + k_VKQ_0 + 2*i);
        }
    } else {
#pragma unroll
        for (int j1 = 0; j1 < ncols1; j1 += nwarps) {
            const int j_sram = j1 + threadIdx.y;
            const int j_vram = fastmodulo(j0 + j_sram, ne01);

            if (j1 + nwarps > ncols1 && j_sram >= ncols1) {
                break;
            }

#pragma unroll
            for (int i0 = 0; i0 < nbatch_fa; i0 += 2*warp_size) {
                const int i = i0 + 2*threadIdx.x;

                ggml_cuda_memcpy_1<sizeof(half2)>(tile_mask + j_sram*(nbatch_fa + 8) + i, mask_h + int64_t(j_vram)*stride_mask + k_VKQ_0 + i);
            }
        }
    }
}

template<int ncols1, int nbatch_fa>
static __device__ __forceinline__ int * flash_attn_ext_f16_tile_bins(half * const tile_mask) {
    return (int *) (tile_mask + ncols1*(nbatch_fa + 8));
}

// cp.async of the bias bins of ncols1 queries x nbatch_fa keys, queries wrapped as for the mask
template<int ncols1, int nwarps, int nbatch_fa>
static __device__ __forceinline__ void flash_attn_ext_f16_load_bias_bins(
        const fattn_bias_indexed & bias, half * const tile_mask, const int k_VKQ_0, const int j0, const uint3 ne01) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int chunks_per_row = nbatch_fa/4; // 16 byte copies
    static_assert(nbatch_fa % 4 == 0 && warp_size % chunks_per_row == 0, "bad nbatch_fa");
    constexpr int rows_per_warp = warp_size/chunks_per_row;
    constexpr int stride_j = nwarps*rows_per_warp;

    const unsigned int tile_bins_32 = ggml_cuda_cvta_generic_to_shared(flash_attn_ext_f16_tile_bins<ncols1, nbatch_fa>(tile_mask));

#pragma unroll
    for (int j1 = 0; j1 < ncols1; j1 += stride_j) {
        const int j_sram = j1 + threadIdx.y*rows_per_warp + threadIdx.x/chunks_per_row;

        if (j1 + stride_j > ncols1 && j_sram >= ncols1) {
            break;
        }

        const int j_vram = fastmodulo(j0 + j_sram, ne01);
        const int i = 4*(threadIdx.x % chunks_per_row);
        cp_async_cg_16<0>(tile_bins_32 + (j_sram*(nbatch_fa + 4) + i)*sizeof(int), bias.bias_idxs + j_vram*bias.n_keys + k_VKQ_0 + i);
    }
}

// The query is wrapped as in flash_attn_ext_f16_load_mask, column jc reads the bias of Q head zt_gqa*ncols2 + jc % ncols2 of its K/V head, wrapped by gqa_ratio.
template<int ncols1, int ncols2, int nbatch_fa, int nstages, bool oob_check>
static __device__ __forceinline__ float flash_attn_ext_f16_add_bias(
        const fattn_bias_indexed & bias, half * const tile_mask, const float mask, const int jt, const int zt_gqa, const int jc, const uint3 ne01,
        const int k_VKQ_0, const int i, const int k_VKQ_sup) {
    if (oob_check && i >= k_VKQ_sup) {
        return mask;
    }
    const int j = fastmodulo(jt*ncols1 + jc/ncols2, ne01);
    const fattn_bias_indexed bias_c = ncols2 == 1 ? bias : bias.for_head(0, fastmodulo(zt_gqa*ncols2 + jc % ncols2, bias.gqa_ratio)); // without grouping the Q head is in the base pointer
    if constexpr (nstages > 1) {
        return bias_c.add_bin(mask, j, flash_attn_ext_f16_tile_bins<ncols1, nbatch_fa>(tile_mask)[(jc/ncols2)*(nbatch_fa + 4) + i]);
    } else {
        return bias_c.add(mask, j, k_VKQ_0 + i);
    }
}

template<int DKQ, int DV, int ncols1, int ncols2, int nwarps,
    bool use_logit_softcap, bool bias_indexed, bool V_is_K_view, bool use_sparse, bool needs_fixup, bool is_fixup, bool last_iter, bool oob_check,
    typename T_A_KQ, typename T_B_KQ, typename T_C_KQ, typename T_A_VKQ, typename T_B_VKQ, typename T_C_VKQ,
    typename T_K, typename T_V, int fused = 0>
static __device__ __forceinline__ void flash_attn_ext_f16_iter(
        const float2 * const __restrict__ Q_f2,
        const T_K    * const __restrict__ K_h2,
        const T_V    * const __restrict__ V_h2,
        const half   * const __restrict__ mask_h,
        const int32_t * const __restrict__ indices,
        float2       * const __restrict__ dstk,
        float2       * const __restrict__ dstk_fixup,
        const float scale,
        const float slope,
        const float logit_softcap,
        const uint3 ne01,
        const int ne02,
        const int stride_K,
        const int stride_V,
        const int stride_mask,
        half2        * const __restrict__ tile_Q,
        half2        * const __restrict__ tile_K,
        half2        * const __restrict__ tile_V,
        half         * const __restrict__ tile_mask,
        T_B_KQ       * const __restrict__ Q_B,
        T_C_VKQ      * const __restrict__ VKQ_C,
        float        * const __restrict__ KQ_max,
        float        * const __restrict__ KQ_rowsum,
        const fattn_bias_indexed bias,
        const int jt,
        const int zt_gqa,
        const int kb0,
        const int kb0_next,
        const int k_VKQ_sup,
        const char * const __restrict__ K_raw,
        const char * const __restrict__ V_raw,
        const int64_t stride_K_raw,
        const int64_t stride_V_raw,
        char * const __restrict__ stage_raw) {
#if defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    constexpr int  warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int  ncols           = ncols1 * ncols2;
    constexpr int  cols_per_warp   = T_B_KQ::I;
    constexpr int  cols_per_thread = get_cols_per_thread();
    constexpr int  np              = cols_per_warp > ncols ? nwarps : nwarps * cols_per_warp/ncols; // Number of parallel CUDA warps per Q column.
    constexpr int  nbatch_K2       = ggml_cuda_fattn_mma_get_nbatch_K2(DKQ, DV, ncols);
    constexpr int  nbatch_V2       = ggml_cuda_fattn_mma_get_nbatch_V2(DKQ, DV, ncols);
    constexpr bool Q_in_reg        = ggml_cuda_fattn_mma_get_Q_in_reg (DKQ, DV, ncols);
    constexpr int  nstages         = (fused && !GGML_CUDA_FA_FUSED_2STAGE) ? 0 : ggml_cuda_fattn_mma_get_nstages(DKQ, DV, ncols1, ncols2, use_sparse);
#ifdef VOLTA_MMA_AVAILABLE
    constexpr int  nbatch_fa       = nstages > 1 ? GGML_CUDA_FATTN_MMA_VOLTA_STAGE_NBATCH_FA : ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, ncols);
#else
    constexpr int  nbatch_fa       = ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, ncols);
#endif

    // FIXME this is causing performance regressions on AMD/V100.
    // Volta reads K/V through the row list for kv_rows, so the indirection is always on.
#if defined(TURING_MMA_AVAILABLE) || defined(VOLTA_MMA_AVAILABLE)
    constexpr bool KV_indirection = true;
#else
    constexpr bool KV_indirection = use_sparse;
#endif // defined(TURING_MMA_AVAILABLE) || defined(VOLTA_MMA_AVAILABLE)

    constexpr int DKQp = GGML_PAD(DKQ, 16);
    constexpr int DVp  = GGML_PAD(DV, 16);

    constexpr bool swz = ggml_cuda_fattn_mma_get_swizzled(DKQ, DV, ncols);
    constexpr int stride_tile_K = swz ? nbatch_K2 : nbatch_K2 + 4;
    constexpr int stride_tile_V = V_is_K_view ? stride_tile_K : (swz ? nbatch_V2 : nbatch_V2 + 4);

    // The 2-stage pipeline sizes the fused raw buffers, and the fused load calls below are not
    // Volta-only, so the constants and buffers are declared before the arch guard.
    constexpr int stage_nthreads   = nwarps*warp_size;
    constexpr int stage_h2_per_cpy = 4; // 16 bytes per copy
    constexpr int stage_D2_K       = nbatch_K2 < DKQ/2 ? nbatch_K2 : DKQ/2;
    constexpr int stage_D2_V       = nbatch_V2 < DV/2  ? nbatch_V2 : DV/2;
    constexpr int stage_chunks_K   = nbatch_fa*(stage_D2_K/stage_h2_per_cpy)/stage_nthreads;
    constexpr int stage_chunks_V   = nbatch_fa*(stage_D2_V/stage_h2_per_cpy)/stage_nthreads;
    constexpr int fused_K = ggml_cuda_fused_k_type(fused);
    constexpr int fused_V = ggml_cuda_fused_v_type(fused);
    fused_raw_chunk v_raw[stage_chunks_V > 0 ? stage_chunks_V : 1];
    fused_raw_chunk k_raw[stage_chunks_K > 0 ? stage_chunks_K : 1];
    (void) v_raw;
    (void) k_raw;

#ifdef VOLTA_MMA_AVAILABLE
    // The Volta 2-stage pipeline stages the next K/V tile in registers. The loads are issued before the MMA
    // instructions that do not depend on them and are copied to SRAM afterwards.
    constexpr int stage_chunks     = stage_chunks_K > stage_chunks_V ? stage_chunks_K : stage_chunks_V;
    constexpr int stage_block_bytes_K = ggml_cuda_fused_k_type(fused) == FATTN_MMA_FUSED_Q8_0 ? sizeof(block_q8_0) : sizeof(block_q4_0);
    constexpr int stage_block_bytes_V = ggml_cuda_fused_v_type(fused) == FATTN_MMA_FUSED_Q8_0 ? sizeof(block_q8_0) : sizeof(block_q4_0);
    constexpr int stage_row_bytes_K = (stage_D2_K/16)*stage_block_bytes_K;
    constexpr int stage_row_bytes_V = (stage_D2_V/16)*stage_block_bytes_V;
    static_assert(nstages < 2 || stage_chunks_K > 0, "bad K stage size");
    static_assert(nstages < 2 || stage_chunks_V > 0, "bad V stage size");
    static_assert(nstages < 2 || stage_D2_K % stage_h2_per_cpy == 0, "bad K stage alignment");
    static_assert(nstages < 2 || stage_D2_V % stage_h2_per_cpy == 0, "bad V stage alignment");
    static_assert(nstages < 2 || nbatch_fa*(stage_D2_K/stage_h2_per_cpy) % stage_nthreads == 0, "bad loop size");
    static_assert(nstages < 2 || nbatch_fa*(stage_D2_V/stage_h2_per_cpy) % stage_nthreads == 0, "bad loop size");
    uint4 stage[stage_chunks > 0 ? stage_chunks : 1];
    (void) stage;
#endif // VOLTA_MMA_AVAILABLE

    const int k_VKQ_0 = kb0 * nbatch_fa;
#if defined(TURING_MMA_AVAILABLE)
    T_C_KQ KQ_C[nbatch_fa/(np*(cols_per_warp == 8 ? T_C_KQ::I : T_C_KQ::J))];
#elif defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    T_C_KQ KQ_C[nbatch_fa/(np*T_C_KQ::J)];
#else // Volta
    T_C_KQ KQ_C[nbatch_fa/(np*T_C_KQ::J)];
#endif // defined(TURING_MMA_AVAILABLE)

    if constexpr (nstages > 1) {
        static_assert(!oob_check, "OOB check incompatible with multi-stage pipeline");
        static_assert(!V_is_K_view, "K data reuse not implemented multi-stage loading");
        static_assert(nbatch_K2 == DKQp/2, "batching not implemented for multi stage loading");
#if defined(CP_ASYNC_AVAILABLE)
        constexpr bool use_cp_async = true;
        cp_async_wait_all();
        __syncthreads();
        flash_attn_load_tile<warp_size, nwarps, nbatch_fa, 2*nbatch_V2, stride_tile_V, use_cp_async, oob_check, use_sparse, KV_indirection, swz, T_V, half2>
            (V_h2, tile_V, nbatch_V2 < DV/2 ? nbatch_V2 : DV/2, stride_V, k_VKQ_0, k_VKQ_sup, indices);
#elif defined(VOLTA_MMA_AVAILABLE)
        // The K tile of this block was staged during the previous iteration, wait until it is visible.
        __syncthreads();
        if constexpr (fused && GGML_CUDA_FA_FUSED_V_ONLY) {
            constexpr int stage_chunks_per_row_V = stage_D2_V/stage_h2_per_cpy;
            const int stage_tid = threadIdx.y*warp_size + threadIdx.x;
#pragma unroll
            for (int i = 0; i < stage_chunks_V; ++i) {
                const int ic = stage_tid + i*stage_nthreads;
                const int iv = ic/stage_chunks_per_row_V;
                const int kv = ic%stage_chunks_per_row_V;
                const int64_t i_KV = indices ? max(indices[k_VKQ_0 + iv], 0) : int64_t(k_VKQ_0 + iv);
                v_raw[i] = flash_attn_ext_f16_load_raw_chunk<fused_V>(V_raw, stride_V_raw, i_KV, kv);
            }
            if constexpr (GGML_CUDA_FA_FUSED_BOTH_RAW && fused_K == FATTN_MMA_FUSED_Q8_0) {
                constexpr int stage_chunks_per_row_K = stage_D2_K/stage_h2_per_cpy;
#pragma unroll
                for (int i = 0; i < stage_chunks_K; ++i) {
                    const int ic = stage_tid + i*stage_nthreads;
                    const int ik = ic/stage_chunks_per_row_K;
                    const int kk = ic%stage_chunks_per_row_K;
                    const int64_t i_KV = indices ? max(indices[k_VKQ_0 + ik], 0) : int64_t(k_VKQ_0 + ik);
                    k_raw[i] = flash_attn_ext_f16_load_raw_chunk<fused_K>(K_raw, stride_K_raw, i_KV, kk);
                }
            }
        } else if constexpr (fused && GGML_CUDA_FA_FUSED_K_ONLY) {
            // V is loaded in one stage before VKQ.
        } else if constexpr (fused) {
            flash_attn_ext_f16_stage_tile_fused<fused_V, nwarps, nbatch_fa, stage_D2_V>
                (V_raw, stage_raw, stride_V_raw, k_VKQ_0, k_VKQ_sup, indices, false);
        } else {
            constexpr int stage_chunks_per_row_V = stage_D2_V/stage_h2_per_cpy;
            const int stage_tid = threadIdx.y*warp_size + threadIdx.x;
#pragma unroll
            for (int i = 0; i < stage_chunks_V; ++i) {
                const int ic = stage_tid + i*stage_nthreads;
                const int iv = ic/stage_chunks_per_row_V;
                const int kv = ic%stage_chunks_per_row_V;
                const int64_t i_KV = indices ? max(indices[k_VKQ_0 + iv], 0) : int64_t(k_VKQ_0 + iv);
                stage[i] = *reinterpret_cast<const uint4 *>(V_h2 + i_KV*stride_V + kv*stage_h2_per_cpy);
            }
        }
#else
        NO_DEVICE_CODE;
#endif // CP_ASYNC_AVAILABLE
    } else {
        // the sparse mask values are gathered per element, always load them synchronously
        constexpr bool use_cp_async = nstages == 1 && !use_sparse;
        if (ncols2 > 1 || mask_h) {
            flash_attn_ext_f16_load_mask<ncols1, nwarps, nbatch_fa, use_cp_async, oob_check, use_sparse>
                (mask_h, tile_mask, stride_mask, k_VKQ_0, k_VKQ_sup, jt*ncols1, ne01, indices);
        }
    }

    if constexpr (nstages > 1 && fused && GGML_CUDA_FA_FUSED_V_ONLY) {
        if constexpr (GGML_CUDA_FA_FUSED_BOTH_RAW && fused_K == FATTN_MMA_FUSED_Q8_0) {
            constexpr int stage_chunks_per_row_K = stage_D2_K/stage_h2_per_cpy;
            const int stage_tid = threadIdx.y*warp_size + threadIdx.x;
#pragma unroll
            for (int i = 0; i < stage_chunks_K; ++i) {
                const int ic = stage_tid + i*stage_nthreads;
                const int ik = ic/stage_chunks_per_row_K;
                const int kk = ic%stage_chunks_per_row_K;
                alignas(16) half vals[8];
                flash_attn_ext_f16_dequant_raw_chunk<fused_K>(k_raw[i], kk, vals);
                ggml_cuda_memcpy_1<16>(swizzle<stride_tile_K>(tile_K, ik*stride_tile_K + kk*stage_h2_per_cpy, ik), vals);
            }
        } else {
            flash_attn_ext_f16_load_tile_fused<fused_K, stride_tile_K, nwarps, nbatch_fa>
                (K_raw, tile_K, min(nbatch_K2, DKQ/2), stride_K_raw, k_VKQ_0, 0, k_VKQ_sup, indices, oob_check);
        }
        __syncthreads();
    }

    // For MLA K and V have the same data.
    // Therefore, iterate over K in reverse and later re-use the data if possible.
#pragma unroll
    for (int k0_start = (DKQp/2-1) - (DKQp/2-1) % nbatch_K2; k0_start >= 0; k0_start -= nbatch_K2) {
        const int k0_stop = k0_start + nbatch_K2 < DKQp/2 ? k0_start + nbatch_K2 : DKQp/2;

        if constexpr (nstages <= 1) {
            const int k0_diff = (k0_stop < DKQ/2 ? k0_stop : DKQ/2) - k0_start; // Only load the real head size from global memory.
            constexpr bool use_cp_async = nstages == 1;
            if constexpr (fused) {
                flash_attn_ext_f16_load_tile_fused<fused_K, stride_tile_K, nwarps, nbatch_fa>
                    (K_raw, tile_K, k0_diff, stride_K_raw, k_VKQ_0, k0_start/16, k_VKQ_sup, indices, oob_check);
            } else {
                flash_attn_load_tile<warp_size, nwarps, nbatch_fa, 2*nbatch_K2, stride_tile_K, use_cp_async, oob_check, use_sparse, KV_indirection, swz, T_K, half2>
                    (K_h2 + k0_start, tile_K, k0_diff, stride_K, k_VKQ_0, k_VKQ_sup, indices);
            }
            if (use_cp_async) {
                cp_async_wait_all();
            }
            __syncthreads();
        }

        // Calculate tile of KQ:
        if constexpr (Q_in_reg) {
#pragma unroll
            for (int i_KQ_00 = 0; i_KQ_00 < nbatch_fa; i_KQ_00 += np*T_A_KQ::I) {
                const int i_KQ_0 = i_KQ_00 + (threadIdx.y % np)*T_A_KQ::I;
#pragma unroll
                for (int k_KQ_0 = k0_start; k_KQ_0 < k0_stop; k_KQ_0 += T_A_KQ::J) {
                    T_A_KQ K_A;
                    load_ldmatrix_swizzled<stride_tile_K>(K_A, tile_K, i_KQ_0*stride_tile_K + k_KQ_0-k0_start);
                    if constexpr (cols_per_warp == 8) {
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], K_A, Q_B[k_KQ_0/T_A_KQ::J]);
                    } else {
                        // Wide version of KQ_C is column-major
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                        // AMD matrix C is column-major.
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], K_A, Q_B[k_KQ_0/T_A_KQ::J]);
#else
                        // swap A and B for CUDA.
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], Q_B[k_KQ_0/T_A_KQ::J], K_A);
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    }
                }
            }
        } else {
            constexpr int stride_tile_Q = DKQp/2 + 4;
#pragma unroll
            for (int k_KQ_0 = k0_start; k_KQ_0 < k0_stop; k_KQ_0 += T_A_KQ::J) {
                load_ldmatrix(Q_B[0], tile_Q + (threadIdx.y / np)*(T_B_KQ::I*stride_tile_Q) + k_KQ_0, stride_tile_Q);

#pragma unroll
                for (int i_KQ_00 = 0; i_KQ_00 < nbatch_fa; i_KQ_00 += np*T_A_KQ::I) {
                    const int i_KQ_0 = i_KQ_00 + (threadIdx.y % np)*T_A_KQ::I;

                    T_A_KQ K_A;
                    load_ldmatrix_swizzled<stride_tile_K>(K_A, tile_K, i_KQ_0*stride_tile_K + k_KQ_0-k0_start);

                    if constexpr (cols_per_warp == 8) {
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], K_A, Q_B[0]);
                    } else {
                        // Wide version of KQ_C is column-major
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                        // AMD matrix C is column-major.
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], K_A, Q_B[0]);
#else
                        // swap A and B for CUDA.
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], Q_B[0], K_A);
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    }
                }
            }
        }

        if constexpr (nstages <= 1) {
            __syncthreads(); // Only needed if tile_K == tile_V.
        }
    }

    if (use_logit_softcap) {
        constexpr int stride = cols_per_warp == 8 ? np*T_C_KQ::I : np*T_C_KQ::J;
        static_assert(nbatch_fa % stride == 0, "bad loop size");
#pragma unroll
        for (int i = 0; i < nbatch_fa/stride; ++i) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                KQ_C[i].x[l] = logit_softcap*tanhf(KQ_C[i].x[l]);
            }
        }
    }

    float KQ_max_new[cols_per_thread];
#pragma unroll
    for (int col = 0; col < cols_per_thread; ++col) {
        KQ_max_new[col] = KQ_max[col];
    }
    float KQ_rowsum_add[cols_per_thread] = {0.0f};

    if constexpr (cols_per_warp == 8) {
        if (ncols2 > 1 || mask_h) {
#pragma unroll
            for (int i00 = 0; i00 < nbatch_fa; i00 += np*T_C_KQ::I) {
                const int i0 = i00 + (threadIdx.y % np)*T_C_KQ::I;
#pragma unroll
                for (int l = 0; l < T_C_KQ::ne; ++l) {
                    const int i  = i0 + T_C_KQ::get_i(l);
                    const int jc = (threadIdx.y / np)*T_C_KQ::J + T_C_KQ::get_j(l);
                    const int j  = jc / ncols2;

                    float tmp = __half2float(tile_mask[j*(nbatch_fa + 8) + i]);
                    if constexpr (bias_indexed) {
                        tmp = flash_attn_ext_f16_add_bias<ncols1, ncols2, nbatch_fa, nstages, oob_check>(bias, tile_mask, tmp, jt, zt_gqa, jc, ne01, k_VKQ_0, i, k_VKQ_sup);
                    }
                    KQ_C[i00/(np*T_C_KQ::I)].x[l] += slope * tmp;
                }
            }
        }

        // Calculate softmax for each KQ column using the current max. value.
        // The divisor is stored in KQ_rowsum and will be applied at the end.
        static_assert(nbatch_fa % (np*T_C_KQ::I) == 0, "bad loop size");
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np*T_C_KQ::I) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                if (!oob_check || k0 + (threadIdx.y % np)*T_C_KQ::I + T_C_KQ::get_i(l) < k_VKQ_sup) {
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    constexpr int KQ_idx = 0;
#else
                    // Turing + Volta:
                    const int KQ_idx = l % 2;
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    KQ_max_new[KQ_idx] = fmaxf(KQ_max_new[KQ_idx], KQ_C[k0/(np*T_C_KQ::I)].x[l] + FATTN_KQ_MAX_OFFSET);
                }
            }
        }

        // Values per KQ column are spread across 8 threads:
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
#pragma unroll
            for (int offset = 16; offset >= 4; offset >>= 1) {
                KQ_max_new[col] = fmaxf(KQ_max_new[col], ggml_cuda_shfl_xor(KQ_max_new[col], offset, warp_size));
            }
        }

        static_assert(nbatch_fa % (np*T_C_KQ::I) == 0, "bad loop size");
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np*T_C_KQ::I) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                if (!oob_check || k0 + (threadIdx.y % np)*T_C_KQ::I + T_C_KQ::get_i(l) < k_VKQ_sup) {
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    constexpr int KQ_idx = 0;
#else
                    // Turing + Volta:
                    const int KQ_idx = l % 2;
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    KQ_C[k0/(np*T_C_KQ::I)].x[l] = expf(KQ_C[k0/(np*T_C_KQ::I)].x[l] - KQ_max_new[KQ_idx]);
                    KQ_rowsum_add[KQ_idx] += KQ_C[k0/(np*T_C_KQ::I)].x[l];
                } else {
                    KQ_C[k0/(np*T_C_KQ::I)].x[l] = 0.0f;
                }
            }
        }
    } else { // not Turing mma or T_B_KQ::I > 8
        if (ncols2 > 1 || mask_h) {
#pragma unroll
            for (int i00 = 0; i00 < nbatch_fa; i00 += np*T_C_KQ::J) {
                const int i0 = i00 + (threadIdx.y % np)*T_C_KQ::J;

                // The mask is stored as 16 bit half values, loading them as 32 bit half2 values is preferred in terms of speed.
                // However, this is not possible for RDNA3 where 2 consecutive l indices are not consecutive in the mask memory layout.
#ifdef RDNA3
#pragma unroll
                for (int l = 0; l < T_C_KQ::ne; ++l) {
                    const int i  = i0 + T_C_KQ::get_j(l);
                    const int jc = (threadIdx.y / np)*cols_per_warp + T_C_KQ::get_i(l);
                    const int j  = jc / ncols2;

                    float tmp = __half2float(tile_mask[j*(nbatch_fa + 8) + i]);
                    if constexpr (bias_indexed) {
                        tmp = flash_attn_ext_f16_add_bias<ncols1, ncols2, nbatch_fa, nstages, oob_check>(bias, tile_mask, tmp, jt, zt_gqa, jc, ne01, k_VKQ_0, i, k_VKQ_sup);
                    }
                    KQ_C[i00/(np*T_C_KQ::J)].x[l] += slope*tmp;
                }
#else
#pragma unroll
                for (int l0 = 0; l0 < T_C_KQ::ne; l0 += 2) {
                    const int i  = (i0 + T_C_KQ::get_j(l0)) / 2;
                    const int jc = (threadIdx.y / np)*cols_per_warp + T_C_KQ::get_i(l0);
                    const int j  = jc / ncols2;

                    float2 tmp = __half22float2(((const half2 *)tile_mask)[j*(nbatch_fa/2 + 4) + i]);
                    if constexpr (bias_indexed) {
                        tmp.x = flash_attn_ext_f16_add_bias<ncols1, ncols2, nbatch_fa, nstages, oob_check>(bias, tile_mask, tmp.x, jt, zt_gqa, jc, ne01, k_VKQ_0, 2*i + 0, k_VKQ_sup);
                        tmp.y = flash_attn_ext_f16_add_bias<ncols1, ncols2, nbatch_fa, nstages, oob_check>(bias, tile_mask, tmp.y, jt, zt_gqa, jc, ne01, k_VKQ_0, 2*i + 1, k_VKQ_sup);
                    }
                    KQ_C[i00/(np*T_C_KQ::J)].x[l0 + 0] += slope*tmp.x;
                    KQ_C[i00/(np*T_C_KQ::J)].x[l0 + 1] += slope*tmp.y;
                }
#endif // RDNA3
            }
        }

        // Calculate softmax for each KQ column using the current max. value.
        // The divisor is stored in KQ_rowsum and will be applied at the end.
        static_assert(nbatch_fa % (np*T_C_KQ::J) == 0, "bad loop size");
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np*T_C_KQ::J) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                if (!oob_check || k0 + (threadIdx.y % np)*T_C_KQ::J + T_C_KQ::get_j(l) < static_cast<uint32_t>(k_VKQ_sup)) {
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    constexpr int KQ_idx = 0;
#else
                    // Turing + Volta:
                    const int KQ_idx = (l/2) % 2;
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    KQ_max_new[KQ_idx] = fmaxf(KQ_max_new[KQ_idx], KQ_C[(k0/(np*T_C_KQ::J))].x[l] + FATTN_KQ_MAX_OFFSET);
                }
            }
        }

#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
#if defined(TURING_MMA_AVAILABLE)
            // Values per KQ column are spread across 4 threads:
            constexpr int offset_first = 2;
            constexpr int offset_last  = 1;
#elif defined(AMD_MFMA_AVAILABLE)
            // MFMA: 4 threads per Q column (threadIdx.x % 16 == col, spaced by 16).
            constexpr int offset_first = 32;
            constexpr int offset_last  = 16;
#elif defined(AMD_WMMA_AVAILABLE)
            // Values per KQ column are spread across 2 threads:
            constexpr int offset_first = 16;
            constexpr int offset_last  = 16;
#else // Volta
            // Values per KQ column are spread across 2 threads:
            constexpr int offset_first = 2;
            constexpr int offset_last  = 2;
#endif // defined(TURING_MMA_AVAILABLE)
#pragma unroll
            for (int offset = offset_first; offset >= offset_last; offset >>= 1) {
                KQ_max_new[col] = fmaxf(KQ_max_new[col], ggml_cuda_shfl_xor(KQ_max_new[col], offset, warp_size));
            }
        }

        static_assert(nbatch_fa % (np*T_C_KQ::J) == 0, "bad loop size");
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np*T_C_KQ::J) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                if (!oob_check || k0 + (threadIdx.y % np)*T_C_KQ::J + T_C_KQ::get_j(l) < static_cast<uint32_t>(k_VKQ_sup)) {
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    constexpr int KQ_idx = 0;
#else
                    // Turing + Volta:
                    const int KQ_idx = (l/2) % 2;
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    KQ_C[(k0/(np*T_C_KQ::J))].x[l] = expf(KQ_C[(k0/(np*T_C_KQ::J))].x[l] - KQ_max_new[KQ_idx]);
                    KQ_rowsum_add[KQ_idx] += KQ_C[(k0/(np*T_C_KQ::J))].x[l];
                } else {
                    KQ_C[(k0/(np*T_C_KQ::J))].x[l] = 0.0f;
                }
            }
        }
    }

    {
        float KQ_max_scale[cols_per_thread];
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
            const float KQ_max_diff = KQ_max[col] - KQ_max_new[col];
            KQ_max_scale[col] = expf(KQ_max_diff);
            KQ_max[col] = KQ_max_new[col];

            *((uint32_t *) &KQ_max_scale[col]) *= KQ_max_diff >= SOFTMAX_FTZ_THRESHOLD;

            // Scale previous KQ_rowsum to account for a potential increase in KQ_max:
            KQ_rowsum[col] = KQ_max_scale[col]*KQ_rowsum[col] + KQ_rowsum_add[col];
        }

#if defined(TURING_MMA_AVAILABLE)
        if constexpr (cols_per_warp == 8) {
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[cols_per_thread - 1]);
#pragma unroll
            for (int i = 0; i < DVp/T_C_VKQ::I; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale_h2;
                }
            }
        } else {
#pragma unroll
            for (int col = 0; col < cols_per_thread; ++col) {
                const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[col], KQ_max_scale[col]);
#pragma unroll
                for (int i = 0; i < (DVp/2)/T_C_VKQ::J; ++i) {
#pragma unroll
                    for (int l0 = 0; l0 < T_C_VKQ::ne; l0 += 2) {
                        VKQ_C[i].x[l0 + col] *= KQ_max_scale_h2;
                    }
                }
            }
        }
#elif defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
        if constexpr (std::is_same_v<decltype(T_C_VKQ::x), half2[T_C_VKQ::ne]>) {
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[0]);
#pragma unroll
            for (int i = 0; i < (DVp/2)/T_C_VKQ::J; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale_h2;
                }
            }
        } else {
            static_assert(std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]>, "bad VKQ type");
#pragma unroll
            for (int i = 0; i < DVp/T_C_VKQ::J; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale[0];
                }
            }
        }
#else // Volta
        const half2 KQ_max_scale_h2 = make_half2(
            KQ_max_scale[(threadIdx.x / 2) % 2], KQ_max_scale[(threadIdx.x / 2) % 2]);
#pragma unroll
        for (int i = 0; i < (DVp/2)/T_C_VKQ::J; ++i) {
#pragma unroll
            for (int l = 0; l < T_C_VKQ::ne; ++l) {
                VKQ_C[i].x[l] *= KQ_max_scale_h2;
            }
        }
#endif // defined(TURING_MMA_AVAILABLE)
    }

    // Convert KQ C tiles into B tiles for VKQ calculation:
    T_B_VKQ B[nbatch_fa/(np*2*T_B_VKQ::J)];
    static_assert(nbatch_fa % (np*2*T_B_VKQ::J) == 0, "bad loop size");
    if constexpr (cols_per_warp == 8) {
#pragma unroll
        for (int k = 0; k < nbatch_fa/(np*2*T_B_VKQ::J); ++k) {
            B[k] = get_transposed(get_half2(KQ_C[k]));
        }
    } else {
        for (int k = 0; k < nbatch_fa/(np*2*T_B_VKQ::J); ++k) {
            B[k] = get_half2(KQ_C[k]);
        }
    }

    if constexpr (nstages > 1) {
        static_assert(!use_sparse, "sparse gather not implemented for multi-stage loading");
        static_assert(!V_is_K_view, "K data reuse not implemented multi-stage loading");
#if defined(CP_ASYNC_AVAILABLE)
        // Preload K tile for next iteration:
        constexpr bool use_cp_async = true;
        cp_async_wait_all();
        __syncthreads();
        if (!last_iter) {
            if (ncols2 > 1 || mask_h) {
                flash_attn_ext_f16_load_mask<ncols1, nwarps, nbatch_fa, use_cp_async, oob_check, use_sparse>
                    (mask_h, tile_mask, stride_mask, kb0_next*nbatch_fa, k_VKQ_sup, jt*ncols1, ne01, nullptr);
            }
            if constexpr (bias_indexed) {
                flash_attn_ext_f16_load_bias_bins<ncols1, nwarps, nbatch_fa>(bias, tile_mask, kb0_next*nbatch_fa, jt*ncols1, ne01);
            }
            flash_attn_load_tile<warp_size, nwarps, nbatch_fa, 2*nbatch_K2, stride_tile_K, use_cp_async, oob_check, use_sparse, KV_indirection, swz, T_K, half2>
                (K_h2, tile_K, nbatch_K2 < DKQ/2 ? nbatch_K2 : DKQ/2, stride_K, kb0_next*nbatch_fa, k_VKQ_sup, indices);
        }
#elif defined(VOLTA_MMA_AVAILABLE)
        const int stage_k_VKQ_0_next = kb0_next*nbatch_fa;
        // Make the staged V tile visible before the VKQ MMA instructions.
        if constexpr (fused && GGML_CUDA_FA_FUSED_V_ONLY) {
            constexpr int stage_chunks_per_row_V = stage_D2_V/stage_h2_per_cpy;
            const int stage_tid = threadIdx.y*warp_size + threadIdx.x;
#pragma unroll
            for (int i = 0; i < stage_chunks_V; ++i) {
                const int ic = stage_tid + i*stage_nthreads;
                const int iv = ic/stage_chunks_per_row_V;
                const int kv = ic%stage_chunks_per_row_V;
                alignas(16) half vals[8];
                flash_attn_ext_f16_dequant_raw_chunk<fused_V>(v_raw[i], kv, vals);
                ggml_cuda_memcpy_1<16>(swizzle<stride_tile_V>(tile_V, iv*stride_tile_V + kv*stage_h2_per_cpy, iv), vals);
            }
        } else if constexpr (fused) {
            if constexpr (!GGML_CUDA_FA_FUSED_K_ONLY) {
                __syncthreads();
                flash_attn_ext_f16_load_tile_fused<fused_V, stride_tile_V, nwarps, nbatch_fa>
                    (stage_raw, tile_V, stage_D2_V, stage_row_bytes_V, 0, 0, nbatch_fa, nullptr, false);
            }
        } else {
            constexpr int stage_chunks_per_row_V = stage_D2_V/stage_h2_per_cpy;
            const int stage_tid = threadIdx.y*warp_size + threadIdx.x;
#pragma unroll
            for (int i = 0; i < stage_chunks_V; ++i) {
                const int ic = stage_tid + i*stage_nthreads;
                const int iv = ic/stage_chunks_per_row_V;
                const int kv = ic%stage_chunks_per_row_V;
                const uint4 tmp = stage[i];
                ggml_cuda_memcpy_1<16>(swizzle<stride_tile_V>(tile_V, iv*stride_tile_V + kv*stage_h2_per_cpy, iv), &tmp);
            }
        }
        __syncthreads();
        // Stage the mask and K tile of the next K/V block while the VKQ MMA instructions run.
        if constexpr (!last_iter) {
            if (ncols2 > 1 || mask_h) {
                flash_attn_ext_f16_load_mask<ncols1, nwarps, nbatch_fa, false, oob_check, use_sparse>
                    (mask_h, tile_mask, stride_mask, stage_k_VKQ_0_next, k_VKQ_sup, jt*ncols1, ne01, nullptr);
            }
            if constexpr (bias_indexed) {
                flash_attn_ext_f16_load_bias_bins<ncols1, nwarps, nbatch_fa>(bias, tile_mask, stage_k_VKQ_0_next, jt*ncols1, ne01);
            }
            if constexpr (fused && !GGML_CUDA_FA_FUSED_V_ONLY) {
                flash_attn_ext_f16_stage_tile_fused<fused_K, nwarps, nbatch_fa, stage_D2_K>
                    (K_raw, stage_raw, stride_K_raw, stage_k_VKQ_0_next, k_VKQ_sup, indices, false);
            } else if constexpr (fused) {
                // K is loaded in one stage before KQ.
            } else {
                constexpr int stage_chunks_per_row_K = stage_D2_K/stage_h2_per_cpy;
                const int stage_tid = threadIdx.y*warp_size + threadIdx.x;
#pragma unroll
                for (int i = 0; i < stage_chunks_K; ++i) {
                    const int ic = stage_tid + i*stage_nthreads;
                    const int ik = ic/stage_chunks_per_row_K;
                    const int kk = ic%stage_chunks_per_row_K;
                    const int64_t i_KV = indices ? max(indices[stage_k_VKQ_0_next + ik], 0) : int64_t(stage_k_VKQ_0_next + ik);
                    stage[i] = *reinterpret_cast<const uint4 *>(K_h2 + i_KV*stride_K + kk*stage_h2_per_cpy);
                }
            }
        }
#else
        NO_DEVICE_CODE;
#endif // CP_ASYNC_AVAILABLE
    }


    if constexpr (nstages > 1 && fused && GGML_CUDA_FA_FUSED_K_ONLY) {
        flash_attn_ext_f16_load_tile_fused<fused_V, stride_tile_V, nwarps, nbatch_fa>
            (V_raw, tile_V, DV/2, stride_V_raw, k_VKQ_0, 0, k_VKQ_sup, indices, oob_check);
        __syncthreads();
    }

    // Calculate VKQ tile, need to use logical rather than physical elements for i0 due to transposition of V:
#pragma unroll
    for (int i0_start = 0; i0_start < DVp; i0_start += 2*nbatch_V2) {
        static_assert(DVp % (2*nbatch_V2) == 0, "bad loop size");
        const int i0_stop = i0_start + 2*nbatch_V2;

        if constexpr (nstages <= 1) {
            // An explicit DVp == DV short-circuit is needed here because the compiler may decide not to unroll the loop if the body is too large:
            const int i0_diff = ((DVp == DV || i0_stop < DV) ? i0_stop : DV) - i0_start; // Only load the real head size from global memory.
            if (!V_is_K_view || i0_stop > 2*nbatch_K2) {
                constexpr bool use_cp_async = nstages == 1;
                if constexpr (fused) {
                    flash_attn_ext_f16_load_tile_fused<fused_V, stride_tile_V, nwarps, nbatch_fa>
                        (V_raw, tile_V, i0_diff/2, stride_V_raw, k_VKQ_0, (i0_start/2)/16, k_VKQ_sup, indices, oob_check);
                } else {
                    flash_attn_load_tile<warp_size, nwarps, nbatch_fa, 2*nbatch_V2, stride_tile_V, use_cp_async, oob_check, use_sparse, KV_indirection, swz, T_V, half2>
                        (V_h2 + i0_start/2, tile_V, i0_diff/2, stride_V, k_VKQ_0, k_VKQ_sup, indices);
                }
                if (use_cp_async) {
                    cp_async_wait_all();
                }
                __syncthreads();
            }
        }
        const int tile_V_offset_i = !V_is_K_view || i0_stop > 2*nbatch_K2 ? 0 : i0_start/2;

#if defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
#pragma unroll
        for (int i_VKQ_0 = i0_start; i_VKQ_0 < i0_stop; i_VKQ_0 += T_A_VKQ::I) {
            static_assert((nbatch_fa/2) % (np*T_A_VKQ::J) == 0, "bad loop size");
#pragma unroll
            for (int k00 = 0; k00 < nbatch_fa/2; k00 += np*T_A_VKQ::J) {
                const int k0 = k00 + (threadIdx.y % np)*T_A_VKQ::J;

                T_A_VKQ A; // Transposed in SRAM but not in registers, gets transposed on load.
                load_ldmatrix_trans_swizzled<stride_tile_V>(A, tile_V, tile_V_offset_i + 2*k0*stride_tile_V + (i_VKQ_0 - i0_start)/2);
                if constexpr (T_B_KQ::I == 8) {
                    mma(VKQ_C[i_VKQ_0/T_A_VKQ::I], A, B[k00/(np*T_A_VKQ::J)]);
                } else {
                    // Wide version of VKQ_C is column-major.
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    // AMD matrix C is column-major.
                    mma(VKQ_C[i_VKQ_0/T_A_VKQ::I], A, B[k00/(np*T_A_VKQ::J)]);
#else
                    // swap A and B for CUDA.
                    mma(VKQ_C[i_VKQ_0/T_A_VKQ::I], B[k00/(np*T_A_VKQ::J)], A);
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                }
            }
        }
#else // Volta
        constexpr int i0_stride = 2*T_C_VKQ::J;
#pragma unroll
        for (int i_VKQ_0 = i0_start; i_VKQ_0 < i0_stop; i_VKQ_0 += i0_stride) {
            static_assert(nbatch_fa % (np*T_A_VKQ::I) == 0, "bad loop size");
            static_assert(2*T_B_VKQ::J == T_A_VKQ::I, "bad tile sizes");
#pragma unroll
            for (int k00 = 0; k00 < nbatch_fa; k00 += np*T_A_VKQ::I) {
                const int k0 = k00 + (threadIdx.y % np)*T_A_VKQ::I;

                T_A_VKQ A; // Transposed in both SRAM and registers, load normally.
                load_ldmatrix_swizzled<stride_tile_V>(A, tile_V, tile_V_offset_i + k0*stride_tile_V + (i_VKQ_0 - i0_start)/2);
                mma(VKQ_C[i_VKQ_0/i0_stride], B[k00/(np*T_A_VKQ::I)], A);
            }
        }
#endif // defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)

        if constexpr (nstages <= 1) {
            __syncthreads(); // Only needed if tile_K == tile_V.
        }
    }

#ifdef VOLTA_MMA_AVAILABLE
    if constexpr (nstages > 1 && !last_iter) {
        if constexpr (fused && GGML_CUDA_FA_FUSED_V_ONLY) {
            // K is reloaded before KQ.
        } else if constexpr (fused) {
            __syncthreads();
            flash_attn_ext_f16_load_tile_fused<fused_K, stride_tile_K, nwarps, nbatch_fa>
                (stage_raw, tile_K, stage_D2_K, stage_row_bytes_K, 0, 0, nbatch_fa, nullptr, false);
        } else {
            // Copy the staged K tile to SRAM, the next iteration waits for it at the start.
            constexpr int stage_chunks_per_row_K = stage_D2_K/stage_h2_per_cpy;
            const int stage_tid = threadIdx.y*warp_size + threadIdx.x;
#pragma unroll
            for (int i = 0; i < stage_chunks_K; ++i) {
                const int ic = stage_tid + i*stage_nthreads;
                const int ik = ic/stage_chunks_per_row_K;
                const int kk = ic%stage_chunks_per_row_K;
                const uint4 tmp = stage[i];
                ggml_cuda_memcpy_1<16>(swizzle<stride_tile_K>(tile_K, ik*stride_tile_K + kk*stage_h2_per_cpy, ik), &tmp);
            }
        }
    }
#endif // VOLTA_MMA_AVAILABLE
#else
    GGML_UNUSED_VARS(Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup,
        scale, slope, logit_softcap, ne01, ne02,
        stride_K, stride_V, stride_mask,
        tile_Q, tile_K, tile_V, tile_mask,
        Q_B, VKQ_C, KQ_max, KQ_rowsum, bias, kb0, kb0_next);
    NO_DEVICE_CODE;
#endif // defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
}

#if defined(TURING_MMA_AVAILABLE)
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  8, half2>; // column-major
};
// If there are only 8 columns, use thinner B tiles to avoid wasting compute:
template<int DKQ> struct mma_tile_sizes<DKQ, 8> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile< 8,  8, half2>; // column-major
    using T_C_KQ  = tile<16,  8, float>; // row-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile< 8,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  4, half2>; // row-major
};
// For very large head sizes, use thinner B tiles to reduce register pressure:
template<> struct mma_tile_sizes<256, 16> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile< 8,  8, half2>; // column-major
    using T_C_KQ  = tile<16,  8, float>; // row-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile< 8,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  4, half2>; // row-major
};
template<> struct mma_tile_sizes<512, 16> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile< 8,  8, half2>; // column-major
    using T_C_KQ  = tile<16,  8, float>; // row-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile< 8,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  4, half2>; // row-major
};
template<> struct mma_tile_sizes<512, 32> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile< 8,  8, half2>; // column-major
    using T_C_KQ  = tile<16,  8, float>; // row-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile< 8,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  4, half2>; // row-major
};
#elif defined(AMD_WMMA_AVAILABLE)
#ifdef RDNA3
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_A_VKQ = tile<32,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_VKQ = tile<16, 16, half2, DATA_LAYOUT_I_MAJOR>;          // column-major
};
template<int ncols> struct mma_tile_sizes<80, ncols> {
    using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_A_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_VKQ = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
};
template<int ncols> struct mma_tile_sizes<112, ncols> {
    using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_A_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_VKQ = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
};
template<int ncols> struct mma_tile_sizes<40, ncols> {
    using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_A_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_VKQ = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
};
template<int ncols> struct mma_tile_sizes<72, ncols> {
    using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_A_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_VKQ = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
};
#else
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR>;           // row-major
    using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR>;           // column-major
    using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;           // column-major
    using T_A_VKQ = tile<32,  8, half2, DATA_LAYOUT_I_MAJOR>;           // row-major
    using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR>;           // column-major
    using T_C_VKQ = tile<16, 16, half2, DATA_LAYOUT_I_MAJOR_SCRAMBLED>; // column-major
};
template<int ncols> struct mma_tile_sizes<80, ncols> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  8, half2>; // column-major
};
template<int ncols> struct mma_tile_sizes<112, ncols> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  8, half2>; // column-major
};
template<int ncols> struct mma_tile_sizes<40, ncols> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  8, half2>; // column-major
};
template<int ncols> struct mma_tile_sizes<72, ncols> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  8, half2>; // column-major
};
#endif // RDNA3
#elif defined(AMD_MFMA_AVAILABLE)
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = tile<16, 16, float>; // column-major
};
#else // Volta
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile< 8,  4, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_KQ  = tile<32,  4, half2, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_C_KQ  = tile<32,  8, float, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_A_VKQ = tile< 8,  4, half2, DATA_LAYOUT_J_MAJOR_MIRRORED>; // column-major
    using T_B_VKQ = tile<32,  4, half2, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_C_VKQ = tile<32,  4, half2, DATA_LAYOUT_I_MAJOR>;          // column-major
};
#endif // defined(TURING_MMA_AVAILABLE)

template<int DKQ, int DV, int ncols1, int ncols2, int nwarps, bool use_logit_softcap, bool bias_indexed, bool V_is_K_view, bool use_sparse, bool needs_fixup, bool is_fixup, typename T_K, typename T_V, int fused = 0>
static __device__ __forceinline__ void flash_attn_ext_f16_process_tile(
        const float2 * const __restrict__ Q_f2,
        const T_K    * const __restrict__ K_h2,
        const T_V    * const __restrict__ V_h2,
        const half   * const __restrict__ mask_h,
        const int32_t * const __restrict__ indices,
        const float  * const __restrict__ sinks_f,
        float2       * const __restrict__ dstk,
        float2       * const __restrict__ dstk_fixup,
        const float scale,
        const float slope,
        const float logit_softcap,
        const uint3 ne01,
        const int ne02,
        const int gqa_ratio,
        const int ne11,
        const int stride_Q1,
        const int stride_Q2,
        const int stride_K,
        const int stride_V,
        const int stride_mask,
        const fattn_bias_indexed bias,
        const int jt,
        const int zt_gqa,
        const int kb0_start,
        const int kb0_stop,
        const int kb0_max,
        const char * const __restrict__ K_raw,
        const char * const __restrict__ V_raw,
        const int64_t stride_K_raw,
        const int64_t stride_V_raw) {
#if defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    //In this kernel Q, K, V are matrices while i, j, k are matrix indices.

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int ncols = ncols1 * ncols2;
    using     T_A_KQ    = typename mma_tile_sizes<DKQ, ncols>::T_A_KQ;
    using     T_B_KQ    = typename mma_tile_sizes<DKQ, ncols>::T_B_KQ;
    using     T_C_KQ    = typename mma_tile_sizes<DKQ, ncols>::T_C_KQ;
    using     T_A_VKQ   = typename mma_tile_sizes<DKQ, ncols>::T_A_VKQ;
    using     T_B_VKQ   = typename mma_tile_sizes<DKQ, ncols>::T_B_VKQ;
    using     T_C_VKQ   = typename mma_tile_sizes<DKQ, ncols>::T_C_VKQ;

    constexpr int  cols_per_warp   = T_B_KQ::I;
    constexpr int  cols_per_thread = get_cols_per_thread();
    constexpr int  np              = cols_per_warp > ncols ? nwarps : nwarps * cols_per_warp/ncols; // Number of parallel CUDA warps per Q column.
    constexpr int  nbatch_K2       = ggml_cuda_fattn_mma_get_nbatch_K2     (DKQ, DV, ncols);
    constexpr int  nbatch_V2       = ggml_cuda_fattn_mma_get_nbatch_V2     (DKQ, DV, ncols);
    constexpr int  nbatch_combine  = ggml_cuda_fattn_mma_get_nbatch_combine(DKQ, DV, ncols);
    constexpr bool Q_in_reg        = ggml_cuda_fattn_mma_get_Q_in_reg      (DKQ, DV, ncols);
    constexpr int  nstages         = (fused && !GGML_CUDA_FA_FUSED_2STAGE) ? 0 : ggml_cuda_fattn_mma_get_nstages(DKQ, DV, ncols1, ncols2, use_sparse);
#ifdef VOLTA_MMA_AVAILABLE
    constexpr int  nbatch_fa       = nstages > 1 ? GGML_CUDA_FATTN_MMA_VOLTA_STAGE_NBATCH_FA : ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, ncols);
#else
    constexpr int  nbatch_fa       = ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, ncols);
#endif

    // FIXME this is causing performance regressions on AMD/V100.
    // Volta reads K/V through the row list for kv_rows, so the indirection is always on.
#if defined(TURING_MMA_AVAILABLE) || defined(VOLTA_MMA_AVAILABLE)
    constexpr bool KV_indirection = true;
#else
    constexpr bool KV_indirection = use_sparse;
#endif // defined(TURING_MMA_AVAILABLE) || defined(VOLTA_MMA_AVAILABLE)

    constexpr int DKQp = GGML_PAD(DKQ, 16);
    constexpr int DVp  = GGML_PAD(DV, 16);

    if (cols_per_warp > ncols) {
        NO_DEVICE_CODE;
        return;
    }

    static_assert(nwarps * (cols_per_warp/ncols2) % ncols1 == 0, "bad nwarps");

    constexpr bool swz = ggml_cuda_fattn_mma_get_swizzled(DKQ, DV, ncols);
    constexpr int stride_tile_Q = DKQp/2 + 4;
    constexpr int stride_tile_K = swz ? nbatch_K2 : nbatch_K2 + 4;
    constexpr int stride_tile_V = V_is_K_view ? stride_tile_K : (swz ? nbatch_V2 : nbatch_V2 + 4);
    constexpr int stride_tile_KV_max = stride_tile_K > stride_tile_V ? stride_tile_K : stride_tile_V;

    extern __shared__ half2 tile_Q[];
    half2 * tile_K    = Q_in_reg              ? tile_Q                             : tile_Q + ncols     * stride_tile_Q;
    half2 * tile_V    =           nstages > 1 ? tile_K + nbatch_fa * stride_tile_K : tile_K;
    half  * tile_mask = (half *) (nstages > 1 ? tile_V + nbatch_fa * stride_tile_V : tile_V + nbatch_fa * stride_tile_KV_max);
    char  * stage_raw = (char *) (tile_mask + ncols1*(nbatch_fa + 8));
    stage_raw = (char *) ((reinterpret_cast<uintptr_t>(stage_raw) + 15) & ~(uintptr_t) 15);

    T_B_KQ    Q_B[(Q_in_reg ? DKQp/(2*T_B_KQ::J) : 1)];
#if defined(TURING_MMA_AVAILABLE)
    T_C_VKQ VKQ_C[cols_per_warp == 8 ? DVp/T_C_VKQ::I : DVp/(2*T_C_VKQ::J)];
#elif defined(AMD_WMMA_256B_AVAILABLE)
    T_C_VKQ VKQ_C[DVp % 32 != 0      ? DVp/T_C_VKQ::J : DVp/(2*T_C_VKQ::J)];
#elif defined(AMD_MFMA_AVAILABLE)
    T_C_VKQ VKQ_C[                                      DVp/T_C_VKQ::J];
#elif defined(AMD_WMMA_AVAILABLE)
    T_C_VKQ VKQ_C[                                      DVp/(2*T_C_VKQ::J)];
#else // Volta
    T_C_VKQ VKQ_C[                                      DVp/(2*T_C_VKQ::J)];
#endif // defined(TURING_MMA_AVAILABLE)

    float KQ_rowsum[cols_per_thread] = {0.0f};
    float KQ_max[cols_per_thread];
#pragma unroll
    for (int col = 0; col < cols_per_thread; ++col) {
        KQ_max[col] = -FLT_MAX/2.0f;
    }

    // Load Q data into tile_Q, either temporarily or permanently.
    // Q in registers is faster, but register pressure is the biggest bottleneck.
    // The loading is done with decreasing granularity for D for better memory bandwidth.
    const half2 scale_h2 = make_half2(scale, scale);
#pragma unroll
    for (int stride_k : {warp_size, warp_size/2, warp_size/4, warp_size/8}) {
        const int k0_start  = stride_k == warp_size ? 0 : DKQp/2 - (DKQp/2) % (2*stride_k);
        const int k0_stop   =                             DKQp/2 - (DKQp/2) % (1*stride_k);
        const int stride_jc = warp_size / stride_k;

        if (k0_start == k0_stop) {
            continue;
        }

#pragma unroll
        for (int jc0 = 0; jc0 < ncols; jc0 += nwarps*stride_jc) {
            const int jc = jc0 + threadIdx.y*stride_jc + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

            if (jc0 + nwarps*stride_jc > ncols && jc >= ncols) {
                break;
            }

            const int j = jc / ncols2;
            const int c = jc % ncols2;

            if ((ncols1 == 1 || jt*ncols1 + j < int(ne01.z)) && (ncols2 == 1 || zt_gqa*ncols2 + c < gqa_ratio)) {
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    const float2 tmp = DKQp == DKQ || k < DKQ/2 ?
                        Q_f2[(jt*ncols1 + j)*stride_Q1 + c*stride_Q2 + k] : make_float2(0.0f, 0.0f);
                    tile_Q[jc*stride_tile_Q + k] = scale_h2 * make_half2(tmp.x, tmp.y);
                }
            } else {
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    tile_Q[jc*stride_tile_Q + k] = make_half2(0.0f, 0.0f);
                }
            }
        }
    }

    __syncthreads();

    if (Q_in_reg) {
        const int j0 = (threadIdx.y / np) * cols_per_warp;

#pragma unroll
        for (int k0 = 0; k0 < DKQp/2; k0 += T_B_KQ::J) {
            load_ldmatrix(Q_B[k0/T_B_KQ::J], tile_Q + j0*stride_tile_Q + k0, stride_tile_Q);
        }
    }

    __syncthreads();

    // Zero the pad columns of the K/V tiles once, the tile loads only write the first DKQ/2 (DV/2) half2 of a row.
    // Done after Q_B is loaded because tile_K may alias tile_Q.
    if constexpr (DKQp != DKQ || DVp != DV) {
        static_assert(!swz, "pad zero-fill assumes unswizzled tiles");
        static_assert(nbatch_K2 == DKQp/2 && nbatch_V2 == DVp/2, "K/V tile batching not implemented for padded head sizes");
        static_assert(DKQ == DV, "pad zero-fill for DKQ != DV requires separate handling of the aliased V tile");

        const half2 zero[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        const int tid = threadIdx.y*warp_size + threadIdx.x;
#pragma unroll
        for (int i0 = 0; i0 < nbatch_fa; i0 += nwarps*warp_size) {
            const int i = i0 + tid;

            if (i0 + nwarps*warp_size > nbatch_fa && i >= nbatch_fa) {
                break;
            }

#pragma unroll
            for (int k = DKQ/2; k < DKQp/2; k += 4) {
                ggml_cuda_memcpy_1<16>(tile_K + i*stride_tile_K + k, zero);
            }
            if constexpr (nstages > 1) { // tile_V is only a separate buffer with multi-stage loading.
#pragma unroll
                for (int k = DV/2; k < DVp/2; k += 4) {
                    ggml_cuda_memcpy_1<16>(tile_V + i*stride_tile_V + k, zero);
                }
            }
        }
        __syncthreads();
    }

    // With multi-stage loading the K/V block order is rotated, see flash_attn_ext_f16.
    // Then K/V blocks >= iter_k wrap around to 0 and the fully masked K/V blocks >= kb0_max are skipped.
    const int iter_k   = (ne11 + nbatch_fa - 1) / nbatch_fa;
    const int nkb_pre  = max(0, min(kb0_stop, kb0_max) - kb0_start);
    const int nkb_post = max(0, min(kb0_stop - iter_k, kb0_max));
    const int nkb      = max(1, nkb_pre + nkb_post);
    int       kb0      = nstages > 1 && nkb_pre == 0 && nkb_post > 0 ? 0 : kb0_start;

    // Preload mask and K data for first iteration when using multiple stages:
    if constexpr (nstages > 1) {
        static_assert(!use_sparse, "sparse gather not implemented for multi-stage loading");
        static_assert(nbatch_K2 == DKQp/2, "batching not implemented for multi-stage pipeline");
        constexpr bool oob_check    = false;
        constexpr int  k_VKQ_sup    = nbatch_fa;
#if defined(CP_ASYNC_AVAILABLE)
        constexpr bool use_cp_async = true;
        if (ncols2 > 1 || mask_h) {
            flash_attn_ext_f16_load_mask<ncols1, nwarps, nbatch_fa, use_cp_async, oob_check, use_sparse>
                (mask_h, tile_mask, stride_mask, kb0*nbatch_fa, k_VKQ_sup, jt*ncols1, ne01, nullptr);
        }
        if constexpr (bias_indexed) {
            flash_attn_ext_f16_load_bias_bins<ncols1, nwarps, nbatch_fa>(bias, tile_mask, kb0*nbatch_fa, jt*ncols1, ne01);
        }
        flash_attn_load_tile<warp_size, nwarps, nbatch_fa, 2*nbatch_K2, stride_tile_K, use_cp_async, oob_check, use_sparse, KV_indirection, swz, T_K, half2>
            (K_h2, tile_K, nbatch_K2 < DKQ/2 ? nbatch_K2 : DKQ/2, stride_K, kb0*nbatch_fa, k_VKQ_sup, indices);
#elif defined(VOLTA_MMA_AVAILABLE)
        // No cp.async on Volta, load the first tile synchronously. Later tiles are staged in registers.
        constexpr bool use_cp_async = false;
        if (ncols2 > 1 || mask_h) {
            flash_attn_ext_f16_load_mask<ncols1, nwarps, nbatch_fa, use_cp_async, oob_check, use_sparse>
                (mask_h, tile_mask, stride_mask, kb0*nbatch_fa, k_VKQ_sup, jt*ncols1, ne01, nullptr);
        }
        if constexpr (bias_indexed) {
            flash_attn_ext_f16_load_bias_bins<ncols1, nwarps, nbatch_fa>(bias, tile_mask, kb0*nbatch_fa, jt*ncols1, ne01);
        }
        if constexpr (fused) {
            constexpr int fused_K = ggml_cuda_fused_k_type(fused);
            constexpr int raw_block_bytes = fused_K == FATTN_MMA_FUSED_Q8_0 ? (int) sizeof(block_q8_0) : (int) sizeof(block_q4_0);
            constexpr int raw_D2 = nbatch_K2 < DKQ/2 ? nbatch_K2 : DKQ/2;
            constexpr int raw_blocks = raw_D2/16;
            constexpr int raw_row_bytes = raw_blocks*raw_block_bytes;
            flash_attn_ext_f16_stage_tile_fused<fused_K, nwarps, nbatch_fa, raw_D2>
                (K_raw, stage_raw, stride_K_raw, kb0*nbatch_fa, k_VKQ_sup, indices, false);
            __syncthreads();
            flash_attn_ext_f16_load_tile_fused<fused_K, stride_tile_K, nwarps, nbatch_fa>
                (stage_raw, tile_K, raw_D2, raw_row_bytes, 0, 0, nbatch_fa, nullptr, false);
            __syncthreads();
        } else {
            flash_attn_load_tile<warp_size, nwarps, nbatch_fa, 2*nbatch_K2, stride_tile_K, use_cp_async, oob_check, use_sparse, KV_indirection, swz, T_K, half2>
                (K_h2, tile_K, nbatch_K2 < DKQ/2 ? nbatch_K2 : DKQ/2, stride_K, kb0*nbatch_fa, k_VKQ_sup, indices);
        }
#else
        NO_DEVICE_CODE;
#endif // CP_ASYNC_AVAILABLE
    }

    // kb0_start is always < kb0_stop so the last iter can be executed unconditionally.
    if constexpr (nstages > 1) {
        constexpr bool oob_check = false;
        for (int ikb = 1; ikb < nkb; ++ikb) {
            const int kb0_next = kb0 + 1 == kb0_max ? 0 : kb0 + 1;
            constexpr bool last_iter = false;
            constexpr int  k_VKQ_sup = nbatch_fa;
            flash_attn_ext_f16_iter
                <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, bias_indexed, V_is_K_view, use_sparse, needs_fixup, is_fixup, last_iter, oob_check,
                 T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, T_K, T_V, fused>
                (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                 ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, Q_B, VKQ_C,
                 KQ_max, KQ_rowsum, bias, jt, zt_gqa, kb0, kb0_next, k_VKQ_sup, K_raw, V_raw, stride_K_raw, stride_V_raw, stage_raw);
            kb0 = kb0_next;
        }
        constexpr bool last_iter = true;
        constexpr int  k_VKQ_sup = nbatch_fa;
        flash_attn_ext_f16_iter
            <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, bias_indexed, V_is_K_view, use_sparse, needs_fixup, is_fixup, last_iter, oob_check,
             T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, T_K, T_V, fused>
            (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
             ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, Q_B, VKQ_C,
             KQ_max, KQ_rowsum, bias, jt, zt_gqa, kb0, kb0, k_VKQ_sup, K_raw, V_raw, stride_K_raw, stride_V_raw, stage_raw);
    } else if constexpr (ncols2 == 1 || use_sparse) {
        constexpr bool oob_check = true;
        for (; kb0 < kb0_stop-1; ++kb0) {
            constexpr bool last_iter = false;
            constexpr int  k_VKQ_sup = nbatch_fa;
            flash_attn_ext_f16_iter
                <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, bias_indexed, V_is_K_view, use_sparse, needs_fixup, is_fixup, last_iter, oob_check,
                 T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, T_K, T_V, fused>
                (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                 ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, Q_B, VKQ_C,
                 KQ_max, KQ_rowsum, bias, jt, zt_gqa, kb0, kb0 + 1, k_VKQ_sup, K_raw, V_raw, stride_K_raw, stride_V_raw, stage_raw);
        }
        constexpr bool last_iter = true;
        const     int  k_VKQ_sup = ne11 - kb0*nbatch_fa;
        flash_attn_ext_f16_iter
            <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, bias_indexed, V_is_K_view, use_sparse, needs_fixup, is_fixup, last_iter, oob_check,
              T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, T_K, T_V, fused>
            (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
             ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, Q_B, VKQ_C,
             KQ_max, KQ_rowsum, bias, jt, zt_gqa, kb0, kb0, k_VKQ_sup, K_raw, V_raw, stride_K_raw, stride_V_raw, stage_raw);
    } else {
        constexpr bool oob_check = false;
        for (; kb0 < kb0_stop-1; ++kb0) {
            constexpr bool last_iter = false;
            constexpr int  k_VKQ_sup = nbatch_fa;
            flash_attn_ext_f16_iter
                <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, bias_indexed, V_is_K_view, use_sparse, needs_fixup, is_fixup, last_iter, oob_check,
                 T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, T_K, T_V, fused>
                (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                 ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, Q_B, VKQ_C,
                 KQ_max, KQ_rowsum, bias, jt, zt_gqa, kb0, kb0 + 1, k_VKQ_sup, K_raw, V_raw, stride_K_raw, stride_V_raw, stage_raw);
        }
        constexpr bool last_iter = true;
        constexpr int  k_VKQ_sup = nbatch_fa;
        flash_attn_ext_f16_iter
            <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, bias_indexed, V_is_K_view, use_sparse, needs_fixup, is_fixup, last_iter, oob_check,
             T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, T_K, T_V, fused>
            (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
             ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, Q_B, VKQ_C,
             KQ_max, KQ_rowsum, bias, jt, zt_gqa, kb0, kb0, k_VKQ_sup, K_raw, V_raw, stride_K_raw, stride_V_raw, stage_raw);
    }

    // With multi-stage loading there is no __syncthreads at the end of the iter,
    //     there can be a race condition on shared memory access for combining/writing back results.
    if constexpr (nstages > 1 && nwarps*cols_per_warp > nbatch_fa) {
        __syncthreads();
    }

    // Finally, sum up partial KQ rowsums.
    {
#if defined(TURING_MMA_AVAILABLE)
        // The partial sums are spread across 8/4 threads.
        constexpr int offset_first = cols_per_warp == 8 ? 16 : 2;
        constexpr int offset_last  = cols_per_warp == 8 ?  4 : 1;
#elif defined(AMD_MFMA_AVAILABLE)
        // The partial sums are spread across 4 threads (wavefront64, 16 cols).
        constexpr int offset_first = 32;
        constexpr int offset_last  = 16;
#elif defined(AMD_WMMA_AVAILABLE)
        // The partial sums are spread across 2 threads.
        constexpr int offset_first = 16;
        constexpr int offset_last  = 16;
#else // Volta
        // The partial sums are spread across 2 threads.
        constexpr int offset_first = 2;
        constexpr int offset_last  = 2;
#endif // defined(TURING_MMA_AVAILABLE)
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
#pragma unroll
            for (int offset = offset_first; offset >= offset_last; offset >>= 1) {
                KQ_rowsum[col] += ggml_cuda_shfl_xor(KQ_rowsum[col], offset, warp_size);
            }
        }
    }

    // If attention sinks are used, potentially re-scale if KQ_max is small.
    // Also add the sink as a value to KQ_rowsum, this is done after synchronization of KQ_rowsum
    //     so it's being done unconditionally for every thread.
    if (!is_fixup && (np == 1 || threadIdx.y % np == 0) && sinks_f) {
        float KQ_max_scale[cols_per_thread];
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
            const int jc = (threadIdx.y/np)*cols_per_warp + (cols_per_warp == 8 ? T_C_KQ::get_j(col) : T_C_KQ::get_i(2*col));
            const float sink = sinks_f[bias_indexed && ncols2 > 1 ? int(fastmodulo(zt_gqa*ncols2 + jc % ncols2, bias.gqa_ratio)) : jc % ncols2]; // with the bias the padded Q heads of a group wrap around, their results are discarded

            const float KQ_max_new = fmaxf(KQ_max[col], sink);
            const float KQ_max_diff = KQ_max[col] - KQ_max_new;
            KQ_max_scale[col] = expf(KQ_max_diff);
            KQ_max[col] = KQ_max_new;

            *((uint32_t *) &KQ_max_scale[col]) *= KQ_max_diff >= SOFTMAX_FTZ_THRESHOLD;

            const float KQ_max_add = expf(sink - KQ_max_new);
            KQ_rowsum[col] = KQ_max_scale[col]*KQ_rowsum[col] + KQ_max_add;
        }

#if defined(TURING_MMA_AVAILABLE)
        if constexpr (cols_per_warp == 8) {
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[cols_per_thread - 1]);
#pragma unroll
            for (int i = 0; i < DVp/T_C_VKQ::I; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale_h2;
                }
            }
        } else {
#pragma unroll
            for (int col = 0; col < cols_per_thread; ++col) {
                const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[col], KQ_max_scale[col]);
#pragma unroll
                for (int i = 0; i < (DVp/2)/T_C_VKQ::J; ++i) {
#pragma unroll
                    for (int l0 = 0; l0 < T_C_VKQ::ne; l0 += 2) {
                        VKQ_C[i].x[l0 + col] *= KQ_max_scale_h2;
                    }
                }
            }
        }
#elif defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
        if constexpr (std::is_same_v<decltype(T_C_VKQ::x), half2[T_C_VKQ::ne]>) {
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[0]);
#pragma unroll
            for (int i = 0; i < (DVp/2)/T_C_VKQ::J; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale_h2;
                }
            }
        } else {
            static_assert(std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]>, "bad VKQ type");
#pragma unroll
            for (int i = 0; i < DVp/T_C_VKQ::J; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale[0];
                }
            }
        }
#else // Volta
        const int col = (threadIdx.x / 2) % 2;
        const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[col], KQ_max_scale[col]);
#pragma unroll
        for (int i = 0; i < (DVp/2)/T_C_VKQ::J; ++i) {
#pragma unroll
            for (int l = 0; l < T_C_VKQ::ne; ++l) {
                VKQ_C[i].x[l] *= KQ_max_scale_h2;
            }
        }
#endif // defined(TURING_MMA_AVAILABLE)
    }

    // Combine VKQ accumulator values if np > 1.
    // It's also faster to do small writes to shared memory, then large write to VRAM than to do small writes to VRAM.
    // So also write VKQ accumulators to shared memory in column-major format if np == 1.

    constexpr int tile_stride = nbatch_combine + 4;
    static_assert((DVp/2) % nbatch_combine == 0, "bad nbatch_combine");

    if constexpr (cols_per_warp == 8) {
        const int jc_cwmo = (threadIdx.x % (2*T_C_VKQ::J)) / T_C_VKQ::J; // jc combine write meta offset
        const int jc_cwm = threadIdx.y*(2*T_C_VKQ::J) + 2*T_C_VKQ::get_j(-1) + jc_cwmo; // jc combine write meta
        const float2 KQ_cmr = make_float2(KQ_max[jc_cwmo], KQ_rowsum[jc_cwmo]); // KQ combine max rowsum

        if constexpr (swz) {
            __syncthreads();
        }

        if (((!needs_fixup && !is_fixup) || np > 1) && threadIdx.x < 2*T_C_VKQ::J) {
            // Use the 16 bytes of padding in each row to store the meta data: KQ max, KQ rowsum, KQ max scale.
            ((float2 *) tile_Q)[jc_cwm*(tile_stride/2) + nbatch_combine/2] = KQ_cmr;
        }

        __syncthreads();

        if (np == 1) {
            // No combination is needed, the meta data can be directly written from registers to VRAM.
            if (needs_fixup && threadIdx.x < T_B_KQ::I) {
                float2 * dstk_fixup_meta = dstk_fixup + blockIdx.x*ncols;
                dstk_fixup_meta[jc_cwm] = KQ_cmr;
            }
            if (is_fixup && threadIdx.x < T_B_KQ::I) {
                float2 * dstk_fixup_meta = dstk_fixup + (gridDim.x + blockIdx.x)*ncols;
                dstk_fixup_meta[jc_cwm] = KQ_cmr;
            }
        }
    } else {
        // jc_cwm = jc combine write meta
        // KQ_cmr = KQ combine max rowsum
        // Use the 16 bytes of padding in each Q column to store the meta data: KQ max, KQ rowsum, KQ max scale.
#if defined(TURING_MMA_AVAILABLE)
        const int jc_cwm = threadIdx.y*cols_per_warp + T_C_VKQ::get_i(threadIdx.x % 4);
        const float2 KQ_cmr = make_float2(KQ_max[threadIdx.x % cols_per_thread], KQ_rowsum[threadIdx.x % cols_per_thread]);
        const bool thread_should_write = threadIdx.x % 4 < cols_per_thread;
#elif defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
        const int jc_cwm = threadIdx.y*cols_per_warp + T_C_VKQ::get_i(0);
        const float2 KQ_cmr = make_float2(KQ_max[0], KQ_rowsum[0]);
        const bool thread_should_write = threadIdx.x / 16 < cols_per_thread;
#else // Volta
        const int jc_cwm = threadIdx.y*cols_per_warp + T_C_KQ::get_i(threadIdx.x & 2);
        const float2 KQ_cmr = make_float2(KQ_max[(threadIdx.x & 2) / 2], KQ_rowsum[(threadIdx.x & 2) / 2]);
        const bool thread_should_write = T_C_KQ::J == 8 || T_C_KQ::get_j(threadIdx.x & 2) < 8;
#endif // defined(TURING_MMA_AVAILABLE)

        if constexpr (swz) {
            __syncthreads();
        }

        if (((!needs_fixup && !is_fixup) || np > 1) && thread_should_write) {
            ((float2 *) tile_Q)[jc_cwm*(tile_stride/2) + nbatch_combine/2] = KQ_cmr;
        }

        __syncthreads();

        if (np == 1) {
            // No combination is needed, the meta data can be directly written from registers to VRAM.
            if (needs_fixup && thread_should_write) {
                float2 * dstk_fixup_meta = dstk_fixup + blockIdx.x*ncols;
                dstk_fixup_meta[jc_cwm] = KQ_cmr;
            }
            if (is_fixup && thread_should_write) {
                float2 * dstk_fixup_meta = dstk_fixup + (gridDim.x + blockIdx.x)*ncols;
                dstk_fixup_meta[jc_cwm] = KQ_cmr;
            }
        }
    }

    if (np > 1) {
        constexpr int nmeta = np*cols_per_warp >= warp_size ? np*cols_per_warp/warp_size : 1;

        float KQ_cmn;
        float KQ_cms[nmeta];
        float KQ_crs;

        const int jc_meta = threadIdx.y*cols_per_warp + (np*cols_per_warp < warp_size ? threadIdx.x % (np*cols_per_warp) : threadIdx.x);
        float2 * const meta_ptr = ((float2 *) tile_Q) + jc_meta*(tile_stride/2) + nbatch_combine/2;

        if (threadIdx.y % np == 0) {
            // Combine the meta data for parallel warps via shared memory.
            float2 meta[nmeta];
#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                meta[imeta] = meta_ptr[imeta * warp_size * tile_stride/2];
            }

            KQ_cmn = meta[0].x; // KQ combine max new, max between all parallel warps.
#pragma unroll
            for (int imeta = 1; imeta < nmeta; ++imeta) {
                KQ_cmn = fmaxf(KQ_cmn, meta[imeta].x);
            }
#pragma unroll
            for (int offset = np*cols_per_warp/2; offset >= cols_per_warp; offset >>= 1) {
                if (offset < warp_size) {
                    KQ_cmn = fmaxf(KQ_cmn, ggml_cuda_shfl_xor(KQ_cmn, offset, warp_size));
                }
            }

#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                KQ_cms[imeta] = expf(meta[imeta].x - KQ_cmn);
            }

            KQ_crs = KQ_cms[0]*meta[0].y; // KQ combine rowsum, scaled sum of all parallel warps.
#pragma unroll
            for (int imeta = 1; imeta < nmeta; ++imeta) {
                KQ_crs += KQ_cms[imeta]*meta[imeta].y;
            }
#pragma unroll
            for (int offset = np*cols_per_warp/2; offset >= cols_per_warp; offset >>= 1) {
                if (offset < warp_size) {
                    KQ_crs += ggml_cuda_shfl_xor(KQ_crs, offset, warp_size);
                }
            }
        }

        __syncthreads();

        if (threadIdx.y % np == 0) {
            // Write back combined meta data:
#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                if (np*cols_per_warp >= warp_size || threadIdx.x < np*cols_per_warp) {
                    // Combined KQ max scale + rowsum.
                    meta_ptr[imeta * warp_size * tile_stride/2] = make_float2(KQ_cms[imeta], KQ_crs);
                }
            }

            // Combined KQ max + rowsum.
            static_assert(cols_per_warp <= warp_size);
            if (needs_fixup && (cols_per_warp == warp_size || threadIdx.x < cols_per_warp)) {
                float2 * dstk_fixup_meta = dstk_fixup + blockIdx.x*ncols;
                dstk_fixup_meta[(threadIdx.y/np)*cols_per_warp + threadIdx.x] = make_float2(KQ_cmn, KQ_crs);
            }
            if (is_fixup && (cols_per_warp == warp_size || threadIdx.x < cols_per_warp)) {
                float2 * dstk_fixup_meta = dstk_fixup + (gridDim.x + blockIdx.x)*ncols;
                dstk_fixup_meta[(threadIdx.y/np)*cols_per_warp + threadIdx.x] = make_float2(KQ_cmn, KQ_crs);
            }
        }
    }

#pragma unroll
    for (int k00 = 0; k00 < DVp/2; k00 += nbatch_combine) {
        if constexpr (cols_per_warp == 8) {
            static_assert(std::is_same_v<decltype(T_C_VKQ::x), half2[T_C_VKQ::ne]>, "bad VKQ type");
            const int jc_cwd = threadIdx.y*T_B_KQ::I + T_B_KQ::get_i(-1); // jc combine write data
#pragma unroll
            for (int k1 = 0; k1 < nbatch_combine; k1 += T_B_KQ::J) {
                const T_B_KQ B = get_transposed(VKQ_C[(k00 + k1)/T_B_KQ::J]); // Conversion of C to B matrix puts it in column-major format.

#pragma unroll
                for (int l = 0; l < T_B_KQ::ne; ++l) {
                    const int k = k1 + T_B_KQ::get_j(l);

                    tile_Q[jc_cwd*tile_stride + k] = B.x[l];
                }
            }
        } else {
            const int j0 = threadIdx.y*cols_per_warp;
            if constexpr (std::is_same_v<decltype(T_C_VKQ::x), half2[T_C_VKQ::ne]>) {
                if constexpr (T_C_VKQ::dl == DATA_LAYOUT_I_MAJOR) {
#pragma unroll
                    for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J) {
#pragma unroll
                        for (int l = 0; l < T_C_VKQ::ne; ++l) {
                            const int j = j0 + T_C_VKQ::get_i(l);
                            const int k = k1 + T_C_VKQ::get_j(l);

                            tile_Q[j*tile_stride + k] = VKQ_C[(k00 + k1)/T_C_VKQ::J].x[l];
                        }
                    }
                } else {
                    static_assert(T_C_VKQ::dl == DATA_LAYOUT_I_MAJOR_SCRAMBLED, "bad T_C_VKQ data layout");
                    using T_C_VKQ_us = tile<T_C_VKQ::I, T_C_VKQ::J, half2, DATA_LAYOUT_I_MAJOR>; // us == unscrambled
#pragma unroll
                    for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J) {
                        const T_C_VKQ_us VKQ_C_us = unscramble(VKQ_C[(k00 + k1)/T_C_VKQ::J]);
#pragma unroll
                        for (int l = 0; l < T_C_VKQ_us::ne; ++l) {
                            const int j = j0 + T_C_VKQ_us::get_i(l);
                            const int k = k1 + T_C_VKQ_us::get_j(l);

                            tile_Q[j*tile_stride + k] = VKQ_C_us.x[l];
                        }
                    }
                }
            } else {
                static_assert(std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]>, "bad VKQ type");
                half * tile_Q_h = (half *) tile_Q;
#pragma unroll
                for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J/2) {
#pragma unroll
                    for (int l = 0; l < T_C_VKQ::ne; ++l) {
                        const int j = j0 + T_C_VKQ::get_i(l);
                        const int k = 2*k1 + T_C_VKQ::get_j(l);

                        tile_Q_h[j*(2*tile_stride) + k] = VKQ_C[(k00 + k1)/(T_C_VKQ::J/2)].x[l];
                    }
                }
            }
        }

        __syncthreads();

        if (np == 1 || threadIdx.y % np == 0) {
            // The first 2*2*gridDim.x*ncols floats in dstk_fixup are for storing max. values and row sums.
            // The values after that are for the partial results of the individual blocks.
            float2 * dstk_fixup_data = dstk_fixup + gridDim.x*(2*ncols) + blockIdx.x*(ncols*(DV/2));

#pragma unroll
            for (int stride_k : {warp_size, warp_size/2, warp_size/4, warp_size/8}) {
                const int k0_start  = stride_k == warp_size ? 0 : nbatch_combine - nbatch_combine % (2*stride_k);
                const int k0_stop   =                             nbatch_combine - nbatch_combine % (1*stride_k);
                const int stride_jc = warp_size / stride_k;

                if (k0_start == k0_stop) {
                    continue;
                }

#pragma unroll
                for (int jc0_dst = 0; jc0_dst < ncols; jc0_dst += (nwarps/np)*stride_jc) {
                    const int jc_dst = jc0_dst + (threadIdx.y/np)*stride_jc + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                    if (jc0_dst + (nwarps/np)*stride_jc > ncols && jc_dst >= ncols) {
                        break;
                    }

                    const int jc_tile_K = (jc_dst/cols_per_warp)*(np*cols_per_warp) + jc_dst % cols_per_warp;

                    const int j_dst = jc_dst / ncols2;
                    const int c_dst = jc_dst % ncols2;

                    if (!is_fixup && ((ncols1 > 1 && jt*ncols1 + j_dst >= int(ne01.z)) || (ncols2 > 1 && zt_gqa*ncols2 + c_dst >= gqa_ratio))) {
                        continue;
                    }

                    const float * meta_j = (const float *) tile_Q + jc_tile_K*tile_stride + nbatch_combine;
#pragma unroll
                    for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                        const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                        if (DVp != DV && k00 + k >= DV/2) {
                            continue;
                        }

                        float2 dstk_val = make_float2(0.0f, 0.0f);
#pragma unroll
                        for (int ip = 0; ip < np; ++ip) {
                            const float KQ_crs = np == 1 ? 1.0f : meta_j[ip*cols_per_warp * tile_stride + 0];
                            const float2 dstk_val_add = __half22float2(tile_Q[(jc_tile_K + ip*cols_per_warp) * tile_stride + k]);
                            dstk_val.x += dstk_val_add.x*KQ_crs;
                            dstk_val.y += dstk_val_add.y*KQ_crs;
                        }

                        if (!needs_fixup && !is_fixup) {
                            const float KQ_rowsum_j = meta_j[1];
                            dstk_val.x = fattn_normalize(dstk_val.x, KQ_rowsum_j);
                            dstk_val.y = fattn_normalize(dstk_val.y, KQ_rowsum_j);
                        }

                        if (is_fixup) {
                            dstk_fixup_data[jc_dst*(DV/2) + k00 + k] = dstk_val;
                        } else {
                            dstk[((jt*ncols1 + j_dst)*ne02 + c_dst)*(DV/2) + k00 + k] = dstk_val;
                        }
                    }
                }
            }
        }
        if (np > 1 || nbatch_combine != DKQ/2) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dstk_fixup,
        scale, slope, logit_softcap, ne01, ne02, gqa_ratio,
        stride_Q1, stride_Q2, stride_K, stride_V, stride_mask,
        bias, jt, kb0_start, kb0_stop, kb0_max);
    NO_DEVICE_CODE;
#endif // defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
}

static constexpr __host__ __device__ bool ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(
        const int DKQ, const int DV, const int ncols1, const int ncols2) {
    return (DKQ == 512 && DV == 512 && ((ncols1 == 1 && ncols2 == 8) || (ncols1 == 4 && ncols2 == 8) || (ncols1 == 8 && ncols2 == 8))) ||
           (DKQ == 576 && DV == 512 && ((ncols1 == 1 && ncols2 == 16) || (ncols1 == 2 && ncols2 == 16) || (ncols1 == 4 && ncols2 == 16))) ||
           (DKQ == 256 && DV == 256 && ncols1 == 1 && ncols2 == 8) ||
           (DKQ == 256 && DV == 256 && ncols1 == 8 && ncols2 == 8);
}

template<int DKQ, int DV, int ncols1, int ncols2, bool use_logit_softcap, bool bias_indexed, bool V_is_K_view, bool use_sparse, ggml_type type_K, ggml_type type_V, int fused = 0>
__launch_bounds__(ggml_cuda_fattn_mma_get_nthreads(DKQ, DV, ncols1*ncols2), ggml_cuda_fattn_mma_get_occupancy(DKQ, DV, ncols1*ncols2))
static __global__ void flash_attn_ext_f16(
        const float2 * Q_ptr,
        const char   * K_ptr,
        const char   * V_ptr,
        const half   * mask_ptr,
        const float  * sinks_ptr,
        const int    * KV_max_ptr,
        const int    * KV_rows_ptr,
        float        * dst_ptr,
        float2       * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_bias_indexed bias) {
    ggml_cuda_pdl_sync(); // TODO optimize placement
#if defined(FLASH_ATTN_AVAILABLE) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE))
    using T_K = decltype(ggml_cuda_fattn_kv_dtype<type_K>());
    using T_V = decltype(ggml_cuda_fattn_kv_dtype<type_V>());

    const float2 * GGML_CUDA_RESTRICT Q              = Q_ptr;
    const T_K    * GGML_CUDA_RESTRICT K              = (const T_K *) K_ptr;
    const T_V    * GGML_CUDA_RESTRICT V              = (const T_V *) V_ptr;
    const half   * GGML_CUDA_RESTRICT mask           = mask_ptr;
    const float  * GGML_CUDA_RESTRICT sinks          = sinks_ptr;
    // sparse: one index list per (sequence, query tile), the live count of each list follows the lists
    const int  * GGML_CUDA_RESTRICT sparse_indices = use_sparse ? KV_max_ptr : nullptr;
    const int  * GGML_CUDA_RESTRICT KV_max         = KV_max_ptr;
    float      * GGML_CUDA_RESTRICT dst            = dst_ptr;
    float2     * GGML_CUDA_RESTRICT dst_meta       = dst_meta_ptr;

    // The sparse gather does not implement the indexed bias.
    static_assert(!bias_indexed || !use_sparse, "bad bias configuration");

    // Skip unused kernel variants for faster compilation:
    if (use_logit_softcap && !(DKQ == 128 || DKQ == 256 || DKQ == 512)) {
        NO_DEVICE_CODE;
        return;
    }
    if (DKQ == 192 && ncols2 != 8 && ncols2 != 16) {
        NO_DEVICE_CODE;
        return;
    }

    if (!ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, ncols1, ncols2) && use_sparse) {
        NO_DEVICE_CODE;
        return;
    }
#if __CUDA_ARCH__ == GGML_CUDA_CC_TURING
    // with an indexed bias only tiles of 32 columns are launched on Turing
    if (bias_indexed && ncols1*ncols2 < 32) {
        NO_DEVICE_CODE;
        return;
    }
#elif defined(TURING_MMA_AVAILABLE) || defined(VOLTA_MMA_AVAILABLE)
    // with an indexed bias only tiles of 64 columns are launched on Volta, Ampere and newer
    if (bias_indexed && ncols1*ncols2 < 64) {
        NO_DEVICE_CODE;
        return;
    }
#elif defined(RDNA3)
    // with an indexed bias the Q heads are not grouped on RDNA3
    if (bias_indexed && ncols2 > 1) {
        NO_DEVICE_CODE;
        return;
    }
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_TURING
#ifdef VOLTA_MMA_AVAILABLE
    if (ncols1*ncols2 < 32) {
        NO_DEVICE_CODE;
        return;
    }
#endif // VOLTA_MMA_AVAILABLE

#if __CUDA_ARCH__ == GGML_CUDA_CC_TURING
    if (ncols1*ncols2 > 32) {
        NO_DEVICE_CODE;
        return;
    }
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_TURING

#if defined(AMD_WMMA_AVAILABLE)
    if (ncols1*ncols2 < 16 || DKQ > 256) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(AMD_WMMA_AVAILABLE)

#if defined(AMD_MFMA_AVAILABLE)
    if (ncols1*ncols2 < 16 || (DKQ > 256 && ncols1*ncols2 < 32 && !use_sparse)) {
        NO_DEVICE_CODE;
        return;
    }
    // only the DKQ=576 variant is selected for sparse attention, see ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse
    if (use_sparse && DKQ != 576) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(AMD_MFMA_AVAILABLE)

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int ncols     = ncols1 * ncols2;
    constexpr int nstages   = (fused && !GGML_CUDA_FA_FUSED_2STAGE) ? 0 : ggml_cuda_fattn_mma_get_nstages(DKQ, DV, ncols1, ncols2, use_sparse);
#ifdef VOLTA_MMA_AVAILABLE
    constexpr int nbatch_fa = nstages > 1 ? GGML_CUDA_FATTN_MMA_VOLTA_STAGE_NBATCH_FA : ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, ncols);
#else
    constexpr int nbatch_fa = ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, ncols);
#endif
    constexpr int nthreads  = ggml_cuda_fattn_mma_get_nthreads(DKQ, DV, ncols);
    constexpr int nwarps    = nthreads / warp_size;

    const int gqa_ratio = ne02 / ne12; // With grouped query attention there are > 1 Q matrices per K, V matrix.

    const int stride_V = V_is_K_view ? s11 : s21;

    const int iter_k     = (ne11      + (nbatch_fa - 1)) / nbatch_fa;
    const int iter_j     = (ne01.z    + (ncols1    - 1)) / ncols1;
    const int iter_z_gqa = (gqa_ratio + (ncols2    - 1)) / ncols2;

    if (use_sparse) {
        KV_max = KV_max_ptr + int64_t(iter_j)*ne33*ne11;
    }

    // kbc == k block continuous, current index in continuous ijk space.
    int       kbc      = int64_t(blockIdx.x + 0)*(iter_k*iter_j*iter_z_gqa*ne12*ne03) / gridDim.x;
    const int kbc_stop = int64_t(blockIdx.x + 1)*(iter_k*iter_j*iter_z_gqa*ne12*ne03) / gridDim.x;

    // If the seams of 2 CUDA blocks fall within an output tile their results need to be combined.
    // For this we need to track both the block that starts the tile (needs_fixup) and the block that finishes the tile (is_fixup).
    // In the most general case >2 seams can fall into the same tile.

    // kb0 == k start index when in the output tile.
    int kb0_start = kbc % iter_k;
    int kb0_stop  = min(iter_k, kb0_start + kbc_stop - kbc);

    // Rotate the K/V block order: kbc uses K/V block (kbc - kbc_tile) % iter_k instead of kbc % iter_k, kbc_tile is the start of the CUDA block that started the tile.
    // Then concurrent CUDA blocks use the same K/V blocks and can share them in L2. Only with multi-stage loading, else they all wait for the same K/V data.
    constexpr bool rotate = nstages > 1;
    const int kbc0     = kbc;
    int       kbc_tile = kbc;
    if (rotate && kb0_start != 0) {
        // Get the CUDA block that started the tile, inverse of the kbc formula above:
        const int64_t nkbc    = int64_t(iter_k)*iter_j*iter_z_gqa*ne12*ne03;
        const int64_t b_first = ((kbc - kb0_start + 1)*int64_t(gridDim.x) - 1) / nkbc;
        kbc_tile = b_first*nkbc / gridDim.x;
    }

    while (kbc < kbc_stop && kb0_stop == iter_k) {
        // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
        const int sequence =  kbc /(iter_k*iter_j*iter_z_gqa*ne12);
        const int z_KV     = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence)/(iter_k*iter_j*iter_z_gqa);
        const int zt_gqa   = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV)/(iter_k*iter_j);
        const int jt       = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV - iter_k*iter_j * zt_gqa) / iter_k;

        const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.
        const fattn_bias_indexed head_bias = bias_indexed ? bias.for_head(int64_t(sequence)*ne01.z, ncols2 > 1 ? z_KV*gqa_ratio : zt_Q) : bias; // with grouped Q heads the Q head of a column is added in add_bias

        const float2 * Q_f2   = Q + s03*sequence + s02*zt_Q;
        const T_K    * K_h2   = K + s13*sequence + s12*z_KV;
        const char   * K_raw  = K_ptr + (s13*sequence + s12*z_KV) * sizeof(T_K);
        const char   * V_raw  = V_is_K_view ? K_raw : V_ptr + (s23*sequence + s22*z_KV) * sizeof(T_V);
        const int64_t  stride_K_raw = int64_t(s11) * sizeof(T_K);
        const int64_t  stride_V_raw = V_is_K_view ? stride_K_raw : int64_t(s21) * sizeof(T_V);
        const half   * mask_h = ncols2 == 1 && !mask ? nullptr :
            mask + s33*(sequence % ne33) + s32*(zt_Q % ne32);
        float2       * dstk   = ((float2 *) dst) + (sequence*ne01.z*ne02 + zt_Q) * (DV/2);

        const T_V   * V_h2 = V_is_K_view ? (const T_V *) K_h2 : V + s23*sequence + s22*z_KV;
        const float * sinks_f = sinks ? sinks + (bias_indexed && ncols2 > 1 ? z_KV*gqa_ratio : zt_Q) : nullptr;
        const int32_t * indices = use_sparse ? sparse_indices + (int64_t(sequence % ne33)*iter_j + jt)*ne11 :
                                  KV_rows_ptr ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;

        const float slope = ncols2 == 1 ? get_alibi_slope(max_bias, zt_Q, n_head_log2, m0, m1) : 1.0f;

        // With rotation kb0_stop is not cut, process_tile skips the fully masked K/V blocks >= kb0_max.
        if (use_sparse) {
            kb0_stop = min(kb0_stop, (KV_max[(sequence % ne33)*iter_j + jt] + nbatch_fa - 1) / nbatch_fa);
        } else if (KV_max && !rotate) {
            kb0_stop = min(kb0_stop, KV_max[sequence*iter_j + jt] / nbatch_fa);
        }
        const int kb0_max = rotate && KV_max ? KV_max[sequence*iter_j + jt] / nbatch_fa : iter_k;
        const int kb0_rot = rotate ? (kbc - kbc_tile) % iter_k : kb0_start;
        constexpr bool is_fixup = false; // All but (potentially) the last iterations write their data to dst rather than the fixup buffer.
        if (kb0_start == 0) {
            constexpr bool needs_fixup = false; // CUDA block is working on an entire tile.
            flash_attn_ext_f16_process_tile<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, bias_indexed, V_is_K_view, use_sparse, needs_fixup, is_fixup, T_K, T_V, fused>
                (Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dst_meta, scale, slope, logit_softcap,
                 ne01, ne02, gqa_ratio, ne11, s01, s02, s11, stride_V, s31, head_bias, jt, zt_gqa, kb0_rot, kb0_rot + kb0_stop - kb0_start, kb0_max, K_raw, V_raw, stride_K_raw, stride_V_raw);
        } else {
            constexpr bool needs_fixup = true; // CUDA block is missing the beginning of a tile.
            flash_attn_ext_f16_process_tile<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, bias_indexed, V_is_K_view, use_sparse, needs_fixup, is_fixup, T_K, T_V, fused>
                (Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dst_meta, scale, slope, logit_softcap,
                 ne01, ne02, gqa_ratio, ne11, s01, s02, s11, stride_V, s31, head_bias, jt, zt_gqa, kb0_rot, kb0_rot + kb0_stop - kb0_start, kb0_max, K_raw, V_raw, stride_K_raw, stride_V_raw);
        }

        kbc += iter_k;
        kbc -= kbc % iter_k;
        kbc_tile = kbc0;

        kb0_start = 0;
        kb0_stop  = min(iter_k, kbc_stop - kbc);
    }

    if (kbc >= kbc_stop) {
        return;
    }

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index.
    const int sequence =  kbc /(iter_k*iter_j*iter_z_gqa*ne12);
    const int z_KV     = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence)/(iter_k*iter_j*iter_z_gqa);
    const int zt_gqa   = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV)/(iter_k*iter_j);
    const int jt       = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV - iter_k*iter_j * zt_gqa) / iter_k;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.
    const fattn_bias_indexed head_bias = bias_indexed ? bias.for_head(int64_t(sequence)*ne01.z, ncols2 > 1 ? z_KV*gqa_ratio : zt_Q) : bias; // with grouped Q heads the Q head of a column is added in add_bias

    const float2 * Q_f2   = Q + s03*sequence + s02*zt_Q;
    const T_K    * K_h2   = K + s13*sequence + s12*z_KV;
    const char   * K_raw  = K_ptr + (s13*sequence + s12*z_KV) * sizeof(T_K);
    const char   * V_raw  = V_is_K_view ? K_raw : V_ptr + (s23*sequence + s22*z_KV) * sizeof(T_V);
    const int64_t  stride_K_raw = int64_t(s11) * sizeof(T_K);
    const int64_t  stride_V_raw = V_is_K_view ? stride_K_raw : int64_t(s21) * sizeof(T_V);
    const half   * mask_h = ncols2 == 1 && !mask ? nullptr :
        mask + s33*(sequence % ne33) + s32*(zt_Q % ne32);
    float2       * dstk   = ((float2 *) dst) + (sequence*ne01.z*ne02 + zt_Q) * (DV/2);

    const T_V   * V_h2 = V_is_K_view ? (const T_V *) K_h2 : V + s23*sequence + s22*z_KV;
    const float * sinks_f = sinks ? sinks + (bias_indexed && ncols2 > 1 ? z_KV*gqa_ratio : zt_Q) : nullptr;
    const int32_t * indices = use_sparse ? sparse_indices + (int64_t(sequence % ne33)*iter_j + jt)*ne11 :
                              KV_rows_ptr ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;

    const float slope = ncols2 == 1 ? get_alibi_slope(max_bias, zt_Q, n_head_log2, m0, m1) : 1.0f;

    if (use_sparse) {
        kb0_stop = min(kb0_stop, (KV_max[(sequence % ne33)*iter_j + jt] + nbatch_fa - 1) / nbatch_fa);
    } else if (KV_max && !rotate) {
        kb0_stop = min(kb0_stop, KV_max[sequence*iter_j + jt] / nbatch_fa);
    }
    const int kb0_max = rotate && KV_max ? KV_max[sequence*iter_j + jt] / nbatch_fa : iter_k;
    const int kb0_rot = rotate ? (kbc - kbc_tile) % iter_k : kb0_start;

    constexpr bool is_fixup = true; // Last index writes its data to fixup buffer to avoid data races with other blocks.
    constexpr bool needs_fixup = false;
    flash_attn_ext_f16_process_tile<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, bias_indexed, V_is_K_view, use_sparse, needs_fixup, is_fixup, T_K, T_V, fused>
        (Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dst_meta, scale, slope, logit_softcap,
         ne01, ne02, gqa_ratio, ne11, s01, s02, s11, stride_V, s31, head_bias, jt, zt_gqa, kb0_rot, kb0_rot + kb0_stop - kb0_start, kb0_max, K_raw, V_raw, stride_K_raw, stride_V_raw);
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              s01,  s02,  s03,
        ne10, ne11, ne12, ne13,
              s11,  s12,  s13,
              s21,  s22,  s23,
              ne31, ne32, ne33,
              s31,  s32,  s33, bias);
    NO_DEVICE_CODE;
#endif // defined(FLASH_ATTN_AVAILABLE) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE))
}

// Host-side predictor for the fused Volta path. Keep in sync with the gate in
// ggml_cuda_flash_attn_ext_mma_f16_case.
static inline bool ggml_cuda_fattn_mma_f16_fused(const int cc, const ggml_tensor * dst) {
    if (!volta_mma_available(cc)) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const int64_t hs = Q == nullptr ? 0 : Q->ne[0];
    const bool fused_head = (hs == 128 || hs == 256 || hs == 512) &&
        K != nullptr && V != nullptr && K->ne[0] == hs && V->ne[0] == hs;
    if (Q == nullptr || K == nullptr || V == nullptr || !fused_head ||
            ggml_get_op_params_i32(dst, 4) > 0 ||
            (K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_Q4_0) ||
            (V->type != GGML_TYPE_Q8_0 && V->type != GGML_TYPE_Q4_0) ||
            K->nb[1] % 8 != 0 || K->nb[2] % 8 != 0 || K->nb[3] % 8 != 0 ||
            V->nb[1] % 8 != 0 || V->nb[2] % 8 != 0 || V->nb[3] % 8 != 0 ||
            (reinterpret_cast<uintptr_t>(K->data) | reinterpret_cast<uintptr_t>(V->data)) % 8 != 0) {
        return false;
    }
    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    return logit_softcap == 0.0f;
}

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2);

template <int DKQ, int DV, int ncols1, int ncols2, ggml_type type_K, ggml_type type_V, bool bias_indexed>
void ggml_cuda_flash_attn_ext_mma_f16_case_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using T_K = decltype(ggml_cuda_fattn_kv_dtype<type_K>());
    using T_V = decltype(ggml_cuda_fattn_kv_dtype<type_V>());

    const ggml_tensor * KQV = dst;
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;

    constexpr int ncols = ncols1 * ncols2;
    GGML_ASSERT(!volta_mma_available(cc) || ncols >= 32);

    const int  nthreads       = ggml_cuda_fattn_mma_get_nthreads      (DKQ, DV, ncols, cc);
    int        nbatch_fa      = ggml_cuda_fattn_mma_get_nbatch_fa     (DKQ, DV, ncols, cc);
    const int  nbatch_K2      = ggml_cuda_fattn_mma_get_nbatch_K2     (DKQ, DV, ncols, cc);
    const int  nbatch_V2      = ggml_cuda_fattn_mma_get_nbatch_V2     (DKQ, DV, ncols, cc);
    const int  nbatch_combine = ggml_cuda_fattn_mma_get_nbatch_combine(DKQ, DV, ncols, cc);
    const bool Q_in_reg       = ggml_cuda_fattn_mma_get_Q_in_reg      (DKQ, DV, ncols, cc);

    float logit_softcap;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    bool use_sparse = false;
#if !defined(GGML_USE_MUSA)
    if (logit_softcap == 0.0f) {
        if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, ncols1, ncols2)) {
            use_sparse = ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, ncols1, ncols2);
        }
    }
#endif // !defined(GGML_USE_MUSA)

    const ggml_tensor * K = KQV->src[1];
    const ggml_tensor * V = KQV->src[2];

    int fused = 0;
    if constexpr (DKQ == DV && (DKQ == 128 || DKQ == 256 || DKQ == 512)) {
        const bool K_ok = K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_Q4_0;
        const bool V_ok = V->type == GGML_TYPE_Q8_0 || V->type == GGML_TYPE_Q4_0;
        if (volta_mma_available(cc) && !use_sparse && logit_softcap == 0.0f && K_ok && V_ok &&
                K->nb[1] % 8 == 0 && K->nb[2] % 8 == 0 && K->nb[3] % 8 == 0 &&
                V->nb[1] % 8 == 0 && V->nb[2] % 8 == 0 && V->nb[3] % 8 == 0 &&
                (reinterpret_cast<uintptr_t>(K->data) | reinterpret_cast<uintptr_t>(V->data)) % 8 == 0) {
            if (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) {
                fused = FATTN_MMA_FUSED_Q8_0;
            } else if (K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0) {
                fused = FATTN_MMA_FUSED_Q4_0;
            } else if (K->type == GGML_TYPE_Q8_0) {
                fused = FATTN_MMA_FUSED_Q8K_Q4V;
            } else {
                fused = FATTN_MMA_FUSED_Q4K_Q8V;
            }
        }
    }

    const int  nstages        = (fused && !GGML_CUDA_FA_FUSED_2STAGE) ? 0 : ggml_cuda_fattn_mma_get_nstages(DKQ, DV, ncols1, ncols2, cc, use_sparse);

    if (volta_mma_available(cc) && nstages > 1) {
        nbatch_fa = GGML_CUDA_FATTN_MMA_VOLTA_STAGE_NBATCH_FA;
    }

    const int cols_per_warp = std::min(ncols, get_cols_per_warp(cc));
    const int warp_size_host = ggml_cuda_info().devices[ctx.device].warp_size;
    const int nwarps         = nthreads / warp_size_host;

    constexpr bool V_is_K_view = DKQ == 576; // Guaranteed by the kernel selection logic in fattn.cu
    constexpr int  DKQp        = GGML_PAD(DKQ, 16);

    // KV tile strides must match flash_attn_ext_f16_iter / _process_tile.
    const bool swz = ggml_cuda_fattn_mma_get_swizzled(DKQ, DV, ncols, cc);
    const int stride_tile_K = swz ? nbatch_K2 : nbatch_K2 + 4;
    const int stride_tile_V = V_is_K_view ? stride_tile_K : (swz ? nbatch_V2 : nbatch_V2 + 4);
    const size_t nbytes_shared_KV_1stage = nbatch_fa            * std::max(stride_tile_K,  stride_tile_V) * sizeof(half2);
    const size_t nbytes_shared_KV_2stage = nbatch_fa            *         (stride_tile_K + stride_tile_V) * sizeof(half2);
    const size_t nbytes_shared_Q         = ncols                * (DKQp/2 + 4)                            * sizeof(half2);
    const size_t nbytes_shared_mask      = ncols1               * (nbatch_fa/2 + 4)                       * sizeof(half2) +
        (bias_indexed && nstages > 1 ? ncols1*(nbatch_fa + 4)*sizeof(int) : 0); // bias bins staged after the mask
    const size_t nbytes_shared_combine   = nwarps*cols_per_warp * (nbatch_combine + 4)                    * sizeof(half2);

    const size_t nbytes_shared_KV = nstages <= 1 ? nbytes_shared_KV_1stage : nbytes_shared_KV_2stage;

    size_t nbytes_shared_total = std::max(nbytes_shared_combine, Q_in_reg ?
        std::max(nbytes_shared_Q,  nbytes_shared_KV + nbytes_shared_mask) :
                 nbytes_shared_Q + nbytes_shared_KV + nbytes_shared_mask);

    if (fused != 0 && nstages > 1) {
        const int raw_block_bytes_K = ggml_cuda_fused_k_type(fused) == FATTN_MMA_FUSED_Q8_0 ? (int) sizeof(block_q8_0) : (int) sizeof(block_q4_0);
        const int raw_block_bytes_V = ggml_cuda_fused_v_type(fused) == FATTN_MMA_FUSED_Q8_0 ? (int) sizeof(block_q8_0) : (int) sizeof(block_q4_0);
        const int raw_row_K = (std::min(nbatch_K2, DKQ/2)/16)*raw_block_bytes_K;
        const int raw_row_V = (std::min(nbatch_V2, DV/2)/16)*raw_block_bytes_V;
        const size_t raw_bytes = (size_t) nbatch_fa * std::max(raw_row_K, raw_row_V) + 16; // 16 B alignment padding
        const size_t base = Q_in_reg ? std::max(nbytes_shared_Q, nbytes_shared_KV + nbytes_shared_mask) :
                                       nbytes_shared_Q + nbytes_shared_KV + nbytes_shared_mask;
        nbytes_shared_total = std::max(nbytes_shared_total, base + raw_bytes);
    }

#if defined(GGML_USE_HIP)
    using fattn_kernel_ptr_t = const void*;
#else
    using fattn_kernel_ptr_t = fattn_kernel_t;
#endif // defined(GGML_USE_HIP)
    fattn_kernel_t fattn_kernel;
    auto set_shared_limit = [&](bool & raised) {
        if (!raised) {
            CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<fattn_kernel_ptr_t>(fattn_kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared_total));
            raised = true;
        }
    };
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (DKQ == DV && (DKQ == 128 || DKQ == 256 || DKQ == 512)) {
        if (fused == FATTN_MMA_FUSED_Q8_0) {
            fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, false, bias_indexed, V_is_K_view, false, type_K, type_V, FATTN_MMA_FUSED_Q8_0>;
            static bool raised_q8[GGML_CUDA_MAX_DEVICES] = {false};
            set_shared_limit(raised_q8[id]);
        } else if (fused == FATTN_MMA_FUSED_Q4_0) {
            fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, false, bias_indexed, V_is_K_view, false, type_K, type_V, FATTN_MMA_FUSED_Q4_0>;
            static bool raised_q4[GGML_CUDA_MAX_DEVICES] = {false};
            set_shared_limit(raised_q4[id]);
        } else if (fused == FATTN_MMA_FUSED_Q8K_Q4V) {
            fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, false, bias_indexed, V_is_K_view, false, type_K, type_V, FATTN_MMA_FUSED_Q8K_Q4V>;
            static bool raised_q8k_q4v[GGML_CUDA_MAX_DEVICES] = {false};
            set_shared_limit(raised_q8k_q4v[id]);
        } else if (fused == FATTN_MMA_FUSED_Q4K_Q8V) {
            fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, false, bias_indexed, V_is_K_view, false, type_K, type_V, FATTN_MMA_FUSED_Q4K_Q8V>;
            static bool raised_q4k_q8v[GGML_CUDA_MAX_DEVICES] = {false};
            set_shared_limit(raised_q4k_q8v[id]);
        }
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (fused == 0) {
    if (logit_softcap == 0.0f) {
        constexpr bool use_logit_softcap = false;
#if !defined(GGML_USE_MUSA)
        if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, ncols1, ncols2)) {
            if (use_sparse) {
                constexpr bool use_sparse_kernel = true;
                fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, bias_indexed, V_is_K_view, use_sparse_kernel, type_K, type_V>;
                use_sparse = true;

                static bool shared_memory_limit_raised[GGML_CUDA_MAX_DEVICES] = {false};
                if (!shared_memory_limit_raised[id]) {
                    CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<fattn_kernel_ptr_t>(fattn_kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared_total));
                    shared_memory_limit_raised[id] = true;
                }
            } else {
                constexpr bool use_sparse_kernel = false;
                fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, bias_indexed, V_is_K_view, use_sparse_kernel, type_K, type_V>;

                static bool shared_memory_limit_raised[GGML_CUDA_MAX_DEVICES] = {false};
                if (!shared_memory_limit_raised[id]) {
                    CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<fattn_kernel_ptr_t>(fattn_kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared_total));
                    shared_memory_limit_raised[id] = true;
                }
            }
        } else
#endif // !defined(GGML_USE_MUSA)
        {
            constexpr bool use_sparse_kernel = false;
            fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, bias_indexed, V_is_K_view, use_sparse_kernel, type_K, type_V>;

            static bool shared_memory_limit_raised[GGML_CUDA_MAX_DEVICES] = {false};
            if (!shared_memory_limit_raised[id]) {
                CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<fattn_kernel_ptr_t>(fattn_kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared_total));
                shared_memory_limit_raised[id] = true;
            }
        }
    } else {
        constexpr bool use_logit_softcap = true;
        constexpr bool use_sparse_kernel = false;
        fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, bias_indexed, V_is_K_view, use_sparse_kernel, type_K, type_V>;

        static bool shared_memory_limit_raised[GGML_CUDA_MAX_DEVICES] = {false};
        if (!shared_memory_limit_raised[id]) {
            CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<fattn_kernel_ptr_t>(fattn_kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared_total));
            shared_memory_limit_raised[id] = true;
        }
    }
    }

    const bool async_kv_preload = nstages == 2 && !use_sparse;
    launch_fattn<DV, ncols1, ncols2, T_K, T_V>
        (ctx, dst, fattn_kernel, nwarps, nbytes_shared_total, nbatch_fa, fused == 0, fused == 0, true, use_sparse, warp_size_host, async_kv_preload);
}

template <int DKQ, int DV, int ncols1, int ncols2, ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16>
void ggml_cuda_flash_attn_ext_mma_f16_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // the indexed bias variants exist for the head sizes the tile and vec kernels support with a bias
    if constexpr (DKQ == 64 || DKQ == 128) {
        if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
            ggml_cuda_flash_attn_ext_mma_f16_case_impl<DKQ, DV, ncols1, ncols2, type_K, type_V, true>(ctx, dst);
            return;
        }
    }
    GGML_ASSERT(!ggml_flash_attn_ext_bias_is_indexed(dst));
    ggml_cuda_flash_attn_ext_mma_f16_case_impl<DKQ, DV, ncols1, ncols2, type_K, type_V, false>(ctx, dst);
}


#define DECL_FATTN_MMA_F16_CASE(DKQ, DV, ncols1, ncols2, type_K, type_V)                          \
    template void ggml_cuda_flash_attn_ext_mma_f16_case                                           \
    <DKQ, DV, ncols1, ncols2, type_K, type_V>(ggml_backend_cuda_context & ctx, ggml_tensor * dst) \

#define DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(DKQ, DV, ncols, type_K, type_V)   \
    extern DECL_FATTN_MMA_F16_CASE(DKQ, DV, (ncols)/ 1,  1, type_K, type_V); \
    extern DECL_FATTN_MMA_F16_CASE(DKQ, DV, (ncols)/ 2,  2, type_K, type_V); \
    extern DECL_FATTN_MMA_F16_CASE(DKQ, DV, (ncols)/ 4,  4, type_K, type_V); \
    extern DECL_FATTN_MMA_F16_CASE(DKQ, DV, (ncols)/ 8,  8, type_K, type_V); \
    extern DECL_FATTN_MMA_F16_CASE(DKQ, DV, (ncols)/16, 16, type_K, type_V); \

DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 64,  64,   8, GGML_TYPE_F16, GGML_TYPE_F16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(128, 128,   8, GGML_TYPE_F16, GGML_TYPE_F16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(256, 256,   8, GGML_TYPE_F16, GGML_TYPE_F16)

DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 64,  64,  16, GGML_TYPE_F16, GGML_TYPE_F16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(128, 128,  16, GGML_TYPE_F16, GGML_TYPE_F16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(256, 256,  16, GGML_TYPE_F16, GGML_TYPE_F16)

DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 64,  64,  32, GGML_TYPE_F16, GGML_TYPE_F16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(128, 128,  32, GGML_TYPE_F16, GGML_TYPE_F16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(256, 256,  32, GGML_TYPE_F16, GGML_TYPE_F16)

DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 64,  64,  64, GGML_TYPE_F16, GGML_TYPE_F16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(128, 128,  64, GGML_TYPE_F16, GGML_TYPE_F16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(256, 256,  64, GGML_TYPE_F16, GGML_TYPE_F16)

extern DECL_FATTN_MMA_F16_CASE( 40,  40,  8,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 40,  40, 16,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 40,  40, 32,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 40,  40, 64,  1, GGML_TYPE_F16, GGML_TYPE_F16);

extern DECL_FATTN_MMA_F16_CASE( 72,  72,  8,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 72,  72, 16,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 72,  72, 32,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 72,  72, 64,  1, GGML_TYPE_F16, GGML_TYPE_F16);

extern DECL_FATTN_MMA_F16_CASE( 80,  80,  8,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 80,  80, 16,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 80,  80, 32,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 80,  80, 64,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 80,  80,  2,  4, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 80,  80,  4,  4, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 80,  80,  8,  4, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 80,  80, 16,  4, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 80,  80,  1,  8, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 80,  80,  2,  8, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 80,  80,  4,  8, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 80,  80,  8,  8, GGML_TYPE_F16, GGML_TYPE_F16);

extern DECL_FATTN_MMA_F16_CASE( 96,  96,  8,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 96,  96, 16,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 96,  96, 32,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 96,  96, 64,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 96,  96,  4,  2, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 96,  96,  8,  2, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 96,  96, 16,  2, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE( 96,  96, 32,  2, GGML_TYPE_F16, GGML_TYPE_F16);

extern DECL_FATTN_MMA_F16_CASE(112, 112,  8,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(112, 112, 16,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(112, 112, 32,  1, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(112, 112, 64,  1, GGML_TYPE_F16, GGML_TYPE_F16);

extern DECL_FATTN_MMA_F16_CASE(512, 512,  4,  2, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  8,  2, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(512, 512, 16,  2, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(512, 512, 32,  2, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  2,  4, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  4,  4, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  8,  4, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(512, 512, 16,  4, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  1,  8, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  2,  8, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  4,  8, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  8,  8, GGML_TYPE_F16, GGML_TYPE_F16);

// The number of viable configurations for Deepseek is very limited:
extern DECL_FATTN_MMA_F16_CASE(576, 512, 1, 16, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(576, 512, 2, 16, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(576, 512, 4, 16, GGML_TYPE_F16, GGML_TYPE_F16);

// Mistral Small 4 (DKQ=320, DV=256), GQA=32-only build:
extern DECL_FATTN_MMA_F16_CASE(320, 256,  1, 32, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(320, 256,  2, 32, GGML_TYPE_F16, GGML_TYPE_F16);

// For GLM 4.7 Flash
extern DECL_FATTN_MMA_F16_CASE(576, 512,  4,  4, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(576, 512,  8,  4, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(576, 512, 16,  4, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(576, 512,  1, 32, GGML_TYPE_F16, GGML_TYPE_F16);
extern DECL_FATTN_MMA_F16_CASE(576, 512,  2, 32, GGML_TYPE_F16, GGML_TYPE_F16);
