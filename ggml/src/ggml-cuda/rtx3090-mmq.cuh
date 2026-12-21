#pragma once

#include "rtx3090.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Adapted from josusanmartin/qwen4-rtx3090 (ac6b57c16, MIT).
// Copyright (c) 2023-2026 The ggml authors. See rtx3090/LICENSE.
// Included from mmq-few.cu after its fragment helpers. The donor's 16x8 tile,
// four-warp split-K and IQ4_XS PTX consume native blocks here. Never rewrite
// shared model buffers or cache pointers to weights between graphs.
#if defined(CP_ASYNC_AVAILABLE)
static __device__ __forceinline__ void rtx3090_mma_s8(int (&c)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}

static __device__ __forceinline__ void rtx3090_iq4(const char * const (&x)[2], const mmq_few_y_frag & y, float * sum) {
    const int t = threadIdx.x % 4;
    const auto * a = (const block_iq4_xs *) x[0];
    const auto * b = (const block_iq4_xs *) x[1];
    const uint32_t sl0 = get_int_b4(a->scales_l, 0);
    const uint32_t sl1 = get_int_b4(b->scales_l, 0);
    float acc[4] = {};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        // Native IQ4_XS stores the second half-block in the high nibbles.
        const int2 u = get_int_from_table_16(get_int_b4(a->qs + 16*s, t), kvalues_iq4nl);
        const int2 v = get_int_from_table_16(get_int_b4(b->qs + 16*s, t), kvalues_iq4nl);
        const int l0 = int(((sl0 >> (4*s)) & 15u) | (((a->scales_h >> (2*s)) & 3u) << 4)) - 32;
        const int l1 = int(((sl1 >> (4*s)) & 15u) | (((b->scales_h >> (2*s)) & 3u) << 4)) - 32;
        const int2 q = mmq_few_get_b(y, s);
        const float2 d = mmq_few_get_d<MMQ_Q8_1_DS_LAYOUT_D4>(y, s);
        int cc[4];
        rtx3090_mma_s8(cc, u.x, v.x, u.y, v.y, q.x, q.y);
        acc[0] += d.x * float(cc[0] * l0);
        acc[1] += d.y * float(cc[1] * l0);
        acc[2] += d.x * float(cc[2] * l1);
        acc[3] += d.y * float(cc[3] * l1);
    }
    sum[0] += __half2float(a->d) * acc[0];
    sum[1] += __half2float(a->d) * acc[1];
    sum[2] += __half2float(b->d) * acc[2];
    sum[3] += __half2float(b->d) * acc[3];
}
#endif

template<ggml_type type, bool has_ids>
static __global__ void __launch_bounds__(128, 2) rtx3090_stream(
        const char * __restrict__ x, const int4 * __restrict__ y, float * __restrict__ dst,
        const int * __restrict__ pairs, const int units, const int rows, const int cols) {
#if defined(CP_ASYNC_AVAILABLE)
    static_assert(MMQ_FEW_NCOLS == 8 && MMQ_FEW_NROWS == 16 && WARP_SIZE == 32, "unexpected MMA layout");
    constexpr size_t bytes = mmq_few_unit_size_of<type>();
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row0 = 16*blockIdx.x;
    const int * pair = nullptr;
    int n = cols;
    if constexpr (has_ids) {
        pair = pairs + blockIdx.y*MMQ_FEW_PAIR_INTS;
        n = pair[1];
        if (!n) {
            return; // uniform for the entire block, including all four warps
        }
        x += (size_t) pair[0]*rows*units*bytes;
        y += (size_t) blockIdx.y*units*MMQ_FEW_Q8_1_INT4;
    }

    float sum[1][1][4] = {};
    for (int i = warp; i < units; i += 4) {
        const char * a = x + ((size_t) (row0 + lane/4)*units + i)*bytes;
        const char * xr[2] = {a, a + 8*units*bytes};
        mmq_few_y_frag yf[1];
        mmq_few_load_y(yf[0], y + (size_t) i*MMQ_FEW_Q8_1_INT4);
        if constexpr (type == GGML_TYPE_IQ4_XS) {
            rtx3090_iq4(xr, yf[0], sum[0][0]);
        } else {
            mmq_few_vec_dot<type, 1>(xr, yf, sum[0]);
        }
    }
    __shared__ float partial[3][4][32];
    if (warp > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            partial[warp - 1][j][lane] = sum[0][0][j];
        }
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }
#pragma unroll
    for (int w = 0; w < 3; ++w) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sum[0][0][j] += partial[w][j][lane];
        }
    }
    mmq_few_write_back<type, 1, 1, has_ids, false, GGML_TYPE_F32>(
        sum, dst, row0, rows, n, cols, rows, rows*cols, pair, nullptr, 1.0f);
#else
    GGML_UNUSED_VARS(x, y, dst, pairs, units, rows, cols);
    NO_DEVICE_CODE;
#endif
}

template<ggml_type type, bool has_ids>
static void rtx3090_run_stream(const ggml_tensor * x, const int4 * y, ggml_tensor * dst,
                               const int * pairs, int npairs, cudaStream_t stream) {
    const dim3 grid((unsigned) (x->ne[1]/16), has_ids ? npairs : 1);
    rtx3090_trace<10 + 2*int(type) + int(has_ids)>(has_ids ? "mmq-id" : "mmq");
    rtx3090_stream<type, has_ids><<<grid, dim3(32, 4), 0, stream>>>(
        (const char *) x->data, y, (float *) dst->data, pairs,
        (int) (x->ne[0]/QK_K), (int) x->ne[1], (int) dst->ne[1]);
}

template<bool has_ids>
static bool rtx3090_mmq(const ggml_tensor * x, const ggml_tensor * y, ggml_tensor * dst,
                        const int4 * yq, const int * pairs, int npairs, cudaStream_t stream) {
    // Restrict the direct loader to complete tiles, aligned row starts and one
    // quantized column group. All other shapes keep the existing cp.async path.
    if (dst->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
            !ggml_is_contiguous(dst) || (uintptr_t(x->data) & 15) || x->ne[3] != 1 ||
            x->ne[0] < 1024 || x->ne[0] > 65536 || x->ne[0] % QK_K ||
            x->ne[1] < 16 || x->ne[1] > (1 << 20) || x->ne[1] % 16 ||
            dst->ne[1] < 1 || dst->ne[1] > 1024 || dst->ne[3] != 1) {
        return false;
    }
    if constexpr (has_ids) {
        if (!pairs || npairs < 1 || npairs > 65535 || y->ne[3] != 1) {
            return false;
        }
    } else if (!ggml_is_matrix(x) || !ggml_is_matrix(y) || !ggml_is_matrix(dst) || y->ne[1] > MMQ_FEW_NCOLS) {
        return false;
    }
    switch (x->type) {
        case GGML_TYPE_IQ4_XS: rtx3090_run_stream<GGML_TYPE_IQ4_XS, has_ids>(x, yq, dst, pairs, npairs, stream); break;
        case GGML_TYPE_Q4_K: rtx3090_run_stream<GGML_TYPE_Q4_K, has_ids>(x, yq, dst, pairs, npairs, stream); break;
        case GGML_TYPE_Q5_K: rtx3090_run_stream<GGML_TYPE_Q5_K, has_ids>(x, yq, dst, pairs, npairs, stream); break;
        case GGML_TYPE_Q6_K: rtx3090_run_stream<GGML_TYPE_Q6_K, has_ids>(x, yq, dst, pairs, npairs, stream); break;
        case GGML_TYPE_Q8_0: rtx3090_run_stream<GGML_TYPE_Q8_0, has_ids>(x, yq, dst, pairs, npairs, stream); break;
        default: return false;
    }
    return true;
}
#endif
