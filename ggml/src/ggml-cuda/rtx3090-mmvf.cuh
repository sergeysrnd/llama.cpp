#pragma once

#include "rtx3090.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Adapted from josusanmartin/qwen4-rtx3090 (ac6b57c16, MIT).
// Copyright (c) 2023-2026 The ggml authors. See rtx3090/LICENSE.
template <int NCOLS>
static __global__ void __launch_bounds__(128, 8) k_mmvf_f32_row4w(
        const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols4, const int nrows, const int stride_row4, const int stride_col_y4, const int stride_col_dst) {
    const int row = blockIdx.x;
    if (row >= nrows) {
        return;
    }
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float4 * x4 = (const float4 *) x + (size_t) row * stride_row4;
    const float4 * y4 = (const float4 *) y;

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        acc[c] = 0.0f;
    }

#pragma unroll 1
    for (int k = tid; k < ncols4; k += 128) {
        const float4 xv = __ldg(x4 + k);
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            const float4 yv = __ldg(y4 + (size_t) c * stride_col_y4 + k);
            acc[c] = fmaf(xv.x, yv.x, acc[c]);
            acc[c] = fmaf(xv.y, yv.y, acc[c]);
            acc[c] = fmaf(xv.z, yv.z, acc[c]);
            acc[c] = fmaf(xv.w, yv.w, acc[c]);
        }
    }

    __shared__ float smem[4][NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        float v = acc[c];
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) {
            smem[warp][c] = v;
        }
    }
    __syncthreads();
    if (tid < NCOLS) {
        dst[(int64_t) tid * stride_col_dst + row] = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
    }
}

template <int NCOLS>
static __global__ void __launch_bounds__(128, 8) k_mmvf_bf16_row4w(
        const nv_bfloat16 * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols8, const int nrows, const int stride_row8, const int stride_col_y4, const int stride_col_dst) {
    const int row = blockIdx.x;
    if (row >= nrows) {
        return;
    }
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4 *  x8 = (const uint4 *) x + (size_t) row * stride_row8;
    const float4 * y4 = (const float4 *) y;

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        acc[c] = 0.0f;
    }

#pragma unroll 1
    for (int k = tid; k < ncols8; k += 128) {
        const uint4 xv = __ldg(x8 + k);
        const float f0 = __uint_as_float(xv.x << 16);
        const float f1 = __uint_as_float(xv.x & 0xFFFF0000u);
        const float f2 = __uint_as_float(xv.y << 16);
        const float f3 = __uint_as_float(xv.y & 0xFFFF0000u);
        const float f4 = __uint_as_float(xv.z << 16);
        const float f5 = __uint_as_float(xv.z & 0xFFFF0000u);
        const float f6 = __uint_as_float(xv.w << 16);
        const float f7 = __uint_as_float(xv.w & 0xFFFF0000u);
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            const float4 y0 = __ldg(y4 + (size_t) c * stride_col_y4 + 2*k);
            const float4 y1 = __ldg(y4 + (size_t) c * stride_col_y4 + 2*k + 1);
            acc[c] = fmaf(f0, y0.x, acc[c]);
            acc[c] = fmaf(f1, y0.y, acc[c]);
            acc[c] = fmaf(f2, y0.z, acc[c]);
            acc[c] = fmaf(f3, y0.w, acc[c]);
            acc[c] = fmaf(f4, y1.x, acc[c]);
            acc[c] = fmaf(f5, y1.y, acc[c]);
            acc[c] = fmaf(f6, y1.z, acc[c]);
            acc[c] = fmaf(f7, y1.w, acc[c]);
        }
    }

    __shared__ float smem[4][NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        float v = acc[c];
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) {
            smem[warp][c] = v;
        }
    }
    __syncthreads();
    if (tid < NCOLS) {
        dst[(int64_t) tid * stride_col_dst + row] = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
    }
}

template<int N>
static void rtx3090_launch_mmvf(const ggml_tensor * x, const float * y, float * out, cudaStream_t stream) {
    const int rows = (int) x->ne[1];
    const int k    = (int) x->ne[0];
    if (x->type == GGML_TYPE_F32) {
        rtx3090_trace<2>("mmvf-f32");
        k_mmvf_f32_row4w<N><<<rows, 128, 0, stream>>>(
            (const float *) x->data, y, out, k/4, rows, k/4, k/4, rows);
    } else {
        rtx3090_trace<3>("mmvf-bf16");
        k_mmvf_bf16_row4w<N><<<rows, 128, 0, stream>>>(
            (const nv_bfloat16 *) x->data, y, out, k/8, rows, k/8, k/4, rows);
    }
}

static bool rtx3090_mmvf(const ggml_tensor * x, const ggml_tensor * y, ggml_tensor * dst, cudaStream_t stream) {
    if ((x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16) ||
            y->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_matrix(x) || !ggml_is_matrix(y) || !ggml_is_matrix(dst) ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(y) || !ggml_is_contiguous(dst) ||
            ((uintptr_t(x->data) | uintptr_t(y->data)) & 15) ||
            x->ne[0] < 1024 || x->ne[0] > 65536 || x->ne[0] % 128 ||
            (x->ne[1] != 1 && x->ne[1] < 32) || x->ne[1] > 512) {
        return false;
    }
    const float * in = (const float *) y->data;
    float * out = (float *) dst->data;
    switch (y->ne[1]) {
        case 1: rtx3090_launch_mmvf<1>(x, in, out, stream); break;
        case 2: rtx3090_launch_mmvf<2>(x, in, out, stream); break;
        case 3: rtx3090_launch_mmvf<3>(x, in, out, stream); break;
        case 4: rtx3090_launch_mmvf<4>(x, in, out, stream); break;
        case 5: rtx3090_launch_mmvf<5>(x, in, out, stream); break;
        case 6: rtx3090_launch_mmvf<6>(x, in, out, stream); break;
        case 7: rtx3090_launch_mmvf<7>(x, in, out, stream); break;
        case 8: rtx3090_launch_mmvf<8>(x, in, out, stream); break;
        default: return false;
    }
    return true;
}
#endif
