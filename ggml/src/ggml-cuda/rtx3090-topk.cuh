#pragma once

// Adapted from josusanmartin/qwen4-rtx3090 (ac6b57c16, MIT).
// Copyright (c) 2023-2026 The ggml authors. See rtx3090/LICENSE.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Single-kernel 11-bit exact radix top-k with early exit when the threshold bucket needs no splitting.
// One 512-thread CTA per row; 8 KB shared histogram; replaces 10 kernel launches with 1.
static __global__ void __launch_bounds__(512, 2) top_k_radix_fused_11bit(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int ncols,
        const int k) {
    constexpr int BLOCK_SIZE = 512;
    constexpr int MAX_BINS   = 2048;
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float * row_src = src + (size_t) row * ncols;
    int *         row_dst = dst + (size_t) row * k;

    __shared__ int      hist[MAX_BINS];
    __shared__ int      warp_sums[16];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int      s_rank;
    __shared__ int      s_done;
    __shared__ int      s_gt_cnt;

    if (tid == 0) {
        s_prefix = 0u;
        s_mask   = 0u;
        s_rank   = k;
        s_done   = 0;
        s_gt_cnt = 0;
    }
    __syncthreads();

    const int      shifts[3]    = { 21, 10, 0 };
    const uint32_t bin_masks[3] = { 0x7FFu, 0x7FFu, 0x3FFu };
    const int      nbins_arr[3] = { 2048, 2048, 1024 };

    for (int pass = 0; pass < 3; ++pass) {
        const int      shift    = shifts[pass];
        const uint32_t bin_mask = bin_masks[pass];
        const int      nbins    = nbins_arr[pass];
        const uint32_t prefix   = s_prefix;
        const uint32_t pmask    = s_mask;
        const int      rank     = s_rank;

        for (int i = tid; i < nbins; i += BLOCK_SIZE) {
            hist[i] = 0;
        }
        __syncthreads();

        for (int col = tid; col < ncols; col += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if (pass == 0 || (key & pmask) == prefix) {
                atomicAdd(&hist[(key >> shift) & bin_mask], 1);
            }
        }
        __syncthreads();

        // Parallel reverse suffix scan: thread tid owns 4 reversed bins [4*tid .. 4*tid+3]
        int c[4];
        int my_sum = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = 4 * tid + u;
            const int v = (r < nbins) ? hist[nbins - 1 - r] : 0;
            c[u] = v;
            my_sum += v;
        }
        int w_incl = my_sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) { w_incl += up; }
        }
        if (lane == 31) {
            warp_sums[warp] = w_incl;
        }
        __syncthreads();
        if (tid < 16) {
            int wt = warp_sums[tid];
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int up = __shfl_up_sync(0xFFFFu, wt, off);
                if (tid >= off) { wt += up; }
            }
            warp_sums[tid] = wt - warp_sums[tid];
        }
        __syncthreads();

        int prev = warp_sums[warp] + (w_incl - my_sum);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int next = prev + c[u];
            if (prev < rank && rank <= next) {
                const int bin = nbins - 1 - (4 * tid + u);
                const int new_rank = rank - prev;
                s_prefix = prefix | ((uint32_t) bin << shift);
                s_mask   = pmask  | (bin_mask << shift);
                s_rank   = new_rank;
                s_done   = (new_rank == c[u]) ? 1 : 0;
            }
            prev = next;
        }
        __syncthreads();
        if (s_done) {
            break;
        }
    }

    const uint32_t thr_prefix = s_prefix;
    const uint32_t thr_mask   = s_mask;
    const int      rem_rank   = s_rank;
    const int      done       = s_done;

    if (done) {
        // Exact full-bucket match: every element with (key & thr_mask) >= thr_prefix belongs in top-K (total == k).
        for (int col = tid; col < ncols; col += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if ((key & thr_mask) >= thr_prefix) {
                const int pos = atomicAdd(&s_gt_cnt, 1);
                row_dst[pos] = col;
            }
        }
        return;
    }

    // Full 32-bit exact tie-splitting: deterministic lowest-column-wins order for == thr_prefix.
    const int chunk_cols = (ncols + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int c_begin    = tid * chunk_cols;
    const int c_end      = min(c_begin + chunk_cols, ncols);
    int nties = 0;
    for (int col = c_begin; col < c_end; ++col) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > thr_prefix) {
            const int pos = atomicAdd(&s_gt_cnt, 1);
            row_dst[pos] = col;
        } else if (key == thr_prefix) {
            ++nties;
        }
    }

    int t_incl = nties;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, t_incl, off);
        if (lane >= off) { t_incl += up; }
    }
    if (lane == 31) {
        warp_sums[warp] = t_incl;
    }
    __syncthreads();
    if (tid < 16) {
        int wt = warp_sums[tid];
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFu, wt, off);
            if (tid >= off) { wt += up; }
        }
        warp_sums[tid] = wt - warp_sums[tid];
    }
    __syncthreads();

    int tie_pos = warp_sums[warp] + (t_incl - nties);
    if (tie_pos < rem_rank && nties > 0) {
        for (int col = c_begin; col < c_end && tie_pos < rem_rank; ++col) {
            if (top_k_float_to_ordered(row_src[col]) == thr_prefix) {
                row_dst[k - rem_rank + tie_pos] = col;
                ++tie_pos;
            }
        }
    }
}

// Stage 1 of 2-kernel exact Top-K for large ncols (> 65536) and small k (<= 64), e.g. 248K vocab sampler.
// Grid: (nblk, nrows). Each block selects the exact top-k elements of its contiguous slice in strictly
// ascending column order (preserving deterministic lowest-column-wins tie-breaking across stage 2).
static __global__ void __launch_bounds__(512, 2) top_k_smallk_block(
        const float * __restrict__ src,
        float * __restrict__ cand_vals,
        int   * __restrict__ cand_idxs,
        const int ncols,
        const int k,
        const int nblk) {
    constexpr int BLOCK_SIZE = 512;
    constexpr int MAX_BINS   = 2048;
    const int blk  = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int slice_len = (ncols + nblk - 1) / nblk;
    const int b_begin   = blk * slice_len;
    const int b_end     = min(b_begin + slice_len, ncols);
    const int n_slice   = max(0, b_end - b_begin);

    const float * row_src = src + (size_t) row * ncols;
    const size_t  out_off = ((size_t) row * nblk + blk) * k;
    float *       out_val = cand_vals + out_off;
    int *         out_idx = cand_idxs + out_off;

    if (n_slice <= k) {
        for (int i = tid; i < k; i += BLOCK_SIZE) {
            if (i < n_slice) {
                out_val[i] = row_src[b_begin + i];
                out_idx[i] = b_begin + i;
            } else {
                out_val[i] = -INFINITY;
                out_idx[i] = -1;
            }
        }
        return;
    }

    __shared__ int      hist[MAX_BINS];
    __shared__ int      warp_sums[16];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int      s_rank;
    __shared__ int      s_done;

    if (tid == 0) {
        s_prefix = 0u;
        s_mask   = 0u;
        s_rank   = k;
        s_done   = 0;
    }
    __syncthreads();

    const int      shifts[3]    = { 21, 10, 0 };
    const uint32_t bin_masks[3] = { 0x7FFu, 0x7FFu, 0x3FFu };
    const int      nbins_arr[3] = { 2048, 2048, 1024 };

    for (int pass = 0; pass < 3; ++pass) {
        const int      shift    = shifts[pass];
        const uint32_t bin_mask = bin_masks[pass];
        const int      nbins    = nbins_arr[pass];
        const uint32_t prefix   = s_prefix;
        const uint32_t pmask    = s_mask;
        const int      rank     = s_rank;

        for (int i = tid; i < nbins; i += BLOCK_SIZE) {
            hist[i] = 0;
        }
        __syncthreads();

        for (int col = b_begin + tid; col < b_end; col += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if (pass == 0 || (key & pmask) == prefix) {
                atomicAdd(&hist[(key >> shift) & bin_mask], 1);
            }
        }
        __syncthreads();

        int c[4];
        int my_sum = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = 4 * tid + u;
            const int v = (r < nbins) ? hist[nbins - 1 - r] : 0;
            c[u] = v;
            my_sum += v;
        }
        int w_incl = my_sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) { w_incl += up; }
        }
        if (lane == 31) {
            warp_sums[warp] = w_incl;
        }
        __syncthreads();
        if (tid < 16) {
            int wt = warp_sums[tid];
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int up = __shfl_up_sync(0xFFFFu, wt, off);
                if (tid >= off) { wt += up; }
            }
            warp_sums[tid] = wt - warp_sums[tid];
        }
        __syncthreads();

        int prev = warp_sums[warp] + (w_incl - my_sum);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int next = prev + c[u];
            if (prev < rank && rank <= next) {
                const int bin = nbins - 1 - (4 * tid + u);
                const int new_rank = rank - prev;
                s_prefix = prefix | ((uint32_t) bin << shift);
                s_mask   = pmask  | (bin_mask << shift);
                s_rank   = new_rank;
                s_done   = (new_rank == c[u]) ? 1 : 0;
            }
            prev = next;
        }
        __syncthreads();
        if (s_done) {
            break;
        }
    }

    const uint32_t thr_prefix = s_prefix;
    const uint32_t thr_mask   = s_mask;
    const int      rem_rank   = s_rank;
    const int      done       = s_done;

    // Emit the exact k winners of [b_begin, b_end) in strictly ascending column order
    const int chunk_cols = (n_slice + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int c_begin    = b_begin + tid * chunk_cols;
    const int c_end      = min(c_begin + chunk_cols, b_end);

    auto block_excl_scan = [&](int val) -> int {
        int incl = val;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, incl, off);
            if (lane >= off) { incl += up; }
        }
        if (lane == 31) {
            warp_sums[warp] = incl;
        }
        __syncthreads();
        if (tid < 16) {
            int wt = warp_sums[tid];
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int up = __shfl_up_sync(0xFFFFu, wt, off);
                if (tid >= off) { wt += up; }
            }
            warp_sums[tid] = wt - warp_sums[tid];
        }
        __syncthreads();
        const int res = warp_sums[warp] + (incl - val);
        __syncthreads();
        return res;
    };

    if (done) {
        int my_cnt = 0;
        for (int col = c_begin; col < c_end; ++col) {
            if ((top_k_float_to_ordered(row_src[col]) & thr_mask) >= thr_prefix) {
                ++my_cnt;
            }
        }
        int pos = block_excl_scan(my_cnt);
        if (my_cnt > 0) {
            for (int col = c_begin; col < c_end; ++col) {
                const float fv = row_src[col];
                if ((top_k_float_to_ordered(fv) & thr_mask) >= thr_prefix) {
                    out_val[pos] = fv;
                    out_idx[pos] = col;
                    ++pos;
                }
            }
        }
        return;
    }

    int gt_cnt = 0;
    int eq_cnt = 0;
    for (int col = c_begin; col < c_end; ++col) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > thr_prefix) {
            ++gt_cnt;
        } else if (key == thr_prefix) {
            ++eq_cnt;
        }
    }
    const int eq_off  = block_excl_scan(eq_cnt);
    const int eq_take = max(0, min(eq_cnt, rem_rank - eq_off));
    int pos = block_excl_scan(gt_cnt + eq_take);
    if (gt_cnt + eq_take > 0) {
        int eq_rem = eq_take;
        for (int col = c_begin; col < c_end; ++col) {
            const float    fv  = row_src[col];
            const uint32_t key = top_k_float_to_ordered(fv);
            if (key > thr_prefix) {
                out_val[pos] = fv;
                out_idx[pos] = col;
                ++pos;
            } else if (key == thr_prefix && eq_rem > 0) {
                out_val[pos] = fv;
                out_idx[pos] = col;
                ++pos;
                --eq_rem;
            }
        }
    }
}

// Stage 2 of 2-kernel exact Top-K: merge n_cand = nblk * k candidates (ordered by ascending orig_idx) into dst[k].
static __global__ void __launch_bounds__(512, 2) top_k_smallk_merge(
        const float * __restrict__ cand_vals,
        const int   * __restrict__ cand_idxs,
        int * __restrict__ dst,
        const int n_cand,
        const int k) {
    constexpr int BLOCK_SIZE = 512;
    constexpr int MAX_BINS   = 2048;
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float * row_val = cand_vals + (size_t) row * n_cand;
    const int *   row_idx = cand_idxs + (size_t) row * n_cand;
    int *         row_dst = dst       + (size_t) row * k;

    __shared__ int      hist[MAX_BINS];
    __shared__ int      warp_sums[16];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int      s_rank;
    __shared__ int      s_done;
    __shared__ int      s_gt_cnt;

    if (tid == 0) {
        s_prefix = 0u;
        s_mask   = 0u;
        s_rank   = k;
        s_done   = 0;
        s_gt_cnt = 0;
    }
    __syncthreads();

    const int      shifts[3]    = { 21, 10, 0 };
    const uint32_t bin_masks[3] = { 0x7FFu, 0x7FFu, 0x3FFu };
    const int      nbins_arr[3] = { 2048, 2048, 1024 };

    for (int pass = 0; pass < 3; ++pass) {
        const int      shift    = shifts[pass];
        const uint32_t bin_mask = bin_masks[pass];
        const int      nbins    = nbins_arr[pass];
        const uint32_t prefix   = s_prefix;
        const uint32_t pmask    = s_mask;
        const int      rank     = s_rank;

        for (int i = tid; i < nbins; i += BLOCK_SIZE) {
            hist[i] = 0;
        }
        __syncthreads();

        for (int c_i = tid; c_i < n_cand; c_i += BLOCK_SIZE) {
            if (row_idx[c_i] < 0) {
                continue;
            }
            const uint32_t key = top_k_float_to_ordered(row_val[c_i]);
            if (pass == 0 || (key & pmask) == prefix) {
                atomicAdd(&hist[(key >> shift) & bin_mask], 1);
            }
        }
        __syncthreads();

        int c[4];
        int my_sum = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = 4 * tid + u;
            const int v = (r < nbins) ? hist[nbins - 1 - r] : 0;
            c[u] = v;
            my_sum += v;
        }
        int w_incl = my_sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) { w_incl += up; }
        }
        if (lane == 31) {
            warp_sums[warp] = w_incl;
        }
        __syncthreads();
        if (tid < 16) {
            int wt = warp_sums[tid];
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int up = __shfl_up_sync(0xFFFFu, wt, off);
                if (tid >= off) { wt += up; }
            }
            warp_sums[tid] = wt - warp_sums[tid];
        }
        __syncthreads();

        int prev = warp_sums[warp] + (w_incl - my_sum);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int next = prev + c[u];
            if (prev < rank && rank <= next) {
                const int bin = nbins - 1 - (4 * tid + u);
                const int new_rank = rank - prev;
                s_prefix = prefix | ((uint32_t) bin << shift);
                s_mask   = pmask  | (bin_mask << shift);
                s_rank   = new_rank;
                s_done   = (new_rank == c[u]) ? 1 : 0;
            }
            prev = next;
        }
        __syncthreads();
        if (s_done) {
            break;
        }
    }

    const uint32_t thr_prefix = s_prefix;
    const uint32_t thr_mask   = s_mask;
    const int      rem_rank   = s_rank;
    const int      done       = s_done;

    if (done) {
        for (int c_i = tid; c_i < n_cand; c_i += BLOCK_SIZE) {
            const int orig = row_idx[c_i];
            if (orig >= 0 && (top_k_float_to_ordered(row_val[c_i]) & thr_mask) >= thr_prefix) {
                const int pos = atomicAdd(&s_gt_cnt, 1);
                row_dst[pos] = orig;
            }
        }
        return;
    }

    const int chunk_c = (n_cand + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int c_begin = tid * chunk_c;
    const int c_end   = min(c_begin + chunk_c, n_cand);
    int nties = 0;
    for (int c_i = c_begin; c_i < c_end; ++c_i) {
        const int orig = row_idx[c_i];
        if (orig < 0) {
            continue;
        }
        const uint32_t key = top_k_float_to_ordered(row_val[c_i]);
        if (key > thr_prefix) {
            const int pos = atomicAdd(&s_gt_cnt, 1);
            row_dst[pos] = orig;
        } else if (key == thr_prefix) {
            ++nties;
        }
    }

    int t_incl = nties;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, t_incl, off);
        if (lane >= off) { t_incl += up; }
    }
    if (lane == 31) {
        warp_sums[warp] = t_incl;
    }
    __syncthreads();
    if (tid < 16) {
        int wt = warp_sums[tid];
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFu, wt, off);
            if (tid >= off) { wt += up; }
        }
        warp_sums[tid] = wt - warp_sums[tid];
    }
    __syncthreads();

    int tie_pos = warp_sums[warp] + (t_incl - nties);
    if (tie_pos < rem_rank && nties > 0) {
        for (int c_i = c_begin; c_i < c_end && tie_pos < rem_rank; ++c_i) {
            const int orig = row_idx[c_i];
            if (orig >= 0 && top_k_float_to_ordered(row_val[c_i]) == thr_prefix) {
                row_dst[k - rem_rank + tie_pos] = orig;
                ++tie_pos;
            }
        }
    }
}

// The largest two-stage temporary is 2 * 2048 * 64 * 64 * sizeof(int) = 64 MiB.
static bool rtx3090_topk(ggml_cuda_pool & pool, const float * src, int * dst,
                         int64_t ncols, int64_t nrows, int64_t k, cudaStream_t stream) {
    if (ncols <= 1024 || ncols > (1 << 24) || nrows < 1 || nrows > 65535 || k < 1 || k > ncols) {
        return false;
    }
    if (ncols <= 65536) {
        rtx3090_trace<0>("topk-radix");
        top_k_radix_fused_11bit<<<(unsigned) nrows, 512, 0, stream>>>(src, dst, (int) ncols, (int) k);
        return true;
    }
    if (k > 64 || nrows > 2048) {
        return false;
    }
    rtx3090_trace<1>("topk-merge");
    constexpr int nblk = 64;
    const int n_cand = nblk * (int) k;
    ggml_cuda_pool_alloc<float> vals(pool, (size_t) nrows * n_cand);
    ggml_cuda_pool_alloc<int>   idxs(pool, (size_t) nrows * n_cand);
    top_k_smallk_block<<<dim3(nblk, (unsigned) nrows), 512, 0, stream>>>(
        src, vals.get(), idxs.get(), (int) ncols, (int) k, nblk);
    top_k_smallk_merge<<<(unsigned) nrows, 512, 0, stream>>>(vals.get(), idxs.get(), dst, n_cand, (int) k);
    return true;
}
#endif
