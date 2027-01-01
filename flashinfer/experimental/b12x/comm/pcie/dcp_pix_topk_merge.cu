/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * DCP2 PIX Fused Deterministic Top-512 Merge & Q-Exchange (PCIe Posted-Write Push,
 * CUDA Graph replay-safe, deadlock-free).
 *
 * Compiled automatically on demand (or at image build) via:
 *   nvcc --cubin -arch=sm_89 -O3 dcp_pix_topk_merge.cu -o dcp_pix_topk_merge.cubin
 *
 * Why PCIe Push (Posted Writes to peer BAR1) instead of Pull (Non-Posted Reads):
 *   On PCIe Gen4 switches (PIX-paired GPUs), remote posted writes run at ~25+ GB/s
 *   while remote non-posted reads stall at ~2.5-4.6 GB/s. Pushing into
 *   peer_stage[slot] and signalling peer_ctrl[CTRL_PEER_READY] makes Kernel 2 poll
 *   and read 100% from local VRAM with zero remote PCIe reads.
 *
 * Guarantees:
 *   1. Deterministic (score desc, global_idx asc) tie-breaking via packed uint64_t key.
 *   2. Handles unsorted dsa_indexer outputs via in-smem 512-element Bitonic Sort.
 *   3. Handles shard_len == 0 or < 512 cleanly (lidx < 0 -> sentinel 0ULL -> -1).
 *   4. Zero deadlock for any rows and any SM count via 2-kernel split with monotonic
 *      device-side signals and a 2-slot ring.
 *   5. Works for any page_size (e.g. 128 for ratio=1, 64 for ratio=2) and dcp_size=2.
 */

#include <stdint.h>

#define K_TOP 512

__device__ __forceinline__ uint32_t ld_cg_u32(const uint32_t* addr) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ void st_cg_u32(uint32_t* addr, uint32_t v) {
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(addr), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* addr) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* addr, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(v) : "memory");
}

__device__ __forceinline__ uint64_t pack_score_gidx(float score, int32_t gidx) {
    uint32_t bits = __float_as_uint(score);
    /* Map IEEE-754 float to strictly order-preserving uint32_t (skipping 0 so 0ULL is sentinel). */
    uint32_t ord = (bits & 0x80000000U) ? (~bits) : (bits ^ 0x80000000U);
    if (ord == 0U) ord = 1U;
    return ((uint64_t)ord << 32) | (uint64_t)(0xFFFFFFFFU - (uint32_t)gidx);
}

/*
 * Ctrl layout per rank (in peer-mapped IPC memory, zero-initialized at channel creation):
 *   TopK Merge uses local_ctrl[0..4]; Q-Exchange uses local_ctrl[16..20] (offset 64B).
 *   ctrl[0] = step_counter   (uint32_t, written by local Kernel 1)
 *   ctrl[1] = peer_ready_sig (uint32_t, pushed by PEER Kernel 1 when peer finished pushing to our local_stage[slot])
 *   ctrl[2] = peer_done_sig  (uint32_t, pushed by PEER Kernel 2 when peer finished reading peer_stage[slot])
 *   ctrl[3] = pack_cta_cnt   (uint32_t, local atomic CTA completion counter for Kernel 1)
 *   ctrl[4] = merge_cta_cnt  (uint32_t, local atomic CTA completion counter for Kernel 2)
 */
#define CTRL_STEP       0
#define CTRL_PEER_READY 1
#define CTRL_PEER_DONE  2
#define CTRL_PACK_CNT   3
#define CTRL_MERGE_CNT  4

extern "C" __global__ void dcp2_pix_topk_pack_and_signal(
    const int32_t*  __restrict__ local_indices, /* [rows, 512] */
    const float*    __restrict__ local_scores,  /* [rows, 512] */
    const int32_t*  __restrict__ shard_lengths, /* [rows] valid local count (nullable -> ignore) */
    uint64_t*       __restrict__ local_own,     /* [max_rows, 512] (local VRAM, stream-serialized) */
    uint64_t*       __restrict__ peer_stage0,   /* [max_rows, 512] (peer BAR1 -> posted write!) */
    uint64_t*       __restrict__ peer_stage1,   /* [max_rows, 512] (peer BAR1 -> posted write!) */
    uint32_t*       __restrict__ local_ctrl,    /* [8] (local VRAM) */
    uint32_t*       __restrict__ peer_ctrl,     /* [8] (peer BAR1 -> posted write!) */
    int32_t rows,
    int32_t page_size,
    int32_t dcp_rank
) {
    uint32_t step = ld_cg_u32(&local_ctrl[CTRL_STEP]) + 1U;
    uint32_t slot = step & 1U;
    uint64_t* peer_stage = (slot == 0U) ? peer_stage0 : peer_stage1;

    /* Wait locally (zero PCIe reads) until peer finished reading peer_stage[slot] from (step - 2). */
    if (step >= 3U && threadIdx.x == 0) {
        uint32_t need_done = step - 2U;
        while ((int32_t)(ld_acquire_sys_u32(&local_ctrl[CTRL_PEER_DONE]) - need_done) < 0) {
            __nanosleep(64U);
        }
    }
    __syncthreads();

    int32_t r = (int32_t)blockIdx.x;
    if (r < rows) {
        __shared__ uint64_t smem[K_TOP]; /* 4 KiB */
        int32_t slen = (shard_lengths != nullptr) ? shard_lengths[r] : 0x7FFFFFFF;
        int64_t base = (int64_t)r * K_TOP;
        int tid = (int)threadIdx.x;
        for (int32_t k = tid; k < K_TOP; k += (int32_t)blockDim.x) {
            int32_t lidx = local_indices[base + k];
            uint64_t key = 0ULL;
            if (lidx >= 0 && lidx < slen) {
                float sc = local_scores[base + k];
                if (!isnan(sc)) {
                    int32_t b   = lidx / page_size;
                    int32_t off = lidx - b * page_size;
                    int32_t gidx = ((b << 1) | dcp_rank) * page_size + off;
                    key = pack_score_gidx(sc, gidx);
                }
            }
            smem[k] = key;
        }
        __syncthreads();
        int ok = 1;
        for (int32_t k = tid; k < K_TOP - 1; k += (int32_t)blockDim.x) {
            if (smem[k] < smem[k + 1]) ok = 0;
        }
        if (!__syncthreads_and(ok)) {
            for (int size = 2; size <= K_TOP; size <<= 1) {
                for (int stride = size >> 1; stride > 0; stride >>= 1) {
                    int pos = 2 * tid - (tid & (stride - 1));
                    int partner = pos ^ stride;
                    bool desc = ((pos & size) == 0);
                    uint64_t a = smem[pos];
                    uint64_t b = smem[partner];
                    if ((a < b) == desc) {
                        smem[pos] = b;
                        smem[partner] = a;
                    }
                    __syncthreads();
                }
            }
        }
        /* Vectorized 128-bit store to local_own (VRAM) and posted write to peer_stage[slot] (PIX BAR1). */
        ulonglong2 v = ((const ulonglong2*)smem)[tid];
        ((ulonglong2*)(local_own + base))[tid] = v;
        ((ulonglong2*)(peer_stage + base))[tid] = v;
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        uint32_t finished = atomicAdd(&local_ctrl[CTRL_PACK_CNT], 1U) + 1U;
        if (finished == (uint32_t)gridDim.x) {
            st_cg_u32(&local_ctrl[CTRL_PACK_CNT], 0U);
            st_cg_u32(&local_ctrl[CTRL_STEP], step);
            __threadfence_system();
            st_release_sys_u32(&peer_ctrl[CTRL_PEER_READY], step);
        }
    }
}

extern "C" __global__ void dcp2_pix_topk_wait_and_merge(
    const uint64_t* __restrict__ local_own,     /* [max_rows, 512] (local VRAM) */
    const uint64_t* __restrict__ local_stage0,  /* [max_rows, 512] (local VRAM, pushed by peer) */
    const uint64_t* __restrict__ local_stage1,  /* [max_rows, 512] (local VRAM, pushed by peer) */
    uint32_t*       __restrict__ local_ctrl,    /* [8] (local VRAM) */
    uint32_t*       __restrict__ peer_ctrl,     /* [8] (peer BAR1 -> posted write!) */
    int32_t*        __restrict__ out_indices,   /* [rows, 512] */
    int32_t rows
) {
    uint32_t step = ld_cg_u32(&local_ctrl[CTRL_STEP]);
    uint32_t slot = step & 1U;

    /* Wait locally (zero PCIe reads) until peer pushed all rows into our local_stage[slot]. */
    if (threadIdx.x == 0) {
        while ((int32_t)(ld_acquire_sys_u32(&local_ctrl[CTRL_PEER_READY]) - step) < 0) {
            __nanosleep(64U);
        }
    }
    __syncthreads();

    __shared__ uint64_t smem[2 * K_TOP]; /* 1024 x 8B = 8 KiB */
    int32_t r = (int32_t)blockIdx.x;
    if (r < rows) {
        const uint64_t* psrc = (slot == 0U) ? local_stage0 : local_stage1;
        int64_t base = (int64_t)r * K_TOP;

        /* 100% local VRAM vectorized 128-bit load (zero PCIe reads). */
        const ulonglong2* l2 = (const ulonglong2*)(local_own + base);
        const ulonglong2* p2 = (const ulonglong2*)(psrc + base);
        ulonglong2* s0 = (ulonglong2*)smem;
        ulonglong2* s1 = (ulonglong2*)(smem + K_TOP);
        int tid = (int)threadIdx.x;
        if (tid < 256) {
            s0[tid] = l2[tid];
            s1[tid] = p2[tid];
        }
        __syncthreads();

        int32_t* out_row = out_indices + base;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int idx = tid + pass * 256;
            int s = idx >> 9;
            int i = idx & 511;
            uint64_t x = smem[idx];
            const uint64_t* other = smem + ((1 - s) << 9);
            int lo = 0, hi = K_TOP;
            if (x != 0ULL) {
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (other[mid] > x) lo = mid + 1;
                    else hi = mid;
                }
            } else {
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (other[mid] > 0ULL || (s == 1 && other[mid] == 0ULL)) lo = mid + 1;
                    else hi = mid;
                }
            }
            int rank = i + lo;
            if (rank < K_TOP) {
                out_row[rank] = (x == 0ULL) ? -1 : (int32_t)(0xFFFFFFFFU - (uint32_t)x);
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        uint32_t finished = atomicAdd(&local_ctrl[CTRL_MERGE_CNT], 1U) + 1U;
        if (finished == (uint32_t)gridDim.x) {
            st_cg_u32(&local_ctrl[CTRL_MERGE_CNT], 0U);
            __threadfence_system();
            st_release_sys_u32(&peer_ctrl[CTRL_PEER_DONE], step);
        }
    }
}

/*
 * DCP2 PIX Pair Query/Weight Exchange (PCIe Posted-Write Push).
 * Uses separate cacheline q_ctrl = local_ctrl + 16 (byte offset 64).
 */
extern "C" __global__ void dcp2_pix_q_pack_and_signal(
    const uint4*    __restrict__ iq_sh,         /* [rows, iq_row_u4] */
    const uint4*    __restrict__ iw_sh,         /* [rows, iw_row_u4] */
    uint4*          __restrict__ peer_q_stage0, /* [max_q_rows, row_u4] (peer BAR1 -> posted write!) */
    uint4*          __restrict__ peer_q_stage1, /* [max_q_rows, row_u4] (peer BAR1 -> posted write!) */
    uint4*          __restrict__ out_iq,        /* [2 * rows, iq_row_u4] */
    uint4*          __restrict__ out_iw,        /* [2 * rows, iw_row_u4] */
    uint32_t*       __restrict__ local_q_ctrl,  /* local_ctrl + 16 (local VRAM) */
    uint32_t*       __restrict__ peer_q_ctrl,   /* peer_ctrl + 16 (peer BAR1 -> posted write!) */
    int32_t rows,
    int32_t iq_row_u4,
    int32_t iw_row_u4,
    int32_t dcp_rank
) {
    uint32_t step = ld_cg_u32(&local_q_ctrl[CTRL_STEP]) + 1U;
    uint32_t slot = step & 1U;
    uint4* pstage = (slot == 0U) ? peer_q_stage0 : peer_q_stage1;

    if (step >= 3U && threadIdx.x == 0) {
        uint32_t need_done = step - 2U;
        while ((int32_t)(ld_acquire_sys_u32(&local_q_ctrl[CTRL_PEER_DONE]) - need_done) < 0) {
            __nanosleep(64U);
        }
    }
    __syncthreads();

    int32_t r = (int32_t)blockIdx.x;
    if (r < rows) {
        int64_t row_u4 = (int64_t)iq_row_u4 + (int64_t)iw_row_u4;
        uint4* dst_pstage = pstage + (int64_t)r * row_u4;
        const uint4* src_iq = iq_sh + (int64_t)r * iq_row_u4;
        const uint4* src_iw = iw_sh + (int64_t)r * iw_row_u4;
        int64_t own_r = (int64_t)dcp_rank * rows + r;
        uint4* dst_iq = out_iq + own_r * iq_row_u4;
        uint4* dst_iw = out_iw + own_r * iw_row_u4;
        int tid = (int)threadIdx.x;
        for (int32_t i = tid; i < iq_row_u4; i += (int32_t)blockDim.x) {
            uint4 v = src_iq[i];
            dst_iq[i] = v;
            dst_pstage[i] = v;
        }
        uint4* dst_pstage_iw = dst_pstage + iq_row_u4;
        for (int32_t i = tid; i < iw_row_u4; i += (int32_t)blockDim.x) {
            uint4 v = src_iw[i];
            dst_iw[i] = v;
            dst_pstage_iw[i] = v;
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        uint32_t finished = atomicAdd(&local_q_ctrl[CTRL_PACK_CNT], 1U) + 1U;
        if (finished == (uint32_t)gridDim.x) {
            st_cg_u32(&local_q_ctrl[CTRL_PACK_CNT], 0U);
            st_cg_u32(&local_q_ctrl[CTRL_STEP], step);
            __threadfence_system();
            st_release_sys_u32(&peer_q_ctrl[CTRL_PEER_READY], step);
        }
    }
}

extern "C" __global__ void dcp2_pix_q_wait_and_gather(
    const uint4*    __restrict__ local_q_stage0, /* [max_q_rows, row_u4] (local VRAM, pushed by peer) */
    const uint4*    __restrict__ local_q_stage1, /* [max_q_rows, row_u4] (local VRAM, pushed by peer) */
    uint32_t*       __restrict__ local_q_ctrl,   /* local_ctrl + 16 (local VRAM) */
    uint32_t*       __restrict__ peer_q_ctrl,    /* peer_ctrl + 16 (peer BAR1 -> posted write!) */
    uint4*          __restrict__ out_iq,         /* [2 * rows, iq_row_u4] */
    uint4*          __restrict__ out_iw,         /* [2 * rows, iw_row_u4] */
    int32_t rows,
    int32_t iq_row_u4,
    int32_t iw_row_u4,
    int32_t dcp_rank
) {
    uint32_t step = ld_cg_u32(&local_q_ctrl[CTRL_STEP]);
    uint32_t slot = step & 1U;

    if (threadIdx.x == 0) {
        while ((int32_t)(ld_acquire_sys_u32(&local_q_ctrl[CTRL_PEER_READY]) - step) < 0) {
            __nanosleep(64U);
        }
    }
    __syncthreads();

    int32_t r = (int32_t)blockIdx.x;
    if (r < rows) {
        const uint4* lstage = (slot == 0U) ? local_q_stage0 : local_q_stage1;
        int64_t row_u4 = (int64_t)iq_row_u4 + (int64_t)iw_row_u4;
        const uint4* src_stage = lstage + (int64_t)r * row_u4;
        int64_t peer_r = (int64_t)(1 - dcp_rank) * rows + r;
        uint4* dst_iq = out_iq + peer_r * iq_row_u4;
        uint4* dst_iw = out_iw + peer_r * iw_row_u4;
        int tid = (int)threadIdx.x;
        for (int32_t i = tid; i < iq_row_u4; i += (int32_t)blockDim.x) {
            dst_iq[i] = src_stage[i];
        }
        const uint4* src_stage_iw = src_stage + iq_row_u4;
        for (int32_t i = tid; i < iw_row_u4; i += (int32_t)blockDim.x) {
            dst_iw[i] = src_stage_iw[i];
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        uint32_t finished = atomicAdd(&local_q_ctrl[CTRL_MERGE_CNT], 1U) + 1U;
        if (finished == (uint32_t)gridDim.x) {
            st_cg_u32(&local_q_ctrl[CTRL_MERGE_CNT], 0U);
            __threadfence_system();
            st_release_sys_u32(&peer_q_ctrl[CTRL_PEER_DONE], step);
        }
    }
}
