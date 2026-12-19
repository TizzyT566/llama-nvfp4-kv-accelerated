#include "fattn-common.cuh"
#include "fattn.cuh"
#include "vecdotq.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080 && defined(FLASH_ATTN_AVAILABLE)
#define GGML_CUDA_FATTN_NVFP4_MMA
#endif

bool ggml_cuda_flash_attn_ext_nvfp4_supported(int device, const ggml_tensor * dst) {
#ifdef GGML_CUDA_FATTN_NVFP4_MMA
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];
    const int cc = ggml_cuda_info().devices[device].cc;
    if (cc < GGML_CUDA_CC_BLACKWELL || cc >= GGML_CUDA_CC_RUBIN || ggml_cuda_highest_compiled_arch(cc) != cc ||
        k->type != GGML_TYPE_NVFP4 || v->type != GGML_TYPE_NVFP4 ||
        q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t d = q->ne[0];
    const int64_t nq = q->ne[1];
    const int64_t hq = q->ne[2];
    const int64_t nk = rows ? rows->ne[0] : k->ne[1];
    const int64_t hk = k->ne[2];
    const int64_t ns = q->ne[3];
    if ((d != 64 && d != 128 && d != 256) || k->ne[0] != d || v->ne[0] != d ||
        nq <= 0 || nq > 65535 || hq <= 0 || hq > 65535 || nq*hq > INT_MAX/d || hk <= 0 || hk > hq ||
        hq % (8*hk) != 0 || v->ne[2] != hk || nk <= 0 || nk > INT_MAX || nk % 16 != 0 ||
        k->ne[1] <= 0 || k->ne[1] > INT_MAX || v->ne[1] != k->ne[1] || ns <= 0 ||
        ns > 65535/(hq/8) || ns > (INT_MAX/d)/(nq*hq) ||
        k->ne[3] != (rows ? 1 : ns) || v->ne[3] != k->ne[3]) {
        return false;
    }
    // Narrow heads still benefit from the vector path for short dense decode.
    if (!rows && nq == 1 && d < 256 && nk < 8192) {
        return false;
    }
    if (q->nb[0] != sizeof(float) || k->nb[0] != sizeof(block_nvfp4) || v->nb[0] != sizeof(block_nvfp4) ||
        ((q->view_offs | k->view_offs | v->view_offs | dst->view_offs |
          q->nb[1] | q->nb[2] | q->nb[3] | k->nb[1] | k->nb[2] | k->nb[3] | v->nb[1] | v->nb[2] | v->nb[3]) % 4) ||
        !ggml_is_contiguous(dst)) {
        return false;
    }
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] < nk || mask->ne[1] < nq ||
                 mask->ne[2] != 1 || mask->ne[3] <= 0 || ns % mask->ne[3] != 0 || mask->nb[0] != sizeof(half) ||
                 (mask->view_offs | mask->nb[1] | mask->nb[3]) % sizeof(half))) {
        return false;
    }
    if (rows && (!mask || rows->type != GGML_TYPE_I32 || rows->ne[1] != ns || rows->ne[2] != 1 || rows->ne[3] != 1 ||
                 rows->view_offs % sizeof(int32_t) || !ggml_is_contiguous(rows))) {
        return false;
    }
    return !dst->src[4] && !ggml_flash_attn_ext_has_bias(dst) &&
           ggml_get_op_params_f32(dst, 1) == 0.0f && ggml_get_op_params_f32(dst, 2) == 0.0f;
#else
    GGML_UNUSED_VARS(device, dst);
    return false;
#endif
}

#ifdef GGML_CUDA_FATTN_NVFP4_MMA
namespace {

// Represent each query as the sum of four block-scaled FP4 fragments. A single FP4 rounding of Q changes attention scores.
constexpr int query_passes = 4;

template<int D>
struct packed_query {
    block_nvfp4 blocks[query_passes][D/QK_NVFP4];
    float scale;
};

#ifdef BLACKWELL_MMA_AVAILABLE
// In the standalone kernel each warp packs 64 channels. In short decode
// one warp owns the entire head and interleaves independent scale groups.
template<int D, bool in_block>
static __device__ __forceinline__ void pack_nvfp4_query(const float * q, packed_query<D> & out) {
    constexpr int blocks = in_block ? D/QK_NVFP4 : 1;
    const int first = in_block ? 0 : threadIdx.x/32;
    const int tid = threadIdx.x % 32;
    const int sub = tid/8;
    const int lane = tid%8;
    float peak = 0.0f;
    float lo[blocks], hi[blocks];
#pragma unroll
    for (int b = 0; b < blocks; ++b) {
        const int i = (first + b)*QK_NVFP4 + sub*QK_NVFP4_SUB + lane;
        lo[b] = q[i];
        hi[b] = q[i+8];
        peak = fmaxf(peak, fmaxf(fabsf(lo[b]), fabsf(hi[b])));
    }
    if constexpr (in_block) {
        peak = warp_reduce_max(peak);
    } else {
        __shared__ float warp_peaks[D/QK_NVFP4];
        peak = block_reduce<block_reduce_method::MAX, D/2>(peak, warp_peaks);
    }
    // Normalize the peak into [16,32) with an exact power of two. Clamp the
    // exponent so both the scale and its reciprocal remain normal floats.
    const int exponent = max(1, int(__float_as_uint(peak) >> 23) - 4);
    const float norm = __uint_as_float((254-exponent) << 23);
    if (first == 0 && tid == 0) {
        out.scale = __uint_as_float(exponent << 23);
    }
#pragma unroll
    for (int b = 0; b < blocks; ++b) {
        lo[b] *= norm;
        hi[b] *= norm;
    }
#pragma unroll
    for (int pass = 0; pass < query_passes; ++pass) {
#pragma unroll
        for (int b = 0; b < blocks; ++b) {
            const float amax = warp_reduce_max<8>(fmaxf(fabsf(lo[b]), fabsf(hi[b])));
            const uint8_t scale = ggml_cuda_fp32_to_ue4m3(amax*(1.0f/6.0f));
            const float d = 2.0f*ggml_cuda_ue4m3_to_fp32(scale);
            const float inv_scale = d > 0.0f ? __frcp_rn(d) : 0.0f;
            const uint8_t codes = __nv_fp4x2_e2m1(make_float2(lo[b]*inv_scale, hi[b]*inv_scale)).__x;
            block_nvfp4 & block = out.blocks[pass][first+b];
            if (lane == 0) {
                block.d[sub] = scale;
            }
            block.qs[sub*8 + lane] = codes;
            const float2 decoded = __half22float2(__nv_cvt_fp4x2_to_halfraw2(codes, __NV_E2M1));
            lo[b] = 16.0f*(lo[b] - d*decoded.x);
            hi[b] = 16.0f*(hi[b] - d*decoded.y);
        }
    }
}
#endif

template<int D>
static __global__ void pack_nvfp4_queries(
        const char * queries, size_t stride_token, size_t stride_head, size_t stride_seq, packed_query<D> * packed) {
#ifdef BLACKWELL_MMA_AVAILABLE
    ggml_cuda_pdl_sync();
    const float * q = (const float *) (queries + blockIdx.z*stride_seq + blockIdx.x*stride_token + blockIdx.y*stride_head);
    pack_nvfp4_query<D, false>(q, packed[(size_t(blockIdx.z)*gridDim.x + blockIdx.x)*gridDim.y + blockIdx.y]);
#else
    GGML_UNUSED_VARS(queries, stride_token, stride_head, stride_seq, packed);
    NO_DEVICE_CODE;
#endif
}

struct nvfp4_kv_layout {
    size_t stride_k_token, stride_k_head, stride_k_seq;
    size_t stride_v_token, stride_v_head, stride_v_seq;
    size_t stride_mask_token, stride_mask_seq;
    int n_mask_seq, n_kv, n_cells, groups, groups_per_head;
};

#ifdef BLACKWELL_MMA_AVAILABLE
static __device__ __forceinline__ int nvfp4_kv_row(const int32_t * rows, int i, int n_cells) {
    if (!rows) {
        return i;
    }
    const int physical = rows[i];
    return (unsigned) physical < (unsigned) n_cells ? physical : 0;
}
#endif

// A warp computes 16 key positions by eight query heads that share K and V.
template<int D, bool pack_in_block>
static __global__ void flash_attn_nvfp4_mma(
        const void * query_data, size_t stride_head, size_t stride_seq, const char * keys, const char * values, const char * mask, const int32_t * rows,
        nvfp4_kv_layout layout, float scale, float * output, float2 * stats) {
#ifdef BLACKWELL_MMA_AVAILABLE
    using namespace ggml_cuda_mma;
    ggml_cuda_pdl_sync();
    const int lane = threadIdx.x % 32;
    const int group = lane/4;
    const int thread = lane%4;
    const int token = blockIdx.x;
    constexpr int warps = pack_in_block ? 8 : 1;
    const int part = blockIdx.y*warps + threadIdx.x/32;
    const int splits = gridDim.y*warps;
    const int seq = blockIdx.z/layout.groups;
    const int q_group = blockIdx.z%layout.groups;
    const int kv_head = q_group/layout.groups_per_head;
    const int row = ((seq*gridDim.x + token)*layout.groups + q_group)*8;
    const packed_query<D> * queries;
    if constexpr (pack_in_block) {
        // Short decode reuses Q across eight warps without an extra launch.
        __shared__ packed_query<D> cache[8];
        const int warp = threadIdx.x/32;
        const char * src = (const char *) query_data + seq*stride_seq + (8*q_group + warp)*stride_head;
        pack_nvfp4_query<D, true>((const float *) src, cache[warp]);
        __syncthreads();
        queries = cache;
    } else {
        queries = (const packed_query<D> *) query_data + row;
    }
    const packed_query<D> & q = queries[group];
    const half * m = mask ? (const half *) (mask + (seq%layout.n_mask_seq)*layout.stride_mask_seq + token*layout.stride_mask_token) : nullptr;
    keys   += seq*layout.stride_k_seq + kv_head*layout.stride_k_head;
    values += seq*layout.stride_v_seq + kv_head*layout.stride_v_head;
    if (rows) {
        rows += size_t(seq)*layout.n_kv;
    }

    tile<16, 8, float> accum[D/16] = {};
    float max_score[2] = {-FLT_MAX, -FLT_MAX};
    float denom[2] = {};
    for (int64_t i = part*16; i < layout.n_kv; i += splits*16) {
        const float mask0 = m ? __half2float(m[i + group]) : 0.0f;
        const float mask1 = m ? __half2float(m[i + group + 8]) : 0.0f;
        if (__all_sync(0xffffffff, mask0 == -INFINITY && mask1 == -INFINITY)) {
            continue;
        }
        const auto * k0 = (const block_nvfp4 *) (keys + nvfp4_kv_row(rows, i + group, layout.n_cells)*layout.stride_k_token);
        const auto * k1 = (const block_nvfp4 *) (keys + nvfp4_kv_row(rows, i + group + 8, layout.n_cells)*layout.stride_k_token);
        tile<16, 8, float> dots[query_passes] = {};
#pragma unroll
        for (int b = 0; b < D/QK_NVFP4; ++b) {
            tile<16, 8, int> a;
            a.x[0] = get_int_b4(k0[b].qs, thread);
            a.x[1] = get_int_b4(k1[b].qs, thread);
            a.x[2] = get_int_b4(k0[b].qs, thread+4);
            a.x[3] = get_int_b4(k1[b].qs, thread+4);
            const uint32_t scale_k = get_int_b4((thread & 1 ? k1 : k0)[b].d, 0);
#pragma unroll
            for (int pass = 0; pass < query_passes; ++pass) {
                const block_nvfp4 & qb = q.blocks[pass][b];
                tile<8, 8, int> frag_q;
                frag_q.x[0] = get_int_b4(qb.qs, thread);
                frag_q.x[1] = get_int_b4(qb.qs, thread+4);
                mma_block_scaled_fp4<GGML_TYPE_NVFP4>(dots[pass], a, frag_q, scale_k, get_int_b4(qb.d, 0));
            }
        }

        float score[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float dot = dots[query_passes-1].x[j];
#pragma unroll
            for (int pass = query_passes-2; pass >= 0; --pass) {
                dot = fmaf(dot, 1.0f/16.0f, dots[pass].x[j]);
            }
            score[j] = fmaf(dot, queries[2*thread + j%2].scale*scale, j < 2 ? mask0 : mask1);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float hi = fmaxf(max_score[j], fmaxf(score[j], score[j+2]));
#pragma unroll
            for (int offset = 4; offset < 32; offset *= 2) {
                hi = fmaxf(hi, __shfl_xor_sync(0xffffffff, hi, offset));
            }
            const float rescale = expf(max_score[j]-hi);
            max_score[j] = hi;
            // A common power of two cancels in normalization and keeps small
            // probabilities representable when casting the MMA input to half.
            constexpr float prob_scale = 32768.0f;
            score[j]   = prob_scale*expf(score[j]-hi);
            score[j+2] = prob_scale*expf(score[j+2]-hi);
            denom[j] = denom[j]*rescale + score[j] + score[j+2];
#pragma unroll
            for (int b = 0; b < D/16; ++b) {
                accum[b].x[j] *= rescale;
                accum[b].x[j+2] *= rescale;
            }
        }

        // V is scaled along channels, not the token axis of the product. Unpack
        // each pair directly into registers and transpose two adjacent tokens
        // into a K=16 half MMA fragment. Scaled E2M1 values fit exactly in half.
        tile<8, 8, half2> prob;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const half2 p = __floats2half2_rn(score[2*r], score[2*r+1]);
            const int src = 8*thread + group/2;
            const half2 p0 = __shfl_sync(0xffffffff, p, src);
            const half2 p1 = __shfl_sync(0xffffffff, p, src+4);
            prob.x[r] = (group & 1) ? __highs2half2(p0, p1) : __lows2half2(p0, p1);
        }
#pragma unroll
        for (int b = 0; b < D/QK_NVFP4; ++b) {
            tile<16, 8, half2> val[4];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                half2 pair[2][4];
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int vr = nvfp4_kv_row(rows, i + 8*r + 2*thread + s, layout.n_cells);
                    const auto & vb = ((const block_nvfp4 *) (values + vr*layout.stride_v_token))[b];
                    const uint32_t codes = get_int_b4(vb.qs, group);
                    const half2 d = __float2half2_rn(2.0f*ggml_cuda_ue4m3_to_fp32(vb.d[group/2]));
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const half2 v = __nv_cvt_fp4x2_to_halfraw2(uint8_t(codes >> (8*j)), __NV_E2M1);
                        pair[s][j] = __hmul2(v, d);
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    val[j].x[2*r]   = __lows2half2(pair[0][j], pair[1][j]);
                    val[j].x[2*r+1] = __highs2half2(pair[0][j], pair[1][j]);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                mma(accum[4*b+j], val[j], prob);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int offset = 4; offset < 32; offset *= 2) {
            denom[j] += __shfl_xor_sync(0xffffffff, denom[j], offset);
        }
        if (stats && group == 0) {
            stats[(row + 2*thread + j)*splits + part] = make_float2(max_score[j], denom[j]);
        }
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float * dst = output + (size_t(row + 2*thread + s%2)*splits + part)*D;
        const int channel = (group/2)*16 + (group%2)*4 + (s/2)*8;
#pragma unroll
        for (int j = 0; j < D/16; ++j) {
            dst[(j/4)*QK_NVFP4 + channel + j%4] = stats ? accum[j].x[s] : fattn_normalize(accum[j].x[s], denom[s%2]);
        }
    }
#else
    GGML_UNUSED_VARS(query_data, stride_head, stride_seq, keys, values, mask, rows, layout, scale, output, stats);
    NO_DEVICE_CODE;
#endif
}

// At long context, split the reduction across channel tiles as well as heads.
// One block combines 32 channels. Its eight warps read disjoint sets of splits.
template<int D>
static __global__ void combine_nvfp4_splits(
        const float * parts, const float2 * stats, float * dst, int splits) {
    constexpr int nthreads = 256;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const size_t row = blockIdx.x / (D/32);
    const int channel = 32*(blockIdx.x % (D/32)) + lane;
    __shared__ float maxima[nthreads/32], sums[nthreads/32];
    __shared__ float weights[nthreads];
    __shared__ float partials[nthreads];
    ggml_cuda_pdl_sync();
    const float2 meta = tid < splits ? stats[row*splits + tid] : make_float2(-FLT_MAX, 0.0f);
    const float hi = block_reduce<block_reduce_method::MAX, nthreads>(meta.x, maxima);
    const float weight = expf(meta.x - hi);
    weights[tid] = weight;
    const float denom = block_reduce<block_reduce_method::SUM, nthreads>(weight*meta.y, sums);
    float sum = 0.0f;
    for (int part = warp; part < splits; part += nthreads/32) {
        sum += weights[part]*parts[(row*splits + part)*D + channel];
    }
    partials[tid] = sum;
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int w = 1; w < nthreads/32; ++w) {
            sum += partials[32*w + lane];
        }
        dst[row*D + channel] = fattn_normalize(sum, denom);
    }
}

template<int D>
static void launch_nvfp4_mma(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];
    const int nq = q->ne[1];
    const int nh = q->ne[2];
    const int ns = q->ne[3];
    const int nk = kv_rows ? kv_rows->ne[0] : k->ne[1];
    const int groups = nh/8;
    const int sm_count = ggml_cuda_info().devices[ctx.device].nsm;
    const int splits = std::min({nk/16, 256, std::max(1, 8*sm_count/(ns*nq*groups))});
    const size_t rows = size_t(ns)*nq*nh;
    const bool pack_in_block = nq == 1 && splits % 8 == 0 && nk <= 4096;
    ggml_cuda_pool_alloc<float> parts(ctx.pool());
    ggml_cuda_pool_alloc<float2> stats(ctx.pool());
    if (splits > 1) {
        parts.alloc(rows*splits*D);
        stats.alloc(rows*splits);
    }

    cudaStream_t stream = ctx.stream();
    const nvfp4_kv_layout layout = {
        k->nb[1], k->nb[2], kv_rows ? 0 : k->nb[3], v->nb[1], v->nb[2], kv_rows ? 0 : v->nb[3],
        mask ? mask->nb[1] : 0, mask ? mask->nb[3] : 0, mask ? int(mask->ne[3]) : 1, nk, int(k->ne[1]), groups, groups/int(k->ne[2])
    };
    ggml_cuda_pool_alloc<packed_query<D>> packed(ctx.pool());
    if (!pack_in_block) {
        packed.alloc(rows);
        pack_nvfp4_queries<D><<<dim3(nq, nh, ns), D/2, 0, stream>>>((const char *) q->data, q->nb[1], q->nb[2], q->nb[3], packed.ptr);
        CUDA_CHECK(cudaGetLastError());
    }
    const int warps = pack_in_block ? 8 : 1;
    const auto kernel = pack_in_block ? flash_attn_nvfp4_mma<D, true> : flash_attn_nvfp4_mma<D, false>;
    kernel<<<dim3(nq, splits/warps, groups*ns), warps*32, 0, stream>>>(
        pack_in_block ? q->data : packed.ptr, q->nb[2], q->nb[3],
        (const char *) k->data, (const char *) v->data, mask ? (const char *) mask->data : nullptr,
        kv_rows ? (const int32_t *) kv_rows->data : nullptr, layout,
        ggml_get_op_params_f32(dst, 0), splits > 1 ? parts.ptr : (float *) dst->data, stats.ptr);
    CUDA_CHECK(cudaGetLastError());
    if (splits >= 32) {
        combine_nvfp4_splits<D><<<rows*(D/32), 256, 0, stream>>>(parts.ptr, stats.ptr, (float *) dst->data, splits);
        CUDA_CHECK(cudaGetLastError());
    } else if (splits > 1) {
        const ggml_cuda_kernel_launch_params params(dim3(nq, nh, ns), dim3(D), splits*sizeof(float2), stream);
        launch_fattn_combine_results<D>(params, parts.ptr, stats.ptr, (float *) dst->data, splits);
        CUDA_CHECK(cudaGetLastError());
    }
}
} // namespace
#endif // GGML_CUDA_FATTN_NVFP4_MMA

void ggml_cuda_flash_attn_ext_nvfp4(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#ifdef GGML_CUDA_FATTN_NVFP4_MMA
    switch (dst->ne[0]) {
        case 64:  launch_nvfp4_mma< 64>(ctx, dst); return;
        case 128: launch_nvfp4_mma<128>(ctx, dst); return;
        case 256: launch_nvfp4_mma<256>(ctx, dst); return;
    }
#endif
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("unsupported NVFP4 attention shape");
}
