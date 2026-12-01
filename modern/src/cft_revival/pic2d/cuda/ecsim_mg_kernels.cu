// Native CUDA C++ kernels for WarpECsimMG (coarsest/small-level 1-block shared-memory
// symmetric 4-color Gauss-Seidel + fast division-free Galerkin coarse-operator assembly).
//
// Compiled on demand via NVRTC (or nvcc fallback) and launched on Warp's active CUDA
// stream so every launch captures natively inside wp.ScopedCapture CUDA graphs.

extern "C" {

// 1-block shared-memory symmetric 4-color Gauss-Seidel solver for coarsest levels (count <= 512).
// Runs half_sweeps forward (colors 0,1,2,3) + backward (colors 3,2,1,0) sweeps entirely
// from registers + shared memory (zero global reads inside the sweep loop).
__global__ void ecsim_mg_coarsest_sgs4_smem_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ b,
    const int* __restrict__ active,
    int ni,
    int nj,
    const float* __restrict__ inv_diag,
    const float* __restrict__ a_e,
    const float* __restrict__ a_n,
    const float* __restrict__ a_ne,
    const float* __restrict__ a_nw,
    int half_sweeps
) {
    __shared__ float sx[512];
    const int count = ni * nj;
    const int n = threadIdx.x;

    int act = 0;
    int color = -1;
    float bn = 0.0f;
    float id = 0.0f;
    float w_e = 0.0f, w_w = 0.0f, w_n = 0.0f, w_s = 0.0f;
    float w_ne = 0.0f, w_nw = 0.0f, w_se = 0.0f, w_sw = 0.0f;
    int idx_e = 0, idx_w = 0, idx_n = 0, idx_s = 0;
    int idx_ne = 0, idx_nw = 0, idx_se = 0, idx_sw = 0;

    if (n < count) {
        sx[n] = 0.0f;
        act = active[n];
        if (act != 0) {
            const int i = n / nj;
            const int j = n - i * nj;
            color = ((i & 1) << 1) | (j & 1);
            bn = b[n];
            id = inv_diag[n];
            if (j + 1 < nj) { w_e = a_e[n]; idx_e = n + 1; }
            if (j > 0)      { w_w = a_e[n - 1]; idx_w = n - 1; }
            if (i + 1 < ni) {
                w_n = a_n[n]; idx_n = n + nj;
                if (j + 1 < nj) { w_ne = a_ne[n]; idx_ne = n + nj + 1; }
                if (j > 0)      { w_nw = a_nw[n]; idx_nw = n + nj - 1; }
            }
            if (i > 0) {
                w_s = a_n[n - nj]; idx_s = n - nj;
                if (j > 0)      { w_sw = a_ne[n - nj - 1]; idx_sw = n - nj - 1; }
                if (j + 1 < nj) { w_se = a_nw[n - nj + 1]; idx_se = n - nj + 1; }
            }
        }
    }
    __syncthreads();

    for (int sw = 0; sw < half_sweeps; ++sw) {
        // Forward colors 0 -> 1 -> 2 -> 3
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (act != 0 && color == c) {
                float off = w_e * sx[idx_e] + w_w * sx[idx_w]
                          + w_n * sx[idx_n] + w_s * sx[idx_s]
                          + w_ne * sx[idx_ne] + w_nw * sx[idx_nw]
                          + w_se * sx[idx_se] + w_sw * sx[idx_sw];
                sx[n] = (bn - off) * id;
            }
            __syncthreads();
        }
        // Backward colors 3 -> 2 -> 1 -> 0 (exact symmetry M = M^T > 0 for PCG)
        #pragma unroll
        for (int c = 3; c >= 0; --c) {
            if (act != 0 && color == c) {
                float off = w_e * sx[idx_e] + w_w * sx[idx_w]
                          + w_n * sx[idx_n] + w_s * sx[idx_s]
                          + w_ne * sx[idx_ne] + w_nw * sx[idx_nw]
                          + w_se * sx[idx_se] + w_sw * sx[idx_sw];
                sx[n] = (bn - off) * id;
            }
            __syncthreads();
        }
    }

    if (n < count) {
        x[n] = sx[n];
    }
}

// 1-block shared-memory 4-color Gauss-Seidel smoother for small coarse levels (count <= 512).
// Replaces 4 * sweeps separate kernel launches with 1 single shared-memory launch.
__global__ void ecsim_mg_smooth4_smem_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ b,
    const int* __restrict__ active,
    int ni,
    int nj,
    const float* __restrict__ inv_diag,
    const float* __restrict__ a_e,
    const float* __restrict__ a_n,
    const float* __restrict__ a_ne,
    const float* __restrict__ a_nw,
    float omega,
    int sweeps,
    int reverse
) {
    __shared__ float sx[512];
    const int count = ni * nj;
    const int n = threadIdx.x;

    int act = 0;
    int color = -1;
    float bn = 0.0f;
    float id = 0.0f;
    float w_e = 0.0f, w_w = 0.0f, w_n = 0.0f, w_s = 0.0f;
    float w_ne = 0.0f, w_nw = 0.0f, w_se = 0.0f, w_sw = 0.0f;
    int idx_e = 0, idx_w = 0, idx_n = 0, idx_s = 0;
    int idx_ne = 0, idx_nw = 0, idx_se = 0, idx_sw = 0;

    if (n < count) {
        act = active[n];
        sx[n] = (act != 0) ? x[n] : 0.0f;
        if (act != 0) {
            const int i = n / nj;
            const int j = n - i * nj;
            color = ((i & 1) << 1) | (j & 1);
            bn = b[n];
            id = inv_diag[n];
            if (j + 1 < nj) { w_e = a_e[n]; idx_e = n + 1; }
            if (j > 0)      { w_w = a_e[n - 1]; idx_w = n - 1; }
            if (i + 1 < ni) {
                w_n = a_n[n]; idx_n = n + nj;
                if (j + 1 < nj) { w_ne = a_ne[n]; idx_ne = n + nj + 1; }
                if (j > 0)      { w_nw = a_nw[n]; idx_nw = n + nj - 1; }
            }
            if (i > 0) {
                w_s = a_n[n - nj]; idx_s = n - nj;
                if (j > 0)      { w_sw = a_ne[n - nj - 1]; idx_sw = n - nj - 1; }
                if (j + 1 < nj) { w_se = a_nw[n - nj + 1]; idx_se = n - nj + 1; }
            }
        }
    }
    __syncthreads();

    const float one_m_w = 1.0f - omega;
    for (int sw = 0; sw < sweeps; ++sw) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int c = (reverse != 0) ? (3 - step) : step;
            if (act != 0 && color == c) {
                float off = w_e * sx[idx_e] + w_w * sx[idx_w]
                          + w_n * sx[idx_n] + w_s * sx[idx_s]
                          + w_ne * sx[idx_ne] + w_nw * sx[idx_nw]
                          + w_se * sx[idx_se] + w_sw * sx[idx_sw];
                float gs = (bn - off) * id;
                sx[n] = one_m_w * sx[n] + omega * gs;
            }
            __syncthreads();
        }
    }

    if (n < count) {
        x[n] = sx[n];
    }
}

// Fast division-free Galerkin coarse-operator assembly A_c = P^T A_f P in FP32.
// Specializes is_5pt=1 (level 0 -> 1) to skip zero diagonal couplings and compares
// target coarse indices directly against {c, c+1, c+nj_c, c+nj_c+1, c+nj_c-1}.
__global__ void ecsim_mg_galerkin_f32_cuda_kernel(
    int ni_f,
    int nj_f,
    const int* __restrict__ f_active,
    const float* __restrict__ f_diag,
    const float* __restrict__ f_ae,
    const float* __restrict__ f_an,
    const float* __restrict__ f_ane,
    const float* __restrict__ f_anw,
    const int* __restrict__ r_idx,
    const float* __restrict__ r_w,
    const int* __restrict__ p_idx,
    const float* __restrict__ p_w,
    const int* __restrict__ c_active,
    int ni_c,
    int nj_c,
    int is_5pt,
    float* __restrict__ c_diag,
    float* __restrict__ c_inv_diag,
    float* __restrict__ c_ae,
    float* __restrict__ c_an,
    float* __restrict__ c_ane,
    float* __restrict__ c_anw
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int c_count = ni_c * nj_c;
    if (c >= c_count) return;

    if (c_active[c] == 0) {
        c_diag[c] = 0.0f;
        c_inv_diag[c] = 0.0f;
        c_ae[c] = 0.0f;
        c_an[c] = 0.0f;
        c_ane[c] = 0.0f;
        c_anw[c] = 0.0f;
        return;
    }

    const int ci = c / nj_c;
    const int cj = c - ci * nj_c;
    const int tgt_d  = c;
    const int tgt_e  = (cj + 1 < nj_c) ? (c + 1) : -2;
    const int tgt_n  = (ci + 1 < ni_c) ? (c + nj_c) : -2;
    const int tgt_ne = (ci + 1 < ni_c && cj + 1 < nj_c) ? (c + nj_c + 1) : -2;
    const int tgt_nw = (ci + 1 < ni_c && cj > 0) ? (c + nj_c - 1) : -2;

    float acc_d = 0.0f, acc_e = 0.0f, acc_n = 0.0f, acc_ne = 0.0f, acc_nw = 0.0f;

    auto accum_g = [&](int g, float w_fg) {
        const int base_p = g * 4;
        #pragma unroll
        for (int pb = 0; pb < 4; ++pb) {
            const int cb = p_idx[base_p + pb];
            if (cb < 0) continue;
            const float val = w_fg * p_w[base_p + pb];
            if (cb == tgt_d)       acc_d  += val;
            else if (cb == tgt_e)  acc_e  += val;
            else if (cb == tgt_n)  acc_n  += val;
            else if (cb == tgt_ne) acc_ne += val;
            else if (cb == tgt_nw) acc_nw += val;
        }
    };

    const int base_r = c * 9;
    #pragma unroll
    for (int kc = 0; kc < 9; ++kc) {
        const int f = r_idx[base_r + kc];
        if (f < 0 || f_active[f] == 0) continue;
        const float wf = r_w[base_r + kc];
        const int fi = f / nj_f;
        const int fj = f - fi * nj_f;

        // Center (0, 0)
        {
            const float a = f_diag[f];
            if (a != 0.0f) accum_g(f, wf * a);
        }
        // East (0, +1)
        if (fj + 1 < nj_f) {
            const float a = f_ae[f];
            if (a != 0.0f) accum_g(f + 1, wf * a);
        }
        // West (0, -1)
        if (fj > 0) {
            const float a = f_ae[f - 1];
            if (a != 0.0f) accum_g(f - 1, wf * a);
        }
        // North (+1, 0)
        if (fi + 1 < ni_f) {
            const float a = f_an[f];
            if (a != 0.0f) accum_g(f + nj_f, wf * a);
        }
        // South (-1, 0)
        if (fi > 0) {
            const float a = f_an[f - nj_f];
            if (a != 0.0f) accum_g(f - nj_f, wf * a);
        }
        if (is_5pt == 0) {
            // NE (+1, +1)
            if (fi + 1 < ni_f && fj + 1 < nj_f) {
                const float a = f_ane[f];
                if (a != 0.0f) accum_g(f + nj_f + 1, wf * a);
            }
            // SW (-1, -1)
            if (fi > 0 && fj > 0) {
                const float a = f_ane[f - nj_f - 1];
                if (a != 0.0f) accum_g(f - nj_f - 1, wf * a);
            }
            // NW (+1, -1)
            if (fi + 1 < ni_f && fj > 0) {
                const float a = f_anw[f];
                if (a != 0.0f) accum_g(f + nj_f - 1, wf * a);
            }
            // SE (-1, +1)
            if (fi > 0 && fj + 1 < nj_f) {
                const float a = f_anw[f - nj_f + 1];
                if (a != 0.0f) accum_g(f - nj_f + 1, wf * a);
            }
        }
    }

    // Mask out inactive targets (matches c_active[cb] == 0 check cleanly)
    if (tgt_e >= 0 && c_active[tgt_e] == 0) acc_e = 0.0f;
    if (tgt_n >= 0 && c_active[tgt_n] == 0) acc_n = 0.0f;
    if (tgt_ne >= 0 && c_active[tgt_ne] == 0) acc_ne = 0.0f;
    if (tgt_nw >= 0 && c_active[tgt_nw] == 0) acc_nw = 0.0f;

    c_diag[c] = acc_d;
    c_inv_diag[c] = (acc_d > 0.0f) ? (1.0f / acc_d) : 0.0f;
    c_ae[c] = acc_e;
    c_an[c] = acc_n;
    c_ane[c] = acc_ne;
    c_anw[c] = acc_nw;
}

// Single-launch deterministic 1-block FP64 dot product <a, b> -> scalars[slot].
// Replaces 3-stage reduction (dot_stride + reduce_stage + final_sum) with 1 launch.
__global__ void ecsim_mg_dot_f64_cuda_kernel(
    const double* __restrict__ a,
    const double* __restrict__ b,
    int n,
    double* __restrict__ scalars,
    int slot
) {
    __shared__ double s_warp[16];
    double acc = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        acc += a[i] * b[i];
    }
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(mask, acc, offset);
    }
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        s_warp[warp_id] = acc;
    }
    __syncthreads();
    if (warp_id == 0) {
        const int num_warps = blockDim.x >> 5;
        double val = (lane < num_warps) ? s_warp[lane] : 0.0;
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(mask, val, offset);
        }
        if (lane == 0) {
            scalars[slot] = val;
        }
    }
}

// Fused FP64 conductance-Laplacian matvec q = A * p AND dot product scalars[slot] += <p, q>.
// Caller guarantees scalars[slot] == 0.0 before launch (reset by ecsim_mg_pcg_alpha_kernel).
__global__ void ecsim_mg_matvec_dot_f64_cuda_kernel(
    const double* __restrict__ p,
    const int* __restrict__ unknown,
    const double* __restrict__ cond_r,
    const double* __restrict__ cond_z,
    int nr,
    int nz,
    double* __restrict__ q_out,
    double* __restrict__ scalars,
    int slot
) {
    __shared__ double s_warp[8];
    const int stride = nz + 1;
    const int n_nodes = (nr + 1) * stride;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;

    double contrib = 0.0;
    if (n < n_nodes) {
        if (unknown[n] == 0) {
            q_out[n] = 0.0;
        } else {
            const int i = n / stride;
            const int j = n - i * stride;
            const double pv = p[n];
            double acc = 0.0;
            if (i < nr) {
                acc += cond_r[i * stride + j] * (pv - p[n + stride]);
            }
            if (i > 0) {
                acc += cond_r[(i - 1) * stride + j] * (pv - p[n - stride]);
            }
            if (j < nz) {
                acc += cond_z[i * nz + j] * (pv - p[n + 1]);
            }
            if (j > 0) {
                acc += cond_z[i * nz + (j - 1)] * (pv - p[n - 1]);
            }
            q_out[n] = acc;
            contrib = pv * acc;
        }
    }

    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        contrib += __shfl_down_sync(mask, contrib, offset);
    }
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        s_warp[warp_id] = contrib;
    }
    __syncthreads();
    if (warp_id == 0) {
        const int num_warps = blockDim.x >> 5;
        double bsum = (lane < num_warps) ? s_warp[lane] : 0.0;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            bsum += __shfl_down_sync(mask, bsum, offset);
        }
        if (lane == 0 && bsum != 0.0) {
            atomicAdd(&scalars[slot], bsum);
        }
    }
}

// Fast native CUDA 2-color Red-Black Gauss-Seidel on the 5-point finest level (L0).
__global__ void ecsim_mg_rbgs_5pt_f32_cuda_kernel(
    float* __restrict__ x,
    const float* __restrict__ b,
    const int* __restrict__ active,
    int ni,
    int nj,
    const float* __restrict__ inv_diag,
    const float* __restrict__ a_e,
    const float* __restrict__ a_n,
    float omega,
    int color
) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = ni * nj;
    if (n >= count) return;
    if (active[n] == 0) {
        x[n] = 0.0f;
        return;
    }
    const int i = n / nj;
    const int j = n - i * nj;
    if (((i + j) & 1) != color) return;

    float off = 0.0f;
    if (j + 1 < nj) off += a_e[n] * x[n + 1];
    if (j > 0)      off += a_e[n - 1] * x[n - 1];
    if (i + 1 < ni) off += a_n[n] * x[n + nj];
    if (i > 0)      off += a_n[n - nj] * x[n - nj];
    const float gs = (b[n] - off) * inv_diag[n];
    x[n] = (1.0f - omega) * x[n] + omega * gs;
}

// ============================================================================
// T1.1: Single-Kernel Persistent Shared-Memory MG V-Cycle (1 block, 1024 threads)
// ============================================================================
// Replaces up to ~50 separate per-V-cycle CUDA kernel launches (and all coarse-level
// global-memory writes) with ONE single-block dynamic-shared-memory launch.
// Supports both:
//   - fused_io = 1 (start_depth == 0): reads r_f64, scales by 1/sqrt(scalars[rr_slot]),
//     runs full V(pre, post) cycle L0..L_last in shared memory, writes z_f64 = x0 * (r_norm / op_scale),
//     and optionally reduces <r_f64, z_f64> into scalars[rz_slot] (when rz_slot >= 0).
//   - fused_io = 0 (start_depth > 0): runs coarse sub-V-cycle L_{start}..L_last in shared
//     memory (reading g_b[start] and writing g_x[start]) for giant grids where L0 > smem.

struct MGLevelDesc {
    const int*   active;
    const float* diag;
    const float* inv_diag;
    const float* a_e;
    const float* a_n;
    const float* a_ne;
    const float* a_nw;
    const int*   r_idx;
    const float* r_w;
    const int*   p_idx;
    const float* p_w;
    float*       g_b;
    float*       g_x;
    int ni;
    int nj;
    int count;
    int is_5pt;
    int x_off;
    int b_off;
};

__device__ __forceinline__ float _smem_apply_f32(
    int n, int i, int j, int ni, int nj, int is_5pt,
    const float* __restrict__ sx,
    const float* __restrict__ diag,
    const float* __restrict__ a_e,
    const float* __restrict__ a_n,
    const float* __restrict__ a_ne,
    const float* __restrict__ a_nw
) {
    float acc = diag[n] * sx[n];
    if (j + 1 < nj) acc += a_e[n] * sx[n + 1];
    if (j > 0)      acc += a_e[n - 1] * sx[n - 1];
    if (i + 1 < ni) {
        acc += a_n[n] * sx[n + nj];
        if (is_5pt == 0) {
            if (j + 1 < nj) acc += a_ne[n] * sx[n + nj + 1];
            if (j > 0)      acc += a_nw[n] * sx[n + nj - 1];
        }
    }
    if (i > 0) {
        acc += a_n[n - nj] * sx[n - nj];
        if (is_5pt == 0) {
            if (j > 0)      acc += a_ne[n - nj - 1] * sx[n - nj - 1];
            if (j + 1 < nj) acc += a_nw[n - nj + 1] * sx[n - nj + 1];
        }
    }
    return acc;
}

__device__ __forceinline__ float _load_rhs(
    const float* __restrict__ smem,
    int b_off,
    const float* __restrict__ g_b,
    int n
) {
    return (b_off >= 0) ? smem[b_off + n] : g_b[n];
}

__device__ __forceinline__ void _smem_smooth_level(
    const MGLevelDesc& L,
    float* __restrict__ sx,
    const float* __restrict__ smem,
    float omega,
    int sweeps,
    int reverse
) {
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int count = L.count;
    const int ni = L.ni;
    const int nj = L.nj;
    const int b_off = L.b_off;
    const float* __restrict__ g_b = L.g_b;
    const float one_m_w = 1.0f - omega;

    if (L.is_5pt != 0) {
        for (int sw = 0; sw < sweeps; ++sw) {
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int color = (reverse != 0) ? (1 - step) : step;
                for (int n = tid; n < count; n += bdim) {
                    if (L.active[n] == 0) {
                        sx[n] = 0.0f;
                        continue;
                    }
                    const int i = n / nj;
                    const int j = n - i * nj;
                    if (((i + j) & 1) != color) continue;
                    float off = 0.0f;
                    if (j + 1 < nj) off += L.a_e[n] * sx[n + 1];
                    if (j > 0)      off += L.a_e[n - 1] * sx[n - 1];
                    if (i + 1 < ni) off += L.a_n[n] * sx[n + nj];
                    if (i > 0)      off += L.a_n[n - nj] * sx[n - nj];
                    const float bn = _load_rhs(smem, b_off, g_b, n);
                    const float gs = (bn - off) * L.inv_diag[n];
                    sx[n] = one_m_w * sx[n] + omega * gs;
                }
                __syncthreads();
            }
        }
    } else {
        for (int sw = 0; sw < sweeps; ++sw) {
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int color = (reverse != 0) ? (3 - step) : step;
                for (int n = tid; n < count; n += bdim) {
                    if (L.active[n] == 0) {
                        sx[n] = 0.0f;
                        continue;
                    }
                    const int i = n / nj;
                    const int j = n - i * nj;
                    if ((((i & 1) << 1) | (j & 1)) != color) continue;
                    float off = 0.0f;
                    if (j + 1 < nj) off += L.a_e[n] * sx[n + 1];
                    if (j > 0)      off += L.a_e[n - 1] * sx[n - 1];
                    if (i + 1 < ni) {
                        off += L.a_n[n] * sx[n + nj];
                        if (j + 1 < nj) off += L.a_ne[n] * sx[n + nj + 1];
                        if (j > 0)      off += L.a_nw[n] * sx[n + nj - 1];
                    }
                    if (i > 0) {
                        off += L.a_n[n - nj] * sx[n - nj];
                        if (j > 0)      off += L.a_ne[n - nj - 1] * sx[n - nj - 1];
                        if (j + 1 < nj) off += L.a_nw[n - nj + 1] * sx[n - nj + 1];
                    }
                    const float bn = _load_rhs(smem, b_off, g_b, n);
                    const float gs = (bn - off) * L.inv_diag[n];
                    sx[n] = one_m_w * sx[n] + omega * gs;
                }
                __syncthreads();
            }
        }
    }
}

__global__ void ecsim_mg_vcycle_persistent_f32_kernel(
    const MGLevelDesc* __restrict__ levels,
    int num_levels,
    int pre_sweeps,
    int post_sweeps,
    float gs_omega,
    int coarsest_half_sweeps,
    int fused_io,
    const double* __restrict__ r_f64,
    double* __restrict__ z_f64,
    double* __restrict__ scalars,
    int rr_slot,
    int op_scale_slot,
    int rz_slot
) {
    extern __shared__ float smem[];
    __shared__ double s_warp_rz[32];

    const int tid = threadIdx.x;
    const int bdim = blockDim.x;

    const MGLevelDesc L0 = levels[0];
    float* sx0 = smem + L0.x_off;

    double r_norm = 1.0;
    double out_factor = 1.0;

    if (fused_io != 0) {
        const double rr = scalars[rr_slot];
        if (!(rr > 0.0) || !isfinite(rr)) {
            for (int n = tid; n < L0.count; n += bdim) {
                z_f64[n] = 0.0;
            }
            if (rz_slot >= 0 && tid == 0) {
                scalars[rz_slot] = 0.0;
            }
            return;
        }
        r_norm = sqrt(rr);
        const double inv_r_norm = 1.0 / r_norm;
        const double op_s = scalars[op_scale_slot];
        out_factor = (op_s > 0.0) ? (r_norm / op_s) : r_norm;
        if (L0.b_off >= 0) {
            float* sb0 = smem + L0.b_off;
            for (int n = tid; n < L0.count; n += bdim) {
                sx0[n] = 0.0f;
                sb0[n] = (L0.active[n] != 0) ? (float)(r_f64[n] * inv_r_norm) : 0.0f;
            }
        } else {
            float* gb0 = L0.g_b;
            for (int n = tid; n < L0.count; n += bdim) {
                sx0[n] = 0.0f;
                gb0[n] = (L0.active[n] != 0) ? (float)(r_f64[n] * inv_r_norm) : 0.0f;
            }
        }
    } else {
        if (L0.b_off >= 0) {
            float* sb0 = smem + L0.b_off;
            const float* gb0 = L0.g_b;
            for (int n = tid; n < L0.count; n += bdim) {
                sx0[n] = 0.0f;
                sb0[n] = gb0[n];
            }
        } else {
            for (int n = tid; n < L0.count; n += bdim) {
                sx0[n] = 0.0f;
            }
        }
    }
    __syncthreads();

    // Down-stroke: d = 0 .. num_levels - 2
    for (int d = 0; d < num_levels - 1; ++d) {
        const MGLevelDesc L = levels[d];
        const MGLevelDesc C = levels[d + 1];
        float* sx = smem + L.x_off;

        if (pre_sweeps > 0) {
            _smem_smooth_level(L, sx, smem, gs_omega, pre_sweeps, 0);
        }

        // Restrict residual: b_c = R (b_f - A_f x_f), x_c = 0
        float* c_sx = smem + C.x_off;
        float* c_sb = smem + C.b_off;
        for (int c = tid; c < C.count; c += bdim) {
            float acc = 0.0f;
            const int base = c * 9;
            #pragma unroll
            for (int k = 0; k < 9; ++k) {
                const int f = L.r_idx[base + k];
                if (f >= 0 && L.active[f] != 0) {
                    const int fi = f / L.nj;
                    const int fj = f - fi * L.nj;
                    const float ax = _smem_apply_f32(
                        f, fi, fj, L.ni, L.nj, L.is_5pt,
                        sx, L.diag, L.a_e, L.a_n, L.a_ne, L.a_nw
                    );
                    const float bf = _load_rhs(smem, L.b_off, L.g_b, f);
                    acc += L.r_w[base + k] * (bf - ax);
                }
            }
            c_sb[c] = acc;
            c_sx[c] = 0.0f;
        }
        __syncthreads();
    }

    // Coarsest level: symmetric 4-color Gauss-Seidel (exact M = M^T > 0 symmetry)
    {
        const MGLevelDesc Lc = levels[num_levels - 1];
        float* sx = smem + Lc.x_off;
        const int count = Lc.count;
        const int ni = Lc.ni;
        const int nj = Lc.nj;

        // If coarsest count <= blockDim.x, cache stencil weights in registers for ultra-fast SGS!
        if (count <= bdim) {
            int act = 0;
            int color = -1;
            float bn = 0.0f, id = 0.0f;
            float w_e = 0.0f, w_w = 0.0f, w_n = 0.0f, w_s = 0.0f;
            float w_ne = 0.0f, w_nw = 0.0f, w_se = 0.0f, w_sw = 0.0f;
            int idx_e = 0, idx_w = 0, idx_n = 0, idx_s = 0;
            int idx_ne = 0, idx_nw = 0, idx_se = 0, idx_sw = 0;
            if (tid < count) {
                act = Lc.active[tid];
                if (act != 0) {
                    const int i = tid / nj;
                    const int j = tid - i * nj;
                    color = ((i & 1) << 1) | (j & 1);
                    bn = _load_rhs(smem, Lc.b_off, Lc.g_b, tid);
                    id = Lc.inv_diag[tid];
                    if (j + 1 < nj) { w_e = Lc.a_e[tid]; idx_e = tid + 1; }
                    if (j > 0)      { w_w = Lc.a_e[tid - 1]; idx_w = tid - 1; }
                    if (i + 1 < ni) {
                        w_n = Lc.a_n[tid]; idx_n = tid + nj;
                        if (j + 1 < nj) { w_ne = Lc.a_ne[tid]; idx_ne = tid + nj + 1; }
                        if (j > 0)      { w_nw = Lc.a_nw[tid]; idx_nw = tid + nj - 1; }
                    }
                    if (i > 0) {
                        w_s = Lc.a_n[tid - nj]; idx_s = tid - nj;
                        if (j > 0)      { w_sw = Lc.a_ne[tid - nj - 1]; idx_sw = tid - nj - 1; }
                        if (j + 1 < nj) { w_se = Lc.a_nw[tid - nj + 1]; idx_se = tid - nj + 1; }
                    }
                }
            }
            for (int sw = 0; sw < coarsest_half_sweeps; ++sw) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (act != 0 && color == c) {
                        const float off = w_e * sx[idx_e] + w_w * sx[idx_w]
                                        + w_n * sx[idx_n] + w_s * sx[idx_s]
                                        + w_ne * sx[idx_ne] + w_nw * sx[idx_nw]
                                        + w_se * sx[idx_se] + w_sw * sx[idx_sw];
                        sx[tid] = (bn - off) * id;
                    }
                    __syncthreads();
                }
                #pragma unroll
                for (int c = 3; c >= 0; --c) {
                    if (act != 0 && color == c) {
                        const float off = w_e * sx[idx_e] + w_w * sx[idx_w]
                                        + w_n * sx[idx_n] + w_s * sx[idx_s]
                                        + w_ne * sx[idx_ne] + w_nw * sx[idx_nw]
                                        + w_se * sx[idx_se] + w_sw * sx[idx_sw];
                        sx[tid] = (bn - off) * id;
                    }
                    __syncthreads();
                }
            }
        } else {
            for (int sw = 0; sw < coarsest_half_sweeps; ++sw) {
                _smem_smooth_level(Lc, sx, smem, 1.0f, 1, 0);
                _smem_smooth_level(Lc, sx, smem, 1.0f, 1, 1);
            }
        }
    }

    // Up-stroke: d = num_levels - 2 .. 0
    for (int d = num_levels - 2; d >= 0; --d) {
        const MGLevelDesc L = levels[d];
        const MGLevelDesc C = levels[d + 1];
        float* sx = smem + L.x_off;
        const float* c_sx = smem + C.x_off;

        // Prolongate: x_f += P x_c
        for (int n = tid; n < L.count; n += bdim) {
            if (L.active[n] == 0) {
                sx[n] = 0.0f;
                continue;
            }
            float acc = 0.0f;
            const int base = n * 4;
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int c = L.p_idx[base + a];
                if (c >= 0) {
                    acc += L.p_w[base + a] * c_sx[c];
                }
            }
            sx[n] += acc;
        }
        __syncthreads();

        if (post_sweeps > 0) {
            _smem_smooth_level(L, sx, smem, gs_omega, post_sweeps, 1);
        }
    }

    // Write output (+ optional fused <r_f64, z_f64> reduction into scalars[rz_slot])
    if (fused_io != 0) {
        double rz_acc = 0.0;
        for (int n = tid; n < L0.count; n += bdim) {
            const double zv = (L0.active[n] != 0) ? ((double)sx0[n] * out_factor) : 0.0;
            z_f64[n] = zv;
            if (rz_slot >= 0) {
                rz_acc += r_f64[n] * zv;
            }
        }
        if (rz_slot >= 0) {
            const unsigned mask = 0xffffffffu;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                rz_acc += __shfl_down_sync(mask, rz_acc, offset);
            }
            const int lane = tid & 31;
            const int warp_id = tid >> 5;
            if (lane == 0) {
                s_warp_rz[warp_id] = rz_acc;
            }
            __syncthreads();
            if (warp_id == 0) {
                const int num_warps = bdim >> 5;
                double total = (lane < num_warps) ? s_warp_rz[lane] : 0.0;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    total += __shfl_down_sync(mask, total, offset);
                }
                if (lane == 0) {
                    scalars[rz_slot] = total;
                }
            }
        }
    } else {
        for (int n = tid; n < L0.count; n += bdim) {
            L0.g_x[n] = sx0[n];
        }
    }
}

// ============================================================================
// T3.2 Part A: Fused Multi-SM Fine-Level L0 RBGS + Residual + Restrict and
//              Fused Bilinear Prolongation + Correction + RBGS Smoother
// ============================================================================

// Fuses the final Black (color=1) 5-point RBGS pass on L0 with immediate
// residual evaluation r = b - A*x_new and 2D full-weighting / operator-dependent
// restriction into L1's RHS b_coarse (and zeroes x_coarse), using a 2D shared-memory
// tile (8x16 interior, 2-cell x halo -> 1-cell residual halo) so intermediate
// residuals never touch global memory and each fine residual is computed once.
//
// Race-freedom:
//   - When x_out != x_in: x_in is strictly read-only for all omega in (0, 2).
//   - When x_out == x_in (allowed only when omega == 1.0f): Black updates read
//     only Red neighbors (never modified) and write only interior Black nodes.
__global__ void mg_l0_black_residual_restrict_kernel(
    const float* __restrict__ x_in,
    float* __restrict__ x_out,
    const float* __restrict__ b,
    const int* __restrict__ active,
    int ni,
    int nj,
    const float* __restrict__ diag,
    const float* __restrict__ inv_diag,
    const float* __restrict__ a_e,
    const float* __restrict__ a_n,
    float omega,
    const int* __restrict__ r_idx,
    const float* __restrict__ r_w,
    int ni_c,
    int nj_c,
    float* __restrict__ b_coarse,
    float* __restrict__ x_coarse
) {
    constexpr int TILE_I = 8;
    constexpr int TILE_J = 16;
    constexpr int SX_I = TILE_I + 4;   // 12: [fi0 - 2, fi0 + 9]
    constexpr int SX_J = TILE_J + 4;   // 20: [fj0 - 2, fj0 + 17]
    constexpr int SR_I = TILE_I + 2;   // 10: [fi0 - 1, fi0 + 8]
    constexpr int SR_J = TILE_J + 2;   // 18: [fj0 - 1, fj0 + 16]

    __shared__ float s_x[SX_I][SX_J];
    __shared__ float s_res[SR_I][SR_J];

    const int fi0 = (int)blockIdx.y * TILE_I;
    const int fj0 = (int)blockIdx.x * TILE_J;
    const int tid = (int)threadIdx.y * TILE_J + (int)threadIdx.x;
    const int bdim = TILE_I * TILE_J;  // 128
    const bool in_place = (x_out == x_in);

    // Stage 1: Populate s_x with post-Black (color=1) L0 values; write interior to x_out.
    for (int idx = tid; idx < SX_I * SX_J; idx += bdim) {
        const int si = idx / SX_J;
        const int sj = idx - si * SX_J;
        const int gi = fi0 - 2 + si;
        const int gj = fj0 - 2 + sj;
        float val = 0.0f;
        if (gi >= 0 && gi < ni && gj >= 0 && gj < nj) {
            const int n = gi * nj + gj;
            const int act = active[n];
            if (act != 0) {
                if (((gi + gj) & 1) == 0) {
                    val = x_in[n];
                } else {
                    float off = 0.0f;
                    if (gj + 1 < nj) off += a_e[n] * x_in[n + 1];
                    if (gj > 0)      off += a_e[n - 1] * x_in[n - 1];
                    if (gi + 1 < ni) off += a_n[n] * x_in[n + nj];
                    if (gi > 0)      off += a_n[n - nj] * x_in[n - nj];
                    const float gs = (b[n] - off) * inv_diag[n];
                    val = (omega == 1.0f) ? gs : ((1.0f - omega) * x_in[n] + omega * gs);
                }
            }
            if (si >= 2 && si < TILE_I + 2 && sj >= 2 && sj < TILE_J + 2) {
                if (!in_place || act == 0 || (((gi + gj) & 1) == 1)) {
                    x_out[n] = val;
                }
            }
        }
        s_x[si][sj] = val;
    }
    __syncthreads();

    // Stage 2: Compute 5-point residual r = b - A * x_new in 1-cell-halo shared tile s_res.
    for (int idx = tid; idx < SR_I * SR_J; idx += bdim) {
        const int ri = idx / SR_J;
        const int rj = idx - ri * SR_J;
        const int gi = fi0 - 1 + ri;
        const int gj = fj0 - 1 + rj;
        float rval = 0.0f;
        if (gi >= 0 && gi < ni && gj >= 0 && gj < nj) {
            const int n = gi * nj + gj;
            if (active[n] != 0) {
                const int si = ri + 1;
                const int sj = rj + 1;
                float ax = diag[n] * s_x[si][sj];
                if (gj + 1 < nj) ax += a_e[n] * s_x[si][sj + 1];
                if (gj > 0)      ax += a_e[n - 1] * s_x[si][sj - 1];
                if (gi + 1 < ni) ax += a_n[n] * s_x[si + 1][sj];
                if (gi > 0)      ax += a_n[n - nj] * s_x[si - 1][sj];
                rval = b[n] - ax;
            }
        }
        s_res[ri][rj] = rval;
    }
    __syncthreads();

    // Stage 3: Restrict residuals from s_res into L1 coarse nodes owned by this tile.
    const int ci_start = fi0 >> 1;
    const int cj_start = fj0 >> 1;
    const int ci_count = (TILE_I >> 1) + ((fi0 + TILE_I == ni && (ni & 1) == 0) ? 1 : 0);
    const int cj_count = (TILE_J >> 1) + ((fj0 + TILE_J == nj && (nj & 1) == 0) ? 1 : 0);
    const int n_coarse_tile = ci_count * cj_count;
    if (tid < n_coarse_tile) {
        const int lci = tid / cj_count;
        const int lcj = tid - lci * cj_count;
        const int ci = ci_start + lci;
        const int cj = cj_start + lcj;
        if (ci < ni_c && cj < nj_c) {
            const int c = ci * nj_c + cj;
            float acc = 0.0f;
            const int base = c * 9;
            #pragma unroll
            for (int k = 0; k < 9; ++k) {
                const int f = r_idx[base + k];
                if (f >= 0 && active[f] != 0) {
                    const int fi = f / nj;
                    const int fj = f - fi * nj;
                    const int ri = fi - (fi0 - 1);
                    const int rj = fj - (fj0 - 1);
                    acc += r_w[base + k] * s_res[ri][rj];
                }
            }
            b_coarse[c] = acc;
            x_coarse[c] = 0.0f;
        }
    }
}

// Fuses L1 -> L0 prolongation + correction (x_p = x_in + P * x_coarse) with an
// immediate 5-point RBGS smoothing pass of the requested color (color=0 Red or
// color=1 Black for symmetric reverse post-smoothing) via a 1-cell-halo shared tile.
// Requires x_out != x_in so halo reads of x_in are strictly race-free.
__global__ void mg_l0_prolong_add_red_kernel(
    const float* __restrict__ x_in,
    float* __restrict__ x_out,
    const float* __restrict__ x_coarse,
    const int* __restrict__ p_idx,
    const float* __restrict__ p_w,
    const float* __restrict__ b,
    const int* __restrict__ active,
    int ni,
    int nj,
    const float* __restrict__ inv_diag,
    const float* __restrict__ a_e,
    const float* __restrict__ a_n,
    float omega,
    int color
) {
    constexpr int TILE_I = 8;
    constexpr int TILE_J = 16;
    constexpr int SX_I = TILE_I + 2;   // 10: [fi0 - 1, fi0 + 8]
    constexpr int SX_J = TILE_J + 2;   // 18: [fj0 - 1, fj0 + 16]

    __shared__ float s_x[SX_I][SX_J];

    const int fi0 = (int)blockIdx.y * TILE_I;
    const int fj0 = (int)blockIdx.x * TILE_J;
    const int tid = (int)threadIdx.y * TILE_J + (int)threadIdx.x;
    const int bdim = TILE_I * TILE_J;  // 128

    // Stage 1: Prolongate + add coarse correction into 1-cell-halo shared tile s_x.
    for (int idx = tid; idx < SX_I * SX_J; idx += bdim) {
        const int si = idx / SX_J;
        const int sj = idx - si * SX_J;
        const int gi = fi0 - 1 + si;
        const int gj = fj0 - 1 + sj;
        float val = 0.0f;
        if (gi >= 0 && gi < ni && gj >= 0 && gj < nj) {
            const int n = gi * nj + gj;
            if (active[n] != 0) {
                float acc = 0.0f;
                const int base = n * 4;
                #pragma unroll
                for (int a = 0; a < 4; ++a) {
                    const int c = p_idx[base + a];
                    if (c >= 0) {
                        acc += p_w[base + a] * x_coarse[c];
                    }
                }
                val = x_in[n] + acc;
            }
        }
        s_x[si][sj] = val;
    }
    __syncthreads();

    // Stage 2: Immediate 5-point RBGS update on matching color; pass-through other color.
    const int gi = fi0 + (int)threadIdx.y;
    const int gj = fj0 + (int)threadIdx.x;
    if (gi < ni && gj < nj) {
        const int n = gi * nj + gj;
        const int si = (int)threadIdx.y + 1;
        const int sj = (int)threadIdx.x + 1;
        if (active[n] == 0) {
            x_out[n] = 0.0f;
        } else if (((gi + gj) & 1) == color) {
            float off = 0.0f;
            if (gj + 1 < nj) off += a_e[n] * s_x[si][sj + 1];
            if (gj > 0)      off += a_e[n - 1] * s_x[si][sj - 1];
            if (gi + 1 < ni) off += a_n[n] * s_x[si + 1][sj];
            if (gi > 0)      off += a_n[n - nj] * s_x[si - 1][sj];
            const float gs = (b[n] - off) * inv_diag[n];
            x_out[n] = (1.0f - omega) * s_x[si][sj] + omega * gs;
        } else {
            x_out[n] = s_x[si][sj];
        }
    }
}

} // extern "C"
