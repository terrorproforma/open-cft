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

} // extern "C"
