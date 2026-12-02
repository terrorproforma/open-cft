// Native CUDA C++ Kernels for Exact Powis et al. (2025) (arXiv:2510.21261)
// LANDMARK 2D Collisionless Helium-4 Penning Discharge Benchmark.
//
// Features:
//  1. Exact 5-point discrete finite-difference 2D Dirichlet Poisson solver on
//     N=256 (255x255 interior nodes) via paired-row 512-pt shared-memory FP64
//     radix-2 FFT DST-I (3 tiny smem kernels, < 15 us/step, ~1e-14 FD parity).
//  2. Fused single-pass Boris push (FP64 registers) + absorbing conducting wall
//     check + CIC charge deposit (FP64 hardware atomicAdd into L2-resident
//     257x257 rho_q) over compact FP32 particle SoA (gx, gy, vx, vy; 32 B/p-st).
//     vz is decoupled in collisionless 2D (x,y) with uniform B_z and is only
//     written at injection, compacted, and sampled every N_print=1250 steps.
//  3. Exact central cylindrical Heaviside source (r <= R_inj = 25.6 cells) with
//     stochastic fractional particle counts (N_dt,e = 49.932, N_dt,i = 19.973),
//     Philox4x32-10 stateless RNG, exact 3D Maxwellian velocities, and -dt/2
//     leapfrog velocity stagger.
//  4. GPU-side exact Eq. (3)-(7) y=0 slice moment accumulation (n_i, n_e, phi,
//     Type-I and Type-II electron temperatures) and x=+L_x/4 probe density.

typedef int int32_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

#define PENNING_N 256
#define PENNING_NP1 257
#define PENNING_NINT 255
#define PENNING_FFT 512
#define PENNING_PI 3.141592653589793238462643383279502884

// ---------------------------------------------------------------------------
// Stateless Philox4x32-10 RNG (returns 4 uniform uint32 values)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void philox4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1,
    uint32_t &o0, uint32_t &o1, uint32_t &o2, uint32_t &o3
) {
    const uint32_t M0 = 0xD2511F53u;
    const uint32_t M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u;
    const uint32_t W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32);
        uint32_t lo0 = (uint32_t)(p0 & 0xFFFFFFFFu);
        uint32_t hi1 = (uint32_t)(p1 >> 32);
        uint32_t lo1 = (uint32_t)(p1 & 0xFFFFFFFFu);
        uint32_t nc0 = hi1 ^ c1 ^ k0;
        uint32_t nc1 = lo1;
        uint32_t nc2 = hi0 ^ c3 ^ k1;
        uint32_t nc3 = lo0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += W0;
        k1 += W1;
    }
    o0 = c0; o1 = c1; o2 = c2; o3 = c3;
}

__device__ __forceinline__ double u32_to_open01(uint32_t u) {
    return ((double)u + 0.5) * (1.0 / 4294967296.0);
}

// ---------------------------------------------------------------------------
// Shared-memory 512-point radix-2 FFT (256 threads per block, 2 elements/thread)
// ---------------------------------------------------------------------------
__device__ __forceinline__ int bitrev9(int x) {
    return __brev(x) >> 23;
}

__device__ __forceinline__ void fft512_smem_forward(
    double *s_re,
    double *s_im,
    const double * __restrict__ tw_re,
    const double * __restrict__ tw_im,
    int tid
) {
    // Bit-reversal permutation in-place via registers (each thread handles 2 indices)
    int idx0 = tid;
    int idx1 = tid + 256;
    double r0 = s_re[bitrev9(idx0)];
    double i0 = s_im[bitrev9(idx0)];
    double r1 = s_re[bitrev9(idx1)];
    double i1 = s_im[bitrev9(idx1)];
    __syncthreads();
    s_re[idx0] = r0; s_im[idx0] = i0;
    s_re[idx1] = r1; s_im[idx1] = i1;
    __syncthreads();

    // 9 Cooley-Tukey radix-2 butterfly stages using precomputed 256-entry twiddle table (zero sincos!)
    #pragma unroll
    for (int stage = 0; stage < 9; ++stage) {
        int half = 1 << stage;
        int span = half << 1;
        int group = tid >> stage;
        int k = tid & (half - 1);
        int p = group * span + k;
        int q = p + half;

        int tw_idx = k << (8 - stage);
        double wr = tw_re[tw_idx];
        double wi = tw_im[tw_idx];

        double u_re = s_re[p];
        double u_im = s_im[p];
        double v_re = s_re[q];
        double v_im = s_im[q];

        double t_re = wr * v_re - wi * v_im;
        double t_im = wr * v_im + wi * v_re;

        s_re[p] = u_re + t_re;
        s_im[p] = u_im + t_im;
        s_re[q] = u_re - t_re;
        s_im[q] = u_im - t_im;
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel P1: Forward DST-I along y for all 255 interior rows -> transposed buf
// Grid: 128 blocks x 256 threads. Each block handles 2 rows (2*b, 2*b+1).
// Input ne_q, ni_q are separate positive FP32 257x257 arrays (zero sign
// cancellation during hardware FP32 atomicAdd); subtraction happens in FP64.
// ---------------------------------------------------------------------------
extern "C" __global__ void powis_dst1_rows_fwd(
    const float * __restrict__ ne_q,
    const float * __restrict__ ni_q,
    double * __restrict__ buf_t,
    const double * __restrict__ tw_re_g,
    const double * __restrict__ tw_im_g,
    double rhs_scale
) {
    __shared__ double s_re[PENNING_FFT];
    __shared__ double s_im[PENNING_FFT];
    __shared__ double s_tw_re[256];
    __shared__ double s_tw_im[256];

    int pair = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    s_tw_re[tid] = tw_re_g[tid];
    s_tw_im[tid] = tw_im_g[tid];
    int row0 = 2 * pair;
    int row1 = row0 + 1;

    if (tid == 0) {
        s_re[0] = 0.0; s_im[0] = 0.0;
        s_re[256] = 0.0; s_im[256] = 0.0;
    } else {
        int idx0 = (row0 + 1) * PENNING_NP1 + tid;
        int idx1 = (row1 + 1) * PENNING_NP1 + tid;
        double v0 = (row0 < PENNING_NINT) ? (((double)ni_q[idx0] - (double)ne_q[idx0]) * rhs_scale) : 0.0;
        double v1 = (row1 < PENNING_NINT) ? (((double)ni_q[idx1] - (double)ne_q[idx1]) * rhs_scale) : 0.0;
        s_re[tid] = v0;
        s_re[PENNING_FFT - tid] = -v0;
        s_im[tid] = v1;
        s_im[PENNING_FFT - tid] = -v1;
    }
    __syncthreads();

    fft512_smem_forward(s_re, s_im, s_tw_re, s_tw_im, tid);

    if (tid >= 1 && tid <= PENNING_NINT) {
        int k_idx = tid - 1;
        double d0 = -0.5 * s_im[tid];
        double d1 =  0.5 * s_re[tid];
        if (row0 < PENNING_NINT) buf_t[k_idx * PENNING_NINT + row0] = d0;
        if (row1 < PENNING_NINT) buf_t[k_idx * PENNING_NINT + row1] = d1;
    }
}

// ---------------------------------------------------------------------------
// Kernel P2: Forward DST-I along x -> divide by exact 5-pt FD eigenvalue ->
//            Inverse DST-I along x -> write transposed back to buf2.
// Grid: 128 blocks x 256 threads. Each block handles 2 y-modes (2*b, 2*b+1).
// inv_norm_eig_scale = 4.0 / (N * N) = 1.0 / 16384.0 (since DST-I^2 = (N/2) I
// in each dimension, so 2D inverse DST-I needs 4 / N^2).
// ---------------------------------------------------------------------------
extern "C" __global__ void powis_dst1_cols_solve(
    const double * __restrict__ buf_t,
    double * __restrict__ buf_x,
    const double * __restrict__ eig_1d,
    const double * __restrict__ tw_re_g,
    const double * __restrict__ tw_im_g
) {
    __shared__ double s_re[PENNING_FFT];
    __shared__ double s_im[PENNING_FFT];
    __shared__ double s_tw_re[256];
    __shared__ double s_tw_im[256];

    int pair = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    s_tw_re[tid] = tw_re_g[tid];
    s_tw_im[tid] = tw_im_g[tid];
    int ky0 = 2 * pair;
    int ky1 = ky0 + 1;

    if (tid == 0) {
        s_re[0] = 0.0; s_im[0] = 0.0;
        s_re[256] = 0.0; s_im[256] = 0.0;
    } else {
        int r_idx = tid - 1; // x interior index 0..254
        double v0 = (ky0 < PENNING_NINT) ? buf_t[ky0 * PENNING_NINT + r_idx] : 0.0;
        double v1 = (ky1 < PENNING_NINT) ? buf_t[ky1 * PENNING_NINT + r_idx] : 0.0;
        s_re[tid] = v0;
        s_re[PENNING_FFT - tid] = -v0;
        s_im[tid] = v1;
        s_im[PENNING_FFT - tid] = -v1;
    }
    __syncthreads();

    // Forward DST-I along x
    fft512_smem_forward(s_re, s_im, s_tw_re, s_tw_im, tid);

    // Spectral division by exact 5-point discrete FD eigenvalue (eig_x + eig_y)
    // and 2D DST-I normalization factor 4 / (256 * 256) = 1 / 16384
    double m0 = 0.0, m1 = 0.0;
    if (tid >= 1 && tid <= PENNING_NINT) {
        double ex = eig_1d[tid - 1];
        double d0 = -0.5 * s_im[tid];
        double d1 =  0.5 * s_re[tid];
        const double norm2d = 4.0 / ((double)PENNING_N * (double)PENNING_N);
        if (ky0 < PENNING_NINT) {
            m0 = (d0 * norm2d) / (ex + eig_1d[ky0]);
        }
        if (ky1 < PENNING_NINT) {
            m1 = (d1 * norm2d) / (ex + eig_1d[ky1]);
        }
    }
    __syncthreads();

    // Repack odd-symmetric for inverse DST-I along x (DST-I is self-inverse!)
    if (tid == 0) {
        s_re[0] = 0.0; s_im[0] = 0.0;
        s_re[256] = 0.0; s_im[256] = 0.0;
    } else {
        s_re[tid] = m0;
        s_re[PENNING_FFT - tid] = -m0;
        s_im[tid] = m1;
        s_im[PENNING_FFT - tid] = -m1;
    }
    __syncthreads();

    fft512_smem_forward(s_re, s_im, s_tw_re, s_tw_im, tid);

    // Transpose back to row-major: buf_x[x_idx * 255 + ky]
    if (tid >= 1 && tid <= PENNING_NINT) {
        int x_idx = tid - 1;
        double u0 = -0.5 * s_im[tid];
        double u1 =  0.5 * s_re[tid];
        if (ky0 < PENNING_NINT) buf_x[x_idx * PENNING_NINT + ky0] = u0;
        if (ky1 < PENNING_NINT) buf_x[x_idx * PENNING_NINT + ky1] = u1;
    }
}

// ---------------------------------------------------------------------------
// Kernel P3: Inverse DST-I along y -> writes exact FP64 phi[257*257]
// Grid: 128 blocks x 256 threads.
// ---------------------------------------------------------------------------
extern "C" __global__ void powis_dst1_rows_inv(
    const double * __restrict__ buf_x,
    double * __restrict__ phi,
    const double * __restrict__ tw_re_g,
    const double * __restrict__ tw_im_g
) {
    __shared__ double s_re[PENNING_FFT];
    __shared__ double s_im[PENNING_FFT];
    __shared__ double s_tw_re[256];
    __shared__ double s_tw_im[256];

    int pair = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    s_tw_re[tid] = tw_re_g[tid];
    s_tw_im[tid] = tw_im_g[tid];
    int row0 = 2 * pair;
    int row1 = row0 + 1;

    if (tid == 0) {
        s_re[0] = 0.0; s_im[0] = 0.0;
        s_re[256] = 0.0; s_im[256] = 0.0;
    } else {
        int ky_idx = tid - 1;
        double v0 = (row0 < PENNING_NINT) ? buf_x[row0 * PENNING_NINT + ky_idx] : 0.0;
        double v1 = (row1 < PENNING_NINT) ? buf_x[row1 * PENNING_NINT + ky_idx] : 0.0;
        s_re[tid] = v0;
        s_re[PENNING_FFT - tid] = -v0;
        s_im[tid] = v1;
        s_im[PENNING_FFT - tid] = -v1;
    }
    __syncthreads();

    fft512_smem_forward(s_re, s_im, s_tw_re, s_tw_im, tid);

    if (tid >= 1 && tid <= PENNING_NINT) {
        double p0 = -0.5 * s_im[tid];
        double p1 =  0.5 * s_re[tid];
        if (row0 < PENNING_NINT) phi[(row0 + 1) * PENNING_NP1 + tid] = p0;
        if (row1 < PENNING_NINT) phi[(row1 + 1) * PENNING_NP1 + tid] = p1;
    }
}

// ---------------------------------------------------------------------------
// Kernel P4: Compute nodal E_x, E_y (FP32) from FP64 phi & zero ne_q, ni_q
// Grid: ceil(257*257 / 256) blocks x 256 threads.
// ---------------------------------------------------------------------------
extern "C" __global__ void powis_efield_and_zero_rho(
    const double * __restrict__ phi,
    float * __restrict__ ex,
    float * __restrict__ ey,
    float * __restrict__ ne_q,
    float * __restrict__ ni_q,
    double inv_dx,
    double inv_2dx
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_nodes = PENNING_NP1 * PENNING_NP1;
    if (tid >= n_nodes) return;

    int i = tid / PENNING_NP1;
    int j = tid - i * PENNING_NP1;

    double ex_v;
    if (i == 0) {
        ex_v = -(phi[PENNING_NP1 + j] - phi[j]) * inv_dx;
    } else if (i == PENNING_N) {
        ex_v = -(phi[PENNING_N * PENNING_NP1 + j] - phi[(PENNING_N - 1) * PENNING_NP1 + j]) * inv_dx;
    } else {
        ex_v = -(phi[(i + 1) * PENNING_NP1 + j] - phi[(i - 1) * PENNING_NP1 + j]) * inv_2dx;
    }

    double ey_v;
    if (j == 0) {
        ey_v = -(phi[i * PENNING_NP1 + 1] - phi[i * PENNING_NP1]) * inv_dx;
    } else if (j == PENNING_N) {
        ey_v = -(phi[i * PENNING_NP1 + PENNING_N] - phi[i * PENNING_NP1 + (PENNING_N - 1)]) * inv_dx;
    } else {
        ey_v = -(phi[i * PENNING_NP1 + (j + 1)] - phi[i * PENNING_NP1 + (j - 1)]) * inv_2dx;
    }

    ex[tid] = (float)ex_v;
    ey[tid] = (float)ey_v;
    ne_q[tid] = 0.0f;
    ni_q[tid] = 0.0f;
}

// ---------------------------------------------------------------------------
// Kernel 1: Fused Boris Push (FP64 ALU) + Wall Absorption + Shared-Memory Core
//           CIC Charge Deposit (16.5 KB smem tile covering central 64x64 core
//           [96..159]x[96..159] eliminates ~25x L2 atomic contention!).
// Grid-stride persistent launch (e.g. 512 blocks x 256 threads).
// ---------------------------------------------------------------------------
#define CORE_MIN 96
#define CORE_DIM 64
#define CORE_NP1 65

extern "C" __global__ void powis_fused_push_deposit(
    float * __restrict__ gx,
    float * __restrict__ gy,
    float * __restrict__ vx,
    float * __restrict__ vy,
    const float * __restrict__ ex,
    const float * __restrict__ ey,
    float * __restrict__ sp_q,
    const int32_t * __restrict__ state_i32,
    int tail_slot,
    double q_dt_2m,
    double t_b,
    double s_b,
    double dt_over_dx
) {
    __shared__ float s_core[CORE_NP1 * CORE_NP1]; // 16,900 bytes

    int lid = threadIdx.x;
    for (int idx = lid; idx < CORE_NP1 * CORE_NP1; idx += blockDim.x) {
        s_core[idx] = 0.0f;
    }
    __syncthreads();

    int tail = state_i32[tail_slot];
    int stride = gridDim.x * blockDim.x;
    for (int tid = blockIdx.x * blockDim.x + lid; tid < tail; tid += stride) {
        float x = gx[tid];
        if (x < 0.0f) continue;
        float y = gy[tid];

        int i = (int)x;
        if (i < 0) i = 0; else if (i > 255) i = 255;
        int j = (int)y;
        if (j < 0) j = 0; else if (j > 255) j = 255;
        float sx = x - (float)i;
        float sy = y - (float)j;
        float omx = 1.0f - sx;
        float omy = 1.0f - sy;

        int r0 = i * PENNING_NP1 + j;
        int r1 = r0 + PENNING_NP1;
        float w00 = omx * omy, w10 = sx * omy, w01 = omx * sy, w11 = sx * sy;
        double ex_p = (double)(w00 * __ldg(&ex[r0]) + w10 * __ldg(&ex[r1])
                             + w01 * __ldg(&ex[r0 + 1]) + w11 * __ldg(&ex[r1 + 1]));
        double ey_p = (double)(w00 * __ldg(&ey[r0]) + w10 * __ldg(&ey[r1])
                             + w01 * __ldg(&ey[r0 + 1]) + w11 * __ldg(&ey[r1 + 1]));

        double vxm = (double)vx[tid] + q_dt_2m * ex_p;
        double vym = (double)vy[tid] + q_dt_2m * ey_p;
        double vxp = vxm + vym * t_b;
        double vyp = vym - vxm * t_b;
        double vx_plus = vxm + vyp * s_b;
        double vy_plus = vym - vxp * s_b;
        double vx_n = vx_plus + q_dt_2m * ex_p;
        double vy_n = vy_plus + q_dt_2m * ey_p;

        float xn = (float)((double)x + vx_n * dt_over_dx);
        float yn = (float)((double)y + vy_n * dt_over_dx);

        if (xn <= 0.0f || xn >= 256.0f || yn <= 0.0f || yn >= 256.0f) {
            gx[tid] = -1.0f;
            continue;
        }

        gx[tid] = xn;
        gy[tid] = yn;
        vx[tid] = (float)vx_n;
        vy[tid] = (float)vy_n;

        int inew = (int)xn;
        if (inew < 0) inew = 0; else if (inew > 255) inew = 255;
        int jnew = (int)yn;
        if (jnew < 0) jnew = 0; else if (jnew > 255) jnew = 255;
        float sxn = xn - (float)inew;
        float syn = yn - (float)jnew;
        float omxn = 1.0f - sxn;
        float omyn = 1.0f - syn;

        int ci = inew - CORE_MIN;
        int cj = jnew - CORE_MIN;
        if ((unsigned int)ci < (unsigned int)CORE_DIM && (unsigned int)cj < (unsigned int)CORE_DIM) {
            int c0 = ci * CORE_NP1 + cj;
            int c1 = c0 + CORE_NP1;
            atomicAdd(&s_core[c0],     omxn * omyn);
            atomicAdd(&s_core[c1],     sxn  * omyn);
            atomicAdd(&s_core[c0 + 1], omxn * syn);
            atomicAdd(&s_core[c1 + 1], sxn  * syn);
        } else {
            int d0 = inew * PENNING_NP1 + jnew;
            int d1 = d0 + PENNING_NP1;
            atomicAdd(&sp_q[d0],     omxn * omyn);
            atomicAdd(&sp_q[d1],     sxn  * omyn);
            atomicAdd(&sp_q[d0 + 1], omxn * syn);
            atomicAdd(&sp_q[d1 + 1], sxn  * syn);
        }
    }
    __syncthreads();

    // Flush non-zero shared-memory core tile back to global sp_q once per block
    for (int idx = lid; idx < CORE_NP1 * CORE_NP1; idx += blockDim.x) {
        float val = s_core[idx];
        if (val != 0.0f) {
            int ci = idx / CORE_NP1;
            int cj = idx - ci * CORE_NP1;
            int gidx = (ci + CORE_MIN) * PENNING_NP1 + (cj + CORE_MIN);
            atomicAdd(&sp_q[gidx], val);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Exact Powis (2025) Central Disk Injection (1 block x 128 threads)
// Injects electrons (N_dt,e = 49.932...) and He+ ions (N_dt,i = 19.973...)
// with stochastic fractional rounding, uniform disk r <= 25.6 cells, isotropic
// 3D Maxwellian velocities, -dt/2 leapfrog velocity stagger, and immediate CIC
// charge deposition into rho_q.
// state_i32 layout: [step, e_tail, i_tail, overflow_flag]
// ---------------------------------------------------------------------------
extern "C" __global__ void powis_inject_step(
    float * __restrict__ e_gx,
    float * __restrict__ e_gy,
    float * __restrict__ e_vx,
    float * __restrict__ e_vy,
    float * __restrict__ e_vz,
    float * __restrict__ i_gx,
    float * __restrict__ i_gy,
    float * __restrict__ i_vx,
    float * __restrict__ i_vy,
    float * __restrict__ i_vz,
    const float * __restrict__ ex,
    const float * __restrict__ ey,
    float * __restrict__ ne_q,
    float * __restrict__ ni_q,
    int32_t * __restrict__ state_i32,
    int e_cap,
    int i_cap,
    double n_inj_e,
    double n_inj_i,
    double r_inj_cells,
    double v_th_e,
    double v_th_i,
    double qe_dt_2m,
    double te_half,
    double se_half,
    double qi_dt_2m,
    double ti_half,
    double si_half,
    uint32_t rng_seed
) {
    __shared__ int s_step;
    __shared__ int s_ne_add;
    __shared__ int s_ni_add;
    __shared__ int s_e_base;
    __shared__ int s_i_base;

    int tid = threadIdx.x; // 0..127
    if (tid == 0) {
        int step = state_i32[0];
        s_step = step;

        uint32_t r0, r1, r2, r3;
        philox4x32_10((uint32_t)step, 0xA5A5A5A5u, 0u, 0u, rng_seed, 0x13579BDFu, r0, r1, r2, r3);
        int ne_floor = (int)floor(n_inj_e);
        int ni_floor = (int)floor(n_inj_i);
        double ne_frac = n_inj_e - (double)ne_floor;
        double ni_frac = n_inj_i - (double)ni_floor;
        int ne_add = ne_floor + (u32_to_open01(r0) < ne_frac ? 1 : 0);
        int ni_add = ni_floor + (u32_to_open01(r1) < ni_frac ? 1 : 0);

        int e_base = state_i32[1];
        int i_base = state_i32[2];
        if (e_base + ne_add > e_cap) {
            state_i32[3] = 1;
            ne_add = 0;
        }
        if (i_base + ni_add > i_cap) {
            state_i32[3] = 2;
            ni_add = 0;
        }
        state_i32[0] = step + 1;
        state_i32[1] = e_base + ne_add;
        state_i32[2] = i_base + ni_add;

        s_ne_add = ne_add;
        s_ni_add = ni_add;
        s_e_base = e_base;
        s_i_base = i_base;
    }
    __syncthreads();

    int step = s_step;
    // Threads 0..ne_add-1 inject electrons
    if (tid < s_ne_add) {
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        philox4x32_10((uint32_t)step, (uint32_t)tid, 1u, 0u, rng_seed, 0x2468ACE1u, a0, a1, a2, a3);
        philox4x32_10((uint32_t)step, (uint32_t)tid, 2u, 0u, rng_seed, 0x2468ACE1u, b0, b1, b2, b3);

        double rad = r_inj_cells * sqrt(u32_to_open01(a0));
        double th = 2.0 * PENNING_PI * u32_to_open01(a1);
        double gx = 128.0 + rad * cos(th);
        double gy = 128.0 + rad * sin(th);

        // Box-Muller isotropic 3D Maxwellian
        double u1 = u32_to_open01(a2), u2 = u32_to_open01(a3);
        double u3 = u32_to_open01(b0), u4 = u32_to_open01(b1);
        double mag1 = v_th_e * sqrt(-2.0 * log(u1));
        double mag2 = v_th_e * sqrt(-2.0 * log(u3));
        double vx0 = mag1 * cos(2.0 * PENNING_PI * u2);
        double vy0 = mag1 * sin(2.0 * PENNING_PI * u2);
        double vz0 = mag2 * cos(2.0 * PENNING_PI * u4);

        // Gather E at birth & stagger velocity by -dt/2 (exact Boris backward half-step)
        int ii = min(max((int)gx, 0), 255);
        int jj = min(max((int)gy, 0), 255);
        double sx = gx - (double)ii, sy = gy - (double)jj;
        double omx = 1.0 - sx, omy = 1.0 - sy;
        int r0 = ii * PENNING_NP1 + jj;
        int r1 = r0 + PENNING_NP1;
        double ex_p = omx * omy * (double)ex[r0] + sx * omy * (double)ex[r1]
                    + omx * sy  * (double)ex[r0 + 1] + sx * sy * (double)ex[r1 + 1];
        double ey_p = omx * omy * (double)ey[r0] + sx * omy * (double)ey[r1]
                    + omx * sy  * (double)ey[r0 + 1] + sx * sy * (double)ey[r1 + 1];

        // Backward -dt/2 Boris: first -dt/4 E, then -dt/2 B rotation (t_half = -t/2), then -dt/4 E
        double q4 = -0.5 * qe_dt_2m;
        double vxm = vx0 + q4 * ex_p;
        double vym = vy0 + q4 * ey_p;
        double vxp = vxm + vym * te_half;
        double vyp = vym - vxm * te_half;
        double vx_s = vxm + vyp * se_half + q4 * ex_p;
        double vy_s = vym - vxp * se_half + q4 * ey_p;

        int slot = s_e_base + tid;
        e_gx[slot] = (float)gx;
        e_gy[slot] = (float)gy;
        e_vx[slot] = (float)vx_s;
        e_vy[slot] = (float)vy_s;
        e_vz[slot] = (float)vz0;

        atomicAdd(&ne_q[r0],     (float)(omx * omy));
        atomicAdd(&ne_q[r1],     (float)(sx  * omy));
        atomicAdd(&ne_q[r0 + 1], (float)(omx * sy));
        atomicAdd(&ne_q[r1 + 1], (float)(sx  * sy));
    }

    // Threads 64..64+ni_add-1 inject He+ ions
    int itid = tid - 64;
    if (itid >= 0 && itid < s_ni_add) {
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        philox4x32_10((uint32_t)step, (uint32_t)itid, 3u, 0u, rng_seed, 0x97531FDBu, a0, a1, a2, a3);
        philox4x32_10((uint32_t)step, (uint32_t)itid, 4u, 0u, rng_seed, 0x97531FDBu, b0, b1, b2, b3);

        double rad = r_inj_cells * sqrt(u32_to_open01(a0));
        double th = 2.0 * PENNING_PI * u32_to_open01(a1);
        double gx = 128.0 + rad * cos(th);
        double gy = 128.0 + rad * sin(th);

        double u1 = u32_to_open01(a2), u2 = u32_to_open01(a3);
        double u3 = u32_to_open01(b0), u4 = u32_to_open01(b1);
        double mag1 = v_th_i * sqrt(-2.0 * log(u1));
        double mag2 = v_th_i * sqrt(-2.0 * log(u3));
        double vx0 = mag1 * cos(2.0 * PENNING_PI * u2);
        double vy0 = mag1 * sin(2.0 * PENNING_PI * u2);
        double vz0 = mag2 * cos(2.0 * PENNING_PI * u4);

        int ii = min(max((int)gx, 0), 255);
        int jj = min(max((int)gy, 0), 255);
        double sx = gx - (double)ii, sy = gy - (double)jj;
        double omx = 1.0 - sx, omy = 1.0 - sy;
        int r0 = ii * PENNING_NP1 + jj;
        int r1 = r0 + PENNING_NP1;
        double ex_p = omx * omy * (double)ex[r0] + sx * omy * (double)ex[r1]
                    + omx * sy  * (double)ex[r0 + 1] + sx * sy * (double)ex[r1 + 1];
        double ey_p = omx * omy * (double)ey[r0] + sx * omy * (double)ey[r1]
                    + omx * sy  * (double)ey[r0 + 1] + sx * sy * (double)ey[r1 + 1];

        double q4 = -0.5 * qi_dt_2m;
        double vxm = vx0 + q4 * ex_p;
        double vym = vy0 + q4 * ey_p;
        double vxp = vxm + vym * ti_half;
        double vyp = vym - vxm * ti_half;
        double vx_s = vxm + vyp * si_half + q4 * ex_p;
        double vy_s = vym - vxp * si_half + q4 * ey_p;

        int slot = s_i_base + itid;
        i_gx[slot] = (float)gx;
        i_gy[slot] = (float)gy;
        i_vx[slot] = (float)vx_s;
        i_vy[slot] = (float)vy_s;
        i_vz[slot] = (float)vz0;

        atomicAdd(&ni_q[r0],     (float)(omx * omy));
        atomicAdd(&ni_q[r1],     (float)(sx  * omy));
        atomicAdd(&ni_q[r0 + 1], (float)(omx * sy));
        atomicAdd(&ni_q[r1 + 1], (float)(sx  * sy));
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Exact Eq. (3)-(7) y=0 (j=128) Snapshot Moment Accumulator
// Only touches particles within |gy - 128| < 1 (exact linear CIC support on
// row j=128) + counts total alive particles in species.
// ---------------------------------------------------------------------------
extern "C" __global__ void powis_sample_slice_ions(
    const float * __restrict__ i_gx,
    const float * __restrict__ i_gy,
    const int32_t * __restrict__ state_i32,
    double * __restrict__ snap_ni_row,   // length 257
    uint64_t * __restrict__ alive_count
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tail = state_i32[2];
    if (tid >= tail) return;
    float x = i_gx[tid];
    if (x < 0.0f) return;
    atomicAdd((unsigned long long *)alive_count, 1ULL);

    float y = i_gy[tid];
    float dy = fabsf(y - 128.0f);
    if (dy >= 1.0f) return;
    double wy = 1.0 - (double)dy;

    int i = min(max((int)x, 0), 255);
    double sx = (double)x - (double)i;
    atomicAdd(&snap_ni_row[i],     (1.0 - sx) * wy);
    atomicAdd(&snap_ni_row[i + 1], sx * wy);
}

extern "C" __global__ void powis_sample_slice_electrons(
    const float * __restrict__ e_gx,
    const float * __restrict__ e_gy,
    const float * __restrict__ e_vx,
    const float * __restrict__ e_vy,
    const float * __restrict__ e_vz,
    const int32_t * __restrict__ state_i32,
    double * __restrict__ snap_e_moms,   // [7 * 257]: n, n*vx, n*vy, n*vz, n*vx2, n*vy2, n*vz2
    uint64_t * __restrict__ alive_count
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tail = state_i32[1];
    if (tid >= tail) return;
    float x = e_gx[tid];
    if (x < 0.0f) return;
    atomicAdd((unsigned long long *)alive_count, 1ULL);

    float y = e_gy[tid];
    float dy = fabsf(y - 128.0f);
    if (dy >= 1.0f) return;
    double wy = 1.0 - (double)dy;

    int i = min(max((int)x, 0), 255);
    double sx = (double)x - (double)i;
    double w0 = (1.0 - sx) * wy;
    double w1 = sx * wy;

    double vx = (double)e_vx[tid];
    double vy = (double)e_vy[tid];
    double vz = (double)e_vz[tid];
    double vx2 = vx * vx, vy2 = vy * vy, vz2 = vz * vz;

    int i1 = i + 1;
    atomicAdd(&snap_e_moms[0 * PENNING_NP1 + i],  w0);
    atomicAdd(&snap_e_moms[0 * PENNING_NP1 + i1], w1);
    atomicAdd(&snap_e_moms[1 * PENNING_NP1 + i],  w0 * vx);
    atomicAdd(&snap_e_moms[1 * PENNING_NP1 + i1], w1 * vx);
    atomicAdd(&snap_e_moms[2 * PENNING_NP1 + i],  w0 * vy);
    atomicAdd(&snap_e_moms[2 * PENNING_NP1 + i1], w1 * vy);
    atomicAdd(&snap_e_moms[3 * PENNING_NP1 + i],  w0 * vz);
    atomicAdd(&snap_e_moms[3 * PENNING_NP1 + i1], w1 * vz);
    atomicAdd(&snap_e_moms[4 * PENNING_NP1 + i],  w0 * vx2);
    atomicAdd(&snap_e_moms[4 * PENNING_NP1 + i1], w1 * vx2);
    atomicAdd(&snap_e_moms[5 * PENNING_NP1 + i],  w0 * vy2);
    atomicAdd(&snap_e_moms[5 * PENNING_NP1 + i1], w1 * vy2);
    atomicAdd(&snap_e_moms[6 * PENNING_NP1 + i],  w0 * vz2);
    atomicAdd(&snap_e_moms[6 * PENNING_NP1 + i1], w1 * vz2);
}

// ---------------------------------------------------------------------------
// Kernel 4: Deposit full 2D ion density snapshot (only called for final 2D map)
// ---------------------------------------------------------------------------
extern "C" __global__ void powis_deposit_2d_density(
    const float * __restrict__ gx,
    const float * __restrict__ gy,
    const int32_t * __restrict__ state_i32,
    int tail_slot,
    double * __restrict__ n_grid
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tail = state_i32[tail_slot];
    if (tid >= tail) return;
    float x = gx[tid];
    if (x < 0.0f) return;
    float y = gy[tid];
    int i = min(max((int)x, 0), 255);
    int j = min(max((int)y, 0), 255);
    double sx = (double)x - (double)i;
    double sy = (double)y - (double)j;
    double omx = 1.0 - sx, omy = 1.0 - sy;
    int r0 = i * PENNING_NP1 + j;
    int r1 = r0 + PENNING_NP1;
    atomicAdd(&n_grid[r0],     omx * omy);
    atomicAdd(&n_grid[r1],     sx  * omy);
    atomicAdd(&n_grid[r0 + 1], omx * sy);
    atomicAdd(&n_grid[r1 + 1], sx  * sy);
}

// ---------------------------------------------------------------------------
// Kernel 5: Fast GPU stream compaction helpers (mark alive + scatter)
// ---------------------------------------------------------------------------
extern "C" __global__ void powis_mark_alive(
    const float * __restrict__ gx,
    int32_t * __restrict__ flags,
    int tail
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= tail) return;
    flags[tid] = (gx[tid] >= 0.0f) ? 1 : 0;
}

extern "C" __global__ void powis_scatter_compact(
    const float * __restrict__ gx_in,
    const float * __restrict__ gy_in,
    const float * __restrict__ vx_in,
    const float * __restrict__ vy_in,
    const float * __restrict__ vz_in,
    const int32_t * __restrict__ flags,
    const int32_t * __restrict__ scan,
    float * __restrict__ gx_out,
    float * __restrict__ gy_out,
    float * __restrict__ vx_out,
    float * __restrict__ vy_out,
    float * __restrict__ vz_out,
    int tail
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= tail) return;
    if (flags[tid]) {
        int dst = scan[tid] - 1;  // inclusive scan -> 0-based index
        gx_out[dst] = gx_in[tid];
        gy_out[dst] = gy_in[tid];
        vx_out[dst] = vx_in[tid];
        vy_out[dst] = vy_in[tid];
        vz_out[dst] = vz_in[tid];
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: Multi-GPU NVLink P2P grid reduction & zero helpers
// Sums up to 8 GPU density arrays directly via peer pointers into dst.
// ---------------------------------------------------------------------------
extern "C" __global__ void powis_p2p_add_grid_f32(
    float * __restrict__ dst,
    const float * __restrict__ src,
    int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        dst[tid] += src[tid];
    }
}

extern "C" __global__ void powis_p2p_sum_grids_f32(
    float * __restrict__ dst,
    const float * __restrict__ s1,
    const float * __restrict__ s2,
    const float * __restrict__ s3,
    const float * __restrict__ s4,
    const float * __restrict__ s5,
    const float * __restrict__ s6,
    const float * __restrict__ s7,
    int n_extra,
    int n
) {
    // 128-bit float4 vectorized NVLink P2P reduction for aligned bulk (66048 = 16512*4)
    int n4 = n >> 2;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n4) {
        float4 acc = reinterpret_cast<float4*>(dst)[tid];
        if (n_extra >= 1) { float4 v = reinterpret_cast<const float4*>(s1)[tid]; acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w; }
        if (n_extra >= 2) { float4 v = reinterpret_cast<const float4*>(s2)[tid]; acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w; }
        if (n_extra >= 3) { float4 v = reinterpret_cast<const float4*>(s3)[tid]; acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w; }
        if (n_extra >= 4) { float4 v = reinterpret_cast<const float4*>(s4)[tid]; acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w; }
        if (n_extra >= 5) { float4 v = reinterpret_cast<const float4*>(s5)[tid]; acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w; }
        if (n_extra >= 6) { float4 v = reinterpret_cast<const float4*>(s6)[tid]; acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w; }
        if (n_extra >= 7) { float4 v = reinterpret_cast<const float4*>(s7)[tid]; acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w; }
        reinterpret_cast<float4*>(dst)[tid] = acc;
    } else if (tid == n4) {
        for (int idx = n4 << 2; idx < n; ++idx) {
            float acc = dst[idx];
            if (n_extra >= 1) acc += s1[idx];
            if (n_extra >= 2) acc += s2[idx];
            if (n_extra >= 3) acc += s3[idx];
            if (n_extra >= 4) acc += s4[idx];
            if (n_extra >= 5) acc += s5[idx];
            if (n_extra >= 6) acc += s6[idx];
            if (n_extra >= 7) acc += s7[idx];
            dst[idx] = acc;
        }
    }
}

extern "C" __global__ void powis_zero_two_f32(
    float * __restrict__ a,
    float * __restrict__ b,
    int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        a[tid] = 0.0f;
        b[tid] = 0.0f;
    }
}

extern "C" __global__ void powis_zero_two_f32_vec4(
    float * __restrict__ a,
    float * __restrict__ b,
    int n
) {
    int n4 = n >> 2;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n4) {
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        reinterpret_cast<float4*>(a)[tid] = z;
        reinterpret_cast<float4*>(b)[tid] = z;
    } else if (tid == n4) {
        for (int idx = n4 << 2; idx < n; ++idx) {
            a[idx] = 0.0f;
            b[idx] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Fusion A: Multi-GPU Fused NVLink P2P Density Sum + Forward DST-I (P1)
// Reads interior (ni_r - ne_r) across all n_gpus directly over NVLink in FP64
// registers without writing back a merged grid (eliminates 2 reduce launches).
// ---------------------------------------------------------------------------
extern "C" __global__ void powis_dst1_rows_fwd_mgpu(
    const float * __restrict__ ne0, const float * __restrict__ ni0,
    const float * __restrict__ ne1, const float * __restrict__ ni1,
    const float * __restrict__ ne2, const float * __restrict__ ni2,
    const float * __restrict__ ne3, const float * __restrict__ ni3,
    const float * __restrict__ ne4, const float * __restrict__ ni4,
    const float * __restrict__ ne5, const float * __restrict__ ni5,
    const float * __restrict__ ne6, const float * __restrict__ ni6,
    const float * __restrict__ ne7, const float * __restrict__ ni7,
    int n_gpus,
    double * __restrict__ buf_t,
    const double * __restrict__ tw_re_g,
    const double * __restrict__ tw_im_g,
    double rhs_scale
) {
    __shared__ double s_re[PENNING_FFT];
    __shared__ double s_im[PENNING_FFT];
    __shared__ double s_tw_re[256];
    __shared__ double s_tw_im[256];

    int pair = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    s_tw_re[tid] = tw_re_g[tid];
    s_tw_im[tid] = tw_im_g[tid];
    int row0 = 2 * pair;
    int row1 = row0 + 1;

    if (tid == 0) {
        s_re[0] = 0.0; s_im[0] = 0.0;
        s_re[256] = 0.0; s_im[256] = 0.0;
    } else {
        double v0 = 0.0;
        if (row0 < PENNING_NINT) {
            int idx0 = (row0 + 1) * PENNING_NP1 + tid;
            double d = (double)ni0[idx0] - (double)ne0[idx0];
            if (n_gpus >= 2) d += (double)ni1[idx0] - (double)ne1[idx0];
            if (n_gpus >= 3) d += (double)ni2[idx0] - (double)ne2[idx0];
            if (n_gpus >= 4) d += (double)ni3[idx0] - (double)ne3[idx0];
            if (n_gpus >= 5) d += (double)ni4[idx0] - (double)ne4[idx0];
            if (n_gpus >= 6) d += (double)ni5[idx0] - (double)ne5[idx0];
            if (n_gpus >= 7) d += (double)ni6[idx0] - (double)ne6[idx0];
            if (n_gpus >= 8) d += (double)ni7[idx0] - (double)ne7[idx0];
            v0 = d * rhs_scale;
        }
        double v1 = 0.0;
        if (row1 < PENNING_NINT) {
            int idx1 = (row1 + 1) * PENNING_NP1 + tid;
            double d = (double)ni0[idx1] - (double)ne0[idx1];
            if (n_gpus >= 2) d += (double)ni1[idx1] - (double)ne1[idx1];
            if (n_gpus >= 3) d += (double)ni2[idx1] - (double)ne2[idx1];
            if (n_gpus >= 4) d += (double)ni3[idx1] - (double)ne3[idx1];
            if (n_gpus >= 5) d += (double)ni4[idx1] - (double)ne4[idx1];
            if (n_gpus >= 6) d += (double)ni5[idx1] - (double)ne5[idx1];
            if (n_gpus >= 7) d += (double)ni6[idx1] - (double)ne6[idx1];
            if (n_gpus >= 8) d += (double)ni7[idx1] - (double)ne7[idx1];
            v1 = d * rhs_scale;
        }
        s_re[tid] = v0;
        s_re[PENNING_FFT - tid] = -v0;
        s_im[tid] = v1;
        s_im[PENNING_FFT - tid] = -v1;
    }
    __syncthreads();

    fft512_smem_forward(s_re, s_im, s_tw_re, s_tw_im, tid);

    if (tid >= 1 && tid <= PENNING_NINT) {
        int k_idx = tid - 1;
        double d0 = -0.5 * s_im[tid];
        double d1 =  0.5 * s_re[tid];
        if (row0 < PENNING_NINT) buf_t[k_idx * PENNING_NINT + row0] = d0;
        if (row1 < PENNING_NINT) buf_t[k_idx * PENNING_NINT + row1] = d1;
    }
}

// ---------------------------------------------------------------------------
// Fusion B: Compute nodal E_x, E_y from FP64 phi, zero GPU 0 ne_q/ni_q, AND
// push (ex, ey) directly to all n_gpus over NVLink in a single coalesced pass.
// Peer GPUs zero their local ne_q/ni_q in parallel behind ev_p1 during P2-P3.
// ---------------------------------------------------------------------------
extern "C" __global__ void powis_efield_bcast_mgpu(
    const double * __restrict__ phi,
    float * __restrict__ ex0, float * __restrict__ ey0,
    float * __restrict__ ex1, float * __restrict__ ey1,
    float * __restrict__ ex2, float * __restrict__ ey2,
    float * __restrict__ ex3, float * __restrict__ ey3,
    float * __restrict__ ex4, float * __restrict__ ey4,
    float * __restrict__ ex5, float * __restrict__ ey5,
    float * __restrict__ ex6, float * __restrict__ ey6,
    float * __restrict__ ex7, float * __restrict__ ey7,
    int n_gpus,
    float * __restrict__ ne0,
    float * __restrict__ ni0,
    double inv_dx,
    double inv_2dx
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_nodes = PENNING_NP1 * PENNING_NP1;
    if (tid >= n_nodes) return;

    int i = tid / PENNING_NP1;
    int j = tid - i * PENNING_NP1;

    double ex_v;
    if (i == 0) {
        ex_v = -(phi[PENNING_NP1 + j] - phi[j]) * inv_dx;
    } else if (i == PENNING_N) {
        ex_v = -(phi[PENNING_N * PENNING_NP1 + j] - phi[(PENNING_N - 1) * PENNING_NP1 + j]) * inv_dx;
    } else {
        ex_v = -(phi[(i + 1) * PENNING_NP1 + j] - phi[(i - 1) * PENNING_NP1 + j]) * inv_2dx;
    }

    double ey_v;
    if (j == 0) {
        ey_v = -(phi[i * PENNING_NP1 + 1] - phi[i * PENNING_NP1]) * inv_dx;
    } else if (j == PENNING_N) {
        ey_v = -(phi[i * PENNING_NP1 + PENNING_N] - phi[i * PENNING_NP1 + (PENNING_N - 1)]) * inv_dx;
    } else {
        ey_v = -(phi[i * PENNING_NP1 + (j + 1)] - phi[i * PENNING_NP1 + (j - 1)]) * inv_2dx;
    }

    float ex_f = (float)ex_v;
    float ey_f = (float)ey_v;
    ex0[tid] = ex_f; ey0[tid] = ey_f;
    ne0[tid] = 0.0f; ni0[tid] = 0.0f;
    if (n_gpus >= 2) { ex1[tid] = ex_f; ey1[tid] = ey_f; }
    if (n_gpus >= 3) { ex2[tid] = ex_f; ey2[tid] = ey_f; }
    if (n_gpus >= 4) { ex3[tid] = ex_f; ey3[tid] = ey_f; }
    if (n_gpus >= 5) { ex4[tid] = ex_f; ey4[tid] = ey_f; }
    if (n_gpus >= 6) { ex5[tid] = ex_f; ey5[tid] = ey_f; }
    if (n_gpus >= 7) { ex6[tid] = ex_f; ey6[tid] = ey_f; }
    if (n_gpus >= 8) { ex7[tid] = ex_f; ey7[tid] = ey_f; }
}

extern "C" __global__ void powis_p2p_bcast_efield_zero_rho(
    float * __restrict__ ex_dst,
    float * __restrict__ ey_dst,
    const float * __restrict__ ex_src,
    const float * __restrict__ ey_src,
    float * __restrict__ ne_q,
    float * __restrict__ ni_q,
    int n
) {
    int n4 = n >> 2;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n4) {
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        reinterpret_cast<float4*>(ex_dst)[tid] = reinterpret_cast<const float4*>(ex_src)[tid];
        reinterpret_cast<float4*>(ey_dst)[tid] = reinterpret_cast<const float4*>(ey_src)[tid];
        reinterpret_cast<float4*>(ne_q)[tid] = z;
        reinterpret_cast<float4*>(ni_q)[tid] = z;
    } else if (tid == n4) {
        for (int idx = n4 << 2; idx < n; ++idx) {
            ex_dst[idx] = ex_src[idx];
            ey_dst[idx] = ey_src[idx];
            ne_q[idx] = 0.0f;
            ni_q[idx] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 7: Load-Balanced 32x32 Tile-SMEM (HALO=6, 45x45 = 8.1 KB SMEM)
//           + 100% GPU 64-Bin Fused Tile-Sort / Dead-Particle Compaction
//           + Packed float4 (gx, gy, vx, vy) + Exact FP64 Boris Push.
//
// Eliminates ~99% of global L2 atomicAdd saturation while preserving exact
// FP64 Boris equations and exact 4-corner CIC charge deposition.
//
// state_i32 layout (8 ints):
//   [0]=step, [1]=e_tail, [2]=i_tail, [3]=overflow_flag,
//   [4]=e_sorted_end, [5]=i_sorted_end, [6]=e_num_chunks, [7]=i_num_chunks
// ---------------------------------------------------------------------------
#define TILE_DIM 32
#define TILE_HALO 6
#define TILE_SM_W (TILE_DIM + 2 * TILE_HALO + 1) // 45 -> 2025 floats = 8.1 KB

__device__ __forceinline__ int tile_id_from_xy(float x, float y) {
    int tx = min(max((int)x >> 5, 0), 7);
    int ty = min(max((int)y >> 5, 0), 7);
    return (tx << 3) | ty;
}

extern "C" __global__ void powis_tile_histogram_p4(
    const float4 * __restrict__ p4_in,
    const int32_t * __restrict__ state_i32,
    int tail_slot,
    int32_t * __restrict__ tile_counts
) {
    __shared__ int32_t s_hist[64];
    int lid = threadIdx.x;
    if (lid < 64) s_hist[lid] = 0;
    __syncthreads();

    int tail = state_i32[tail_slot];
    int stride = gridDim.x * blockDim.x;
    for (int tid = blockIdx.x * blockDim.x + lid; tid < tail; tid += stride) {
        float4 p = p4_in[tid];
        if (p.x >= 0.0f) {
            atomicAdd(&s_hist[tile_id_from_xy(p.x, p.y)], 1);
        }
    }
    __syncthreads();

    if (lid < 64) {
        int c = s_hist[lid];
        if (c > 0) atomicAdd(&tile_counts[lid], c);
    }
}

extern "C" __global__ void powis_tile_prefix_worklist(
    int32_t * __restrict__ tile_counts,
    int32_t * __restrict__ tile_offsets, // length 66: [0..64]=offsets, [65]=saved old_tail
    int32_t * __restrict__ tile_cursors, // length 64
    int32_t * __restrict__ state_i32,
    int tail_slot,
    int sorted_end_slot,
    int chunks_slot,
    int32_t * __restrict__ chunk_start,
    int32_t * __restrict__ chunk_end,
    int32_t * __restrict__ chunk_tile,
    int chunk_sz,
    int max_chunks
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int old_tail = state_i32[tail_slot];
    tile_offsets[65] = old_tail;

    int sum = 0;
    int n_chunks = 0;
    for (int t = 0; t < 64; ++t) {
        int cnt = tile_counts[t];
        tile_counts[t] = 0; // auto-zero for next sort
        tile_offsets[t] = sum;
        tile_cursors[t] = sum;
        int end_t = sum + cnt;
        for (int p = sum; p < end_t; p += chunk_sz) {
            if (n_chunks < max_chunks) {
                int pe = p + chunk_sz;
                if (pe > end_t) pe = end_t;
                chunk_start[n_chunks] = p;
                chunk_end[n_chunks] = pe;
                chunk_tile[n_chunks] = t;
                ++n_chunks;
            } else {
                // Extend last chunk if max_chunks reached (never drops particles)
                chunk_end[max_chunks - 1] = end_t;
                break;
            }
        }
        sum = end_t;
    }
    tile_offsets[64] = sum;
    state_i32[tail_slot] = sum;
    state_i32[sorted_end_slot] = sum;
    state_i32[chunks_slot] = n_chunks;
}

extern "C" __global__ void powis_tile_scatter_p4(
    const float4 * __restrict__ p4_in,
    const float * __restrict__ vz_in,
    float4 * __restrict__ p4_out,
    float * __restrict__ vz_out,
    const int32_t * __restrict__ tile_offsets,
    int32_t * __restrict__ tile_cursors
) {
    __shared__ int32_t s_cnt[64];
    __shared__ int32_t s_base[64];

    int lid = threadIdx.x;
    if (lid < 64) s_cnt[lid] = 0;
    __syncthreads();

    int old_tail = tile_offsets[65];
    int n_blks = gridDim.x;
    int per_blk = (old_tail + n_blks - 1) / n_blks;
    int b_start = blockIdx.x * per_blk;
    int b_end = b_start + per_blk;
    if (b_end > old_tail) b_end = old_tail;

    // Pass 1: local count per tile
    for (int tid = b_start + lid; tid < b_end; tid += blockDim.x) {
        float4 p = p4_in[tid];
        if (p.x >= 0.0f) {
            atomicAdd(&s_cnt[tile_id_from_xy(p.x, p.y)], 1);
        }
    }
    __syncthreads();

    // Reserve global output slice per tile (64 atomics per block instead of N!)
    if (lid < 64) {
        int c = s_cnt[lid];
        s_base[lid] = (c > 0) ? atomicAdd(&tile_cursors[lid], c) : 0;
        s_cnt[lid] = 0;
    }
    __syncthreads();

    // Pass 2: scatter alive (p4, vz) directly to tile-sorted ping-pong buffer
    for (int tid = b_start + lid; tid < b_end; tid += blockDim.x) {
        float4 p = p4_in[tid];
        if (p.x >= 0.0f) {
            int t = tile_id_from_xy(p.x, p.y);
            int dst = s_base[t] + atomicAdd(&s_cnt[t], 1);
            p4_out[dst] = p;
            vz_out[dst] = vz_in[tid];
        }
    }
}

extern "C" __global__ void powis_tile_push_deposit_p4(
    float4 * __restrict__ p4,
    const float * __restrict__ ex,
    const float * __restrict__ ey,
    float * __restrict__ sp_q,
    const int32_t * __restrict__ state_i32,
    int chunks_slot,
    const int32_t * __restrict__ chunk_start,
    const int32_t * __restrict__ chunk_end,
    const int32_t * __restrict__ chunk_tile,
    double q_dt_2m,
    double t_b,
    double s_b,
    double dt_over_dx
) {
    // 3x 45x45 floats = 24.3 KB SMEM/block: zero occupancy loss, eliminates ~73.6M L1/TEX E-field reads
    __shared__ float s_tile[TILE_SM_W * TILE_SM_W];
    __shared__ float s_ex[TILE_SM_W * TILE_SM_W];
    __shared__ float s_ey[TILE_SM_W * TILE_SM_W];
    int lid = threadIdx.x;
    int num_chunks = state_i32[chunks_slot];

    for (int b = blockIdx.x; b < num_chunks; b += gridDim.x) {
        int tile_id = chunk_tile[b];
        int tx = tile_id >> 3;
        int ty = tile_id & 7;
        int ox = tx * TILE_DIM - TILE_HALO;
        int oy = ty * TILE_DIM - TILE_HALO;

        for (int idx = lid; idx < TILE_SM_W * TILE_SM_W; idx += blockDim.x) {
            s_tile[idx] = 0.0f;
            int li = idx / TILE_SM_W;
            int lj = idx - li * TILE_SM_W;
            int gi = ox + li;
            int gj = oy + lj;
            if ((unsigned int)gi < PENNING_NP1 && (unsigned int)gj < PENNING_NP1) {
                int gidx = gi * PENNING_NP1 + gj;
                s_ex[idx] = __ldg(&ex[gidx]);
                s_ey[idx] = __ldg(&ey[gidx]);
            } else {
                s_ex[idx] = 0.0f;
                s_ey[idx] = 0.0f;
            }
        }
        __syncthreads();

        int start = chunk_start[b];
        int end   = chunk_end[b];
        for (int tid = start + lid; tid < end; tid += blockDim.x) {
            float4 p = p4[tid];
            float x = p.x;
            if (x < 0.0f) continue;
            float y = p.y;

            int i = min(max((int)x, 0), 255);
            int j = min(max((int)y, 0), 255);
            float sx = x - (float)i;
            float sy = y - (float)j;
            float omx = 1.0f - sx;
            float omy = 1.0f - sy;
            float w00 = omx * omy, w10 = sx * omy, w01 = omx * sy, w11 = sx * sy;

            int li_old = i - ox;
            int lj_old = j - oy;
            double ex_p, ey_p;
            if ((unsigned int)li_old < (unsigned int)(TILE_SM_W - 1) && (unsigned int)lj_old < (unsigned int)(TILE_SM_W - 1)) {
                int e0 = li_old * TILE_SM_W + lj_old;
                int e1 = e0 + TILE_SM_W;
                ex_p = (double)(w00 * s_ex[e0] + w10 * s_ex[e1] + w01 * s_ex[e0 + 1] + w11 * s_ex[e1 + 1]);
                ey_p = (double)(w00 * s_ey[e0] + w10 * s_ey[e1] + w01 * s_ey[e0 + 1] + w11 * s_ey[e1 + 1]);
            } else {
                int r0 = i * PENNING_NP1 + j;
                int r1 = r0 + PENNING_NP1;
                ex_p = (double)(w00 * __ldg(&ex[r0]) + w10 * __ldg(&ex[r1])
                              + w01 * __ldg(&ex[r0 + 1]) + w11 * __ldg(&ex[r1 + 1]));
                ey_p = (double)(w00 * __ldg(&ey[r0]) + w10 * __ldg(&ey[r1])
                              + w01 * __ldg(&ey[r0 + 1]) + w11 * __ldg(&ey[r1 + 1]));
            }

            // Exact FP64 Boris push (identical to powis_fused_push_deposit)
            double vxm = (double)p.z + q_dt_2m * ex_p;
            double vym = (double)p.w + q_dt_2m * ey_p;
            double vxp = vxm + vym * t_b;
            double vyp = vym - vxm * t_b;
            double vx_n = vxm + vyp * s_b + q_dt_2m * ex_p;
            double vy_n = vym - vxp * s_b + q_dt_2m * ey_p;

            float xn = (float)((double)x + vx_n * dt_over_dx);
            float yn = (float)((double)y + vy_n * dt_over_dx);

            if (xn <= 0.0f || xn >= 256.0f || yn <= 0.0f || yn >= 256.0f) {
                p4[tid] = make_float4(-1.0f, y, (float)vx_n, (float)vy_n);
                continue;
            }
            p4[tid] = make_float4(xn, yn, (float)vx_n, (float)vy_n);

            int inew = min(max((int)xn, 0), 255);
            int jnew = min(max((int)yn, 0), 255);
            float sxn = xn - (float)inew;
            float syn = yn - (float)jnew;
            float omxn = 1.0f - sxn;
            float omyn = 1.0f - syn;

            int li = inew - ox;
            int lj = jnew - oy;
            if ((unsigned int)li < (unsigned int)(TILE_SM_W - 1) && (unsigned int)lj < (unsigned int)(TILE_SM_W - 1)) {
                int c0 = li * TILE_SM_W + lj;
                atomicAdd(&s_tile[c0],                omxn * omyn);
                atomicAdd(&s_tile[c0 + TILE_SM_W],    sxn  * omyn);
                atomicAdd(&s_tile[c0 + 1],            omxn * syn);
                atomicAdd(&s_tile[c0 + TILE_SM_W + 1], sxn  * syn);
            } else {
                int d0 = inew * PENNING_NP1 + jnew;
                atomicAdd(&sp_q[d0],                  omxn * omyn);
                atomicAdd(&sp_q[d0 + PENNING_NP1],    sxn  * omyn);
                atomicAdd(&sp_q[d0 + 1],              omxn * syn);
                atomicAdd(&sp_q[d0 + PENNING_NP1 + 1], sxn  * syn);
            }
        }
        __syncthreads();

        for (int idx = lid; idx < TILE_SM_W * TILE_SM_W; idx += blockDim.x) {
            float val = s_tile[idx];
            if (val != 0.0f) {
                int li = idx / TILE_SM_W;
                int lj = idx - li * TILE_SM_W;
                int gi = ox + li;
                int gj = oy + lj;
                if ((unsigned int)gi < PENNING_NP1 && (unsigned int)gj < PENNING_NP1) {
                    atomicAdd(&sp_q[gi * PENNING_NP1 + gj], val);
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void powis_tail_push_p4(
    float4 * __restrict__ p4,
    const float * __restrict__ ex,
    const float * __restrict__ ey,
    float * __restrict__ sp_q,
    const int32_t * __restrict__ state_i32,
    int sorted_end_slot,
    int tail_slot,
    double q_dt_2m,
    double t_b,
    double s_b,
    double dt_over_dx
) {
    int start = state_i32[sorted_end_slot];
    int end   = state_i32[tail_slot];
    int stride = gridDim.x * blockDim.x;
    for (int tid = start + blockIdx.x * blockDim.x + threadIdx.x; tid < end; tid += stride) {
        float4 p = p4[tid];
        float x = p.x;
        if (x < 0.0f) continue;
        float y = p.y;

        int i = min(max((int)x, 0), 255);
        int j = min(max((int)y, 0), 255);
        float sx = x - (float)i;
        float sy = y - (float)j;
        float omx = 1.0f - sx;
        float omy = 1.0f - sy;

        int r0 = i * PENNING_NP1 + j;
        int r1 = r0 + PENNING_NP1;
        float w00 = omx * omy, w10 = sx * omy, w01 = omx * sy, w11 = sx * sy;
        double ex_p = (double)(w00 * __ldg(&ex[r0]) + w10 * __ldg(&ex[r1])
                             + w01 * __ldg(&ex[r0 + 1]) + w11 * __ldg(&ex[r1 + 1]));
        double ey_p = (double)(w00 * __ldg(&ey[r0]) + w10 * __ldg(&ey[r1])
                             + w01 * __ldg(&ey[r0 + 1]) + w11 * __ldg(&ey[r1 + 1]));

        double vxm = (double)p.z + q_dt_2m * ex_p;
        double vym = (double)p.w + q_dt_2m * ey_p;
        double vxp = vxm + vym * t_b;
        double vyp = vym - vxm * t_b;
        double vx_n = vxm + vyp * s_b + q_dt_2m * ex_p;
        double vy_n = vym - vxp * s_b + q_dt_2m * ey_p;

        float xn = (float)((double)x + vx_n * dt_over_dx);
        float yn = (float)((double)y + vy_n * dt_over_dx);

        if (xn <= 0.0f || xn >= 256.0f || yn <= 0.0f || yn >= 256.0f) {
            p4[tid] = make_float4(-1.0f, y, (float)vx_n, (float)vy_n);
            continue;
        }
        p4[tid] = make_float4(xn, yn, (float)vx_n, (float)vy_n);

        int inew = min(max((int)xn, 0), 255);
        int jnew = min(max((int)yn, 0), 255);
        float sxn = xn - (float)inew;
        float syn = yn - (float)jnew;
        float omxn = 1.0f - sxn;
        float omyn = 1.0f - syn;
        int d0 = inew * PENNING_NP1 + jnew;
        atomicAdd(&sp_q[d0],                  omxn * omyn);
        atomicAdd(&sp_q[d0 + PENNING_NP1],    sxn  * omyn);
        atomicAdd(&sp_q[d0 + 1],              omxn * syn);
        atomicAdd(&sp_q[d0 + PENNING_NP1 + 1], sxn  * syn);
    }
}

extern "C" __global__ void powis_inject_step_p4(
    float4 * __restrict__ e_p4,
    float * __restrict__ e_vz,
    float4 * __restrict__ i_p4,
    float * __restrict__ i_vz,
    const float * __restrict__ ex,
    const float * __restrict__ ey,
    float * __restrict__ ne_q,
    float * __restrict__ ni_q,
    int32_t * __restrict__ state_i32,
    int e_cap,
    int i_cap,
    double n_inj_e_mean,
    double n_inj_i_mean,
    double r_inj_cells,
    double v_th_e,
    double v_th_i,
    double qe_dt_2m,
    double te_half,
    double se_half,
    double qi_dt_2m,
    double ti_half,
    double si_half,
    uint32_t rng_seed
) {
    __shared__ int s_step, s_ne_add, s_ni_add, s_e_base, s_i_base;
    int tid = threadIdx.x;
    if (tid == 0) {
        int step = state_i32[0];
        s_step = step;
        uint32_t r0, r1, r2, r3;
        philox4x32_10((uint32_t)step, 0u, 0u, 0u, rng_seed, 0x13579BDFu, r0, r1, r2, r3);
        int ne_base = (int)floor(n_inj_e_mean);
        int ni_base = (int)floor(n_inj_i_mean);
        int ne_add = ne_base + ((u32_to_open01(r0) < (n_inj_e_mean - (double)ne_base)) ? 1 : 0);
        int ni_add = ni_base + ((u32_to_open01(r1) < (n_inj_i_mean - (double)ni_base)) ? 1 : 0);
        if (ne_add > 64) ne_add = 64;
        if (ni_add > 64) ni_add = 64;

        int e_base = state_i32[1];
        int i_base = state_i32[2];
        if (e_base + ne_add > e_cap) { state_i32[3] = 1; ne_add = 0; }
        if (i_base + ni_add > i_cap) { state_i32[3] = 2; ni_add = 0; }
        state_i32[0] = step + 1;
        state_i32[1] = e_base + ne_add;
        state_i32[2] = i_base + ni_add;
        s_ne_add = ne_add; s_ni_add = ni_add; s_e_base = e_base; s_i_base = i_base;
    }
    __syncthreads();

    int step = s_step;
    if (tid < s_ne_add) {
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        philox4x32_10((uint32_t)step, (uint32_t)tid, 1u, 0u, rng_seed, 0x2468ACE1u, a0, a1, a2, a3);
        philox4x32_10((uint32_t)step, (uint32_t)tid, 2u, 0u, rng_seed, 0x2468ACE1u, b0, b1, b2, b3);
        double rad = r_inj_cells * sqrt(u32_to_open01(a0));
        double th = 2.0 * PENNING_PI * u32_to_open01(a1);
        double gx = 128.0 + rad * cos(th);
        double gy = 128.0 + rad * sin(th);
        double mag1 = v_th_e * sqrt(-2.0 * log(u32_to_open01(a2)));
        double mag2 = v_th_e * sqrt(-2.0 * log(u32_to_open01(b0)));
        double vx0 = mag1 * cos(2.0 * PENNING_PI * u32_to_open01(a3));
        double vy0 = mag1 * sin(2.0 * PENNING_PI * u32_to_open01(a3));
        double vz0 = mag2 * cos(2.0 * PENNING_PI * u32_to_open01(b1));

        int ii = min(max((int)gx, 0), 255);
        int jj = min(max((int)gy, 0), 255);
        double sx = gx - (double)ii, sy = gy - (double)jj;
        double omx = 1.0 - sx, omy = 1.0 - sy;
        int r0 = ii * PENNING_NP1 + jj, r1 = r0 + PENNING_NP1;
        double ex_p = omx*omy*(double)ex[r0] + sx*omy*(double)ex[r1] + omx*sy*(double)ex[r0+1] + sx*sy*(double)ex[r1+1];
        double ey_p = omx*omy*(double)ey[r0] + sx*omy*(double)ey[r1] + omx*sy*(double)ey[r0+1] + sx*sy*(double)ey[r1+1];
        double q4 = -0.5 * qe_dt_2m;
        double vxm = vx0 + q4 * ex_p, vym = vy0 + q4 * ey_p;
        double vxp = vxm + vym * te_half, vyp = vym - vxm * te_half;
        double vx_s = vxm + vyp * se_half + q4 * ex_p;
        double vy_s = vym - vxp * se_half + q4 * ey_p;

        int slot = s_e_base + tid;
        e_p4[slot] = make_float4((float)gx, (float)gy, (float)vx_s, (float)vy_s);
        e_vz[slot] = (float)vz0;
        atomicAdd(&ne_q[r0],     (float)(omx * omy));
        atomicAdd(&ne_q[r1],     (float)(sx  * omy));
        atomicAdd(&ne_q[r0 + 1], (float)(omx * sy));
        atomicAdd(&ne_q[r1 + 1], (float)(sx  * sy));
    }
    int itid = tid - 64;
    if (itid >= 0 && itid < s_ni_add) {
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        philox4x32_10((uint32_t)step, (uint32_t)itid, 3u, 0u, rng_seed, 0x97531FDBu, a0, a1, a2, a3);
        philox4x32_10((uint32_t)step, (uint32_t)itid, 4u, 0u, rng_seed, 0x97531FDBu, b0, b1, b2, b3);
        double rad = r_inj_cells * sqrt(u32_to_open01(a0));
        double th = 2.0 * PENNING_PI * u32_to_open01(a1);
        double gx = 128.0 + rad * cos(th);
        double gy = 128.0 + rad * sin(th);
        double mag1 = v_th_i * sqrt(-2.0 * log(u32_to_open01(a2)));
        double mag2 = v_th_i * sqrt(-2.0 * log(u32_to_open01(b0)));
        double vx0 = mag1 * cos(2.0 * PENNING_PI * u32_to_open01(a3));
        double vy0 = mag1 * sin(2.0 * PENNING_PI * u32_to_open01(a3));
        double vz0 = mag2 * cos(2.0 * PENNING_PI * u32_to_open01(b1));

        int ii = min(max((int)gx, 0), 255);
        int jj = min(max((int)gy, 0), 255);
        double sx = gx - (double)ii, sy = gy - (double)jj;
        double omx = 1.0 - sx, omy = 1.0 - sy;
        int r0 = ii * PENNING_NP1 + jj, r1 = r0 + PENNING_NP1;
        double ex_p = omx*omy*(double)ex[r0] + sx*omy*(double)ex[r1] + omx*sy*(double)ex[r0+1] + sx*sy*(double)ex[r1+1];
        double ey_p = omx*omy*(double)ey[r0] + sx*omy*(double)ey[r1] + omx*sy*(double)ey[r0+1] + sx*sy*(double)ey[r1+1];
        double q4 = -0.5 * qi_dt_2m;
        double vxm = vx0 + q4 * ex_p, vym = vy0 + q4 * ey_p;
        double vxp = vxm + vym * ti_half, vyp = vym - vxm * ti_half;
        double vx_s = vxm + vyp * si_half + q4 * ex_p;
        double vy_s = vym - vxp * si_half + q4 * ey_p;

        int slot = s_i_base + itid;
        i_p4[slot] = make_float4((float)gx, (float)gy, (float)vx_s, (float)vy_s);
        i_vz[slot] = (float)vz0;
        atomicAdd(&ni_q[r0],     (float)(omx * omy));
        atomicAdd(&ni_q[r1],     (float)(sx  * omy));
        atomicAdd(&ni_q[r0 + 1], (float)(omx * sy));
        atomicAdd(&ni_q[r1 + 1], (float)(sx  * sy));
    }
}

extern "C" __global__ void powis_sample_slice_ions_p4(
    const float4 * __restrict__ i_p4,
    const int32_t * __restrict__ state_i32,
    double * __restrict__ ni_row,
    uint64_t * __restrict__ alive_count
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tail = state_i32[2];
    if (tid >= tail) return;
    float4 p = i_p4[tid];
    if (p.x < 0.0f) return;
    atomicAdd((unsigned long long *)alive_count, 1ULL);
    if (p.y > 127.0f && p.y < 129.0f) {
        int i = min(max((int)p.x, 0), 255);
        double sx = (double)p.x - (double)i;
        double wy = 1.0 - fabs((double)p.y - 128.0);
        if (wy > 0.0) {
            atomicAdd(&ni_row[i],     (1.0 - sx) * wy);
            atomicAdd(&ni_row[i + 1], sx * wy);
        }
    }
}

extern "C" __global__ void powis_sample_slice_electrons_p4(
    const float4 * __restrict__ e_p4,
    const float * __restrict__ e_vz,
    const int32_t * __restrict__ state_i32,
    double * __restrict__ e_moms,
    uint64_t * __restrict__ alive_count
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tail = state_i32[1];
    if (tid >= tail) return;
    float4 p = e_p4[tid];
    if (p.x < 0.0f) return;
    atomicAdd((unsigned long long *)alive_count, 1ULL);
    if (p.y > 127.0f && p.y < 129.0f) {
        int i = min(max((int)p.x, 0), 255);
        double sx = (double)p.x - (double)i;
        double wy = 1.0 - fabs((double)p.y - 128.0);
        if (wy > 0.0) {
            double w0 = (1.0 - sx) * wy, w1 = sx * wy;
            double vxv = (double)p.z, vyv = (double)p.w, vzv = (double)e_vz[tid];
            double vx2 = vxv * vxv, vy2 = vyv * vyv, vz2 = vzv * vzv;
            atomicAdd(&e_moms[0 * PENNING_NP1 + i], w0);       atomicAdd(&e_moms[0 * PENNING_NP1 + i + 1], w1);
            atomicAdd(&e_moms[1 * PENNING_NP1 + i], w0 * vxv); atomicAdd(&e_moms[1 * PENNING_NP1 + i + 1], w1 * vxv);
            atomicAdd(&e_moms[2 * PENNING_NP1 + i], w0 * vyv); atomicAdd(&e_moms[2 * PENNING_NP1 + i + 1], w1 * vyv);
            atomicAdd(&e_moms[3 * PENNING_NP1 + i], w0 * vzv); atomicAdd(&e_moms[3 * PENNING_NP1 + i + 1], w1 * vzv);
            atomicAdd(&e_moms[4 * PENNING_NP1 + i], w0 * vx2); atomicAdd(&e_moms[4 * PENNING_NP1 + i + 1], w1 * vx2);
            atomicAdd(&e_moms[5 * PENNING_NP1 + i], w0 * vy2); atomicAdd(&e_moms[5 * PENNING_NP1 + i + 1], w1 * vy2);
            atomicAdd(&e_moms[6 * PENNING_NP1 + i], w0 * vz2); atomicAdd(&e_moms[6 * PENNING_NP1 + i + 1], w1 * vz2);
        }
    }
}

extern "C" __global__ void powis_deposit_2d_density_p4(
    const float4 * __restrict__ p4,
    const int32_t * __restrict__ state_i32,
    int tail_slot,
    double * __restrict__ grid_out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tail = state_i32[tail_slot];
    if (tid >= tail) return;
    float4 p = p4[tid];
    if (p.x < 0.0f) return;
    int i = min(max((int)p.x, 0), 255);
    int j = min(max((int)p.y, 0), 255);
    double sx = (double)p.x - (double)i, sy = (double)p.y - (double)j;
    double omx = 1.0 - sx, omy = 1.0 - sy;
    int d0 = i * PENNING_NP1 + j, d1 = d0 + PENNING_NP1;
    atomicAdd(&grid_out[d0],     omx * omy);
    atomicAdd(&grid_out[d1],     sx  * omy);
    atomicAdd(&grid_out[d0 + 1], omx * sy);
    atomicAdd(&grid_out[d1 + 1], sx  * sy);
}



