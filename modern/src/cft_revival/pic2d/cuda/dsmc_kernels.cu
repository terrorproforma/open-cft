// Native CUDA C++ 2D DSMC Cell-Binning, Prefix-Sum Scatter, Shared-Memory NTC
// Variable Hard Sphere (VHS) Collision & Wall Diffuse Reflection Kernels for Open-CFT.
//
// Physics matches Open-CFT neutral DSMC (Bird 1994 NTC, Xe-Xe VHS cross-section,
// exact weighted center-of-mass momentum & kinetic energy conservation, cosine-law
// diffuse / specular thermal wall reflection).
//
// All kernels use fixed device buffers and stateless deterministic Philox4x32-10 RNG
// so the entire DSMC substep captures natively inside wp.ScopedCapture CUDA graphs.

#if !defined(__CUDACC_RTC__)
#include <stdint.h>
#else
#ifndef __NVRTC_SELF_CONTAINED_TYPES__
#define __NVRTC_SELF_CONTAINED_TYPES__
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef unsigned char uint8_t;
#endif
#endif

static constexpr double DSMC_TWO_PI = 6.283185307179586476925286766559;

// ---------------------------------------------------------------------------
// Stateless deterministic Philox4x32-10 PRNG (Salmon et al., SC11)
// ---------------------------------------------------------------------------

struct DsmcPhilox4 {
    uint32_t v[4];
};

__device__ __forceinline__ DsmcPhilox4 dsmc_philox4x32_10(
    uint32_t ctr0,
    uint32_t ctr1,
    uint32_t ctr2,
    uint32_t ctr3,
    uint32_t key0,
    uint32_t key1
) {
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;

    uint32_t c0 = ctr0, c1 = ctr1, c2 = ctr2, c3 = ctr3;
    uint32_t k0 = key0, k1 = key1;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(M0) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(M1) * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);

        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;

        k0 += W0;
        k1 += W1;
    }

    DsmcPhilox4 out;
    out.v[0] = c0;
    out.v[1] = c1;
    out.v[2] = c2;
    out.v[3] = c3;
    return out;
}

__device__ __forceinline__ double dsmc_u32_to_unit_f64(uint32_t x) {
    // Open interval (0, 1) midpoint mapping: strictly > 0 and < 1, safe for log().
    return (static_cast<double>(x) + 0.5) * 2.3283064365386962890625e-10;
}

__device__ __forceinline__ int32_t dsmc_u32_to_index(uint32_t x, int32_t n) {
    return static_cast<int32_t>((static_cast<uint64_t>(x) * static_cast<uint64_t>(n)) >> 32);
}

__device__ __forceinline__ int32_t dsmc_cell_of(
    double r,
    double z,
    double dr,
    double dz,
    double z_min,
    int32_t nr,
    int32_t nz
) {
    int32_t i = static_cast<int32_t>(floor(r / dr));
    if (i < 0) i = 0;
    else if (i >= nr) i = nr - 1;
    int32_t j = static_cast<int32_t>(floor((z - z_min) / dz));
    if (j < 0) j = 0;
    else if (j >= nz) j = nz - 1;
    return i * nz + j;
}

extern "C" {

// Zero an int32 array on device (graph-capturable).
__global__ void dsmc_zero_i32_kernel(int32_t* __restrict__ buf, int32_t n) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        buf[idx] = 0;
    }
}

// Advance device-resident step counter inside a captured CUDA graph.
__global__ void dsmc_increment_step_kernel(int32_t* __restrict__ step_counter) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        step_counter[0] += 1;
    }
}

// ---------------------------------------------------------------------------
// Stage 1: Warp-aggregated 2D cell counting (one atomicAdd per unique cell/warp)
// ---------------------------------------------------------------------------
__global__ void dsmc_cell_count_kernel(
    const double* __restrict__ r,
    const double* __restrict__ z,
    const int32_t* __restrict__ alive,
    const int32_t* __restrict__ nslots,
    int32_t capacity,
    double dr,
    double dz,
    double z_min,
    int32_t nr,
    int32_t nz,
    int32_t* __restrict__ cell_count,
    int32_t* __restrict__ local_rank,
    int32_t* __restrict__ particle_cell
) {
    const int32_t p = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t n_live = (nslots[0] < capacity) ? nslots[0] : capacity;
    const bool in_cap = (p < capacity);
    const bool is_live = in_cap && (p < n_live) && (alive[p] != 0);

    const unsigned active_mask = __ballot_sync(0xffffffffu, is_live);
    if (is_live) {
        const int32_t c = dsmc_cell_of(r[p], z[p], dr, dz, z_min, nr, nz);
        const unsigned peer_mask = __match_any_sync(active_mask, c);
        const int leader = __ffs(peer_mask) - 1;
        const int warp_cnt = __popc(peer_mask);
        const int lane = static_cast<int>(threadIdx.x & 31u);
        const int intra_rank = __popc(peer_mask & ((1u << lane) - 1u));

        int32_t base_rank = 0;
        if (lane == leader) {
            base_rank = atomicAdd(&cell_count[c], warp_cnt);
        }
        base_rank = __shfl_sync(peer_mask, base_rank, leader);
        local_rank[p] = base_rank + intra_rank;
        particle_cell[p] = c;
    } else if (in_cap) {
        local_rank[p] = -1;
        particle_cell[p] = -1;
    }
}

// ---------------------------------------------------------------------------
// Stage 2: Work-efficient Blelloch exclusive prefix sum over cells
//          (512 threads/block, 1024 elements/block -> supports up to 1M cells)
// ---------------------------------------------------------------------------
__global__ void dsmc_scan_blocks_i32_kernel(
    const int32_t* __restrict__ in,
    int32_t* __restrict__ out,
    int32_t* __restrict__ block_sums,
    int32_t n
) {
    constexpr int BLOCK_ELEMS = 1024;
    __shared__ int32_t s_data[BLOCK_ELEMS];

    const int tid = static_cast<int>(threadIdx.x);
    const int base = static_cast<int>(blockIdx.x) * BLOCK_ELEMS;
    const int i0 = base + 2 * tid;
    const int i1 = i0 + 1;

    s_data[2 * tid]     = (i0 < n) ? in[i0] : 0;
    s_data[2 * tid + 1] = (i1 < n) ? in[i1] : 0;

    // Up-sweep (parallel reduction)
    int offset = 1;
    #pragma unroll
    for (int d = BLOCK_ELEMS >> 1; d > 0; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            const int ai = offset * (2 * tid + 1) - 1;
            const int bi = offset * (2 * tid + 2) - 1;
            s_data[bi] += s_data[ai];
        }
        offset <<= 1;
    }

    if (tid == 0) {
        if (block_sums != nullptr) {
            block_sums[blockIdx.x] = s_data[BLOCK_ELEMS - 1];
        }
        s_data[BLOCK_ELEMS - 1] = 0;
    }

    // Down-sweep (exclusive scan)
    #pragma unroll
    for (int d = 1; d < BLOCK_ELEMS; d <<= 1) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            const int ai = offset * (2 * tid + 1) - 1;
            const int bi = offset * (2 * tid + 2) - 1;
            const int32_t tmp = s_data[ai];
            s_data[ai] = s_data[bi];
            s_data[bi] += tmp;
        }
    }
    __syncthreads();

    if (i0 < n) out[i0] = s_data[2 * tid];
    if (i1 < n) out[i1] = s_data[2 * tid + 1];
}

__global__ void dsmc_scan_add_offsets_i32_kernel(
    int32_t* __restrict__ data,
    const int32_t* __restrict__ block_offsets,
    int32_t n
) {
    constexpr int BLOCK_ELEMS = 1024;
    const int32_t add = block_offsets[blockIdx.x];
    if (add == 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int base = static_cast<int>(blockIdx.x) * BLOCK_ELEMS;
    const int i0 = base + 2 * tid;
    const int i1 = i0 + 1;
    if (i0 < n) data[i0] += add;
    if (i1 < n) data[i1] += add;
}

// ---------------------------------------------------------------------------
// Stage 3: Coalesced permutation scatter using precomputed (cell, local_rank)
// ---------------------------------------------------------------------------
__global__ void dsmc_bin_scatter_kernel(
    const int32_t* __restrict__ nslots,
    int32_t capacity,
    const int32_t* __restrict__ cell_start,
    const int32_t* __restrict__ local_rank,
    const int32_t* __restrict__ particle_cell,
    int32_t* __restrict__ perm
) {
    const int32_t p = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t n_live = (nslots[0] < capacity) ? nslots[0] : capacity;
    if (p >= n_live) return;
    const int32_t rank = local_rank[p];
    if (rank < 0) return;
    const int32_t c = particle_cell[p];
    perm[cell_start[c] + rank] = p;
}

// ---------------------------------------------------------------------------
// Stage 4: Multi-warp-per-block, warp-parallel shared-memory Bird NTC Variable
//          Hard Sphere (VHS) collision kernel with exact weighted COM momentum
//          & kinetic energy conservation and deterministic Philox4x32-10 RNG.
// ---------------------------------------------------------------------------
// Launch with blockDim = (128, 1, 1) (4 warps = 4 cells per block),
// gridDim = ((n_cells + 3) / 4, 1, 1).
// All 32 lanes of each warp cooperatively load the cell into shared memory and
// evaluate 32 NTC candidates in parallel (Philox4x32-10 + VHS cross-section +
// acceptance test + scattering angles), then commit only accepted pairs with
// exact FP64 momentum/energy conservation and dirty-only cooperative writeback.
__global__ void dsmc_vhs_ntc_smem_kernel(
    int32_t n_cells,
    const int32_t* __restrict__ cell_count,
    const int32_t* __restrict__ cell_start,
    const int32_t* __restrict__ perm,
    const double* __restrict__ inv_volume,
    double* __restrict__ vr,
    double* __restrict__ vt,
    double* __restrict__ vz,
    const double* __restrict__ w,
    double* __restrict__ s_max_cell,
    double* __restrict__ pair_carry,
    const int32_t* __restrict__ step_counter,
    int32_t step_fallback,
    uint32_t rng_seed,
    double dt_sub,
    double c_vhs,
    double vhs_exp,
    int32_t max_cand_per_particle,
    int64_t* __restrict__ collision_counter
) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int SMEM_CAP = 256;

    __shared__ double s_vr_all[WARPS_PER_BLOCK][SMEM_CAP];
    __shared__ double s_vt_all[WARPS_PER_BLOCK][SMEM_CAP];
    __shared__ double s_vz_all[WARPS_PER_BLOCK][SMEM_CAP];
    __shared__ double s_w_all[WARPS_PER_BLOCK][SMEM_CAP];
    __shared__ int32_t s_pid_all[WARPS_PER_BLOCK][SMEM_CAP];
    __shared__ uint8_t s_dirty_all[WARPS_PER_BLOCK][SMEM_CAP];

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int32_t c = static_cast<int32_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (c >= n_cells) return;

    const int32_t nc = cell_count[c];
    if (nc < 2) return;
    const double inv_v = inv_volume[c];
    if (inv_v <= 0.0) return;
    double s_max = s_max_cell[c];
    if (s_max <= 0.0) return;

    const double cand_f =
        0.5 * static_cast<double>(nc) * static_cast<double>(nc - 1) * dt_sub * s_max * inv_v
        + pair_carry[c];
    int32_t n_cand = static_cast<int32_t>(floor(cand_f));
    double new_carry = cand_f - static_cast<double>(n_cand);
    if (max_cand_per_particle > 0) {
        const int32_t max_cand = max_cand_per_particle * nc;
        if (n_cand > max_cand) {
            n_cand = max_cand;
            new_carry = 0.0;
        }
    }

    if (n_cand <= 0) {
        if (lane == 0) {
            pair_carry[c] = new_carry;
        }
        return;
    }

    const int32_t base = cell_start[c];
    const uint32_t step_val = (step_counter != nullptr)
        ? static_cast<uint32_t>(step_counter[0])
        : static_cast<uint32_t>(step_fallback);
    const uint32_t key0 = rng_seed ^ 0x5A17D5C3u;
    const uint32_t key1 = (rng_seed * 0x9E3779B1u) ^ 0xA5A55A5Au;
    const double half_vhs_exp = 0.5 * vhs_exp;
    const unsigned full_mask = 0xffffffffu;

    const bool use_smem = (nc <= SMEM_CAP);
    double* s_vr = s_vr_all[warp_id];
    double* s_vt = s_vt_all[warp_id];
    double* s_vz = s_vz_all[warp_id];
    double* s_w = s_w_all[warp_id];
    int32_t* s_pid = s_pid_all[warp_id];
    uint8_t* s_dirty = s_dirty_all[warp_id];

    if (use_smem) {
        // Round nc up to next power of 2 (<= SMEM_CAP = 128) and sort particle IDs
        // via an in-warp bitonic sort so cell ordering is 100% independent of
        // atomicAdd block scheduling (guaranteeing bitwise-deterministic graph replay).
        int32_t m_pow2 = 2;
        while (m_pow2 < nc) m_pow2 <<= 1;
        for (int32_t k = lane; k < m_pow2; k += 32) {
            s_pid[k] = (k < nc) ? perm[base + k] : 0x7fffffff;
        }
        __syncwarp(full_mask);
        for (int32_t k = 2; k <= m_pow2; k <<= 1) {
            for (int32_t j = k >> 1; j > 0; j >>= 1) {
                for (int32_t i = lane; i < m_pow2; i += 32) {
                    const int32_t ixj = i ^ j;
                    if (ixj > i) {
                        const int32_t a_id = s_pid[i];
                        const int32_t b_id = s_pid[ixj];
                        const bool asc = ((i & k) == 0);
                        if ((asc && a_id > b_id) || (!asc && a_id < b_id)) {
                            s_pid[i] = b_id;
                            s_pid[ixj] = a_id;
                        }
                    }
                }
                __syncwarp(full_mask);
            }
        }
        for (int32_t k = lane; k < nc; k += 32) {
            const int32_t p = s_pid[k];
            s_vr[k] = vr[p];
            s_vt[k] = vt[p];
            s_vz[k] = vz[p];
            s_w[k] = w[p];
            s_dirty[k] = 0u;
        }
        __syncwarp(full_mask);
    }

    int32_t total_accepted = 0;

    // Warp-parallel NTC candidate batches of 32
    for (int32_t batch = 0; batch < n_cand; batch += 32) {
        const int32_t k = batch + lane;
        const bool active = (k < n_cand);

        int32_t a = 0, b = 0;
        double s_val = 0.0;
        double u_acc = 1.0;

        if (active) {
            const DsmcPhilox4 r0 = dsmc_philox4x32_10(
                static_cast<uint32_t>(k),
                static_cast<uint32_t>(c),
                step_val,
                0u,
                key0,
                key1
            );
            a = dsmc_u32_to_index(r0.v[0], nc);
            b = dsmc_u32_to_index(r0.v[1], nc - 1);
            if (b >= a) ++b;
            u_acc = dsmc_u32_to_unit_f64(r0.v[2]);

            double v1r, v1t, v1z, v2r, v2t, v2z, w1, w2;
            if (use_smem) {
                v1r = s_vr[a]; v1t = s_vt[a]; v1z = s_vz[a]; w1 = s_w[a];
                v2r = s_vr[b]; v2t = s_vt[b]; v2z = s_vz[b]; w2 = s_w[b];
            } else {
                const int32_t p1 = perm[base + a];
                const int32_t p2 = perm[base + b];
                v1r = vr[p1]; v1t = vt[p1]; v1z = vz[p1]; w1 = w[p1];
                v2r = vr[p2]; v2t = vt[p2]; v2z = vz[p2]; w2 = w[p2];
            }

            const double dr_v = v1r - v2r;
            const double dt_v = v1t - v2t;
            const double dz_v = v1z - v2z;
            const double cr2 = dr_v * dr_v + dt_v * dt_v + dz_v * dz_v;
            if (cr2 > 1.0e-24 && (w1 + w2) > 0.0) {
                const double w_max = (w1 >= w2) ? w1 : w2;
                s_val = w_max * c_vhs * exp(half_vhs_exp * log(cr2));
            }
        }

        // Warp-wide max reduction on s_val so every lane shares the updated s_max
        double max_sv = s_val;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double other = __shfl_xor_sync(full_mask, max_sv, off);
            if (other > max_sv) max_sv = other;
        }
        if (max_sv > s_max) {
            s_max = max_sv;
        }

        const bool accepted = active && (s_val > 0.0) && (u_acc * s_max < s_val);
        unsigned acc_mask = __ballot_sync(full_mask, accepted);

        if (acc_mask != 0u) {
            // Compute isotropic scatter unit direction in parallel across all accepted lanes
            double ux = 0.0, uy = 0.0, uz = 1.0;
            if (accepted) {
                const DsmcPhilox4 r1 = dsmc_philox4x32_10(
                    static_cast<uint32_t>(k),
                    static_cast<uint32_t>(c),
                    step_val,
                    1u,
                    key0,
                    key1
                );
                const double u1 = dsmc_u32_to_unit_f64(r1.v[0]);
                const double u2 = dsmc_u32_to_unit_f64(r1.v[1]);
                const double cos_chi = 1.0 - 2.0 * u1;
                const double sin_chi = sqrt(fmax(0.0, 1.0 - cos_chi * cos_chi));
                double sin_ang = 0.0, cos_ang = 1.0;
                sincos(DSMC_TWO_PI * u2, &sin_ang, &cos_ang);
                ux = sin_chi * cos_ang;
                uy = sin_chi * sin_ang;
                uz = cos_chi;
            }

            // Apply only accepted pairs sequentially on lane 0 using CURRENT velocities
            // so weighted 3D momentum & kinetic energy are conserved to < 1e-15 even if
            // two accepted pairs in the same batch share a particle.
            while (acc_mask != 0u) {
                const int src = __ffs(acc_mask) - 1;
                acc_mask &= (acc_mask - 1u);

                const int32_t pa = __shfl_sync(full_mask, a, src);
                const int32_t pb = __shfl_sync(full_mask, b, src);
                const double sx = __shfl_sync(full_mask, ux, src);
                const double sy = __shfl_sync(full_mask, uy, src);
                const double sz = __shfl_sync(full_mask, uz, src);

                if (lane == 0) {
                    double v1r, v1t, v1z, v2r, v2t, v2z, w1, w2;
                    int32_t p1 = 0, p2 = 0;
                    if (use_smem) {
                        v1r = s_vr[pa]; v1t = s_vt[pa]; v1z = s_vz[pa]; w1 = s_w[pa];
                        v2r = s_vr[pb]; v2t = s_vt[pb]; v2z = s_vz[pb]; w2 = s_w[pb];
                    } else {
                        p1 = perm[base + pa];
                        p2 = perm[base + pb];
                        v1r = vr[p1]; v1t = vt[p1]; v1z = vz[p1]; w1 = w[p1];
                        v2r = vr[p2]; v2t = vt[p2]; v2z = vz[p2]; w2 = w[p2];
                    }

                    const double dr_v = v1r - v2r;
                    const double dt_v = v1t - v2t;
                    const double dz_v = v1z - v2z;
                    const double cr2 = dr_v * dr_v + dt_v * dt_v + dz_v * dz_v;
                    const double w_sum = w1 + w2;
                    if (cr2 > 1.0e-24 && w_sum > 0.0) {
                        const double cr = sqrt(cr2);
                        const double er = cr * sx;
                        const double et = cr * sy;
                        const double ez = cr * sz;

                        const double inv_w = 1.0 / w_sum;
                        const double f1 = w2 * inv_w;
                        const double f2 = w1 * inv_w;
                        const double cm_r = (w1 * v1r + w2 * v2r) * inv_w;
                        const double cm_t = (w1 * v1t + w2 * v2t) * inv_w;
                        const double cm_z = (w1 * v1z + w2 * v2z) * inv_w;

                        if (use_smem) {
                            s_vr[pa] = cm_r + f1 * er;
                            s_vt[pa] = cm_t + f1 * et;
                            s_vz[pa] = cm_z + f1 * ez;
                            s_vr[pb] = cm_r - f2 * er;
                            s_vt[pb] = cm_t - f2 * et;
                            s_vz[pb] = cm_z - f2 * ez;
                            s_dirty[pa] = 1u;
                            s_dirty[pb] = 1u;
                        } else {
                            vr[p1] = cm_r + f1 * er;
                            vt[p1] = cm_t + f1 * et;
                            vz[p1] = cm_z + f1 * ez;
                            vr[p2] = cm_r - f2 * er;
                            vt[p2] = cm_t - f2 * et;
                            vz[p2] = cm_z - f2 * ez;
                        }
                        ++total_accepted;
                    }
                }
            }
            __syncwarp(full_mask);
        }
    }

    if (lane == 0) {
        s_max_cell[c] = s_max;
        pair_carry[c] = new_carry;
        if (total_accepted > 0 && collision_counter != nullptr) {
            atomicAdd(
                reinterpret_cast<unsigned long long*>(collision_counter),
                static_cast<unsigned long long>(total_accepted)
            );
        }
    }

    const int32_t any_acc = __shfl_sync(full_mask, total_accepted, 0);
    if (use_smem && any_acc > 0) {
        for (int32_t k = lane; k < nc; k += 32) {
            if (s_dirty[k] != 0u) {
                const int32_t p = s_pid[k];
                vr[p] = s_vr[k];
                vt[p] = s_vt[k];
                vz[p] = s_vz[k];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 5: Cylindrical free-flight + Open-CFT diffuse/specular thermal wall
//          reflection (cosine-law flux Maxwellian at T_wall with accommodation
//          coefficient alpha; exact meridional (r, theta) rotation).
// ---------------------------------------------------------------------------
__global__ void dsmc_wall_diffuse_reflect_kernel(
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ vr,
    double* __restrict__ vt,
    double* __restrict__ vz,
    const int32_t* __restrict__ alive,
    const int32_t* __restrict__ nslots,
    int32_t capacity,
    const int32_t* __restrict__ plasma_cell,
    double dr,
    double dz,
    double z_min,
    double z_max,
    double r_max,
    int32_t nr,
    int32_t nz,
    double dt_sub,
    double accommodation,
    double thermal_wall,
    const int32_t* __restrict__ step_counter,
    int32_t step_fallback,
    uint32_t rng_seed,
    int64_t* __restrict__ wall_hit_counter
) {
    const int32_t p = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t n_live = (nslots[0] < capacity) ? nslots[0] : capacity;
    if (p >= n_live || alive[p] == 0) return;

    const uint32_t step_val = (step_counter != nullptr)
        ? static_cast<uint32_t>(step_counter[0])
        : static_cast<uint32_t>(step_fallback);
    const uint32_t key0 = rng_seed ^ 0x3C6EF372u;
    const uint32_t key1 = (rng_seed * 0x85EBCA6Bu) ^ 0x1B873593u;

    double rp = r[p];
    double zp = z[p];
    double vrp = vr[p];
    double vtp = vt[p];
    double vzp = vz[p];

    const double march_step = 0.5 * fmin(dr, dz);
    double remaining = dt_sub;
    int32_t hits = 0;
    const int32_t max_pieces = 64 * (nr + nz) + 64;

    for (int32_t piece = 0; piece < max_pieces && remaining > 1.0e-15 * dt_sub; ++piece) {
        const double speed = sqrt(vrp * vrp + vtp * vtp + vzp * vzp);
        double dt = remaining;
        if (speed > 0.0) {
            dt = fmin(remaining, march_step / speed);
        }

        // Exact meridional advance in cylindrical coordinates (r = 0 handled smoothly)
        const double x_new = rp + vrp * dt;
        const double y_new = vtp * dt;
        const double r_new = sqrt(x_new * x_new + y_new * y_new);
        double cos_a = 1.0, sin_a = 0.0;
        if (r_new > 0.0) {
            cos_a = x_new / r_new;
            sin_a = y_new / r_new;
        }
        const double vr_new = vrp * cos_a + vtp * sin_a;
        const double vt_new = -vrp * sin_a + vtp * cos_a;
        const double z_new = zp + vzp * dt;

        int32_t i0 = static_cast<int32_t>(floor(rp / dr));
        if (i0 < 0) i0 = 0; else if (i0 >= nr) i0 = nr - 1;
        int32_t j0 = static_cast<int32_t>(floor((zp - z_min) / dz));
        if (j0 < 0) j0 = 0; else if (j0 >= nz) j0 = nz - 1;

        const bool hit_z_lo = (z_new < z_min);
        const bool hit_z_hi = (z_new >= z_max);
        const bool hit_r_hi = (r_new >= r_max);
        const int32_t i1 = static_cast<int32_t>(floor(r_new / dr));
        int32_t j1 = static_cast<int32_t>(floor((z_new - z_min) / dz));
        if (j1 < 0) j1 = 0; else if (j1 >= nz) j1 = nz - 1;

        bool inside = (!hit_z_lo && !hit_z_hi && !hit_r_hi && i1 >= 0 && i1 < nr);
        if (inside && plasma_cell != nullptr) {
            inside = (plasma_cell[i1 * nz + j1] != 0);
        }

        if (inside) {
            rp = r_new;
            zp = z_new;
            vrp = vr_new;
            vtp = vt_new;
            remaining -= dt;
        } else {
            double normal_r = 0.0;
            double normal_z = 0.0;
            if (hit_z_lo) {
                normal_z = 1.0;
            } else if (hit_z_hi) {
                normal_z = -1.0;
            } else if (hit_r_hi || i1 != i0 || i1 >= nr) {
                normal_r = (hit_r_hi || i1 > i0) ? -1.0 : 1.0;
            } else {
                normal_z = (j1 < j0) ? 1.0 : -1.0;
            }

            const DsmcPhilox4 u_vec = dsmc_philox4x32_10(
                static_cast<uint32_t>(p),
                static_cast<uint32_t>(piece),
                step_val,
                2u,
                key0,
                key1
            );
            const double u0 = dsmc_u32_to_unit_f64(u_vec.v[0]);
            if (u0 < accommodation) {
                const double u1 = dsmc_u32_to_unit_f64(u_vec.v[1]);
                const double u2 = dsmc_u32_to_unit_f64(u_vec.v[2]);
                const double u3 = dsmc_u32_to_unit_f64(u_vec.v[3]);
                const double vn = thermal_wall * sqrt(-2.0 * log(fmax(u1, 1.0e-300)));
                const double rad = sqrt(-2.0 * log(fmax(u2, 1.0e-300)));
                double sin_phi = 0.0, cos_phi = 1.0;
                sincos(DSMC_TWO_PI * u3, &sin_phi, &cos_phi);
                const double g0 = rad * cos_phi;
                const double g1 = rad * sin_phi;
                if (normal_r != 0.0) {
                    vrp = normal_r * vn;
                    vzp = thermal_wall * g0;
                } else {
                    vzp = normal_z * vn;
                    vrp = thermal_wall * g0;
                }
                vtp = thermal_wall * g1;
            } else {
                if (normal_r != 0.0) vrp = -vrp;
                if (normal_z != 0.0) vzp = -vzp;
            }
            ++hits;
            remaining -= 1.0e-3 * dt;
        }
    }

    r[p] = rp;
    z[p] = zp;
    vr[p] = vrp;
    vt[p] = vtp;
    vz[p] = vzp;
    if (hits > 0 && wall_hit_counter != nullptr) {
        atomicAdd(
            reinterpret_cast<unsigned long long*>(wall_hit_counter),
            static_cast<unsigned long long>(hits)
        );
    }
}

} // extern "C"
