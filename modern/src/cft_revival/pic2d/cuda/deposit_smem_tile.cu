// Native CUDA C++ warp-aggregated & shared-memory tiled int64 fixed-point charge deposition
// for open-cft axisymmetric (r, z) PIC.
//
// Guarantees bit-for-bit exact int64 parity with Warp's deposit_fixed_kernel (CIC) and
// deposit_tsc_fixed_kernel (TSC), while collapsing intra-warp atomic contention via
// __match_any_sync leader reductions and optional per-block shared-memory node tiles.

#ifndef __NVRTC_SELF_CONTAINED_TYPES__
#define __NVRTC_SELF_CONTAINED_TYPES__
typedef int int32_t;
typedef long long int64_t;
#endif

__device__ __forceinline__ int64_t rint_i64(double x) {
    return static_cast<int64_t>(rint(x));
}

__device__ __forceinline__ void atomic_add_i64_global(int64_t* addr, int64_t val) {
    if (val != 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(val));
    }
}

__device__ __forceinline__ void atomic_add_i64_shared(int64_t* addr, int64_t val) {
    if (val != 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(val));
    }
}

// Warp-level sum of an int64 value across a subgroup defined by `group_mask`.
// Every lane in `group_mask` holds the identical `group_mask`, so passing `group_mask`
// to `__shfl_sync` is strictly lockstep & deadlock-free under sm_70+ Independent Thread Scheduling.
__device__ __forceinline__ int64_t warp_subgroup_sum_i64(
    unsigned int group_mask,
    int lane,
    int64_t val
) {
    int leader = __ffs(group_mask) - 1;
    int64_t sum = val;
    unsigned int rem = group_mask & ~(1u << leader);
    while (rem != 0u) {
        int peer = __ffs(rem) - 1;
        rem &= (rem - 1u);
        int64_t peer_val = __shfl_sync(group_mask, val, peer);
        if (lane == leader) {
            sum += peer_val;
        }
    }
    return sum;
}

extern "C" __global__ void deposit_cic_warp_agg_int64_kernel(
    const double* __restrict__ r,
    const double* __restrict__ z,
    const int32_t* __restrict__ alive,
    const int32_t* __restrict__ slots,
    int slot,
    double dr,
    double dz,
    double z_min,
    int nr,
    int nz,
    double scale,
    int64_t* __restrict__ accumulator
) {
    int p = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int n_active_slots = slots[slot];
    bool is_live = (p < n_active_slots) && (alive[p] != 0);

    int base = -1;
    int64_t c00 = 0, c10 = 0, c01 = 0, c11 = 0;
    int stride = nz + 1;

    if (is_live) {
        double fr = r[p] / dr;
        double fz = (z[p] - z_min) / dz;
        int i = static_cast<int>(floor(fr));
        int j = static_cast<int>(floor(fz));
        i = i < 0 ? 0 : (i > nr - 1 ? nr - 1 : i);
        j = j < 0 ? 0 : (j > nz - 1 ? nz - 1 : j);
        double s = fr - static_cast<double>(i);
        double t = fz - static_cast<double>(j);
        double om_s = 1.0 - s;
        double om_t = 1.0 - t;
        c00 = rint_i64((om_s * om_t) * scale);
        c10 = rint_i64((s * om_t) * scale);
        c01 = rint_i64((om_s * t) * scale);
        c11 = rint_i64((s * t) * scale);
        base = i * stride + j;
    }

    unsigned int active_mask = __ballot_sync(0xFFFFFFFFu, is_live);
    if (!is_live) {
        return;
    }

    int lane = static_cast<int>(threadIdx.x & 31);
    unsigned int peer_mask = __match_any_sync(active_mask, base);
    int leader = __ffs(peer_mask) - 1;

    int64_t s00 = warp_subgroup_sum_i64(peer_mask, lane, c00);
    int64_t s10 = warp_subgroup_sum_i64(peer_mask, lane, c10);
    int64_t s01 = warp_subgroup_sum_i64(peer_mask, lane, c01);
    int64_t s11 = warp_subgroup_sum_i64(peer_mask, lane, c11);

    if (lane == leader) {
        atomic_add_i64_global(&accumulator[base], s00);
        atomic_add_i64_global(&accumulator[base + stride], s10);
        atomic_add_i64_global(&accumulator[base + 1], s01);
        atomic_add_i64_global(&accumulator[base + stride + 1], s11);
    }
}

extern "C" __global__ void deposit_cic_smem_tile_int64_kernel(
    const double* __restrict__ r,
    const double* __restrict__ z,
    const int32_t* __restrict__ alive,
    const int32_t* __restrict__ slots,
    int slot,
    double dr,
    double dz,
    double z_min,
    int nr,
    int nz,
    double scale,
    int node_count,
    int64_t* __restrict__ accumulator
) {
    // Dynamic shared-memory node accumulator tile: requires dynamic_smem_bytes >= node_count * sizeof(int64_t).
    // Grid-stride loop keeps a small persistent grid of blocks so shared-memory flush cost is O(blocks * nodes) << O(N_p).
    extern __shared__ int64_t s_acc[];

    for (int idx = static_cast<int>(threadIdx.x); idx < node_count; idx += static_cast<int>(blockDim.x)) {
        s_acc[idx] = 0;
    }
    __syncthreads();

    int n_active_slots = slots[slot];
    int stride = nz + 1;
    int lane = static_cast<int>(threadIdx.x & 31);
    int total_threads = static_cast<int>(gridDim.x * blockDim.x);
    int tid0 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);

    // Pad upper loop bound to full warp so __ballot_sync / __match_any_sync stay warp-convergent.
    int n_padded = ((n_active_slots + 31) / 32) * 32;

    for (int p = tid0; p < n_padded; p += total_threads) {
        bool is_live = (p < n_active_slots) && (alive[p] != 0);
        int base = -1;
        int64_t c00 = 0, c10 = 0, c01 = 0, c11 = 0;
        if (is_live) {
            double fr = r[p] / dr;
            double fz = (z[p] - z_min) / dz;
            int i = static_cast<int>(floor(fr));
            int j = static_cast<int>(floor(fz));
            i = i < 0 ? 0 : (i > nr - 1 ? nr - 1 : i);
            j = j < 0 ? 0 : (j > nz - 1 ? nz - 1 : j);
            double s = fr - static_cast<double>(i);
            double t = fz - static_cast<double>(j);
            double om_s = 1.0 - s;
            double om_t = 1.0 - t;
            c00 = rint_i64((om_s * om_t) * scale);
            c10 = rint_i64((s * om_t) * scale);
            c01 = rint_i64((om_s * t) * scale);
            c11 = rint_i64((s * t) * scale);
            base = i * stride + j;
        }
        unsigned int active_mask = __ballot_sync(0xFFFFFFFFu, is_live);
        if (is_live) {
            unsigned int peer_mask = __match_any_sync(active_mask, base);
            int leader = __ffs(peer_mask) - 1;
            int64_t s00 = warp_subgroup_sum_i64(peer_mask, lane, c00);
            int64_t s10 = warp_subgroup_sum_i64(peer_mask, lane, c10);
            int64_t s01 = warp_subgroup_sum_i64(peer_mask, lane, c01);
            int64_t s11 = warp_subgroup_sum_i64(peer_mask, lane, c11);
            if (lane == leader) {
                atomic_add_i64_shared(&s_acc[base], s00);
                atomic_add_i64_shared(&s_acc[base + stride], s10);
                atomic_add_i64_shared(&s_acc[base + 1], s01);
                atomic_add_i64_shared(&s_acc[base + stride + 1], s11);
            }
        }
    }

    __syncthreads();
    for (int idx = static_cast<int>(threadIdx.x); idx < node_count; idx += static_cast<int>(blockDim.x)) {
        int64_t v = s_acc[idx];
        if (v != 0) {
            atomic_add_i64_global(&accumulator[idx], v);
        }
    }
}

extern "C" __global__ void deposit_tsc_warp_agg_int64_kernel(
    const double* __restrict__ r,
    const double* __restrict__ z,
    const int32_t* __restrict__ alive,
    const int32_t* __restrict__ slots,
    int slot,
    double dr,
    double dz,
    double z_min,
    int nr,
    int nz,
    double scale,
    const int32_t* __restrict__ fold_map,
    int64_t* __restrict__ accumulator
) {
    int p = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int n_active_slots = slots[slot];
    bool is_live = (p < n_active_slots) && (alive[p] != 0);

    int cell_key = -1;
    int ir[3] = {0, 0, 0};
    int jz[3] = {0, 0, 0};
    int64_t c[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    int stride = nz + 1;

    if (is_live) {
        double ur = r[p] / dr;
        double uz = (z[p] - z_min) / dz;
        ur = ur < 0.0 ? 0.0 : (ur > static_cast<double>(nr) ? static_cast<double>(nr) : ur);
        uz = uz < 0.0 ? 0.0 : (uz > static_cast<double>(nz) ? static_cast<double>(nz) : uz);
        int kr = static_cast<int>(floor(ur + 0.5));
        int kz = static_cast<int>(floor(uz + 0.5));
        kr = kr < 0 ? 0 : (kr > nr ? nr : kr);
        kz = kz < 0 ? 0 : (kz > nz ? nz : kz);
        double dr_off = ur - static_cast<double>(kr);
        double dz_off = uz - static_cast<double>(kz);

        ir[0] = (kr - 1 < 0) ? 1 : (kr - 1);
        ir[1] = kr;
        ir[2] = (kr + 1 >= nr + 1) ? nr : (kr + 1);
        jz[0] = (kz - 1 < 0) ? 0 : (kz - 1);
        jz[1] = kz;
        jz[2] = (kz + 1 >= nz + 1) ? nz : (kz + 1);

        double hmr = 0.5 - dr_off, hpr = 0.5 + dr_off;
        double wr[3] = {0.5 * hmr * hmr, 0.75 - dr_off * dr_off, 0.5 * hpr * hpr};
        double hmz = 0.5 - dz_off, hpz = 0.5 + dz_off;
        double wz[3] = {0.5 * hmz * hmz, 0.75 - dz_off * dz_off, 0.5 * hpz * hpz};

        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                c[a * 3 + b] = rint_i64((wr[a] * wz[b]) * scale);
            }
        }
        cell_key = kr * stride + kz;
    }

    unsigned int active_mask = __ballot_sync(0xFFFFFFFFu, is_live);
    if (!is_live) {
        return;
    }

    int lane = static_cast<int>(threadIdx.x & 31);
    unsigned int peer_mask = __match_any_sync(active_mask, cell_key);
    int leader = __ffs(peer_mask) - 1;

    int64_t sc[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        sc[k] = warp_subgroup_sum_i64(peer_mask, lane, c[k]);
    }

    if (lane == leader) {
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            int row = ir[a] * stride;
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                int64_t val = sc[a * 3 + b];
                if (val != 0) {
                    int dst = fold_map[row + jz[b]];
                    atomic_add_i64_global(&accumulator[dst], val);
                }
            }
        }
    }
}
