// Native CUDA C++ Fused Particle Super-Kernel (Tier 1.2) for Open-CFT PIC2D.
//
// Fuses for every live electron in registers (1 global SoA read + 1 global SoA write):
//   (a) CIC (shape_order=1) bilinear / Lewis EC or TSC (shape_order=2) 3x3 quadratic B-spline
//       analytical-gradient E gather & bilinear B gather
//   (b) Relativistic / non-relativistic Boris or ECsim midpoint push in cylindrical (r, z)
//       with exact meridional coordinate rotation and r = 0 axis reflection
//   (c) Wall / anode / exit boundary classification, absorption (alive = 0), exact int64
//       surface charge deposition, and SEE wall-hit telemetry queue recording (fail-closed)
//   (d) In-register anomalous cross-field Bohm / local 2D ECDI scattering (alpha_2d bilinear
//       sample when enabled, stateless deterministic Philox4x32-10 RNG per (seed, step, pid))
//   (e) In-register MCC null-collision check against spatially varying n_neutral(r, z)
//       (elastic, arbitrary multi-level excitation 1..16 with per-level tallies, ionization;
//       appends newborn ion/electron pairs to device birth queue via atomic counter, fail-closed)
//   (f) Warp-aggregated / shared-memory-tiled exact int64 CIC or 3x3 TSC charge deposit and
//       optional FP64 rho_e / ECsim susceptibility sigma_e deposition before a single SoA writeback.
//
// Compiled on demand via NVRTC (or nvcc fallback) and launched on Warp's active CUDA stream
// so every launch captures natively inside wp.ScopedCapture CUDA graphs.

#if !defined(__CUDACC_RTC__)
#include <stdint.h>
#else
#ifndef __NVRTC_SELF_CONTAINED_TYPES__
#define __NVRTC_SELF_CONTAINED_TYPES__
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#endif
#endif

static constexpr double SUPER_LIGHT_SPEED = 299792458.0;
static constexpr double SUPER_C2 = SUPER_LIGHT_SPEED * SUPER_LIGHT_SPEED;
static constexpr double SUPER_INV_C2 = 1.0 / SUPER_C2;
static constexpr float SUPER_INV_C2_F = 1.1126500560536185e-17f;
static constexpr double SUPER_EV_J = 1.602176634e-19;
static constexpr double SUPER_TWO_PI = 6.283185307179586476925286766559;

// Fixed stats buffer slot indices (float64 device array, length >= SUPER_STAT_COUNT).
static constexpr int SUPER_STAT_WORK = 0;
static constexpr int SUPER_STAT_MAX_SPEED2 = 1;
static constexpr int SUPER_STAT_INVALID = 2;
static constexpr int SUPER_STAT_ANODE_COUNT = 3;
static constexpr int SUPER_STAT_EXIT_COUNT = 4;
static constexpr int SUPER_STAT_WALL_COUNT = 5;
static constexpr int SUPER_STAT_ANODE_ENERGY = 6;
static constexpr int SUPER_STAT_EXIT_ENERGY = 7;
static constexpr int SUPER_STAT_WALL_ENERGY = 8;
static constexpr int SUPER_STAT_BOHM_HITS = 9;
static constexpr int SUPER_STAT_MCC_CANDIDATES = 10;
static constexpr int SUPER_STAT_MCC_ELASTIC = 11;
static constexpr int SUPER_STAT_MCC_EXCITATION = 12;
static constexpr int SUPER_STAT_MCC_IONIZATION = 13;
static constexpr int SUPER_STAT_MCC_NULL = 14;
static constexpr int SUPER_STAT_MCC_INELASTIC_J = 15;
static constexpr int SUPER_STAT_BIRTH_OVERFLOW = 16;
static constexpr int SUPER_STAT_WALL_OVERFLOW = 17;
static constexpr int SUPER_STAT_SURVIVING = 18;
static constexpr int SUPER_STAT_PZ_IMPULSE = 19;
static constexpr int SUPER_STAT_PZ_COLLISIONS = 20;
static constexpr int SUPER_STAT_META_STEPWISE = 21;
static constexpr int SUPER_STAT_META_SUPERELASTIC = 22;
static constexpr int SUPER_STAT_ION_PLUME = 23;
static constexpr int SUPER_MAX_EXC_LEVELS = 16;
static constexpr int SUPER_STAT_EXC_LEVELS = 24;  // slots 24..39: per-level excitation tallies (up to 16 levels)
static constexpr int SUPER_STAT_MI_DIRECT_XE2 = 40;
static constexpr int SUPER_STAT_MI_DIRECT_XE3 = 41;
static constexpr int SUPER_STAT_MI_E_BORN = 42;
static constexpr int SUPER_STAT_MI_I_BORN = 43;
static constexpr int SUPER_STAT_MI_INELASTIC_EV = 44;
static constexpr int SUPER_STAT_MI_PZ_COLL = 45;
static constexpr int SUPER_STAT_COUNT = 48;

// Strictly 8-byte aligned POD parameter struct (exact byte layout matched by Python ctypes.Structure).
struct alignas(8) SuperParticleParams {
    // --- 32 x 64-bit device pointers (256 bytes) ---
    const double* alpha_2d_ptr;
    const double* sigma_tables;
    const double* exc_thresholds_ptr;
    const double* n_neutral_ptr;
    const double* neutral_scale_ptr;
    const int32_t* plasma_cell_ptr;
    const int32_t* plasma_node_ptr;
    const int32_t* step_counter_ptr;
    const double* weight_mult_ptr;
    const int32_t* slots_ptr;
    const double* meta_density_ptr;
    const double* meta_table_ptr;
    const int64_t* branching_units_ptr;
    int64_t* sink_iz_ptr;
    int64_t* sink_exc_ptr;
    int64_t* sink_miz_ptr;
    int64_t* sink_msuper_ptr;
    const double* gas_drift_r_ptr;
    const double* gas_drift_t_ptr;
    const double* gas_drift_z_ptr;
    const double* gas_thermal_ptr;
    const double* mi_table_ptr;
    int32_t* birth_e_count_ptr;
    int32_t* birth_e_offset_ptr;
    int32_t* birth_charge_state_ptr;
    double* birth_e2_vr_ptr;
    double* birth_e2_vt_ptr;
    double* birth_e2_vz_ptr;
    double* birth_e3_vr_ptr;
    double* birth_e3_vt_ptr;
    double* birth_e3_vz_ptr;
    int32_t* birth_origin_ptr;

    // --- 44 x 64-bit scalars (352 bytes) ---
    double dr;
    double dz;
    double inv_dr;
    double inv_dz;
    double r_max;
    double z_min;
    double z_max;
    double dt;
    double charge;
    double mass;
    double q_over_m;
    double weight;
    double mass_weight;
    double fixed_point_scale;
    int64_t charge_sign;
    double ion_mass_weight;
    double ion_thermal;
    double alpha_scalar;
    double dt_e_over_m;
    double nu_max;
    double mcc_prob;
    double e_min;
    double dlog_e;
    double e_max;
    double threshold_exc;
    double threshold_ion;
    double vahedi_b_ev;
    double n_neutral_scalar;
    double z_exit;
    double r_outer;
    double r_exit;
    double ecsim_mass_coeff;
    double meta_step_ev;
    double meta_max_ev;
    double meta_threshold;
    double meta_energy;
    double sink_unit;
    double mi_nu_max;
    double mi_prob;
    double mi_step_ev;
    double mi_max_ev;
    double mi_th_d2;
    double mi_th_d3;
    double mi_ion_thermal;

    // --- 34 x 32-bit ints (136 bytes; total = 744 bytes, 8-byte aligned) ---
    int32_t nr;
    int32_t nz;
    int32_t node_count;
    int32_t cell_count;
    int32_t n_particles;
    int32_t slot_index;
    int32_t bohm_enabled;
    int32_t use_local_alpha;
    int32_t bohm_mode;
    int32_t mcc_enabled;
    int32_t n_energy_bins;
    int32_t n_exc;
    int32_t mcc_log_grid;
    int32_t neutral_layout;
    int32_t has_plume;
    int32_t ec_gather;
    int32_t relativistic;
    int32_t fp32_compute;
    int32_t fuse_deposit;
    int32_t deposit_ecsim_sigma;
    int32_t birth_capacity;
    int32_t wall_queue_capacity;
    int32_t weighted;
    int32_t rng_seed;
    int32_t step_index;
    int32_t shape_order;  // 1 = CIC bilinear (default), 2 = TSC 2nd-order quadratic B-spline (3x3)
    int32_t meta_on;
    int32_t meta_points;
    int32_t spatial_on;
    int32_t mi_direct_enabled;
    int32_t mi_include_d2;
    int32_t mi_include_d3;
    int32_t mi_points;
    int32_t _pad0;
};

static_assert(sizeof(SuperParticleParams) == 744, "SuperParticleParams ABI size mismatch");
static_assert(alignof(SuperParticleParams) == 8, "SuperParticleParams ABI alignment mismatch");

// ---------------------------------------------------------------------------
// Stateless deterministic Philox4x32-10 PRNG (Salmon et al., SC11)
// ---------------------------------------------------------------------------

struct Philox4 {
    uint32_t v[4];
};

__device__ __forceinline__ Philox4 philox4x32_10(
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
        uint64_t p0 = static_cast<uint64_t>(M0) * static_cast<uint64_t>(c0);
        uint64_t p1 = static_cast<uint64_t>(M1) * static_cast<uint64_t>(c2);
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);

        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;

        k0 += W0;
        k1 += W1;
    }

    Philox4 out;
    out.v[0] = c0;
    out.v[1] = c1;
    out.v[2] = c2;
    out.v[3] = c3;
    return out;
}

__device__ __forceinline__ double u32_to_unit_f64(uint32_t x) {
    // Open interval (0, 1) midpoint mapping: strictly > 0 and < 1, safe for log().
    return (static_cast<double>(x) + 0.5) * 2.3283064365386962890625e-10;
}

// ---------------------------------------------------------------------------
// Numeric, atomic, and warp-aggregation helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ int64_t rint_i64(double x) {
    return static_cast<int64_t>(rint(x));
}

__device__ __forceinline__ void atomic_add_i64(int64_t* addr, int64_t val) {
    if (val != 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(val));
    }
}

__device__ __forceinline__ void atomic_max_nonneg_f64(double* addr, double val) {
    if (val > 0.0) {
        atomicMax(
            reinterpret_cast<unsigned long long*>(addr),
            static_cast<unsigned long long>(__double_as_longlong(val))
        );
    }
}

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ double clamp_d(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ float clamp_f(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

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

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ double warp_reduce_max_f64(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        double other = __shfl_down_sync(0xFFFFFFFFu, val, offset);
        if (other > val) val = other;
    }
    return val;
}

// ---------------------------------------------------------------------------
// Physics helpers (exact match to Open-CFT WarpBackend kernels)
// ---------------------------------------------------------------------------

__device__ __forceinline__ double kinetic_energy_f64(double vx, double vy, double vz, double mass_weight) {
    double speed2 = vx * vx + vy * vy + vz * vz;
    double b2 = speed2 * SUPER_INV_C2;
    if (b2 > 0.999999999999) b2 = 0.999999999999;
    double gm1 = b2 / (1.0 + sqrt(1.0 - b2));
    return gm1 * mass_weight * SUPER_C2;
}

__device__ __forceinline__ float kinetic_energy_f32(float vx, float vy, float vz, float mass_weight_c2) {
    float speed2 = vx * vx + vy * vy + vz * vz;
    float b2 = fminf(speed2 * SUPER_INV_C2_F, 0.9999999f);
    float gm1 = b2 / (1.0f + sqrtf(1.0f - b2));
    return gm1 * mass_weight_c2;
}

template <typename T>
struct is_f32_soa {
    static const bool value = false;
};

template <>
struct is_f32_soa<float> {
    static const bool value = true;
};

__device__ __forceinline__ void boris_push_f64(
    double vx0, double vy0, double vz0,
    double ex, double ez,
    double bx, double bz,
    double q_over_m, double dt,
    int relativistic,
    double& vx_n, double& vy_n, double& vz_n
) {
    double half_kick = 0.5 * q_over_m * dt;
    if (relativistic != 0) {
        double speed2 = vx0 * vx0 + vy0 * vy0 + vz0 * vz0;
        double b2 = speed2 * SUPER_INV_C2;
        if (b2 > 0.999999999999) b2 = 0.999999999999;
        double gamma = 1.0 / sqrt(1.0 - b2);
        double ux = gamma * vx0;
        double uy = gamma * vy0;
        double uz = gamma * vz0;

        double ux_m = ux + half_kick * ex;
        double uy_m = uy;
        double uz_m = uz + half_kick * ez;

        double gamma_m = sqrt(1.0 + (ux_m * ux_m + uy_m * uy_m + uz_m * uz_m) * SUPER_INV_C2);
        double tx = (half_kick * bx) / gamma_m;
        double tz = (half_kick * bz) / gamma_m;
        double t2 = tx * tx + tz * tz;
        double inv_1pt2 = 2.0 / (1.0 + t2);
        double sx = tx * inv_1pt2;
        double sz = tz * inv_1pt2;

        double upx = ux_m + uy_m * tz;
        double upy = uy_m + (uz_m * tx - ux_m * tz);
        double upz = uz_m - uy_m * tx;

        double ux_p = ux_m + upy * sz;
        double uy_p = uy_m + (upz * sx - upx * sz);
        double uz_p = uz_m - upy * sx;

        double ux_n = ux_p + half_kick * ex;
        double uy_n = uy_p;
        double uz_n = uz_p + half_kick * ez;

        double gamma_n = sqrt(1.0 + (ux_n * ux_n + uy_n * uy_n + uz_n * uz_n) * SUPER_INV_C2);
        double inv_gn = 1.0 / gamma_n;
        vx_n = ux_n * inv_gn;
        vy_n = uy_n * inv_gn;
        vz_n = uz_n * inv_gn;
    } else {
        double vx_m = vx0 + half_kick * ex;
        double vy_m = vy0;
        double vz_m = vz0 + half_kick * ez;

        double tx = half_kick * bx;
        double tz = half_kick * bz;
        double t2 = tx * tx + tz * tz;
        double inv_1pt2 = 2.0 / (1.0 + t2);
        double sx = tx * inv_1pt2;
        double sz = tz * inv_1pt2;

        double vpx = vx_m + vy_m * tz;
        double vpy = vy_m + (vz_m * tx - vx_m * tz);
        double vpz = vz_m - vy_m * tx;

        double vx_p = vx_m + vpy * sz;
        double vy_p = vy_m + (vpz * sx - vpx * sz);
        double vz_p = vz_m - vpy * sx;

        vx_n = vx_p + half_kick * ex;
        vy_n = vy_p;
        vz_n = vz_p + half_kick * ez;
    }
}

__device__ __forceinline__ void boris_push_f32(
    float vx0, float vy0, float vz0,
    float ex, float ez,
    float bx, float bz,
    float half_kick,
    int relativistic,
    float& vx_n, float& vy_n, float& vz_n
) {
    if (relativistic != 0) {
        // Cancellation-free gamma - 1 formulation matching warp_mixed_precision.py
        float speed2 = vx0 * vx0 + vy0 * vy0 + vz0 * vz0;
        float b2 = fminf(speed2 * SUPER_INV_C2_F, 0.9999999f);
        float inv_g = sqrtf(1.0f - b2);
        float gm1 = b2 / (inv_g * (1.0f + inv_g));
        float ux = vx0 + gm1 * vx0;
        float uy = vy0 + gm1 * vy0;
        float uz = vz0 + gm1 * vz0;

        float ux_m = ux + half_kick * ex;
        float uy_m = uy;
        float uz_m = uz + half_kick * ez;

        float gamma_m = sqrtf(1.0f + (ux_m * ux_m + uy_m * uy_m + uz_m * uz_m) * SUPER_INV_C2_F);
        float inv_gm = 1.0f / gamma_m;
        float tx = half_kick * bx * inv_gm;
        float tz = half_kick * bz * inv_gm;
        float inv_1pt2 = 2.0f / (1.0f + tx * tx + tz * tz);
        float sx = tx * inv_1pt2;
        float sz = tz * inv_1pt2;

        float upx = ux_m + uy_m * tz;
        float upy = uy_m + (uz_m * tx - ux_m * tz);
        float upz = uz_m - uy_m * tx;

        float ux_p = ux_m + upy * sz;
        float uy_p = uy_m + (upz * sx - upx * sz);
        float uz_p = uz_m - upy * sx;

        float ux_n = ux_p + half_kick * ex;
        float uy_n = uy_p;
        float uz_n = uz_p + half_kick * ez;

        float un2_c2 = (ux_n * ux_n + uy_n * uy_n + uz_n * uz_n) * SUPER_INV_C2_F;
        float gamma_n = sqrtf(1.0f + un2_c2);
        if (un2_c2 < 0.5f) {
            float frac = (un2_c2 / (1.0f + gamma_n)) / gamma_n;
            vx_n = ux_n - frac * ux_n;
            vy_n = uy_n - frac * uy_n;
            vz_n = uz_n - frac * uz_n;
        } else {
            float inv_gn = 1.0f / gamma_n;
            vx_n = ux_n * inv_gn;
            vy_n = uy_n * inv_gn;
            vz_n = uz_n * inv_gn;
        }
    } else {
        float vx_m = vx0 + half_kick * ex;
        float vy_m = vy0;
        float vz_m = vz0 + half_kick * ez;
        float tx = half_kick * bx;
        float tz = half_kick * bz;
        float inv_1pt2 = 2.0f / (1.0f + tx * tx + tz * tz);
        float sx = tx * inv_1pt2;
        float sz = tz * inv_1pt2;
        float vpx = vx_m + vy_m * tz;
        float vpy = vy_m + (vz_m * tx - vx_m * tz);
        float vpz = vz_m - vy_m * tx;
        float vx_p = vx_m + vpy * sz;
        float vy_p = vy_m + (vpz * sx - vpx * sz);
        float vz_p = vz_m - vpy * sx;
        vx_n = vx_p + half_kick * ex;
        vy_n = vy_p;
        vz_n = vz_p + half_kick * ez;
    }
}

__device__ __forceinline__ void isotropic_scatter_f64(
    double speed, double u1, double u2,
    double& out_r, double& out_t, double& out_z
) {
    double cos_chi = 1.0 - 2.0 * u1;
    double sin_chi = sqrt(fmax(0.0, 1.0 - cos_chi * cos_chi));
    double phi = SUPER_TWO_PI * u2;
    double s_phi, c_phi;
    sincos(phi, &s_phi, &c_phi);
    out_r = speed * sin_chi * c_phi;
    out_t = speed * sin_chi * s_phi;
    out_z = speed * cos_chi;
}

__device__ __forceinline__ void rotate_about_field_f64(
    double vr, double vt, double vz,
    double br, double bz, double phi,
    double& out_r, double& out_t, double& out_z
) {
    double b_mag = sqrt(br * br + bz * bz);
    if (b_mag <= 0.0) {
        out_r = vr;
        out_t = vt;
        out_z = vz;
        return;
    }
    double inv_b = 1.0 / b_mag;
    double nr = br * inv_b;
    double nz = bz * inv_b;
    double s, c;
    sincos(phi, &s, &c);
    double k = (nr * vr + nz * vz) * (1.0 - c);
    out_r = vr * c + (-nz * vt) * s + nr * k;
    out_t = vt * c + (nz * vr - nr * vz) * s;
    out_z = vz * c + (nr * vt) * s + nz * k;
}

__device__ __forceinline__ double sigma_lookup_f64(
    const double* __restrict__ table,
    int n_bins,
    double e_min,
    double step_or_dlog,
    double e_max,
    int log_grid,
    double energy_ev,
    int process_row
) {
    if (table == nullptr || n_bins < 2) {
        return 0.0;
    }
    double pos;
    if (log_grid != 0) {
        if (energy_ev <= e_min) {
            pos = 0.0;
        } else {
            double ec = energy_ev > e_max ? e_max : energy_ev;
            pos = log(ec / e_min) / step_or_dlog;
        }
    } else {
        double ec = clamp_d(energy_ev, e_min, e_max);
        pos = (ec - e_min) / step_or_dlog;
    }
    int idx = static_cast<int>(floor(pos));
    idx = clamp_i(idx, 0, n_bins - 2);
    double frac = clamp_d(pos - static_cast<double>(idx), 0.0, 1.0);
    int off = process_row * n_bins + idx;
    double lo = table[off];
    double hi = table[off + 1];
    return lo + frac * (hi - lo);
}

__device__ __forceinline__ int fold_node(const int32_t* __restrict__ fold_map, int raw_idx) {
    return (fold_map != nullptr) ? fold_map[raw_idx] : raw_idx;
}

__device__ __forceinline__ void tsc_1d_f64(
    double u_raw,
    int n_cells,
    int reflect_low,
    int& idx0, int& idx1, int& idx2,
    double& w0, double& w1, double& w2,
    double& d_out,
    int& k_out
) {
    double u = clamp_d(u_raw, 0.0, static_cast<double>(n_cells));
    int k = clamp_i(static_cast<int>(floor(u + 0.5)), 0, n_cells);
    double d = u - static_cast<double>(k);
    double hm = 0.5 - d;
    double hp = 0.5 + d;
    w0 = 0.5 * (hm * hm);
    w1 = 0.75 - d * d;
    w2 = 0.5 * (hp * hp);
    int im1 = k - 1;
    if (im1 < 0) {
        im1 = (reflect_low != 0) ? 1 : 0;
    }
    int ip1 = k + 1;
    if (ip1 > n_cells) {
        ip1 = n_cells;
    }
    idx0 = im1;
    idx1 = k;
    idx2 = ip1;
    d_out = d;
    k_out = k;
}

__device__ __forceinline__ void tsc_1d_f32(
    float u_raw,
    int n_cells,
    int reflect_low,
    int& idx0, int& idx1, int& idx2,
    float& w0, float& w1, float& w2,
    float& d_out,
    int& k_out
) {
    float u = clamp_f(u_raw, 0.0f, static_cast<float>(n_cells));
    int k = clamp_i(static_cast<int>(floorf(u + 0.5f)), 0, n_cells);
    float d = u - static_cast<float>(k);
    float hm = 0.5f - d;
    float hp = 0.5f + d;
    w0 = 0.5f * (hm * hm);
    w2 = 0.5f * (hp * hp);
    w1 = 1.0f - w0 - w2;
    int im1 = k - 1;
    if (im1 < 0) {
        im1 = (reflect_low != 0) ? 1 : 0;
    }
    int ip1 = k + 1;
    if (ip1 > n_cells) {
        ip1 = n_cells;
    }
    idx0 = im1;
    idx1 = k;
    idx2 = ip1;
    d_out = d;
    k_out = k;
}

// Core per-particle fused step operating in registers (FP64 state or native FP32 compute).
// Templated on SHAPE_ORDER (1 = CIC bilinear, 2 = TSC 3x3 quadratic B-spline) and FP32_FAST
// so CIC has zero register/branch overhead and FP32 SoA executes gather+push+advance in native FP32.
struct ParticleStepStats {
    double work;
    double speed2;
    double dpz_push;
    double dpz_coll;
    double bohm_hit;
    double mcc_cand;
    double mcc_el;
    double mcc_exc;
    double mcc_ion;
    double mcc_null;
    double mcc_inel_j;
    double birth_ovf;
    double wall_ovf;
    double survived;
    double meta_stepwise;
    double meta_superelastic;
    double ion_plume;
    double mi_d2;
    double mi_d3;
    double mi_e_born;
    double mi_i_born;
    double mi_inel_ev;
    double mi_dpz_coll;
};

__device__ __forceinline__ void accum_step_stats(ParticleStepStats& dst, const ParticleStepStats& src) {
    dst.work += src.work;
    if (src.speed2 > dst.speed2) dst.speed2 = src.speed2;
    dst.dpz_push += src.dpz_push;
    dst.dpz_coll += src.dpz_coll;
    dst.bohm_hit += src.bohm_hit;
    dst.mcc_cand += src.mcc_cand;
    dst.mcc_el += src.mcc_el;
    dst.mcc_exc += src.mcc_exc;
    dst.mcc_ion += src.mcc_ion;
    dst.mcc_null += src.mcc_null;
    dst.mcc_inel_j += src.mcc_inel_j;
    dst.birth_ovf += src.birth_ovf;
    dst.wall_ovf += src.wall_ovf;
    dst.survived += src.survived;
    dst.meta_stepwise += src.meta_stepwise;
    dst.meta_superelastic += src.meta_superelastic;
    dst.ion_plume += src.ion_plume;
    dst.mi_d2 += src.mi_d2;
    dst.mi_d3 += src.mi_d3;
    dst.mi_e_born += src.mi_e_born;
    dst.mi_i_born += src.mi_i_born;
    dst.mi_inel_ev += src.mi_inel_ev;
    dst.mi_dpz_coll += src.mi_dpz_coll;
}

__device__ __forceinline__ double sample_neutral_density_f64(
    const SuperParticleParams& params,
    int in_c,
    int jn_c,
    int dep_base,
    double dep_w00,
    double dep_w10,
    double dep_w01,
    double dep_w11
) {
    double n_n = params.n_neutral_scalar;
    if (params.n_neutral_ptr != nullptr) {
        if (params.neutral_layout == 1) {
            n_n = params.n_neutral_ptr[in_c * params.nz + jn_c];
        } else if (params.neutral_layout == 2) {
            int stride = params.nz + 1;
            int bn10 = dep_base + stride;
            n_n = dep_w00 * params.n_neutral_ptr[dep_base]
                + dep_w10 * params.n_neutral_ptr[bn10]
                + dep_w01 * params.n_neutral_ptr[dep_base + 1]
                + dep_w11 * params.n_neutral_ptr[bn10 + 1];
        }
    }
    if (params.neutral_scale_ptr != nullptr) {
        n_n *= params.neutral_scale_ptr[0];
    }
    return n_n;
}

// Shared FP64 MCC + Xe(6s) metastable stepwise/superelastic collision handler
// (called on the rare colliding path from both FP64 and FP32 super-steps).
__device__ __forceinline__ void apply_mcc_and_metastables_f64(
    const SuperParticleParams& params,
    uint32_t pid_u,
    uint32_t key0,
    uint32_t key1,
    const Philox4& r_mcc0,
    int in_c,
    int jn_c,
    int dep_base,
    double dep_w00,
    double dep_w10,
    double dep_w01,
    double dep_w11,
    double r_new,
    double z_new,
    double w_p,
    double mass_weight,
    double& vr_new,
    double& vt_new,
    double& vz_new,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats,
    double& out_el,
    double& out_exc,
    double& out_ion,
    double& out_null,
    double& out_inel_j,
    double& out_bovf,
    double& out_dpz_coll,
    double& out_meta_step,
    double& out_meta_super,
    double& out_ion_plume
) {
    double speed2_c = vr_new * vr_new + vt_new * vt_new + vz_new * vz_new;
    double speed = sqrt(speed2_c);
    double energy_ev = 0.5 * params.mass * speed2_c / SUPER_EV_J;

    int cell = in_c * params.nz + jn_c;
    double n_n = sample_neutral_density_f64(params, in_c, jn_c, dep_base, dep_w00, dep_w10, dep_w01, dep_w11);

    const int n_bins = params.n_energy_bins;
    const int n_exc = params.n_exc > 0 ? params.n_exc : 1;
    double nu_el = n_n * sigma_lookup_f64(
        params.sigma_tables, n_bins, params.e_min, params.dlog_e, params.e_max, params.mcc_log_grid, energy_ev, 0
    ) * speed;

    double nu_exc = 0.0;
    for (int k = 0; k < n_exc; ++k) {
        double thr_k = (params.exc_thresholds_ptr != nullptr)
            ? params.exc_thresholds_ptr[k]
            : params.threshold_exc;
        if (energy_ev >= thr_k) {
            nu_exc += n_n * sigma_lookup_f64(
                params.sigma_tables, n_bins, params.e_min, params.dlog_e, params.e_max, params.mcc_log_grid, energy_ev, 1 + k
            ) * speed;
        }
    }

    double nu_ion = 0.0;
    if (energy_ev >= params.threshold_ion) {
        nu_ion = n_n * sigma_lookup_f64(
            params.sigma_tables, n_bins, params.e_min, params.dlog_e, params.e_max, params.mcc_log_grid, energy_ev, 1 + n_exc
        ) * speed;
    }

    double c1 = nu_el;
    double c2 = c1 + nu_exc;
    double c3 = c2 + nu_ion;
    double c4 = c3;
    double c5 = c3;
    if (params.meta_on != 0 && params.meta_density_ptr != nullptr && params.meta_table_ptr != nullptr) {
        double n_m = params.meta_density_ptr[cell];
        double nu_step = 0.0;
        if (energy_ev >= params.meta_threshold) {
            nu_step = n_m * sigma_lookup_f64(
                params.meta_table_ptr, params.meta_points, 0.0, params.meta_step_ev, params.meta_max_ev, 0, energy_ev, 0
            ) * speed;
        }
        double nu_super = n_m * sigma_lookup_f64(
            params.meta_table_ptr, params.meta_points, 0.0, params.meta_step_ev, params.meta_max_ev, 0, energy_ev, 1
        ) * speed;
        c4 = c3 + nu_step;
        c5 = c4 + nu_super;
    }

    double selector = u32_to_unit_f64(r_mcc0.v[1]) * params.nu_max;
    double u2 = u32_to_unit_f64(r_mcc0.v[2]);
    double u3 = u32_to_unit_f64(r_mcc0.v[3]);
    double vz_pre = vz_new;

    if (selector < c1) {
        // Elastic isotropic scatter (speed preserved)
        double or_, ot_, oz_;
        isotropic_scatter_f64(speed, u2, u3, or_, ot_, oz_);
        vr_new = or_;
        vt_new = ot_;
        vz_new = oz_;
        out_el = 1.0;
        out_dpz_coll += mass_weight * (vz_new - vz_pre);
    } else if (selector < c2) {
        // Excitation (pick level across 1..n_exc levels, record per-level tally & metastable branching)
        int level = 0;
        if (n_exc > 1) {
            double acc = c1;
            int chosen = -1;
            int last_active = 0;
            for (int k = 0; k < n_exc; ++k) {
                double thr_k = (params.exc_thresholds_ptr != nullptr)
                    ? params.exc_thresholds_ptr[k]
                    : params.threshold_exc;
                double nuk = 0.0;
                if (energy_ev >= thr_k) {
                    nuk = n_n * sigma_lookup_f64(
                        params.sigma_tables, n_bins, params.e_min, params.dlog_e, params.e_max, params.mcc_log_grid, energy_ev, 1 + k
                    ) * speed;
                }
                if (nuk > 0.0) {
                    last_active = k;
                }
                acc += nuk;
                if (chosen < 0 && selector < acc) {
                    chosen = k;
                }
            }
            level = (chosen < 0) ? last_active : chosen;
        }
        if (stats != nullptr && level >= 0 && level < SUPER_MAX_EXC_LEVELS) {
            atomicAdd(&stats[SUPER_STAT_EXC_LEVELS + level], 1.0);
        }
        if (params.meta_on != 0 && params.sink_exc_ptr != nullptr && params.branching_units_ptr != nullptr) {
            atomic_add_i64(
                &params.sink_exc_ptr[cell],
                rint_i64(static_cast<double>(params.branching_units_ptr[level]) * w_p)
            );
        }
        double thr = (params.exc_thresholds_ptr != nullptr)
            ? params.exc_thresholds_ptr[level]
            : params.threshold_exc;
        double rem = fmax(energy_ev - thr, 0.0);
        double new_speed = sqrt(2.0 * rem * SUPER_EV_J / params.mass);
        double or_, ot_, oz_;
        isotropic_scatter_f64(new_speed, u2, u3, or_, ot_, oz_);
        vr_new = or_;
        vt_new = ot_;
        vz_new = oz_;
        out_exc = 1.0;
        out_inel_j = thr * SUPER_EV_J * w_p;
        out_dpz_coll += mass_weight * (vz_new - vz_pre);
    } else if (selector < c5) {
        if (selector >= c4) {
            // Superelastic de-excitation: e + Xe* -> e + Xe + E_meta
            double gained = energy_ev + params.meta_energy;
            double new_speed = sqrt(2.0 * gained * SUPER_EV_J / params.mass);
            double or_, ot_, oz_;
            isotropic_scatter_f64(new_speed, u2, u3, or_, ot_, oz_);
            vr_new = or_;
            vt_new = ot_;
            vz_new = oz_;
            if (params.sink_msuper_ptr != nullptr) {
                atomic_add_i64(&params.sink_msuper_ptr[cell], rint_i64(params.sink_unit * w_p));
            }
            out_meta_super = 1.0;
            out_inel_j = -params.meta_energy * SUPER_EV_J * w_p;
            out_dpz_coll += mass_weight * (vz_new - vz_pre);
        } else {
            // Ground ionization (selector < c3) or metastable stepwise ionization (c3 <= selector < c4)
            const bool is_stepwise = (selector >= c3);
            const double thr_iz = is_stepwise ? params.meta_threshold : params.threshold_ion;

            Philox4 r_ion1 = philox4x32_10(pid_u, 3u, 0u, 0u, key0, key1);
            Philox4 r_ion2 = philox4x32_10(pid_u, 4u, 0u, 0u, key0, key1);

            double avail = fmax(energy_ev - thr_iz, 0.0);
            double u4 = u32_to_unit_f64(r_ion1.v[0]);
            double b_ev = params.vahedi_b_ev;
            double e_sec = clamp_d(b_ev * tan(u4 * atan(avail / (2.0 * b_ev))), 0.0, avail);
            double e_pri = avail - e_sec;

            double pri_speed = sqrt(2.0 * e_pri * SUPER_EV_J / params.mass);
            double or_, ot_, oz_;
            isotropic_scatter_f64(pri_speed, u2, u3, or_, ot_, oz_);
            vr_new = or_;
            vt_new = ot_;
            vz_new = oz_;

            double sec_speed = sqrt(2.0 * e_sec * SUPER_EV_J / params.mass);
            double u5 = u32_to_unit_f64(r_ion1.v[1]);
            double u6 = u32_to_unit_f64(r_ion1.v[2]);
            double svr, svt, svz;
            isotropic_scatter_f64(sec_speed, u5, u6, svr, svt, svz);

            // Newborn ion Maxwellian via Box-Muller (local gas moments when spatial_on)
            double u7 = fmax(u32_to_unit_f64(r_ion2.v[0]), 1.0e-30);
            double u8 = u32_to_unit_f64(r_ion2.v[1]);
            double u9 = fmax(u32_to_unit_f64(r_ion2.v[2]), 1.0e-30);
            double u10 = u32_to_unit_f64(r_ion2.v[3]);
            double rad1 = sqrt(-2.0 * log(u7));
            double rad2 = sqrt(-2.0 * log(u9));
            double s8, c8;
            sincos(SUPER_TWO_PI * u8, &s8, &c8);
            double th_gas = params.ion_thermal;
            double ur_gas = 0.0, ut_gas = 0.0, uz_gas = 0.0;
            if (params.spatial_on != 0 && params.gas_drift_r_ptr != nullptr) {
                ur_gas = params.gas_drift_r_ptr[cell];
                ut_gas = params.gas_drift_t_ptr[cell];
                uz_gas = params.gas_drift_z_ptr[cell];
                if (params.gas_thermal_ptr != nullptr && params.gas_thermal_ptr[cell] > 0.0) {
                    th_gas = params.gas_thermal_ptr[cell];
                }
            }
            double ivr = ur_gas + th_gas * rad1 * c8;
            double ivt = ut_gas + th_gas * rad1 * s8;
            double ivz = uz_gas + th_gas * rad2 * cos(SUPER_TWO_PI * u10);

            // Book neutral or metastable atom sink at the event cell (exact match to mcc_kernel)
            if (is_stepwise) {
                if (params.sink_miz_ptr != nullptr) {
                    atomic_add_i64(&params.sink_miz_ptr[cell], rint_i64(params.sink_unit * w_p));
                }
            } else if (params.spatial_on != 0 && params.sink_iz_ptr != nullptr) {
                atomic_add_i64(&params.sink_iz_ptr[cell], rint_i64(params.sink_unit * w_p));
            }

            // Append to device birth queue via atomic counter (strictly fail-closed on overflow)
            if (birth_count != nullptr) {
                int bidx = atomicAdd(birth_count, 1);
                if (bidx < params.birth_capacity) {
                    int e_off = (params.birth_e_count_ptr != nullptr)
                        ? atomicAdd(params.birth_e_count_ptr, 1)
                        : bidx;
                    if (params.birth_e_offset_ptr != nullptr) params.birth_e_offset_ptr[bidx] = e_off;
                    if (params.birth_charge_state_ptr != nullptr) params.birth_charge_state_ptr[bidx] = 1;
                    if (params.birth_origin_ptr != nullptr) params.birth_origin_ptr[bidx] = is_stepwise ? 1 : 0;
                    if (birth_r != nullptr) birth_r[bidx] = r_new;
                    if (birth_z != nullptr) birth_z[bidx] = z_new;
                    if (birth_e_vr != nullptr) birth_e_vr[bidx] = svr;
                    if (birth_e_vt != nullptr) birth_e_vt[bidx] = svt;
                    if (birth_e_vz != nullptr) birth_e_vz[bidx] = svz;
                    if (birth_i_vr != nullptr) birth_i_vr[bidx] = ivr;
                    if (birth_i_vt != nullptr) birth_i_vt[bidx] = ivt;
                    if (birth_i_vz != nullptr) birth_i_vz[bidx] = ivz;
                    if (birth_weight != nullptr) birth_weight[bidx] = w_p;
                } else {
                    if (birth_overflow != nullptr) {
                        atomicAdd(birth_overflow, 1);
                    }
                    out_bovf = 1.0;
                }
            }

            out_ion = 1.0;
            if (is_stepwise) {
                out_meta_step = 1.0;
            }
            if (params.has_plume != 0 && z_new >= params.z_exit) {
                out_ion_plume = w_p;
            }
            out_inel_j = thr_iz * SUPER_EV_J * w_p;
            out_dpz_coll += mass_weight * (vz_new - vz_pre);
        }
    } else {
        out_null = 1.0;
    }
}

// Shared FP64 direct multi-ionization handler: e + Xe -> 3e + Xe2+ and e + Xe -> 4e + Xe3+.
__device__ __forceinline__ void apply_direct_multispecies_f64(
    const SuperParticleParams& params,
    uint32_t pid_u,
    uint32_t key0,
    uint32_t key1,
    const Philox4& r_mi0,
    int in_c,
    int jn_c,
    int dep_base,
    double dep_w00,
    double dep_w10,
    double dep_w01,
    double dep_w11,
    double r_new,
    double z_new,
    double w_p,
    double mass_weight,
    double& vr_new,
    double& vt_new,
    double& vz_new,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double& out_bovf,
    double& out_mi_d2,
    double& out_mi_d3,
    double& out_mi_e_born,
    double& out_mi_i_born,
    double& out_mi_inel_ev,
    double& out_mi_dpz_coll
) {
    double speed2_m = vr_new * vr_new + vt_new * vt_new + vz_new * vz_new;
    double speed_m = sqrt(speed2_m);
    double energy_ev = 0.5 * params.mass * speed2_m / SUPER_EV_J;
    double min_th = (params.mi_include_d2 != 0) ? params.mi_th_d2 : params.mi_th_d3;
    if (energy_ev < min_th) {
        return;
    }

    int cell = in_c * params.nz + jn_c;
    double n_n = sample_neutral_density_f64(params, in_c, jn_c, dep_base, dep_w00, dep_w10, dep_w01, dep_w11);

    double nu2 = 0.0;
    if (params.mi_include_d2 != 0 && energy_ev >= params.mi_th_d2) {
        nu2 = n_n * sigma_lookup_f64(
            params.mi_table_ptr, params.mi_points, 0.0, params.mi_step_ev, params.mi_max_ev, 0, energy_ev, 0
        ) * speed_m;
    }
    double nu3 = 0.0;
    if (params.mi_include_d3 != 0 && energy_ev >= params.mi_th_d3) {
        nu3 = n_n * sigma_lookup_f64(
            params.mi_table_ptr, params.mi_points, 0.0, params.mi_step_ev, params.mi_max_ev, 0, energy_ev, 1
        ) * speed_m;
    }

    double sel = u32_to_unit_f64(r_mi0.v[1]) * params.mi_nu_max;
    int q_born = 0;
    double th_mi = 0.0;
    if (sel < nu2) {
        q_born = 2;
        th_mi = params.mi_th_d2;
    } else if (sel < nu2 + nu3) {
        q_born = 3;
        th_mi = params.mi_th_d3;
    } else {
        return;
    }

    Philox4 r_mi1 = philox4x32_10(pid_u, 6u, 0u, 0u, key0, key1);
    Philox4 r_mi2 = philox4x32_10(pid_u, 7u, 0u, 0u, key0, key1);
    Philox4 r_mi3 = philox4x32_10(pid_u, 8u, 0u, 0u, key0, key1);
    Philox4 r_mi4 = philox4x32_10(pid_u, 9u, 0u, 0u, key0, key1);

    // Partition remaining kinetic energy across primary + q_born secondary electrons (matches warp_multispecies.py)
    double avail = fmax(energy_ev - th_mi, 0.0);
    double e_rem = avail;
    double e_s1 = u32_to_unit_f64(r_mi0.v[2]) * e_rem * 0.5;
    e_rem = fmax(e_rem - e_s1, 0.0);
    double e_s2 = u32_to_unit_f64(r_mi0.v[3]) * e_rem * 0.5;
    e_rem = fmax(e_rem - e_s2, 0.0);
    double e_s3 = 0.0;
    if (q_born == 3) {
        e_s3 = u32_to_unit_f64(r_mi1.v[0]) * e_rem * 0.5;
        e_rem = fmax(e_rem - e_s3, 0.0);
    }
    double e_prim = e_rem;

    double vz_pre = vz_new;
    double pvr, pvt, pvz;
    isotropic_scatter_f64(
        sqrt(2.0 * e_prim * SUPER_EV_J / params.mass),
        u32_to_unit_f64(r_mi1.v[1]), u32_to_unit_f64(r_mi1.v[2]),
        pvr, pvt, pvz
    );
    vr_new = pvr;
    vt_new = pvt;
    vz_new = pvz;

    double s1r, s1t, s1z;
    isotropic_scatter_f64(
        sqrt(2.0 * e_s1 * SUPER_EV_J / params.mass),
        u32_to_unit_f64(r_mi1.v[3]), u32_to_unit_f64(r_mi2.v[0]),
        s1r, s1t, s1z
    );
    double s2r, s2t, s2z;
    isotropic_scatter_f64(
        sqrt(2.0 * e_s2 * SUPER_EV_J / params.mass),
        u32_to_unit_f64(r_mi2.v[1]), u32_to_unit_f64(r_mi2.v[2]),
        s2r, s2t, s2z
    );
    double s3r = 0.0, s3t = 0.0, s3z = 0.0;
    if (q_born == 3) {
        isotropic_scatter_f64(
            sqrt(2.0 * e_s3 * SUPER_EV_J / params.mass),
            u32_to_unit_f64(r_mi2.v[3]), u32_to_unit_f64(r_mi3.v[0]),
            s3r, s3t, s3z
        );
    }

    // Thermal born Xe^{q+} ion (Box-Muller, local gas moments if spatial_on)
    double u7 = fmax(u32_to_unit_f64(r_mi4.v[0]), 1.0e-30);
    double u8 = u32_to_unit_f64(r_mi4.v[1]);
    double u9 = fmax(u32_to_unit_f64(r_mi4.v[2]), 1.0e-30);
    double u10 = u32_to_unit_f64(r_mi4.v[3]);
    double rad1 = sqrt(-2.0 * log(u7));
    double rad2 = sqrt(-2.0 * log(u9));
    double s8, c8;
    sincos(SUPER_TWO_PI * u8, &s8, &c8);
    double th_gas = params.mi_ion_thermal > 0.0 ? params.mi_ion_thermal : params.ion_thermal;
    double ur_gas = 0.0, ut_gas = 0.0, uz_gas = 0.0;
    if (params.spatial_on != 0 && params.gas_drift_r_ptr != nullptr) {
        ur_gas = params.gas_drift_r_ptr[cell];
        ut_gas = params.gas_drift_t_ptr[cell];
        uz_gas = params.gas_drift_z_ptr[cell];
        if (params.gas_thermal_ptr != nullptr && params.gas_thermal_ptr[cell] > 0.0) {
            th_gas = params.gas_thermal_ptr[cell];
        }
    }
    double ivr = ur_gas + th_gas * rad1 * c8;
    double ivt = ut_gas + th_gas * rad1 * s8;
    double ivz = uz_gas + th_gas * rad2 * cos(SUPER_TWO_PI * u10);

    if (birth_count != nullptr) {
        int bidx = atomicAdd(birth_count, 1);
        if (bidx < params.birth_capacity) {
            int e_off = (params.birth_e_count_ptr != nullptr)
                ? atomicAdd(params.birth_e_count_ptr, q_born)
                : bidx;
            if (params.birth_e_offset_ptr != nullptr) params.birth_e_offset_ptr[bidx] = e_off;
            if (params.birth_charge_state_ptr != nullptr) params.birth_charge_state_ptr[bidx] = q_born;
            if (params.birth_origin_ptr != nullptr) params.birth_origin_ptr[bidx] = q_born;
            if (birth_r != nullptr) birth_r[bidx] = r_new;
            if (birth_z != nullptr) birth_z[bidx] = z_new;
            if (birth_e_vr != nullptr) birth_e_vr[bidx] = s1r;
            if (birth_e_vt != nullptr) birth_e_vt[bidx] = s1t;
            if (birth_e_vz != nullptr) birth_e_vz[bidx] = s1z;
            if (params.birth_e2_vr_ptr != nullptr) params.birth_e2_vr_ptr[bidx] = s2r;
            if (params.birth_e2_vt_ptr != nullptr) params.birth_e2_vt_ptr[bidx] = s2t;
            if (params.birth_e2_vz_ptr != nullptr) params.birth_e2_vz_ptr[bidx] = s2z;
            if (q_born == 3) {
                if (params.birth_e3_vr_ptr != nullptr) params.birth_e3_vr_ptr[bidx] = s3r;
                if (params.birth_e3_vt_ptr != nullptr) params.birth_e3_vt_ptr[bidx] = s3t;
                if (params.birth_e3_vz_ptr != nullptr) params.birth_e3_vz_ptr[bidx] = s3z;
            }
            if (birth_i_vr != nullptr) birth_i_vr[bidx] = ivr;
            if (birth_i_vt != nullptr) birth_i_vt[bidx] = ivt;
            if (birth_i_vz != nullptr) birth_i_vz[bidx] = ivz;
            if (birth_weight != nullptr) birth_weight[bidx] = w_p;
        } else {
            if (birth_overflow != nullptr) {
                atomicAdd(birth_overflow, 1);
            }
            out_bovf += 1.0;
        }
    }

    if (q_born == 2) {
        out_mi_d2 = 1.0;
    } else {
        out_mi_d3 = 1.0;
    }
    out_mi_e_born = static_cast<double>(q_born);
    out_mi_i_born = 1.0;
    out_mi_inel_ev = th_mi * w_p;
    out_mi_dpz_coll = mass_weight * (vz_new - vz_pre);
}

template <int SHAPE_ORDER, bool FP32_FAST = false>
__device__ __forceinline__ bool super_step_single_electron(
    int p,
    const SuperParticleParams& params,
    uint32_t step_u32,
    double rp, double zp,
    double vx0, double vy0, double vz0,
    double w_p,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    const int32_t* __restrict__ tsc_fold_map,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats,
    double& r_new, double& z_new,
    double& vr_new, double& vt_new, double& vz_new,
    double& bx_new, double& bz_new,
    int& dep_base,
    double& dep_w00, double& dep_w10, double& dep_w01, double& dep_w11,
    ParticleStepStats& st
) {
    const int nr = params.nr;
    const int nz = params.nz;
    const int stride = nz + 1;

    // -----------------------------------------------------------------------
    // (a) E & B gather at pre-push (rp, zp)
    //     B_r, B_z are always bilinear (matching WarpBackend push_kernel).
    //     E_r, E_z use 3x3 TSC analytical gradient of phi when SHAPE_ORDER == 2
    //     (or 3x3 TSC nodal gather when phi == nullptr), else CIC / Lewis EC.
    // -----------------------------------------------------------------------
    double fr = rp / params.dr;
    double fz = (zp - params.z_min) / params.dz;
    int i = clamp_i(static_cast<int>(floor(fr)), 0, nr - 1);
    int j = clamp_i(static_cast<int>(floor(fz)), 0, nz - 1);
    double s = fr - static_cast<double>(i);
    double t = fz - static_cast<double>(j);
    double om_s = 1.0 - s;
    double om_t = 1.0 - t;
    double w00 = om_s * om_t;
    double w10 = s * om_t;
    double w01 = om_s * t;
    double w11 = s * t;
    int n00 = i * stride + j;
    int n10 = n00 + stride;
    int n01 = n00 + 1;
    int n11 = n10 + 1;

    double ex, ez;
    if (SHAPE_ORDER == 2) {
        int ir0, ir1, ir2, jz0, jz1, jz2, kr_g, kz_g;
        double wr0, wr1, wr2, wz0, wz1, wz2, dr_off, dz_off;
        tsc_1d_f64(rp / params.dr, nr, 1, ir0, ir1, ir2, wr0, wr1, wr2, dr_off, kr_g);
        tsc_1d_f64((zp - params.z_min) / params.dz, nz, 0, jz0, jz1, jz2, wz0, wz1, wz2, dz_off, kz_g);

        int r0 = ir0 * stride;
        int r1 = ir1 * stride;
        int r2 = ir2 * stride;

        int m00 = fold_node(tsc_fold_map, r0 + jz0);
        int m10 = fold_node(tsc_fold_map, r1 + jz0);
        int m20 = fold_node(tsc_fold_map, r2 + jz0);
        int m01 = fold_node(tsc_fold_map, r0 + jz1);
        int m11 = fold_node(tsc_fold_map, r1 + jz1);
        int m21 = fold_node(tsc_fold_map, r2 + jz1);
        int m02 = fold_node(tsc_fold_map, r0 + jz2);
        int m12 = fold_node(tsc_fold_map, r1 + jz2);
        int m22 = fold_node(tsc_fold_map, r2 + jz2);

        if (phi != nullptr) {
            double dwr0 = -(0.5 - dr_off) * params.inv_dr;
            double dwr2 = (0.5 + dr_off) * params.inv_dr;
            double dwz0 = -(0.5 - dz_off) * params.inv_dz;
            double dwz2 = (0.5 + dz_off) * params.inv_dz;

            double tp00 = phi[m00];
            double tp10 = phi[m10];
            double tp20 = phi[m20];
            double tp01 = phi[m01];
            double tp11 = phi[m11];
            double tp21 = phi[m21];
            double tp02 = phi[m02];
            double tp12 = phi[m12];
            double tp22 = phi[m22];

            double grad_r =
                wz0 * (dwr0 * (tp00 - tp10) + dwr2 * (tp20 - tp10))
                + wz1 * (dwr0 * (tp01 - tp11) + dwr2 * (tp21 - tp11))
                + wz2 * (dwr0 * (tp02 - tp12) + dwr2 * (tp22 - tp12));
            if (rp <= 0.0) {
                grad_r = 0.0;
            }
            double tq0 = wr0 * tp00 + wr1 * tp10 + wr2 * tp20;
            double tq1 = wr0 * tp01 + wr1 * tp11 + wr2 * tp21;
            double tq2 = wr0 * tp02 + wr1 * tp12 + wr2 * tp22;
            double grad_z = dwz0 * (tq0 - tq1) + dwz2 * (tq2 - tq1);
            ex = -grad_r;
            ez = -grad_z;
        } else {
            ex = wz0 * (wr0 * e_r[m00] + wr1 * e_r[m10] + wr2 * e_r[m20])
               + wz1 * (wr0 * e_r[m01] + wr1 * e_r[m11] + wr2 * e_r[m21])
               + wz2 * (wr0 * e_r[m02] + wr1 * e_r[m12] + wr2 * e_r[m22]);
            ez = wz0 * (wr0 * e_z[m00] + wr1 * e_z[m10] + wr2 * e_z[m20])
               + wz1 * (wr0 * e_z[m01] + wr1 * e_z[m11] + wr2 * e_z[m21])
               + wz2 * (wr0 * e_z[m02] + wr1 * e_z[m12] + wr2 * e_z[m22]);
        }
    } else if (params.ec_gather != 0 && phi != nullptr) {
        double p00 = phi[n00];
        double p10 = phi[n10];
        double p01 = phi[n01];
        double p11 = phi[n11];
        ex = -(om_t * (p10 - p00) + t * (p11 - p01)) / params.dr;
        ez = -(om_s * (p01 - p00) + s * (p11 - p10)) / params.dz;
    } else {
        ex = w00 * e_r[n00] + w10 * e_r[n10] + w01 * e_r[n01] + w11 * e_r[n11];
        ez = w00 * e_z[n00] + w10 * e_z[n10] + w01 * e_z[n01] + w11 * e_z[n11];
    }
    double bx = w00 * b_r[n00] + w10 * b_r[n10] + w01 * b_r[n01] + w11 * b_r[n11];
    double bz = w00 * b_z[n00] + w10 * b_z[n10] + w01 * b_z[n01] + w11 * b_z[n11];

    double mass_weight = params.mass_weight * w_p;
    double k_before = kinetic_energy_f64(vx0, vy0, vz0, mass_weight);

    // -----------------------------------------------------------------------
    // (b) Relativistic / non-relativistic Boris or ECsim midpoint push
    //     + cylindrical coordinate rotation & r = 0 axis reflection
    // -----------------------------------------------------------------------
    double vx_n, vy_n, vz_n;
    double vpos_r, vpos_t, vpos_z;

    if (params.ec_gather == 2) {
        // Exact implicit-midpoint ECsim advance (Lapenta 2017)
        double hk = 0.5 * params.q_over_m * params.dt;
        double br_b = hk * bx;
        double bz_b = hk * bz;
        double inv_d = 1.0 / (1.0 + br_b * br_b + bz_b * bz_b);
        double ux = vx0 + hk * ex;
        double uy = vy0;
        double uz = vz0 + hk * ez;
        double vbar_r = ((1.0 + br_b * br_b) * ux + bz_b * uy + (br_b * bz_b) * uz) * inv_d;
        double vbar_t = (-bz_b * ux + uy + br_b * uz) * inv_d;
        double vbar_z = ((br_b * bz_b) * ux - br_b * uy + (1.0 + bz_b * bz_b) * uz) * inv_d;
        vx_n = 2.0 * vbar_r - vx0;
        vy_n = 2.0 * vbar_t - vy0;
        vz_n = 2.0 * vbar_z - vz0;
        vpos_r = vbar_r;
        vpos_t = vbar_t;
        vpos_z = vbar_z;
    } else if (params.fp32_compute != 0) {
        float fx_n, fy_n, fz_n;
        float hk_f = static_cast<float>(0.5 * params.q_over_m * params.dt);
        boris_push_f32(
            static_cast<float>(vx0), static_cast<float>(vy0), static_cast<float>(vz0),
            static_cast<float>(ex), static_cast<float>(ez),
            static_cast<float>(bx), static_cast<float>(bz),
            hk_f, params.relativistic,
            fx_n, fy_n, fz_n
        );
        vx_n = static_cast<double>(fx_n);
        vy_n = static_cast<double>(fy_n);
        vz_n = static_cast<double>(fz_n);
        vpos_r = vx_n;
        vpos_t = vy_n;
        vpos_z = vz_n;
    } else {
        boris_push_f64(
            vx0, vy0, vz0, ex, ez, bx, bz,
            params.q_over_m, params.dt, params.relativistic,
            vx_n, vy_n, vz_n
        );
        vpos_r = vx_n;
        vpos_t = vy_n;
        vpos_z = vz_n;
    }

    double x_new = rp + vpos_r * params.dt;
    double y_new = vpos_t * params.dt;
    r_new = sqrt(x_new * x_new + y_new * y_new);
    double cos_a = 1.0;
    double sin_a = 0.0;
    if (r_new > 0.0) {
        cos_a = x_new / r_new;
        sin_a = y_new / r_new;
    } else if (vx_n < 0.0) {
        vx_n = -vx_n;
    }
    vr_new = vx_n * cos_a + vy_n * sin_a;
    vt_new = -vx_n * sin_a + vy_n * cos_a;
    vz_new = vz_n;
    z_new = zp + vpos_z * params.dt;

    double k_after = kinetic_energy_f64(vr_new, vt_new, vz_new, mass_weight);
    st.work = k_after - k_before;
    st.dpz_push = mass_weight * (vz_new - vz0);

    // -----------------------------------------------------------------------
    // (c) Boundary classification & wall/anode/exit absorption + SEE queue
    // -----------------------------------------------------------------------
    int code = 0;
    if (z_new < params.z_min) {
        code = 1;  // anode
    } else if (z_new >= params.z_max) {
        code = 2;  // exit
    } else if (params.has_plume != 0 && z_new >= params.z_exit && r_new >= params.r_outer) {
        code = 2;  // far-field plume exit
    } else {
        int fi = static_cast<int>(floor(r_new / params.dr));
        int jj = clamp_i(static_cast<int>(floor((z_new - params.z_min) / params.dz)), 0, nz - 1);
        int inside = 0;
        if (fi >= 0 && fi < nr) {
            if (params.plasma_cell_ptr != nullptr) {
                if (params.plasma_cell_ptr[fi * nz + jj] != 0) {
                    inside = 1;
                }
            } else if (r_new < params.r_max) {
                inside = 1;
            }
        }
        if (inside == 0) {
            code = (fi > nr) ? 4 : 3;  // 3 = wall, 4 = invalid out-of-domain jump
        }
    }

    if (code != 0) {
        st.speed2 = vr_new * vr_new + vt_new * vt_new + vz_new * vz_new;
        if (stats != nullptr) {
            if (code == 4) {
                atomicAdd(&stats[SUPER_STAT_INVALID], 1.0);
            } else {
                atomicAdd(&stats[SUPER_STAT_ANODE_COUNT + (code - 1)], 1.0);
                atomicAdd(&stats[SUPER_STAT_ANODE_ENERGY + (code - 1)], k_after);
            }
        }
        if (code == 3) {
            // Renormalized bilinear surface charge deposit on plasma nodes (exact int64)
            double gr = clamp_d(r_new / params.dr, 0.0, static_cast<double>(nr) - 1.0e-12);
            double gz = clamp_d((z_new - params.z_min) / params.dz, 0.0, static_cast<double>(nz) - 1.0e-12);
            int ii = clamp_i(static_cast<int>(floor(gr)), 0, nr - 1);
            int jw = clamp_i(static_cast<int>(floor(gz)), 0, nz - 1);
            double ss = gr - static_cast<double>(ii);
            double tt = gz - static_cast<double>(jw);
            int m00 = ii * stride + jw;
            int m10 = m00 + stride;
            int m01 = m00 + 1;
            int m11 = m10 + 1;
            double a00 = (params.plasma_node_ptr == nullptr || params.plasma_node_ptr[m00] != 0) ? (1.0 - ss) * (1.0 - tt) : 0.0;
            double a10 = (params.plasma_node_ptr == nullptr || params.plasma_node_ptr[m10] != 0) ? ss * (1.0 - tt) : 0.0;
            double a01 = (params.plasma_node_ptr == nullptr || params.plasma_node_ptr[m01] != 0) ? (1.0 - ss) * tt : 0.0;
            double a11 = (params.plasma_node_ptr == nullptr || params.plasma_node_ptr[m11] != 0) ? ss * tt : 0.0;
            double total = (a00 + a10) + (a01 + a11);
            if (total <= 0.0) {
                if (stats != nullptr) {
                    atomicAdd(&stats[SUPER_STAT_INVALID], 1.0);
                }
            } else {
                if (wall_hit_flags != nullptr) {
                    wall_hit_flags[p] = 1;
                }
                if (wall_acc != nullptr) {
                    double wp_wall = w_p * params.fixed_point_scale;
                    int64_t qsign = params.charge_sign;
                    atomic_add_i64(&wall_acc[m00], rint_i64((a00 / total) * wp_wall) * qsign);
                    atomic_add_i64(&wall_acc[m10], rint_i64((a10 / total) * wp_wall) * qsign);
                    atomic_add_i64(&wall_acc[m01], rint_i64((a01 / total) * wp_wall) * qsign);
                    atomic_add_i64(&wall_acc[m11], rint_i64((a11 / total) * wp_wall) * qsign);
                }
                // Record wall-hit telemetry / SEE queue entry via atomic counter (fail-closed)
                if (wall_queue_count != nullptr) {
                    int widx = atomicAdd(wall_queue_count, 1);
                    if (widx < params.wall_queue_capacity) {
                        if (wall_queue_pid != nullptr) wall_queue_pid[widx] = p;
                        if (wall_queue_r != nullptr) wall_queue_r[widx] = r_new;
                        if (wall_queue_z != nullptr) wall_queue_z[widx] = z_new;
                        if (wall_queue_vr != nullptr) wall_queue_vr[widx] = vr_new;
                        if (wall_queue_vt != nullptr) wall_queue_vt[widx] = vt_new;
                        if (wall_queue_vz != nullptr) wall_queue_vz[widx] = vz_new;
                    } else {
                        if (wall_queue_overflow != nullptr) {
                            atomicAdd(wall_queue_overflow, 1);
                        }
                        st.wall_ovf = 1.0;
                    }
                }
            }
        }
        return false;
    }

    // -----------------------------------------------------------------------
    // Compute post-push cell & bilinear weights ONCE for Bohm, MCC & Deposit
    // -----------------------------------------------------------------------
    double fr_n = r_new / params.dr;
    double fz_n = (z_new - params.z_min) / params.dz;
    int in_c = clamp_i(static_cast<int>(floor(fr_n)), 0, nr - 1);
    int jn_c = clamp_i(static_cast<int>(floor(fz_n)), 0, nz - 1);
    double sn = fr_n - static_cast<double>(in_c);
    double tn = fz_n - static_cast<double>(jn_c);
    double om_sn = 1.0 - sn;
    double om_tn = 1.0 - tn;
    dep_w00 = om_sn * om_tn;
    dep_w10 = sn * om_tn;
    dep_w01 = om_sn * tn;
    dep_w11 = sn * tn;
    dep_base = in_c * stride + jn_c;

    bx_new = bx;
    bz_new = bz;
    if (params.bohm_enabled != 0 || params.deposit_ecsim_sigma != 0) {
        int bn10 = dep_base + stride;
        bx_new = dep_w00 * b_r[dep_base] + dep_w10 * b_r[bn10]
               + dep_w01 * b_r[dep_base + 1] + dep_w11 * b_r[bn10 + 1];
        bz_new = dep_w00 * b_z[dep_base] + dep_w10 * b_z[bn10]
               + dep_w01 * b_z[dep_base + 1] + dep_w11 * b_z[bn10 + 1];
    }

    const uint32_t key0 = static_cast<uint32_t>(params.rng_seed);
    const uint32_t key1 = step_u32;
    const uint32_t pid_u = static_cast<uint32_t>(p);

    // -----------------------------------------------------------------------
    // (d) In-register anomalous cross-field Bohm / local 2D ECDI scattering
    // -----------------------------------------------------------------------
    if (params.bohm_enabled != 0) {
        double alpha_loc = params.alpha_scalar;
        if (params.use_local_alpha != 0 && params.alpha_2d_ptr != nullptr) {
            int bn10 = dep_base + stride;
            alpha_loc = dep_w00 * params.alpha_2d_ptr[dep_base]
                      + dep_w10 * params.alpha_2d_ptr[bn10]
                      + dep_w01 * params.alpha_2d_ptr[dep_base + 1]
                      + dep_w11 * params.alpha_2d_ptr[bn10 + 1];
        }
        double b_mag = sqrt(bx_new * bx_new + bz_new * bz_new);
        double rate_dt = alpha_loc * params.dt_e_over_m * b_mag;
        if (rate_dt > 0.0) {
            double prob = -expm1(-rate_dt);
            Philox4 r_bohm = philox4x32_10(pid_u, 1u, 0u, 0u, key0, key1);
            double u0 = u32_to_unit_f64(r_bohm.v[0]);
            if (u0 < prob) {
                double u1 = u32_to_unit_f64(r_bohm.v[1]);
                double vz_pre = vz_new;
                double out_r, out_t, out_z;
                if (params.bohm_mode == 0) {
                    double speed = sqrt(vr_new * vr_new + vt_new * vt_new + vz_new * vz_new);
                    double u2 = u32_to_unit_f64(r_bohm.v[2]);
                    isotropic_scatter_f64(speed, u1, u2, out_r, out_t, out_z);
                } else {
                    rotate_about_field_f64(
                        vr_new, vt_new, vz_new,
                        bx_new, bz_new, SUPER_TWO_PI * u1,
                        out_r, out_t, out_z
                    );
                }
                vr_new = out_r;
                vt_new = out_t;
                vz_new = out_z;
                st.bohm_hit = 1.0;
                st.dpz_coll += mass_weight * (vz_new - vz_pre);
            }
        }
    }

    // -----------------------------------------------------------------------
    // (e) In-register MCC + Xe(6s) metastable stepwise/superelastic null-collision check
    // -----------------------------------------------------------------------
    if (params.mcc_enabled != 0 && params.mcc_prob > 0.0 && params.nu_max > 0.0) {
        Philox4 r_mcc0 = philox4x32_10(pid_u, 2u, 0u, 0u, key0, key1);
        double u0 = u32_to_unit_f64(r_mcc0.v[0]);
        if (u0 < params.mcc_prob) {
            st.mcc_cand = 1.0;
            apply_mcc_and_metastables_f64(
                params, pid_u, key0, key1, r_mcc0,
                in_c, jn_c, dep_base, dep_w00, dep_w10, dep_w01, dep_w11,
                r_new, z_new, w_p, mass_weight,
                vr_new, vt_new, vz_new,
                birth_count, birth_overflow,
                birth_r, birth_z, birth_e_vr, birth_e_vt, birth_e_vz,
                birth_i_vr, birth_i_vt, birth_i_vz, birth_weight,
                stats,
                st.mcc_el, st.mcc_exc, st.mcc_ion, st.mcc_null,
                st.mcc_inel_j, st.birth_ovf, st.dpz_coll,
                st.meta_stepwise, st.meta_superelastic, st.ion_plume
            );
        }
    }

    // -----------------------------------------------------------------------
    // (e2) In-register direct multi-ionization: e + Xe -> 3e + Xe2+ / 4e + Xe3+
    // -----------------------------------------------------------------------
    if (params.mi_direct_enabled != 0 && params.mi_prob > 0.0 && params.mi_nu_max > 0.0 && params.mi_table_ptr != nullptr) {
        Philox4 r_mi0 = philox4x32_10(pid_u, 5u, 0u, 0u, key0, key1);
        double u0 = u32_to_unit_f64(r_mi0.v[0]);
        if (u0 < params.mi_prob) {
            apply_direct_multispecies_f64(
                params, pid_u, key0, key1, r_mi0,
                in_c, jn_c, dep_base, dep_w00, dep_w10, dep_w01, dep_w11,
                r_new, z_new, w_p, mass_weight,
                vr_new, vt_new, vz_new,
                birth_count, birth_overflow,
                birth_r, birth_z, birth_e_vr, birth_e_vt, birth_e_vz,
                birth_i_vr, birth_i_vt, birth_i_vz, birth_weight,
                st.birth_ovf,
                st.mi_d2, st.mi_d3, st.mi_e_born, st.mi_i_born,
                st.mi_inel_ev, st.mi_dpz_coll
            );
        }
    }

    st.speed2 = vr_new * vr_new + vt_new * vt_new + vz_new * vz_new;
    st.survived = 1.0;
    return true;
}

// Helper: warp-reduce & flush per-block telemetry stats (1 atomicAdd per warp, not per thread).
__device__ __forceinline__ void flush_warp_stats(const ParticleStepStats& st, double* __restrict__ stats) {
    if (stats == nullptr) {
        return;
    }
    int lane = static_cast<int>(threadIdx.x & 31);
    double w_work = warp_reduce_sum_f64(st.work);
    double w_max_s2 = warp_reduce_max_f64(st.speed2);
    double w_dpz_p = warp_reduce_sum_f64(st.dpz_push);
    double w_dpz_c = warp_reduce_sum_f64(st.dpz_coll);
    double w_bohm = warp_reduce_sum_f64(st.bohm_hit);
    double w_cand = warp_reduce_sum_f64(st.mcc_cand);
    double w_el = warp_reduce_sum_f64(st.mcc_el);
    double w_exc = warp_reduce_sum_f64(st.mcc_exc);
    double w_ion = warp_reduce_sum_f64(st.mcc_ion);
    double w_null = warp_reduce_sum_f64(st.mcc_null);
    double w_inel = warp_reduce_sum_f64(st.mcc_inel_j);
    double w_bovf = warp_reduce_sum_f64(st.birth_ovf);
    double w_wovf = warp_reduce_sum_f64(st.wall_ovf);
    double w_surv = warp_reduce_sum_f64(st.survived);
    double w_mstep = warp_reduce_sum_f64(st.meta_stepwise);
    double w_msuper = warp_reduce_sum_f64(st.meta_superelastic);
    double w_plume = warp_reduce_sum_f64(st.ion_plume);
    double w_mi_d2 = warp_reduce_sum_f64(st.mi_d2);
    double w_mi_d3 = warp_reduce_sum_f64(st.mi_d3);
    double w_mi_eb = warp_reduce_sum_f64(st.mi_e_born);
    double w_mi_ib = warp_reduce_sum_f64(st.mi_i_born);
    double w_mi_ie = warp_reduce_sum_f64(st.mi_inel_ev);
    double w_mi_pz = warp_reduce_sum_f64(st.mi_dpz_coll);

    if (lane == 0) {
        if (w_work != 0.0) atomicAdd(&stats[SUPER_STAT_WORK], w_work);
        if (w_max_s2 > 0.0) atomic_max_nonneg_f64(&stats[SUPER_STAT_MAX_SPEED2], w_max_s2);
        if (w_dpz_p != 0.0) atomicAdd(&stats[SUPER_STAT_PZ_IMPULSE], w_dpz_p);
        if (w_dpz_c != 0.0) atomicAdd(&stats[SUPER_STAT_PZ_COLLISIONS], w_dpz_c);
        if (w_bohm != 0.0) atomicAdd(&stats[SUPER_STAT_BOHM_HITS], w_bohm);
        if (w_cand != 0.0) atomicAdd(&stats[SUPER_STAT_MCC_CANDIDATES], w_cand);
        if (w_el != 0.0) atomicAdd(&stats[SUPER_STAT_MCC_ELASTIC], w_el);
        if (w_exc != 0.0) atomicAdd(&stats[SUPER_STAT_MCC_EXCITATION], w_exc);
        if (w_ion != 0.0) atomicAdd(&stats[SUPER_STAT_MCC_IONIZATION], w_ion);
        if (w_null != 0.0) atomicAdd(&stats[SUPER_STAT_MCC_NULL], w_null);
        if (w_inel != 0.0) atomicAdd(&stats[SUPER_STAT_MCC_INELASTIC_J], w_inel);
        if (w_bovf != 0.0) atomicAdd(&stats[SUPER_STAT_BIRTH_OVERFLOW], w_bovf);
        if (w_wovf != 0.0) atomicAdd(&stats[SUPER_STAT_WALL_OVERFLOW], w_wovf);
        if (w_surv != 0.0) atomicAdd(&stats[SUPER_STAT_SURVIVING], w_surv);
        if (w_mstep != 0.0) atomicAdd(&stats[SUPER_STAT_META_STEPWISE], w_mstep);
        if (w_msuper != 0.0) atomicAdd(&stats[SUPER_STAT_META_SUPERELASTIC], w_msuper);
        if (w_plume != 0.0) atomicAdd(&stats[SUPER_STAT_ION_PLUME], w_plume);
        if (w_mi_d2 != 0.0) atomicAdd(&stats[SUPER_STAT_MI_DIRECT_XE2], w_mi_d2);
        if (w_mi_d3 != 0.0) atomicAdd(&stats[SUPER_STAT_MI_DIRECT_XE3], w_mi_d3);
        if (w_mi_eb != 0.0) atomicAdd(&stats[SUPER_STAT_MI_E_BORN], w_mi_eb);
        if (w_mi_ib != 0.0) atomicAdd(&stats[SUPER_STAT_MI_I_BORN], w_mi_ib);
        if (w_mi_ie != 0.0) atomicAdd(&stats[SUPER_STAT_MI_INELASTIC_EV], w_mi_ie);
        if (w_mi_pz != 0.0) atomicAdd(&stats[SUPER_STAT_MI_PZ_COLL], w_mi_pz);
    }
}

// ---------------------------------------------------------------------------
// Native FP32-compute per-particle step & exact-sum int64 deposit (T3.1)
// Keeps fields (phi, E, B) in FP64 and accumulators in exact int64 while
// running the hot gather + Boris/ECsim push + advance + TSC/CIC weights in
// native FP32 registers (massive speedup on consumer/Blackwell GPUs).
// ---------------------------------------------------------------------------
struct ParticleStepStatsF32 {
    float work;
    float speed2;
    float dpz_push;
    float dpz_coll;
    float bohm_hit;
    float mcc_cand;
    float mcc_el;
    float mcc_exc;
    float mcc_ion;
    float mcc_null;
    float mcc_inel_j;
    float birth_ovf;
    float wall_ovf;
    float survived;
    float meta_stepwise;
    float meta_superelastic;
    float ion_plume;
    float mi_d2;
    float mi_d3;
    float mi_e_born;
    float mi_i_born;
    float mi_inel_ev;
    float mi_dpz_coll;
};

__device__ __forceinline__ void accum_step_stats(ParticleStepStatsF32& dst, const ParticleStepStatsF32& src) {
    dst.work += src.work;
    if (src.speed2 > dst.speed2) dst.speed2 = src.speed2;
    dst.dpz_push += src.dpz_push;
    dst.dpz_coll += src.dpz_coll;
    dst.bohm_hit += src.bohm_hit;
    dst.mcc_cand += src.mcc_cand;
    dst.mcc_el += src.mcc_el;
    dst.mcc_exc += src.mcc_exc;
    dst.mcc_ion += src.mcc_ion;
    dst.mcc_null += src.mcc_null;
    dst.mcc_inel_j += src.mcc_inel_j;
    dst.birth_ovf += src.birth_ovf;
    dst.wall_ovf += src.wall_ovf;
    dst.survived += src.survived;
    dst.meta_stepwise += src.meta_stepwise;
    dst.meta_superelastic += src.meta_superelastic;
    dst.ion_plume += src.ion_plume;
    dst.mi_d2 += src.mi_d2;
    dst.mi_d3 += src.mi_d3;
    dst.mi_e_born += src.mi_e_born;
    dst.mi_i_born += src.mi_i_born;
    dst.mi_inel_ev += src.mi_inel_ev;
    dst.mi_dpz_coll += src.mi_dpz_coll;
}

__device__ __forceinline__ void flush_warp_stats_f32(const ParticleStepStatsF32& s, double* __restrict__ stats) {
    ParticleStepStats d;
    d.work = static_cast<double>(s.work);
    d.speed2 = static_cast<double>(s.speed2);
    d.dpz_push = static_cast<double>(s.dpz_push);
    d.dpz_coll = static_cast<double>(s.dpz_coll);
    d.bohm_hit = static_cast<double>(s.bohm_hit);
    d.mcc_cand = static_cast<double>(s.mcc_cand);
    d.mcc_el = static_cast<double>(s.mcc_el);
    d.mcc_exc = static_cast<double>(s.mcc_exc);
    d.mcc_ion = static_cast<double>(s.mcc_ion);
    d.mcc_null = static_cast<double>(s.mcc_null);
    d.mcc_inel_j = static_cast<double>(s.mcc_inel_j);
    d.birth_ovf = static_cast<double>(s.birth_ovf);
    d.wall_ovf = static_cast<double>(s.wall_ovf);
    d.survived = static_cast<double>(s.survived);
    d.meta_stepwise = static_cast<double>(s.meta_stepwise);
    d.meta_superelastic = static_cast<double>(s.meta_superelastic);
    d.ion_plume = static_cast<double>(s.ion_plume);
    d.mi_d2 = static_cast<double>(s.mi_d2);
    d.mi_d3 = static_cast<double>(s.mi_d3);
    d.mi_e_born = static_cast<double>(s.mi_e_born);
    d.mi_i_born = static_cast<double>(s.mi_i_born);
    d.mi_inel_ev = static_cast<double>(s.mi_inel_ev);
    d.mi_dpz_coll = static_cast<double>(s.mi_dpz_coll);
    flush_warp_stats(d, stats);
}

template <int SHAPE_ORDER>
__device__ __forceinline__ bool super_step_single_electron_f32(
    int p,
    const SuperParticleParams& params,
    uint32_t step_u32,
    float rp, float zp,
    float vx0, float vy0, float vz0,
    float w_p,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    const int32_t* __restrict__ tsc_fold_map,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats,
    float& r_new, float& z_new,
    float& vr_new, float& vt_new, float& vz_new,
    float& bx_new, float& bz_new,
    int& dep_base,
    float& dep_w00, float& dep_w10, float& dep_w01, float& dep_w11,
    ParticleStepStatsF32& st
) {
    const int nr = params.nr;
    const int nz = params.nz;
    const int stride = nz + 1;
    const float inv_dr_f = static_cast<float>(params.inv_dr);
    const float inv_dz_f = static_cast<float>(params.inv_dz);
    const float z_min_f = static_cast<float>(params.z_min);
    const float z_max_f = static_cast<float>(params.z_max);
    const float dt_f = static_cast<float>(params.dt);

    // (a) Native FP32 E & B gather from FP64 fields (local phi diffs computed before cast!)
    float fr = rp * inv_dr_f;
    float fz = (zp - z_min_f) * inv_dz_f;
    int i = clamp_i(static_cast<int>(floorf(fr)), 0, nr - 1);
    int j = clamp_i(static_cast<int>(floorf(fz)), 0, nz - 1);
    float s = fr - static_cast<float>(i);
    float t = fz - static_cast<float>(j);
    float om_s = 1.0f - s;
    float om_t = 1.0f - t;
    float w00 = om_s * om_t;
    float w10 = s * om_t;
    float w01 = om_s * t;
    float w11 = s * t;
    int n00 = i * stride + j;
    int n10 = n00 + stride;
    int n01 = n00 + 1;
    int n11 = n10 + 1;

    float ex, ez;
    if (SHAPE_ORDER == 2) {
        int ir0, ir1, ir2, jz0, jz1, jz2, kr_g, kz_g;
        float wr0, wr1, wr2, wz0, wz1, wz2, dr_off, dz_off;
        tsc_1d_f32(fr, nr, 1, ir0, ir1, ir2, wr0, wr1, wr2, dr_off, kr_g);
        tsc_1d_f32(fz, nz, 0, jz0, jz1, jz2, wz0, wz1, wz2, dz_off, kz_g);

        int r0 = ir0 * stride;
        int r1 = ir1 * stride;
        int r2 = ir2 * stride;

        int m00 = fold_node(tsc_fold_map, r0 + jz0);
        int m10 = fold_node(tsc_fold_map, r1 + jz0);
        int m20 = fold_node(tsc_fold_map, r2 + jz0);
        int m01 = fold_node(tsc_fold_map, r0 + jz1);
        int m11 = fold_node(tsc_fold_map, r1 + jz1);
        int m21 = fold_node(tsc_fold_map, r2 + jz1);
        int m02 = fold_node(tsc_fold_map, r0 + jz2);
        int m12 = fold_node(tsc_fold_map, r1 + jz2);
        int m22 = fold_node(tsc_fold_map, r2 + jz2);

        if (phi != nullptr) {
            float dwr0 = -(0.5f - dr_off) * inv_dr_f;
            float dwr2 = (0.5f + dr_off) * inv_dr_f;
            float dwz0 = -(0.5f - dz_off) * inv_dz_f;
            float dwz2 = (0.5f + dz_off) * inv_dz_f;

            double tp00 = phi[m00];
            double tp10 = phi[m10];
            double tp20 = phi[m20];
            double tp01 = phi[m01];
            double tp11 = phi[m11];
            double tp21 = phi[m21];
            double tp02 = phi[m02];
            double tp12 = phi[m12];
            double tp22 = phi[m22];

            float grad_r =
                wz0 * (dwr0 * static_cast<float>(tp00 - tp10) + dwr2 * static_cast<float>(tp20 - tp10))
                + wz1 * (dwr0 * static_cast<float>(tp01 - tp11) + dwr2 * static_cast<float>(tp21 - tp11))
                + wz2 * (dwr0 * static_cast<float>(tp02 - tp12) + dwr2 * static_cast<float>(tp22 - tp12));
            if (rp <= 0.0f) {
                grad_r = 0.0f;
            }
            float dq0 = wr0 * static_cast<float>(tp00 - tp01) + wr1 * static_cast<float>(tp10 - tp11) + wr2 * static_cast<float>(tp20 - tp21);
            float dq2 = wr0 * static_cast<float>(tp02 - tp01) + wr1 * static_cast<float>(tp12 - tp11) + wr2 * static_cast<float>(tp22 - tp21);
            float grad_z = dwz0 * dq0 + dwz2 * dq2;
            ex = -grad_r;
            ez = -grad_z;
        } else {
            ex = wz0 * (wr0 * static_cast<float>(e_r[m00]) + wr1 * static_cast<float>(e_r[m10]) + wr2 * static_cast<float>(e_r[m20]))
               + wz1 * (wr0 * static_cast<float>(e_r[m01]) + wr1 * static_cast<float>(e_r[m11]) + wr2 * static_cast<float>(e_r[m21]))
               + wz2 * (wr0 * static_cast<float>(e_r[m02]) + wr1 * static_cast<float>(e_r[m12]) + wr2 * static_cast<float>(e_r[m22]));
            ez = wz0 * (wr0 * static_cast<float>(e_z[m00]) + wr1 * static_cast<float>(e_z[m10]) + wr2 * static_cast<float>(e_z[m20]))
               + wz1 * (wr0 * static_cast<float>(e_z[m01]) + wr1 * static_cast<float>(e_z[m11]) + wr2 * static_cast<float>(e_z[m21]))
               + wz2 * (wr0 * static_cast<float>(e_z[m02]) + wr1 * static_cast<float>(e_z[m12]) + wr2 * static_cast<float>(e_z[m22]));
        }
    } else if (params.ec_gather != 0 && phi != nullptr) {
        double p00 = phi[n00];
        double p10 = phi[n10];
        double p01 = phi[n01];
        double p11 = phi[n11];
        ex = -(om_t * static_cast<float>(p10 - p00) + t * static_cast<float>(p11 - p01)) * inv_dr_f;
        ez = -(om_s * static_cast<float>(p01 - p00) + s * static_cast<float>(p11 - p10)) * inv_dz_f;
    } else {
        ex = w00 * static_cast<float>(e_r[n00]) + w10 * static_cast<float>(e_r[n10])
           + w01 * static_cast<float>(e_r[n01]) + w11 * static_cast<float>(e_r[n11]);
        ez = w00 * static_cast<float>(e_z[n00]) + w10 * static_cast<float>(e_z[n10])
           + w01 * static_cast<float>(e_z[n01]) + w11 * static_cast<float>(e_z[n11]);
    }
    float bx = w00 * static_cast<float>(b_r[n00]) + w10 * static_cast<float>(b_r[n10])
             + w01 * static_cast<float>(b_r[n01]) + w11 * static_cast<float>(b_r[n11]);
    float bz = w00 * static_cast<float>(b_z[n00]) + w10 * static_cast<float>(b_z[n10])
             + w01 * static_cast<float>(b_z[n01]) + w11 * static_cast<float>(b_z[n11]);

    float mass_weight_f = static_cast<float>(params.mass_weight) * w_p;
    float mass_weight_c2_f = static_cast<float>(params.mass_weight * SUPER_C2) * w_p;
    float k_before = kinetic_energy_f32(vx0, vy0, vz0, mass_weight_c2_f);

    // (b) Native FP32 Boris / ECsim push + cylindrical coordinate rotation
    float vx_n, vy_n, vz_n;
    float vpos_r, vpos_t, vpos_z;
    float hk_f = static_cast<float>(0.5 * params.q_over_m * params.dt);

    if (params.ec_gather == 2) {
        float br_b = hk_f * bx;
        float bz_b = hk_f * bz;
        float inv_d = 1.0f / (1.0f + br_b * br_b + bz_b * bz_b);
        float ux = vx0 + hk_f * ex;
        float uy = vy0;
        float uz = vz0 + hk_f * ez;
        float vbar_r = ((1.0f + br_b * br_b) * ux + bz_b * uy + (br_b * bz_b) * uz) * inv_d;
        float vbar_t = (-bz_b * ux + uy + br_b * uz) * inv_d;
        float vbar_z = ((br_b * bz_b) * ux - br_b * uy + (1.0f + bz_b * bz_b) * uz) * inv_d;
        vx_n = 2.0f * vbar_r - vx0;
        vy_n = 2.0f * vbar_t - vy0;
        vz_n = 2.0f * vbar_z - vz0;
        vpos_r = vbar_r;
        vpos_t = vbar_t;
        vpos_z = vbar_z;
    } else {
        boris_push_f32(
            vx0, vy0, vz0, ex, ez, bx, bz,
            hk_f, params.relativistic,
            vx_n, vy_n, vz_n
        );
        vpos_r = vx_n;
        vpos_t = vy_n;
        vpos_z = vz_n;
    }

    float x_new = rp + vpos_r * dt_f;
    float y_new = vpos_t * dt_f;
    r_new = sqrtf(x_new * x_new + y_new * y_new);
    float cos_a = 1.0f;
    float sin_a = 0.0f;
    if (r_new > 0.0f) {
        float inv_rn = 1.0f / r_new;
        cos_a = x_new * inv_rn;
        sin_a = y_new * inv_rn;
    } else if (vx_n < 0.0f) {
        vx_n = -vx_n;
    }
    vr_new = vx_n * cos_a + vy_n * sin_a;
    vt_new = -vx_n * sin_a + vy_n * cos_a;
    vz_new = vz_n;
    z_new = zp + vpos_z * dt_f;

    float k_after = kinetic_energy_f32(vr_new, vt_new, vz_new, mass_weight_c2_f);
    st.work = k_after - k_before;
    st.dpz_push = mass_weight_f * (vz_new - vz0);

    // (c) Boundary classification
    int code = 0;
    float fr_n = r_new * inv_dr_f;
    float fz_n = (z_new - z_min_f) * inv_dz_f;
    if (z_new < z_min_f) {
        code = 1;
    } else if (z_new >= z_max_f) {
        code = 2;
    } else if (params.has_plume != 0 && z_new >= static_cast<float>(params.z_exit) && r_new >= static_cast<float>(params.r_outer)) {
        code = 2;
    } else {
        int fi = static_cast<int>(floorf(fr_n));
        int jj = clamp_i(static_cast<int>(floorf(fz_n)), 0, nz - 1);
        int inside = 0;
        if (fi >= 0 && fi < nr) {
            if (params.plasma_cell_ptr != nullptr) {
                if (params.plasma_cell_ptr[fi * nz + jj] != 0) {
                    inside = 1;
                }
            } else if (r_new < static_cast<float>(params.r_max)) {
                inside = 1;
            }
        }
        if (inside == 0) {
            code = (fi > nr) ? 4 : 3;
        }
    }

    if (code != 0) {
        st.speed2 = vr_new * vr_new + vt_new * vt_new + vz_new * vz_new;
        if (stats != nullptr) {
            if (code == 4) {
                atomicAdd(&stats[SUPER_STAT_INVALID], 1.0);
            } else {
                atomicAdd(&stats[SUPER_STAT_ANODE_COUNT + (code - 1)], 1.0);
                atomicAdd(&stats[SUPER_STAT_ANODE_ENERGY + (code - 1)], static_cast<double>(k_after));
            }
        }
        if (code == 3) {
            double gr = clamp_d(static_cast<double>(r_new) * params.inv_dr, 0.0, static_cast<double>(nr) - 1.0e-12);
            double gz = clamp_d((static_cast<double>(z_new) - params.z_min) * params.inv_dz, 0.0, static_cast<double>(nz) - 1.0e-12);
            int ii = clamp_i(static_cast<int>(floor(gr)), 0, nr - 1);
            int jw = clamp_i(static_cast<int>(floor(gz)), 0, nz - 1);
            double ss = gr - static_cast<double>(ii);
            double tt = gz - static_cast<double>(jw);
            int m00 = ii * stride + jw;
            int m10 = m00 + stride;
            int m01 = m00 + 1;
            int m11 = m10 + 1;
            double a00 = (params.plasma_node_ptr == nullptr || params.plasma_node_ptr[m00] != 0) ? (1.0 - ss) * (1.0 - tt) : 0.0;
            double a10 = (params.plasma_node_ptr == nullptr || params.plasma_node_ptr[m10] != 0) ? ss * (1.0 - tt) : 0.0;
            double a01 = (params.plasma_node_ptr == nullptr || params.plasma_node_ptr[m01] != 0) ? (1.0 - ss) * tt : 0.0;
            double a11 = (params.plasma_node_ptr == nullptr || params.plasma_node_ptr[m11] != 0) ? ss * tt : 0.0;
            double total = (a00 + a10) + (a01 + a11);
            if (total <= 0.0) {
                if (stats != nullptr) {
                    atomicAdd(&stats[SUPER_STAT_INVALID], 1.0);
                }
            } else {
                if (wall_hit_flags != nullptr) {
                    wall_hit_flags[p] = 1;
                }
                if (wall_acc != nullptr) {
                    double wp_wall = static_cast<double>(w_p) * params.fixed_point_scale;
                    int64_t qsign = params.charge_sign;
                    atomic_add_i64(&wall_acc[m00], rint_i64((a00 / total) * wp_wall) * qsign);
                    atomic_add_i64(&wall_acc[m10], rint_i64((a10 / total) * wp_wall) * qsign);
                    atomic_add_i64(&wall_acc[m01], rint_i64((a01 / total) * wp_wall) * qsign);
                    atomic_add_i64(&wall_acc[m11], rint_i64((a11 / total) * wp_wall) * qsign);
                }
                if (wall_queue_count != nullptr) {
                    int widx = atomicAdd(wall_queue_count, 1);
                    if (widx < params.wall_queue_capacity) {
                        if (wall_queue_pid != nullptr) wall_queue_pid[widx] = p;
                        if (wall_queue_r != nullptr) wall_queue_r[widx] = static_cast<double>(r_new);
                        if (wall_queue_z != nullptr) wall_queue_z[widx] = static_cast<double>(z_new);
                        if (wall_queue_vr != nullptr) wall_queue_vr[widx] = static_cast<double>(vr_new);
                        if (wall_queue_vt != nullptr) wall_queue_vt[widx] = static_cast<double>(vt_new);
                        if (wall_queue_vz != nullptr) wall_queue_vz[widx] = static_cast<double>(vz_new);
                    } else {
                        if (wall_queue_overflow != nullptr) {
                            atomicAdd(wall_queue_overflow, 1);
                        }
                        st.wall_ovf = 1.0f;
                    }
                }
            }
        }
        return false;
    }

    // Post-push cell & bilinear weights in native FP32
    int in_c = clamp_i(static_cast<int>(floorf(fr_n)), 0, nr - 1);
    int jn_c = clamp_i(static_cast<int>(floorf(fz_n)), 0, nz - 1);
    float sn = fr_n - static_cast<float>(in_c);
    float tn = fz_n - static_cast<float>(jn_c);
    float om_sn = 1.0f - sn;
    float om_tn = 1.0f - tn;
    dep_w00 = om_sn * om_tn;
    dep_w10 = sn * om_tn;
    dep_w01 = om_sn * tn;
    dep_w11 = sn * tn;
    dep_base = in_c * stride + jn_c;

    bx_new = bx;
    bz_new = bz;
    if (params.bohm_enabled != 0 || params.deposit_ecsim_sigma != 0) {
        int bn10 = dep_base + stride;
        bx_new = dep_w00 * static_cast<float>(b_r[dep_base]) + dep_w10 * static_cast<float>(b_r[bn10])
               + dep_w01 * static_cast<float>(b_r[dep_base + 1]) + dep_w11 * static_cast<float>(b_r[bn10 + 1]);
        bz_new = dep_w00 * static_cast<float>(b_z[dep_base]) + dep_w10 * static_cast<float>(b_z[bn10])
               + dep_w01 * static_cast<float>(b_z[dep_base + 1]) + dep_w11 * static_cast<float>(b_z[bn10 + 1]);
    }

    const uint32_t key0 = static_cast<uint32_t>(params.rng_seed);
    const uint32_t key1 = step_u32;
    const uint32_t pid_u = static_cast<uint32_t>(p);

    // (d) In-register anomalous cross-field Bohm / local 2D ECDI scattering
    if (params.bohm_enabled != 0) {
        float alpha_loc = static_cast<float>(params.alpha_scalar);
        if (params.use_local_alpha != 0 && params.alpha_2d_ptr != nullptr) {
            int bn10 = dep_base + stride;
            alpha_loc = dep_w00 * static_cast<float>(params.alpha_2d_ptr[dep_base])
                      + dep_w10 * static_cast<float>(params.alpha_2d_ptr[bn10])
                      + dep_w01 * static_cast<float>(params.alpha_2d_ptr[dep_base + 1])
                      + dep_w11 * static_cast<float>(params.alpha_2d_ptr[bn10 + 1]);
        }
        float b_mag = sqrtf(bx_new * bx_new + bz_new * bz_new);
        float rate_dt = alpha_loc * static_cast<float>(params.dt_e_over_m) * b_mag;
        if (rate_dt > 0.0f) {
            float prob = -expm1f(-rate_dt);
            Philox4 r_bohm = philox4x32_10(pid_u, 1u, 0u, 0u, key0, key1);
            float u0 = static_cast<float>(u32_to_unit_f64(r_bohm.v[0]));
            if (u0 < prob) {
                double u1 = u32_to_unit_f64(r_bohm.v[1]);
                double vz_pre = static_cast<double>(vz_new);
                double out_r, out_t, out_z;
                if (params.bohm_mode == 0) {
                    double speed = sqrt(
                        static_cast<double>(vr_new) * static_cast<double>(vr_new)
                        + static_cast<double>(vt_new) * static_cast<double>(vt_new)
                        + static_cast<double>(vz_new) * static_cast<double>(vz_new)
                    );
                    double u2 = u32_to_unit_f64(r_bohm.v[2]);
                    isotropic_scatter_f64(speed, u1, u2, out_r, out_t, out_z);
                } else {
                    rotate_about_field_f64(
                        static_cast<double>(vr_new), static_cast<double>(vt_new), static_cast<double>(vz_new),
                        static_cast<double>(bx_new), static_cast<double>(bz_new), SUPER_TWO_PI * u1,
                        out_r, out_t, out_z
                    );
                }
                vr_new = static_cast<float>(out_r);
                vt_new = static_cast<float>(out_t);
                vz_new = static_cast<float>(out_z);
                st.bohm_hit = 1.0f;
                st.dpz_coll += mass_weight_f * static_cast<float>(static_cast<double>(vz_new) - vz_pre);
            }
        }
    }

    // (e) In-register MCC + Xe(6s) metastable stepwise/superelastic null-collision check
    if (params.mcc_enabled != 0 && params.mcc_prob > 0.0 && params.nu_max > 0.0) {
        Philox4 r_mcc0 = philox4x32_10(pid_u, 2u, 0u, 0u, key0, key1);
        double u0 = u32_to_unit_f64(r_mcc0.v[0]);
        if (u0 < params.mcc_prob) {
            st.mcc_cand = 1.0f;
            double vr_d = static_cast<double>(vr_new);
            double vt_d = static_cast<double>(vt_new);
            double vz_d = static_cast<double>(vz_new);
            double w_d = static_cast<double>(w_p);
            double mass_weight_d = params.mass_weight * w_d;
            double d_el = 0.0, d_exc = 0.0, d_ion = 0.0, d_null = 0.0;
            double d_inel = 0.0, d_bovf = 0.0, d_dpz = 0.0;
            double d_mstep = 0.0, d_msuper = 0.0, d_plume = 0.0;
            apply_mcc_and_metastables_f64(
                params, pid_u, key0, key1, r_mcc0,
                in_c, jn_c, dep_base,
                static_cast<double>(dep_w00), static_cast<double>(dep_w10),
                static_cast<double>(dep_w01), static_cast<double>(dep_w11),
                static_cast<double>(r_new), static_cast<double>(z_new),
                w_d, mass_weight_d,
                vr_d, vt_d, vz_d,
                birth_count, birth_overflow,
                birth_r, birth_z, birth_e_vr, birth_e_vt, birth_e_vz,
                birth_i_vr, birth_i_vt, birth_i_vz, birth_weight,
                stats,
                d_el, d_exc, d_ion, d_null,
                d_inel, d_bovf, d_dpz,
                d_mstep, d_msuper, d_plume
            );
            vr_new = static_cast<float>(vr_d);
            vt_new = static_cast<float>(vt_d);
            vz_new = static_cast<float>(vz_d);
            st.mcc_el = static_cast<float>(d_el);
            st.mcc_exc = static_cast<float>(d_exc);
            st.mcc_ion = static_cast<float>(d_ion);
            st.mcc_null = static_cast<float>(d_null);
            st.mcc_inel_j = static_cast<float>(d_inel);
            st.birth_ovf += static_cast<float>(d_bovf);
            st.dpz_coll += static_cast<float>(d_dpz);
            st.meta_stepwise = static_cast<float>(d_mstep);
            st.meta_superelastic = static_cast<float>(d_msuper);
            st.ion_plume = static_cast<float>(d_plume);
        }
    }

    // (e2) In-register direct multi-ionization: e + Xe -> 3e + Xe2+ / 4e + Xe3+
    if (params.mi_direct_enabled != 0 && params.mi_prob > 0.0 && params.mi_nu_max > 0.0 && params.mi_table_ptr != nullptr) {
        Philox4 r_mi0 = philox4x32_10(pid_u, 5u, 0u, 0u, key0, key1);
        double u0 = u32_to_unit_f64(r_mi0.v[0]);
        if (u0 < params.mi_prob) {
            double vr_d = static_cast<double>(vr_new);
            double vt_d = static_cast<double>(vt_new);
            double vz_d = static_cast<double>(vz_new);
            double w_d = static_cast<double>(w_p);
            double mass_weight_d = params.mass_weight * w_d;
            double d_bovf = 0.0, d_d2 = 0.0, d_d3 = 0.0, d_eb = 0.0, d_ib = 0.0, d_ie = 0.0, d_dpz = 0.0;
            apply_direct_multispecies_f64(
                params, pid_u, key0, key1, r_mi0,
                in_c, jn_c, dep_base,
                static_cast<double>(dep_w00), static_cast<double>(dep_w10),
                static_cast<double>(dep_w01), static_cast<double>(dep_w11),
                static_cast<double>(r_new), static_cast<double>(z_new),
                w_d, mass_weight_d,
                vr_d, vt_d, vz_d,
                birth_count, birth_overflow,
                birth_r, birth_z, birth_e_vr, birth_e_vt, birth_e_vz,
                birth_i_vr, birth_i_vt, birth_i_vz, birth_weight,
                d_bovf, d_d2, d_d3, d_eb, d_ib, d_ie, d_dpz
            );
            vr_new = static_cast<float>(vr_d);
            vt_new = static_cast<float>(vt_d);
            vz_new = static_cast<float>(vz_d);
            st.birth_ovf += static_cast<float>(d_bovf);
            st.mi_d2 = static_cast<float>(d_d2);
            st.mi_d3 = static_cast<float>(d_d3);
            st.mi_e_born = static_cast<float>(d_eb);
            st.mi_i_born = static_cast<float>(d_ib);
            st.mi_inel_ev = static_cast<float>(d_ie);
            st.mi_dpz_coll = static_cast<float>(d_dpz);
        }
    }

    st.speed2 = vr_new * vr_new + vt_new * vt_new + vz_new * vz_new;
    st.survived = 1.0f;
    return true;
}

__device__ __forceinline__ void super_electron_step_cic_f32_impl(
    const SuperParticleParams& params,
    float* __restrict__ r,
    float* __restrict__ z,
    float* __restrict__ vr,
    float* __restrict__ vt,
    float* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    const int32_t* __restrict__ tsc_fold_map,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats
) {
    const int p = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int n_active = (params.slots_ptr != nullptr) ? params.slots_ptr[params.slot_index] : params.n_particles;
    const uint32_t step_u32 = static_cast<uint32_t>(
        (params.step_counter_ptr != nullptr) ? params.step_counter_ptr[0] : params.step_index
    );

    ParticleStepStatsF32 st = {};
    bool survived = false;
    int dep_base = -1;
    int64_t c00 = 0, c10 = 0, c01 = 0, c11 = 0;

    if (p < n_active && alive[p] != 0) {
        float rp = r[p];
        float zp = z[p];
        float vx0 = vr[p];
        float vy0 = vt[p];
        float vz0 = vz[p];
        float w_p = (params.weighted != 0 && params.weight_mult_ptr != nullptr) ? static_cast<float>(params.weight_mult_ptr[p]) : 1.0f;

        float r_new = rp, z_new = zp, vr_new = vx0, vt_new = vy0, vz_new = vz0;
        float bx_new = 0.0f, bz_new = 0.0f;
        float dw00 = 0.0f, dw10 = 0.0f, dw01 = 0.0f, dw11 = 0.0f;

        survived = super_step_single_electron_f32<1>(
            p, params, step_u32,
            rp, zp, vx0, vy0, vz0, w_p,
            e_r, e_z, b_r, b_z, phi, tsc_fold_map,
            wall_acc, wall_hit_flags,
            wall_queue_count, wall_queue_overflow, wall_queue_pid,
            wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
            birth_count, birth_overflow,
            birth_r, birth_z, birth_e_vr, birth_e_vt, birth_e_vz,
            birth_i_vr, birth_i_vt, birth_i_vz, birth_weight,
            stats,
            r_new, z_new, vr_new, vt_new, vz_new,
            bx_new, bz_new,
            dep_base, dw00, dw10, dw01, dw11,
            st
        );

        if (survived) {
            r[p] = r_new;
            z[p] = z_new;
            vr[p] = vr_new;
            vt[p] = vt_new;
            vz[p] = vz_new;

            if (params.fuse_deposit != 0) {
                int stride = params.nz + 1;
                if (next_charge_acc != nullptr) {
                    int64_t q_tot = (params.weighted == 0)
                        ? static_cast<int64_t>(params.fixed_point_scale)
                        : rint_i64(static_cast<double>(w_p) * params.fixed_point_scale);
                    float wp_scale_f = static_cast<float>(q_tot);
                    c00 = static_cast<int64_t>(rintf(dw00 * wp_scale_f));
                    c10 = static_cast<int64_t>(rintf(dw10 * wp_scale_f));
                    c01 = static_cast<int64_t>(rintf(dw01 * wp_scale_f));
                    c11 = q_tot - (c00 + c10 + c01);
                }
                if (rho_e != nullptr) {
                    double q_macro = params.charge * params.weight * static_cast<double>(w_p);
                    double d00 = static_cast<double>(dw00);
                    double d10 = static_cast<double>(dw10);
                    double d01 = static_cast<double>(dw01);
                    double d11 = 1.0 - (d00 + d10 + d01);
                    atomicAdd(&rho_e[dep_base], d00 * q_macro);
                    atomicAdd(&rho_e[dep_base + stride], d10 * q_macro);
                    atomicAdd(&rho_e[dep_base + 1], d01 * q_macro);
                    atomicAdd(&rho_e[dep_base + stride + 1], d11 * q_macro);
                }
                if (params.deposit_ecsim_sigma != 0 && sigma_e != nullptr) {
                    double hk = 0.5 * params.q_over_m * params.dt;
                    double br_b = hk * static_cast<double>(bx_new);
                    double bz_b = hk * static_cast<double>(bz_new);
                    double inv_d = 1.0 / (1.0 + br_b * br_b + bz_b * bz_b);
                    double sig_p = params.ecsim_mass_coeff * static_cast<double>(w_p) * inv_d;
                    atomicAdd(&sigma_e[dep_base], static_cast<double>(dw00) * sig_p);
                    atomicAdd(&sigma_e[dep_base + stride], static_cast<double>(dw10) * sig_p);
                    atomicAdd(&sigma_e[dep_base + 1], static_cast<double>(dw01) * sig_p);
                    atomicAdd(&sigma_e[dep_base + stride + 1], static_cast<double>(dw11) * sig_p);
                }
            }
        } else {
            alive[p] = 0;
        }
    }

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int stride = params.nz + 1;
    bool do_dep = survived && (params.fuse_deposit != 0) && (next_charge_acc != nullptr);
    unsigned int active_mask = __ballot_sync(0xFFFFFFFFu, do_dep);
    if (do_dep) {
        unsigned int peer_mask = __match_any_sync(active_mask, dep_base);
        int leader = __ffs(peer_mask) - 1;
        int64_t s00 = warp_subgroup_sum_i64(peer_mask, lane, c00);
        int64_t s10 = warp_subgroup_sum_i64(peer_mask, lane, c10);
        int64_t s01 = warp_subgroup_sum_i64(peer_mask, lane, c01);
        int64_t s11 = warp_subgroup_sum_i64(peer_mask, lane, c11);
        if (lane == leader) {
            atomic_add_i64(&next_charge_acc[dep_base], s00);
            atomic_add_i64(&next_charge_acc[dep_base + stride], s10);
            atomic_add_i64(&next_charge_acc[dep_base + 1], s01);
            atomic_add_i64(&next_charge_acc[dep_base + stride + 1], s11);
        }
    }
    flush_warp_stats_f32(st, stats);
}

__device__ __forceinline__ void super_electron_step_tsc_f32_impl(
    const SuperParticleParams& params,
    float* __restrict__ r,
    float* __restrict__ z,
    float* __restrict__ vr,
    float* __restrict__ vt,
    float* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    const int32_t* __restrict__ tsc_fold_map,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats
) {
    const int p = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int n_active = (params.slots_ptr != nullptr) ? params.slots_ptr[params.slot_index] : params.n_particles;
    const uint32_t step_u32 = static_cast<uint32_t>(
        (params.step_counter_ptr != nullptr) ? params.step_counter_ptr[0] : params.step_index
    );
    const int nr = params.nr;
    const int nz = params.nz;
    const int stride = nz + 1;
    const float inv_dr_f = static_cast<float>(params.inv_dr);
    const float inv_dz_f = static_cast<float>(params.inv_dz);
    const float z_min_f = static_cast<float>(params.z_min);

    ParticleStepStatsF32 st = {};
    bool survived = false;
    int cell_key = -1;
    int ir[3] = {0, 0, 0};
    int jz[3] = {0, 0, 0};
    int64_t c[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

    if (p < n_active && alive[p] != 0) {
        float rp = r[p];
        float zp = z[p];
        float vx0 = vr[p];
        float vy0 = vt[p];
        float vz0 = vz[p];
        float w_p = (params.weighted != 0 && params.weight_mult_ptr != nullptr) ? static_cast<float>(params.weight_mult_ptr[p]) : 1.0f;

        float r_new = rp, z_new = zp, vr_new = vx0, vt_new = vy0, vz_new = vz0;
        float bx_new = 0.0f, bz_new = 0.0f;
        int dep_base = -1;
        float dw00 = 0.0f, dw10 = 0.0f, dw01 = 0.0f, dw11 = 0.0f;

        survived = super_step_single_electron_f32<2>(
            p, params, step_u32,
            rp, zp, vx0, vy0, vz0, w_p,
            e_r, e_z, b_r, b_z, phi, tsc_fold_map,
            wall_acc, wall_hit_flags,
            wall_queue_count, wall_queue_overflow, wall_queue_pid,
            wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
            birth_count, birth_overflow,
            birth_r, birth_z, birth_e_vr, birth_e_vt, birth_e_vz,
            birth_i_vr, birth_i_vt, birth_i_vz, birth_weight,
            stats,
            r_new, z_new, vr_new, vt_new, vz_new,
            bx_new, bz_new,
            dep_base, dw00, dw10, dw01, dw11,
            st
        );

        if (survived) {
            r[p] = r_new;
            z[p] = z_new;
            vr[p] = vr_new;
            vt[p] = vt_new;
            vz[p] = vz_new;

            if (params.fuse_deposit != 0) {
                int kr = 0, kz = 0;
                float dr_off = 0.0f, dz_off = 0.0f;
                float wr[3], wz[3];
                tsc_1d_f32(r_new * inv_dr_f, nr, 1, ir[0], ir[1], ir[2], wr[0], wr[1], wr[2], dr_off, kr);
                tsc_1d_f32((z_new - z_min_f) * inv_dz_f, nz, 0, jz[0], jz[1], jz[2], wz[0], wz[1], wz[2], dz_off, kz);
                cell_key = kr * stride + kz;

                if (next_charge_acc != nullptr) {
                    int64_t q_tot = (params.weighted == 0)
                        ? static_cast<int64_t>(params.fixed_point_scale)
                        : rint_i64(static_cast<double>(w_p) * params.fixed_point_scale);
                    float wp_scale_f = static_cast<float>(q_tot);
                    int64_t sum_outer = 0;
                    #pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        #pragma unroll
                        for (int b = 0; b < 3; ++b) {
                            int idx = a * 3 + b;
                            if (idx != 4) {
                                int64_t cv = static_cast<int64_t>(rintf((wr[a] * wz[b]) * wp_scale_f));
                                c[idx] = cv;
                                sum_outer += cv;
                            }
                        }
                    }
                    c[4] = q_tot - sum_outer;
                }
                if (rho_e != nullptr) {
                    double q_macro = params.charge * params.weight * static_cast<double>(w_p);
                    double wr_d[3] = {static_cast<double>(wr[0]), 1.0 - static_cast<double>(wr[0]) - static_cast<double>(wr[2]), static_cast<double>(wr[2])};
                    double wz_d[3] = {static_cast<double>(wz[0]), 1.0 - static_cast<double>(wz[0]) - static_cast<double>(wz[2]), static_cast<double>(wz[2])};
                    #pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        int row = ir[a] * stride;
                        double wra = wr_d[a] * q_macro;
                        #pragma unroll
                        for (int b = 0; b < 3; ++b) {
                            int dst = fold_node(tsc_fold_map, row + jz[b]);
                            atomicAdd(&rho_e[dst], wra * wz_d[b]);
                        }
                    }
                }
                if (params.deposit_ecsim_sigma != 0 && sigma_e != nullptr) {
                    double hk = 0.5 * params.q_over_m * params.dt;
                    double br_b = hk * static_cast<double>(bx_new);
                    double bz_b = hk * static_cast<double>(bz_new);
                    double inv_d = 1.0 / (1.0 + br_b * br_b + bz_b * bz_b);
                    double sig_p = params.ecsim_mass_coeff * static_cast<double>(w_p) * inv_d;
                    #pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        int row = ir[a] * stride;
                        double wra = static_cast<double>(wr[a]) * sig_p;
                        #pragma unroll
                        for (int b = 0; b < 3; ++b) {
                            int dst = fold_node(tsc_fold_map, row + jz[b]);
                            atomicAdd(&sigma_e[dst], wra * static_cast<double>(wz[b]));
                        }
                    }
                }
            }
        } else {
            alive[p] = 0;
        }
    }

    const int lane = static_cast<int>(threadIdx.x & 31);
    bool do_dep = survived && (params.fuse_deposit != 0) && (next_charge_acc != nullptr);
    unsigned int active_mask = __ballot_sync(0xFFFFFFFFu, do_dep);
    if (do_dep) {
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
                        int dst = fold_node(tsc_fold_map, row + jz[b]);
                        atomic_add_i64(&next_charge_acc[dst], val);
                    }
                }
            }
        }
    }
    flush_warp_stats_f32(st, stats);
}

__device__ __forceinline__ void super_electron_step_cic_smem_f32_impl(
    const SuperParticleParams& params,
    float* __restrict__ r,
    float* __restrict__ z,
    float* __restrict__ vr,
    float* __restrict__ vt,
    float* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    const int32_t* __restrict__ tsc_fold_map,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats
) {
    extern __shared__ int64_t s_acc[];
    const int node_count = params.node_count;
    const bool use_smem = (params.fuse_deposit != 0) && (next_charge_acc != nullptr);

    if (use_smem) {
        for (int idx = static_cast<int>(threadIdx.x); idx < node_count; idx += static_cast<int>(blockDim.x)) {
            s_acc[idx] = 0;
        }
        __syncthreads();
    }

    const int n_active = (params.slots_ptr != nullptr) ? params.slots_ptr[params.slot_index] : params.n_particles;
    const uint32_t step_u32 = static_cast<uint32_t>(
        (params.step_counter_ptr != nullptr) ? params.step_counter_ptr[0] : params.step_index
    );
    const int stride = params.nz + 1;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int total_threads = static_cast<int>(gridDim.x * blockDim.x);
    const int tid0 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int n_padded = ((n_active + 31) / 32) * 32;
    const int64_t q_tot_unw = static_cast<int64_t>(params.fixed_point_scale);

    ParticleStepStatsF32 acc_st = {};

    for (int p = tid0; p < n_padded; p += total_threads) {
        ParticleStepStatsF32 st = {};
        bool survived = false;
        int dep_base = -1;
        int64_t c00 = 0, c10 = 0, c01 = 0, c11 = 0;

        if (p < n_active && alive[p] != 0) {
            float rp = r[p];
            float zp = z[p];
            float vx0 = vr[p];
            float vy0 = vt[p];
            float vz0 = vz[p];
            float w_p = (params.weighted != 0 && params.weight_mult_ptr != nullptr) ? static_cast<float>(params.weight_mult_ptr[p]) : 1.0f;

            float r_new = rp, z_new = zp, vr_new = vx0, vt_new = vy0, vz_new = vz0;
            float bx_new = 0.0f, bz_new = 0.0f;
            float dw00 = 0.0f, dw10 = 0.0f, dw01 = 0.0f, dw11 = 0.0f;

            survived = super_step_single_electron_f32<1>(
                p, params, step_u32,
                rp, zp, vx0, vy0, vz0, w_p,
                e_r, e_z, b_r, b_z, phi, tsc_fold_map,
                wall_acc, wall_hit_flags,
                wall_queue_count, wall_queue_overflow, wall_queue_pid,
                wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
                birth_count, birth_overflow,
                birth_r, birth_z, birth_e_vr, birth_e_vt, birth_e_vz,
                birth_i_vr, birth_i_vt, birth_i_vz, birth_weight,
                stats,
                r_new, z_new, vr_new, vt_new, vz_new,
                bx_new, bz_new,
                dep_base, dw00, dw10, dw01, dw11,
                st
            );

            if (survived) {
                r[p] = r_new;
                z[p] = z_new;
                vr[p] = vr_new;
                vt[p] = vt_new;
                vz[p] = vz_new;

                if (use_smem) {
                    int64_t q_tot = (params.weighted == 0) ? q_tot_unw : rint_i64(static_cast<double>(w_p) * params.fixed_point_scale);
                    float wp_scale_f = static_cast<float>(q_tot);
                    c00 = static_cast<int64_t>(rintf(dw00 * wp_scale_f));
                    c10 = static_cast<int64_t>(rintf(dw10 * wp_scale_f));
                    c01 = static_cast<int64_t>(rintf(dw01 * wp_scale_f));
                    c11 = q_tot - (c00 + c10 + c01);
                }
                if (params.fuse_deposit != 0 && rho_e != nullptr) {
                    double q_macro = params.charge * params.weight * static_cast<double>(w_p);
                    double d00 = static_cast<double>(dw00);
                    double d10 = static_cast<double>(dw10);
                    double d01 = static_cast<double>(dw01);
                    double d11 = 1.0 - (d00 + d10 + d01);
                    atomicAdd(&rho_e[dep_base], d00 * q_macro);
                    atomicAdd(&rho_e[dep_base + stride], d10 * q_macro);
                    atomicAdd(&rho_e[dep_base + 1], d01 * q_macro);
                    atomicAdd(&rho_e[dep_base + stride + 1], d11 * q_macro);
                }
                if (params.fuse_deposit != 0 && params.deposit_ecsim_sigma != 0 && sigma_e != nullptr) {
                    double hk = 0.5 * params.q_over_m * params.dt;
                    double br_b = hk * static_cast<double>(bx_new);
                    double bz_b = hk * static_cast<double>(bz_new);
                    double inv_d = 1.0 / (1.0 + br_b * br_b + bz_b * bz_b);
                    double sig_p = params.ecsim_mass_coeff * static_cast<double>(w_p) * inv_d;
                    atomicAdd(&sigma_e[dep_base], static_cast<double>(dw00) * sig_p);
                    atomicAdd(&sigma_e[dep_base + stride], static_cast<double>(dw10) * sig_p);
                    atomicAdd(&sigma_e[dep_base + 1], static_cast<double>(dw01) * sig_p);
                    atomicAdd(&sigma_e[dep_base + stride + 1], static_cast<double>(dw11) * sig_p);
                }
            } else {
                alive[p] = 0;
            }
        }

        accum_step_stats(acc_st, st);

        bool do_dep = survived && use_smem;
        unsigned int active_mask = __ballot_sync(0xFFFFFFFFu, do_dep);
        if (do_dep) {
            unsigned int peer_mask = __match_any_sync(active_mask, dep_base);
            int leader = __ffs(peer_mask) - 1;
            int64_t s00 = warp_subgroup_sum_i64(peer_mask, lane, c00);
            int64_t s10 = warp_subgroup_sum_i64(peer_mask, lane, c10);
            int64_t s01 = warp_subgroup_sum_i64(peer_mask, lane, c01);
            int64_t s11 = warp_subgroup_sum_i64(peer_mask, lane, c11);
            if (lane == leader) {
                atomic_add_i64(&s_acc[dep_base], s00);
                atomic_add_i64(&s_acc[dep_base + stride], s10);
                atomic_add_i64(&s_acc[dep_base + 1], s01);
                atomic_add_i64(&s_acc[dep_base + stride + 1], s11);
            }
        }
    }

    if (use_smem) {
        __syncthreads();
        for (int idx = static_cast<int>(threadIdx.x); idx < node_count; idx += static_cast<int>(blockDim.x)) {
            int64_t v = s_acc[idx];
            if (v != 0) {
                atomic_add_i64(&next_charge_acc[idx], v);
            }
        }
    }
    flush_warp_stats_f32(acc_st, stats);
}

__device__ __forceinline__ void super_electron_step_tsc_smem_f32_impl(
    const SuperParticleParams& params,
    float* __restrict__ r,
    float* __restrict__ z,
    float* __restrict__ vr,
    float* __restrict__ vt,
    float* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    const int32_t* __restrict__ tsc_fold_map,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats
) {
    extern __shared__ int64_t s_acc[];
    const int node_count = params.node_count;
    const bool use_smem = (params.fuse_deposit != 0) && (next_charge_acc != nullptr);

    if (use_smem) {
        for (int idx = static_cast<int>(threadIdx.x); idx < node_count; idx += static_cast<int>(blockDim.x)) {
            s_acc[idx] = 0;
        }
        __syncthreads();
    }

    const int n_active = (params.slots_ptr != nullptr) ? params.slots_ptr[params.slot_index] : params.n_particles;
    const uint32_t step_u32 = static_cast<uint32_t>(
        (params.step_counter_ptr != nullptr) ? params.step_counter_ptr[0] : params.step_index
    );
    const int nr = params.nr;
    const int nz = params.nz;
    const int stride = nz + 1;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int total_threads = static_cast<int>(gridDim.x * blockDim.x);
    const int tid0 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int n_padded = ((n_active + 31) / 32) * 32;
    const float inv_dr_f = static_cast<float>(params.inv_dr);
    const float inv_dz_f = static_cast<float>(params.inv_dz);
    const float z_min_f = static_cast<float>(params.z_min);
    const int64_t q_tot_unw = static_cast<int64_t>(params.fixed_point_scale);

    ParticleStepStatsF32 acc_st = {};

    for (int p = tid0; p < n_padded; p += total_threads) {
        ParticleStepStatsF32 st = {};
        bool survived = false;
        int cell_key = -1;
        int ir[3] = {0, 0, 0};
        int jz[3] = {0, 0, 0};
        int64_t c[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

        if (p < n_active && alive[p] != 0) {
            float rp = r[p];
            float zp = z[p];
            float vx0 = vr[p];
            float vy0 = vt[p];
            float vz0 = vz[p];
            float w_p = (params.weighted != 0 && params.weight_mult_ptr != nullptr) ? static_cast<float>(params.weight_mult_ptr[p]) : 1.0f;

            float r_new = rp, z_new = zp, vr_new = vx0, vt_new = vy0, vz_new = vz0;
            float bx_new = 0.0f, bz_new = 0.0f;
            int dep_base = -1;
            float dw00 = 0.0f, dw10 = 0.0f, dw01 = 0.0f, dw11 = 0.0f;

            survived = super_step_single_electron_f32<2>(
                p, params, step_u32,
                rp, zp, vx0, vy0, vz0, w_p,
                e_r, e_z, b_r, b_z, phi, tsc_fold_map,
                wall_acc, wall_hit_flags,
                wall_queue_count, wall_queue_overflow, wall_queue_pid,
                wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
                birth_count, birth_overflow,
                birth_r, birth_z, birth_e_vr, birth_e_vt, birth_e_vz,
                birth_i_vr, birth_i_vt, birth_i_vz, birth_weight,
                stats,
                r_new, z_new, vr_new, vt_new, vz_new,
                bx_new, bz_new,
                dep_base, dw00, dw10, dw01, dw11,
                st
            );

            if (survived) {
                r[p] = r_new;
                z[p] = z_new;
                vr[p] = vr_new;
                vt[p] = vt_new;
                vz[p] = vz_new;

                if (params.fuse_deposit != 0) {
                    int kr = 0, kz = 0;
                    float dr_off = 0.0f, dz_off = 0.0f;
                    float wr[3], wz[3];
                    tsc_1d_f32(r_new * inv_dr_f, nr, 1, ir[0], ir[1], ir[2], wr[0], wr[1], wr[2], dr_off, kr);
                    tsc_1d_f32((z_new - z_min_f) * inv_dz_f, nz, 0, jz[0], jz[1], jz[2], wz[0], wz[1], wz[2], dz_off, kz);
                    cell_key = kr * stride + kz;

                    if (use_smem) {
                        int64_t q_tot = (params.weighted == 0) ? q_tot_unw : rint_i64(static_cast<double>(w_p) * params.fixed_point_scale);
                        float wp_scale_f = static_cast<float>(q_tot);
                        int64_t sum_outer = 0;
                        #pragma unroll
                        for (int a = 0; a < 3; ++a) {
                            #pragma unroll
                            for (int b = 0; b < 3; ++b) {
                                int idx = a * 3 + b;
                                if (idx != 4) {
                                    int64_t cv = static_cast<int64_t>(rintf((wr[a] * wz[b]) * wp_scale_f));
                                    c[idx] = cv;
                                    sum_outer += cv;
                                }
                            }
                        }
                        c[4] = q_tot - sum_outer;
                    }
                    if (rho_e != nullptr) {
                        double q_macro = params.charge * params.weight * static_cast<double>(w_p);
                        double wr_d[3] = {static_cast<double>(wr[0]), 1.0 - static_cast<double>(wr[0]) - static_cast<double>(wr[2]), static_cast<double>(wr[2])};
                        double wz_d[3] = {static_cast<double>(wz[0]), 1.0 - static_cast<double>(wz[0]) - static_cast<double>(wz[2]), static_cast<double>(wz[2])};
                        #pragma unroll
                        for (int a = 0; a < 3; ++a) {
                            int row = ir[a] * stride;
                            double wra = wr_d[a] * q_macro;
                            #pragma unroll
                            for (int b = 0; b < 3; ++b) {
                                int dst = fold_node(tsc_fold_map, row + jz[b]);
                                atomicAdd(&rho_e[dst], wra * wz_d[b]);
                            }
                        }
                    }
                    if (params.deposit_ecsim_sigma != 0 && sigma_e != nullptr) {
                        double hk = 0.5 * params.q_over_m * params.dt;
                        double br_b = hk * static_cast<double>(bx_new);
                        double bz_b = hk * static_cast<double>(bz_new);
                        double inv_d = 1.0 / (1.0 + br_b * br_b + bz_b * bz_b);
                        double sig_p = params.ecsim_mass_coeff * static_cast<double>(w_p) * inv_d;
                        #pragma unroll
                        for (int a = 0; a < 3; ++a) {
                            int row = ir[a] * stride;
                            double wra = static_cast<double>(wr[a]) * sig_p;
                            #pragma unroll
                            for (int b = 0; b < 3; ++b) {
                                int dst = fold_node(tsc_fold_map, row + jz[b]);
                                atomicAdd(&sigma_e[dst], wra * static_cast<double>(wz[b]));
                            }
                        }
                    }
                }
            } else {
                alive[p] = 0;
            }
        }

        accum_step_stats(acc_st, st);

        bool do_dep = survived && use_smem;
        unsigned int active_mask = __ballot_sync(0xFFFFFFFFu, do_dep);
        if (do_dep) {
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
                            int dst = fold_node(tsc_fold_map, row + jz[b]);
                            atomic_add_i64(&s_acc[dst], val);
                        }
                    }
                }
            }
        }
    }

    if (use_smem) {
        __syncthreads();
        for (int idx = static_cast<int>(threadIdx.x); idx < node_count; idx += static_cast<int>(blockDim.x)) {
            int64_t v = s_acc[idx];
            if (v != 0) {
                atomic_add_i64(&next_charge_acc[idx], v);
            }
        }
    }
    flush_warp_stats_f32(acc_st, stats);
}

// ---------------------------------------------------------------------------
// Templated CIC (shape_order=1) and TSC (shape_order=2) step implementations
// ---------------------------------------------------------------------------

template <typename SoaT>
__device__ __forceinline__ void super_electron_step_cic_impl(
    const SuperParticleParams& params,
    SoaT* __restrict__ r,
    SoaT* __restrict__ z,
    SoaT* __restrict__ vr,
    SoaT* __restrict__ vt,
    SoaT* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    const int32_t* __restrict__ tsc_fold_map,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats
) {
    const int p = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int n_active = (params.slots_ptr != nullptr) ? params.slots_ptr[params.slot_index] : params.n_particles;
    const uint32_t step_u32 = static_cast<uint32_t>(
        (params.step_counter_ptr != nullptr) ? params.step_counter_ptr[0] : params.step_index
    );

    ParticleStepStats st = {};

    bool survived = false;
    int dep_base = -1;
    int64_t c00 = 0, c10 = 0, c01 = 0, c11 = 0;

    if (p < n_active && alive[p] != 0) {
        double rp = static_cast<double>(r[p]);
        double zp = static_cast<double>(z[p]);
        double vx0 = static_cast<double>(vr[p]);
        double vy0 = static_cast<double>(vt[p]);
        double vz0 = static_cast<double>(vz[p]);
        double w_p = (params.weighted != 0 && params.weight_mult_ptr != nullptr) ? params.weight_mult_ptr[p] : 1.0;

        double r_new = rp, z_new = zp, vr_new = vx0, vt_new = vy0, vz_new = vz0;
        double bx_new = 0.0, bz_new = 0.0;
        double dw00 = 0.0, dw10 = 0.0, dw01 = 0.0, dw11 = 0.0;

        survived = super_step_single_electron<1>(
            p, params, step_u32,
            rp, zp, vx0, vy0, vz0, w_p,
            e_r, e_z, b_r, b_z, phi, tsc_fold_map,
            wall_acc, wall_hit_flags,
            wall_queue_count, wall_queue_overflow, wall_queue_pid,
            wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
            birth_count, birth_overflow,
            birth_r, birth_z, birth_e_vr, birth_e_vt, birth_e_vz,
            birth_i_vr, birth_i_vt, birth_i_vz, birth_weight,
            stats,
            r_new, z_new, vr_new, vt_new, vz_new,
            bx_new, bz_new,
            dep_base, dw00, dw10, dw01, dw11,
            st
        );

        if (survived) {
            r[p] = static_cast<SoaT>(r_new);
            z[p] = static_cast<SoaT>(z_new);
            vr[p] = static_cast<SoaT>(vr_new);
            vt[p] = static_cast<SoaT>(vt_new);
            vz[p] = static_cast<SoaT>(vz_new);

            if (params.fuse_deposit != 0) {
                int stride = params.nz + 1;
                if (next_charge_acc != nullptr) {
                    double wp_scale = w_p * params.fixed_point_scale;
                    c00 = rint_i64(dw00 * wp_scale);
                    c10 = rint_i64(dw10 * wp_scale);
                    c01 = rint_i64(dw01 * wp_scale);
                    c11 = rint_i64(dw11 * wp_scale);
                }
                if (rho_e != nullptr) {
                    double q_macro = params.charge * params.weight * w_p;
                    atomicAdd(&rho_e[dep_base], dw00 * q_macro);
                    atomicAdd(&rho_e[dep_base + stride], dw10 * q_macro);
                    atomicAdd(&rho_e[dep_base + 1], dw01 * q_macro);
                    atomicAdd(&rho_e[dep_base + stride + 1], dw11 * q_macro);
                }
                if (params.deposit_ecsim_sigma != 0 && sigma_e != nullptr) {
                    double hk = 0.5 * params.q_over_m * params.dt;
                    double br_b = hk * bx_new;
                    double bz_b = hk * bz_new;
                    double inv_d = 1.0 / (1.0 + br_b * br_b + bz_b * bz_b);
                    double sig_p = params.ecsim_mass_coeff * w_p * inv_d;
                    atomicAdd(&sigma_e[dep_base], dw00 * sig_p);
                    atomicAdd(&sigma_e[dep_base + stride], dw10 * sig_p);
                    atomicAdd(&sigma_e[dep_base + 1], dw01 * sig_p);
                    atomicAdd(&sigma_e[dep_base + stride + 1], dw11 * sig_p);
                }
            }
        } else {
            alive[p] = 0;
        }
    }

    // (f) Warp-aggregated exact int64 bilinear charge deposit (lockstep across full warp)
    bool do_i64_dep = survived && (params.fuse_deposit != 0) && (next_charge_acc != nullptr);
    unsigned int active_mask = __ballot_sync(0xFFFFFFFFu, do_i64_dep);
    if (do_i64_dep) {
        int lane = static_cast<int>(threadIdx.x & 31);
        int stride = params.nz + 1;
        unsigned int peer_mask = __match_any_sync(active_mask, dep_base);
        int leader = __ffs(peer_mask) - 1;

        int64_t s00 = warp_subgroup_sum_i64(peer_mask, lane, c00);
        int64_t s10 = warp_subgroup_sum_i64(peer_mask, lane, c10);
        int64_t s01 = warp_subgroup_sum_i64(peer_mask, lane, c01);
        int64_t s11 = warp_subgroup_sum_i64(peer_mask, lane, c11);

        if (lane == leader) {
            atomic_add_i64(&next_charge_acc[dep_base], s00);
            atomic_add_i64(&next_charge_acc[dep_base + stride], s10);
            atomic_add_i64(&next_charge_acc[dep_base + 1], s01);
            atomic_add_i64(&next_charge_acc[dep_base + stride + 1], s11);
        }
    }

    flush_warp_stats(st, stats);
}

template <typename SoaT>
__device__ __forceinline__ void super_electron_step_tsc_impl(
    const SuperParticleParams& params,
    SoaT* __restrict__ r,
    SoaT* __restrict__ z,
    SoaT* __restrict__ vr,
    SoaT* __restrict__ vt,
    SoaT* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    const int32_t* __restrict__ tsc_fold_map,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats
) {
    const int p = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int n_active = (params.slots_ptr != nullptr) ? params.slots_ptr[params.slot_index] : params.n_particles;
    const uint32_t step_u32 = static_cast<uint32_t>(
        (params.step_counter_ptr != nullptr) ? params.step_counter_ptr[0] : params.step_index
    );

    ParticleStepStats st = {};

    bool survived = false;
    int cell_key = -1;
    int ir[3] = {0, 0, 0};
    int jz[3] = {0, 0, 0};
    int64_t c[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

    if (p < n_active && alive[p] != 0) {
        double rp = static_cast<double>(r[p]);
        double zp = static_cast<double>(z[p]);
        double vx0 = static_cast<double>(vr[p]);
        double vy0 = static_cast<double>(vt[p]);
        double vz0 = static_cast<double>(vz[p]);
        double w_p = (params.weighted != 0 && params.weight_mult_ptr != nullptr) ? params.weight_mult_ptr[p] : 1.0;

        double r_new = rp, z_new = zp, vr_new = vx0, vt_new = vy0, vz_new = vz0;
        double bx_new = 0.0, bz_new = 0.0;
        int dep_base = -1;
        double dw00 = 0.0, dw10 = 0.0, dw01 = 0.0, dw11 = 0.0;

        survived = super_step_single_electron<2>(
            p, params, step_u32,
            rp, zp, vx0, vy0, vz0, w_p,
            e_r, e_z, b_r, b_z, phi, tsc_fold_map,
            wall_acc, wall_hit_flags,
            wall_queue_count, wall_queue_overflow, wall_queue_pid,
            wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
            birth_count, birth_overflow,
            birth_r, birth_z, birth_e_vr, birth_e_vt, birth_e_vz,
            birth_i_vr, birth_i_vt, birth_i_vz, birth_weight,
            stats,
            r_new, z_new, vr_new, vt_new, vz_new,
            bx_new, bz_new,
            dep_base, dw00, dw10, dw01, dw11,
            st
        );

        if (survived) {
            r[p] = static_cast<SoaT>(r_new);
            z[p] = static_cast<SoaT>(z_new);
            vr[p] = static_cast<SoaT>(vr_new);
            vt[p] = static_cast<SoaT>(vt_new);
            vz[p] = static_cast<SoaT>(vz_new);

            if (params.fuse_deposit != 0) {
                const int nr = params.nr;
                const int nz = params.nz;
                const int stride = nz + 1;
                int kr = 0, kz = 0;
                double dr_off = 0.0, dz_off = 0.0;
                double wr[3], wz[3];
                tsc_1d_f64(r_new / params.dr, nr, 1, ir[0], ir[1], ir[2], wr[0], wr[1], wr[2], dr_off, kr);
                tsc_1d_f64((z_new - params.z_min) / params.dz, nz, 0, jz[0], jz[1], jz[2], wz[0], wz[1], wz[2], dz_off, kz);
                cell_key = kr * stride + kz;

                if (next_charge_acc != nullptr) {
                    double wp_scale = w_p * params.fixed_point_scale;
                    #pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        #pragma unroll
                        for (int b = 0; b < 3; ++b) {
                            c[a * 3 + b] = rint_i64((wr[a] * wz[b]) * wp_scale);
                        }
                    }
                }
                if (rho_e != nullptr) {
                    double q_macro = params.charge * params.weight * w_p;
                    #pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        int row = ir[a] * stride;
                        double wra = wr[a] * q_macro;
                        #pragma unroll
                        for (int b = 0; b < 3; ++b) {
                            int dst = fold_node(tsc_fold_map, row + jz[b]);
                            atomicAdd(&rho_e[dst], wra * wz[b]);
                        }
                    }
                }
                if (params.deposit_ecsim_sigma != 0 && sigma_e != nullptr) {
                    double hk = 0.5 * params.q_over_m * params.dt;
                    double br_b = hk * bx_new;
                    double bz_b = hk * bz_new;
                    double inv_d = 1.0 / (1.0 + br_b * br_b + bz_b * bz_b);
                    double sig_p = params.ecsim_mass_coeff * w_p * inv_d;
                    #pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        int row = ir[a] * stride;
                        double wra = wr[a] * sig_p;
                        #pragma unroll
                        for (int b = 0; b < 3; ++b) {
                            int dst = fold_node(tsc_fold_map, row + jz[b]);
                            atomicAdd(&sigma_e[dst], wra * wz[b]);
                        }
                    }
                }
            }
        } else {
            alive[p] = 0;
        }
    }

    // (f) Warp-aggregated exact int64 3x3 TSC charge deposit (lockstep across full warp)
    bool do_i64_dep = survived && (params.fuse_deposit != 0) && (next_charge_acc != nullptr);
    unsigned int active_mask = __ballot_sync(0xFFFFFFFFu, do_i64_dep);
    if (do_i64_dep) {
        int lane = static_cast<int>(threadIdx.x & 31);
        int stride = params.nz + 1;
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
                        int dst = fold_node(tsc_fold_map, row + jz[b]);
                        atomic_add_i64(&next_charge_acc[dst], val);
                    }
                }
            }
        }
    }

    flush_warp_stats(st, stats);
}

template <typename SoaT>
__device__ __forceinline__ void super_electron_step_cic_smem_impl(
    const SuperParticleParams& params,
    SoaT* __restrict__ r,
    SoaT* __restrict__ z,
    SoaT* __restrict__ vr,
    SoaT* __restrict__ vt,
    SoaT* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    const int32_t* __restrict__ tsc_fold_map,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats
) {
    extern __shared__ int64_t s_acc[];
    const int node_count = params.node_count;
    const bool use_smem = (params.fuse_deposit != 0) && (next_charge_acc != nullptr);

    if (use_smem) {
        for (int idx = static_cast<int>(threadIdx.x); idx < node_count; idx += static_cast<int>(blockDim.x)) {
            s_acc[idx] = 0;
        }
        __syncthreads();
    }

    const int n_active = (params.slots_ptr != nullptr) ? params.slots_ptr[params.slot_index] : params.n_particles;
    const uint32_t step_u32 = static_cast<uint32_t>(
        (params.step_counter_ptr != nullptr) ? params.step_counter_ptr[0] : params.step_index
    );
    const int stride = params.nz + 1;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int total_threads = static_cast<int>(gridDim.x * blockDim.x);
    const int tid0 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int n_padded = ((n_active + 31) / 32) * 32;

    ParticleStepStats acc_st = {};

    for (int p = tid0; p < n_padded; p += total_threads) {
        ParticleStepStats st = {};
        bool survived = false;
        int dep_base = -1;
        int64_t c00 = 0, c10 = 0, c01 = 0, c11 = 0;

        if (p < n_active && alive[p] != 0) {
            double rp = static_cast<double>(r[p]);
            double zp = static_cast<double>(z[p]);
            double vx0 = static_cast<double>(vr[p]);
            double vy0 = static_cast<double>(vt[p]);
            double vz0 = static_cast<double>(vz[p]);
            double w_p = (params.weighted != 0 && params.weight_mult_ptr != nullptr) ? params.weight_mult_ptr[p] : 1.0;

            double r_new = rp, z_new = zp, vr_new = vx0, vt_new = vy0, vz_new = vz0;
            double bx_new = 0.0, bz_new = 0.0;
            double dw00 = 0.0, dw10 = 0.0, dw01 = 0.0, dw11 = 0.0;

            survived = super_step_single_electron<1>(
                p, params, step_u32,
                rp, zp, vx0, vy0, vz0, w_p,
                e_r, e_z, b_r, b_z, phi, tsc_fold_map,
                wall_acc, wall_hit_flags,
                wall_queue_count, wall_queue_overflow, wall_queue_pid,
                wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
                birth_count, birth_overflow,
                birth_r, birth_z, birth_e_vr, birth_e_vt, birth_e_vz,
                birth_i_vr, birth_i_vt, birth_i_vz, birth_weight,
                stats,
                r_new, z_new, vr_new, vt_new, vz_new,
                bx_new, bz_new,
                dep_base, dw00, dw10, dw01, dw11,
                st
            );

            if (survived) {
                r[p] = static_cast<SoaT>(r_new);
                z[p] = static_cast<SoaT>(z_new);
                vr[p] = static_cast<SoaT>(vr_new);
                vt[p] = static_cast<SoaT>(vt_new);
                vz[p] = static_cast<SoaT>(vz_new);

                if (params.fuse_deposit != 0) {
                    if (use_smem) {
                        double wp_scale = w_p * params.fixed_point_scale;
                        c00 = rint_i64(dw00 * wp_scale);
                        c10 = rint_i64(dw10 * wp_scale);
                        c01 = rint_i64(dw01 * wp_scale);
                        c11 = rint_i64(dw11 * wp_scale);
                    }
                    if (rho_e != nullptr) {
                        double q_macro = params.charge * params.weight * w_p;
                        atomicAdd(&rho_e[dep_base], dw00 * q_macro);
                        atomicAdd(&rho_e[dep_base + stride], dw10 * q_macro);
                        atomicAdd(&rho_e[dep_base + 1], dw01 * q_macro);
                        atomicAdd(&rho_e[dep_base + stride + 1], dw11 * q_macro);
                    }
                    if (params.deposit_ecsim_sigma != 0 && sigma_e != nullptr) {
                        double hk = 0.5 * params.q_over_m * params.dt;
                        double br_b = hk * bx_new;
                        double bz_b = hk * bz_new;
                        double inv_d = 1.0 / (1.0 + br_b * br_b + bz_b * bz_b);
                        double sig_p = params.ecsim_mass_coeff * w_p * inv_d;
                        atomicAdd(&sigma_e[dep_base], dw00 * sig_p);
                        atomicAdd(&sigma_e[dep_base + stride], dw10 * sig_p);
                        atomicAdd(&sigma_e[dep_base + 1], dw01 * sig_p);
                        atomicAdd(&sigma_e[dep_base + stride + 1], dw11 * sig_p);
                    }
                }
            } else {
                alive[p] = 0;
            }
        }

        accum_step_stats(acc_st, st);

        bool do_dep = survived && use_smem;
        unsigned int active_mask = __ballot_sync(0xFFFFFFFFu, do_dep);
        if (do_dep) {
            unsigned int peer_mask = __match_any_sync(active_mask, dep_base);
            int leader = __ffs(peer_mask) - 1;
            int64_t s00 = warp_subgroup_sum_i64(peer_mask, lane, c00);
            int64_t s10 = warp_subgroup_sum_i64(peer_mask, lane, c10);
            int64_t s01 = warp_subgroup_sum_i64(peer_mask, lane, c01);
            int64_t s11 = warp_subgroup_sum_i64(peer_mask, lane, c11);
            if (lane == leader) {
                atomic_add_i64(&s_acc[dep_base], s00);
                atomic_add_i64(&s_acc[dep_base + stride], s10);
                atomic_add_i64(&s_acc[dep_base + 1], s01);
                atomic_add_i64(&s_acc[dep_base + stride + 1], s11);
            }
        }
    }

    if (use_smem) {
        __syncthreads();
        for (int idx = static_cast<int>(threadIdx.x); idx < node_count; idx += static_cast<int>(blockDim.x)) {
            int64_t v = s_acc[idx];
            if (v != 0) {
                atomic_add_i64(&next_charge_acc[idx], v);
            }
        }
    }

    flush_warp_stats(acc_st, stats);
}

template <typename SoaT>
__device__ __forceinline__ void super_electron_step_tsc_smem_impl(
    const SuperParticleParams& params,
    SoaT* __restrict__ r,
    SoaT* __restrict__ z,
    SoaT* __restrict__ vr,
    SoaT* __restrict__ vt,
    SoaT* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    const int32_t* __restrict__ tsc_fold_map,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats
) {
    extern __shared__ int64_t s_acc[];
    const int node_count = params.node_count;
    const bool use_smem = (params.fuse_deposit != 0) && (next_charge_acc != nullptr);

    if (use_smem) {
        for (int idx = static_cast<int>(threadIdx.x); idx < node_count; idx += static_cast<int>(blockDim.x)) {
            s_acc[idx] = 0;
        }
        __syncthreads();
    }

    const int n_active = (params.slots_ptr != nullptr) ? params.slots_ptr[params.slot_index] : params.n_particles;
    const uint32_t step_u32 = static_cast<uint32_t>(
        (params.step_counter_ptr != nullptr) ? params.step_counter_ptr[0] : params.step_index
    );
    const int nr = params.nr;
    const int nz = params.nz;
    const int stride = nz + 1;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int total_threads = static_cast<int>(gridDim.x * blockDim.x);
    const int tid0 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int n_padded = ((n_active + 31) / 32) * 32;

    ParticleStepStats acc_st = {};

    for (int p = tid0; p < n_padded; p += total_threads) {
        ParticleStepStats st = {};
        bool survived = false;
        int cell_key = -1;
        int ir[3] = {0, 0, 0};
        int jz[3] = {0, 0, 0};
        int64_t c[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

        if (p < n_active && alive[p] != 0) {
            double rp = static_cast<double>(r[p]);
            double zp = static_cast<double>(z[p]);
            double vx0 = static_cast<double>(vr[p]);
            double vy0 = static_cast<double>(vt[p]);
            double vz0 = static_cast<double>(vz[p]);
            double w_p = (params.weighted != 0 && params.weight_mult_ptr != nullptr) ? params.weight_mult_ptr[p] : 1.0;

            double r_new = rp, z_new = zp, vr_new = vx0, vt_new = vy0, vz_new = vz0;
            double bx_new = 0.0, bz_new = 0.0;
            int dep_base = -1;
            double dw00 = 0.0, dw10 = 0.0, dw01 = 0.0, dw11 = 0.0;

            survived = super_step_single_electron<2>(
                p, params, step_u32,
                rp, zp, vx0, vy0, vz0, w_p,
                e_r, e_z, b_r, b_z, phi, tsc_fold_map,
                wall_acc, wall_hit_flags,
                wall_queue_count, wall_queue_overflow, wall_queue_pid,
                wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
                birth_count, birth_overflow,
                birth_r, birth_z, birth_e_vr, birth_e_vt, birth_e_vz,
                birth_i_vr, birth_i_vt, birth_i_vz, birth_weight,
                stats,
                r_new, z_new, vr_new, vt_new, vz_new,
                bx_new, bz_new,
                dep_base, dw00, dw10, dw01, dw11,
                st
            );

            if (survived) {
                r[p] = static_cast<SoaT>(r_new);
                z[p] = static_cast<SoaT>(z_new);
                vr[p] = static_cast<SoaT>(vr_new);
                vt[p] = static_cast<SoaT>(vt_new);
                vz[p] = static_cast<SoaT>(vz_new);

                if (params.fuse_deposit != 0) {
                    int kr = 0, kz = 0;
                    double dr_off = 0.0, dz_off = 0.0;
                    double wr[3], wz[3];
                    tsc_1d_f64(r_new / params.dr, nr, 1, ir[0], ir[1], ir[2], wr[0], wr[1], wr[2], dr_off, kr);
                    tsc_1d_f64((z_new - params.z_min) / params.dz, nz, 0, jz[0], jz[1], jz[2], wz[0], wz[1], wz[2], dz_off, kz);
                    cell_key = kr * stride + kz;

                    if (use_smem) {
                        double wp_scale = w_p * params.fixed_point_scale;
                        #pragma unroll
                        for (int a = 0; a < 3; ++a) {
                            #pragma unroll
                            for (int b = 0; b < 3; ++b) {
                                c[a * 3 + b] = rint_i64((wr[a] * wz[b]) * wp_scale);
                            }
                        }
                    }
                    if (rho_e != nullptr) {
                        double q_macro = params.charge * params.weight * w_p;
                        #pragma unroll
                        for (int a = 0; a < 3; ++a) {
                            int row = ir[a] * stride;
                            double wra = wr[a] * q_macro;
                            #pragma unroll
                            for (int b = 0; b < 3; ++b) {
                                int dst = fold_node(tsc_fold_map, row + jz[b]);
                                atomicAdd(&rho_e[dst], wra * wz[b]);
                            }
                        }
                    }
                    if (params.deposit_ecsim_sigma != 0 && sigma_e != nullptr) {
                        double hk = 0.5 * params.q_over_m * params.dt;
                        double br_b = hk * bx_new;
                        double bz_b = hk * bz_new;
                        double inv_d = 1.0 / (1.0 + br_b * br_b + bz_b * bz_b);
                        double sig_p = params.ecsim_mass_coeff * w_p * inv_d;
                        #pragma unroll
                        for (int a = 0; a < 3; ++a) {
                            int row = ir[a] * stride;
                            double wra = wr[a] * sig_p;
                            #pragma unroll
                            for (int b = 0; b < 3; ++b) {
                                int dst = fold_node(tsc_fold_map, row + jz[b]);
                                atomicAdd(&sigma_e[dst], wra * wz[b]);
                            }
                        }
                    }
                }
            } else {
                alive[p] = 0;
            }
        }

        accum_step_stats(acc_st, st);

        bool do_dep = survived && use_smem;
        unsigned int active_mask = __ballot_sync(0xFFFFFFFFu, do_dep);
        if (do_dep) {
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
                            int dst = fold_node(tsc_fold_map, row + jz[b]);
                            atomic_add_i64(&s_acc[dst], val);
                        }
                    }
                }
            }
        }
    }

    if (use_smem) {
        __syncthreads();
        for (int idx = static_cast<int>(threadIdx.x); idx < node_count; idx += static_cast<int>(blockDim.x)) {
            int64_t v = s_acc[idx];
            if (v != 0) {
                atomic_add_i64(&next_charge_acc[idx], v);
            }
        }
    }

    flush_warp_stats(acc_st, stats);
}

template <typename ElectronSoaT>
__device__ __forceinline__ void super_commit_births_impl(
    const int32_t* __restrict__ birth_count,
    int32_t birth_capacity,
    int32_t* __restrict__ slots,
    int32_t e_capacity,
    int32_t i_capacity,
    const double* __restrict__ birth_r,
    const double* __restrict__ birth_z,
    const double* __restrict__ birth_e_vr,
    const double* __restrict__ birth_e_vt,
    const double* __restrict__ birth_e_vz,
    const double* __restrict__ birth_i_vr,
    const double* __restrict__ birth_i_vt,
    const double* __restrict__ birth_i_vz,
    const double* __restrict__ birth_weight,
    const int32_t* __restrict__ birth_e_offset,
    const int32_t* __restrict__ birth_charge_state,
    const double* __restrict__ birth_e2_vr,
    const double* __restrict__ birth_e2_vt,
    const double* __restrict__ birth_e2_vz,
    const double* __restrict__ birth_e3_vr,
    const double* __restrict__ birth_e3_vt,
    const double* __restrict__ birth_e3_vz,
    ElectronSoaT* __restrict__ e_r,
    ElectronSoaT* __restrict__ e_z,
    ElectronSoaT* __restrict__ e_vr,
    ElectronSoaT* __restrict__ e_vt,
    ElectronSoaT* __restrict__ e_vz,
    int32_t* __restrict__ e_alive,
    double* __restrict__ e_weight,
    int32_t* __restrict__ e_charge,
    double* __restrict__ i_r,
    double* __restrict__ i_z,
    double* __restrict__ i_vr,
    double* __restrict__ i_vt,
    double* __restrict__ i_vz,
    int32_t* __restrict__ i_alive,
    double* __restrict__ i_weight,
    int32_t* __restrict__ i_charge,
    int32_t* __restrict__ species_overflow
) {
    int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int raw_births = birth_count[0];
    int n_queued = raw_births < birth_capacity ? raw_births : birth_capacity;
    if (k >= n_queued) {
        return;
    }
    int q = (birth_charge_state != nullptr && birth_charge_state[k] >= 1) ? birth_charge_state[k] : 1;
    int e_off = (birth_e_offset != nullptr) ? birth_e_offset[k] : k;
    int de0 = slots[0] + e_off;
    int di = slots[1] + k;
    if (de0 + q > e_capacity || di >= i_capacity) {
        if (species_overflow != nullptr) {
            atomicAdd(species_overflow, 1);
        }
        return;
    }
    double rp = birth_r[k];
    double zp = birth_z[k];
    double wp_v = (birth_weight != nullptr) ? birth_weight[k] : 1.0;

    // Secondary electron #1
    e_r[de0] = static_cast<ElectronSoaT>(rp);
    e_z[de0] = static_cast<ElectronSoaT>(zp);
    e_vr[de0] = static_cast<ElectronSoaT>(birth_e_vr[k]);
    e_vt[de0] = static_cast<ElectronSoaT>(birth_e_vt[k]);
    e_vz[de0] = static_cast<ElectronSoaT>(birth_e_vz[k]);
    e_alive[de0] = 1;
    if (e_weight != nullptr) e_weight[de0] = wp_v;
    if (e_charge != nullptr) e_charge[de0] = 1;

    // Secondary electron #2 (direct double/triple ionization: Xe2+, Xe3+)
    if (q >= 2 && birth_e2_vr != nullptr) {
        e_r[de0 + 1] = static_cast<ElectronSoaT>(rp);
        e_z[de0 + 1] = static_cast<ElectronSoaT>(zp);
        e_vr[de0 + 1] = static_cast<ElectronSoaT>(birth_e2_vr[k]);
        e_vt[de0 + 1] = static_cast<ElectronSoaT>(birth_e2_vt[k]);
        e_vz[de0 + 1] = static_cast<ElectronSoaT>(birth_e2_vz[k]);
        e_alive[de0 + 1] = 1;
        if (e_weight != nullptr) e_weight[de0 + 1] = wp_v;
        if (e_charge != nullptr) e_charge[de0 + 1] = 1;
    }

    // Secondary electron #3 (direct triple ionization: Xe3+)
    if (q >= 3 && birth_e3_vr != nullptr) {
        e_r[de0 + 2] = static_cast<ElectronSoaT>(rp);
        e_z[de0 + 2] = static_cast<ElectronSoaT>(zp);
        e_vr[de0 + 2] = static_cast<ElectronSoaT>(birth_e3_vr[k]);
        e_vt[de0 + 2] = static_cast<ElectronSoaT>(birth_e3_vt[k]);
        e_vz[de0 + 2] = static_cast<ElectronSoaT>(birth_e3_vz[k]);
        e_alive[de0 + 2] = 1;
        if (e_weight != nullptr) e_weight[de0 + 2] = wp_v;
        if (e_charge != nullptr) e_charge[de0 + 2] = 1;
    }

    // Born xenon ion (charge_state = 1, 2, or 3)
    i_r[di] = rp;
    i_z[di] = zp;
    i_vr[di] = birth_i_vr[k];
    i_vt[di] = birth_i_vt[k];
    i_vz[di] = birth_i_vz[k];
    i_alive[di] = 1;
    if (i_weight != nullptr) i_weight[di] = wp_v;
    if (i_charge != nullptr) i_charge[di] = q;
}

extern "C" {

// ---------------------------------------------------------------------------
// Kernel 1 (CIC): Primary FP64-SoA Fused Particle Super-Kernel (warp-aggregated)
// ---------------------------------------------------------------------------
__global__ void super_electron_step_kernel(
    SuperParticleParams params,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ vr,
    double* __restrict__ vt,
    double* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats,
    const int32_t* __restrict__ tsc_fold_map
) {
    super_electron_step_cic_impl<double>(
        params, r, z, vr, vt, vz, alive,
        e_r, e_z, b_r, b_z, phi, tsc_fold_map,
        next_charge_acc, rho_e, sigma_e, wall_acc,
        wall_hit_flags, wall_queue_count, wall_queue_overflow, wall_queue_pid,
        wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
        birth_count, birth_overflow, birth_r, birth_z,
        birth_e_vr, birth_e_vt, birth_e_vz,
        birth_i_vr, birth_i_vt, birth_i_vz, birth_weight, stats
    );
}

// ---------------------------------------------------------------------------
// Kernel 1B (TSC): Primary FP64-SoA Fused Particle Super-Kernel (3x3 TSC warp-agg)
// ---------------------------------------------------------------------------
__global__ void super_electron_step_tsc_kernel(
    SuperParticleParams params,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ vr,
    double* __restrict__ vt,
    double* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats,
    const int32_t* __restrict__ tsc_fold_map
) {
    super_electron_step_tsc_impl<double>(
        params, r, z, vr, vt, vz, alive,
        e_r, e_z, b_r, b_z, phi, tsc_fold_map,
        next_charge_acc, rho_e, sigma_e, wall_acc,
        wall_hit_flags, wall_queue_count, wall_queue_overflow, wall_queue_pid,
        wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
        birth_count, birth_overflow, birth_r, birth_z,
        birth_e_vr, birth_e_vt, birth_e_vz,
        birth_i_vr, birth_i_vt, birth_i_vz, birth_weight, stats
    );
}

// ---------------------------------------------------------------------------
// Kernel 2 (CIC): Shared-Memory-Tiled Persistent Grid-Stride Super-Kernel
// ---------------------------------------------------------------------------
__global__ void super_electron_step_smem_kernel(
    SuperParticleParams params,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ vr,
    double* __restrict__ vt,
    double* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats,
    const int32_t* __restrict__ tsc_fold_map
) {
    super_electron_step_cic_smem_impl<double>(
        params, r, z, vr, vt, vz, alive,
        e_r, e_z, b_r, b_z, phi, tsc_fold_map,
        next_charge_acc, rho_e, sigma_e, wall_acc,
        wall_hit_flags, wall_queue_count, wall_queue_overflow, wall_queue_pid,
        wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
        birth_count, birth_overflow, birth_r, birth_z,
        birth_e_vr, birth_e_vt, birth_e_vz,
        birth_i_vr, birth_i_vt, birth_i_vz, birth_weight, stats
    );
}

// ---------------------------------------------------------------------------
// Kernel 2B (TSC): Shared-Memory-Tiled Persistent Grid-Stride 3x3 TSC Super-Kernel
// ---------------------------------------------------------------------------
__global__ void super_electron_step_tsc_smem_kernel(
    SuperParticleParams params,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ vr,
    double* __restrict__ vt,
    double* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats,
    const int32_t* __restrict__ tsc_fold_map
) {
    super_electron_step_tsc_smem_impl<double>(
        params, r, z, vr, vt, vz, alive,
        e_r, e_z, b_r, b_z, phi, tsc_fold_map,
        next_charge_acc, rho_e, sigma_e, wall_acc,
        wall_hit_flags, wall_queue_count, wall_queue_overflow, wall_queue_pid,
        wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
        birth_count, birth_overflow, birth_r, birth_z,
        birth_e_vr, birth_e_vt, birth_e_vz,
        birth_i_vr, birth_i_vt, birth_i_vz, birth_weight, stats
    );
}

// ---------------------------------------------------------------------------
// Kernel 3 (CIC): Native FP32-SoA Fused Particle Super-Kernel (halves bandwidth)
// ---------------------------------------------------------------------------
__global__ void super_electron_step_fp32_soa_kernel(
    SuperParticleParams params,
    float* __restrict__ r,
    float* __restrict__ z,
    float* __restrict__ vr,
    float* __restrict__ vt,
    float* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats,
    const int32_t* __restrict__ tsc_fold_map
) {
    super_electron_step_cic_f32_impl(
        params, r, z, vr, vt, vz, alive,
        e_r, e_z, b_r, b_z, phi, tsc_fold_map,
        next_charge_acc, rho_e, sigma_e, wall_acc,
        wall_hit_flags, wall_queue_count, wall_queue_overflow, wall_queue_pid,
        wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
        birth_count, birth_overflow, birth_r, birth_z,
        birth_e_vr, birth_e_vt, birth_e_vz,
        birth_i_vr, birth_i_vt, birth_i_vz, birth_weight, stats
    );
}

// ---------------------------------------------------------------------------
// Kernel 3B (TSC): Native FP32-SoA Fused Particle Super-Kernel (3x3 TSC)
// ---------------------------------------------------------------------------
__global__ void super_electron_step_tsc_fp32_soa_kernel(
    SuperParticleParams params,
    float* __restrict__ r,
    float* __restrict__ z,
    float* __restrict__ vr,
    float* __restrict__ vt,
    float* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats,
    const int32_t* __restrict__ tsc_fold_map
) {
    super_electron_step_tsc_f32_impl(
        params, r, z, vr, vt, vz, alive,
        e_r, e_z, b_r, b_z, phi, tsc_fold_map,
        next_charge_acc, rho_e, sigma_e, wall_acc,
        wall_hit_flags, wall_queue_count, wall_queue_overflow, wall_queue_pid,
        wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
        birth_count, birth_overflow, birth_r, birth_z,
        birth_e_vr, birth_e_vt, birth_e_vz,
        birth_i_vr, birth_i_vt, birth_i_vz, birth_weight, stats
    );
}

// ---------------------------------------------------------------------------
// Kernel 3C (CIC): Native FP32-SoA Shared-Memory-Tiled Persistent Super-Kernel
// ---------------------------------------------------------------------------
__global__ void super_electron_step_smem_fp32_soa_kernel(
    SuperParticleParams params,
    float* __restrict__ r,
    float* __restrict__ z,
    float* __restrict__ vr,
    float* __restrict__ vt,
    float* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats,
    const int32_t* __restrict__ tsc_fold_map
) {
    super_electron_step_cic_smem_f32_impl(
        params, r, z, vr, vt, vz, alive,
        e_r, e_z, b_r, b_z, phi, tsc_fold_map,
        next_charge_acc, rho_e, sigma_e, wall_acc,
        wall_hit_flags, wall_queue_count, wall_queue_overflow, wall_queue_pid,
        wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
        birth_count, birth_overflow, birth_r, birth_z,
        birth_e_vr, birth_e_vt, birth_e_vz,
        birth_i_vr, birth_i_vt, birth_i_vz, birth_weight, stats
    );
}

// ---------------------------------------------------------------------------
// Kernel 3D (TSC): Native FP32-SoA Shared-Memory-Tiled 3x3 TSC Super-Kernel
// ---------------------------------------------------------------------------
__global__ void super_electron_step_tsc_smem_fp32_soa_kernel(
    SuperParticleParams params,
    float* __restrict__ r,
    float* __restrict__ z,
    float* __restrict__ vr,
    float* __restrict__ vt,
    float* __restrict__ vz,
    int32_t* __restrict__ alive,
    const double* __restrict__ e_r,
    const double* __restrict__ e_z,
    const double* __restrict__ b_r,
    const double* __restrict__ b_z,
    const double* __restrict__ phi,
    int64_t* __restrict__ next_charge_acc,
    double* __restrict__ rho_e,
    double* __restrict__ sigma_e,
    int64_t* __restrict__ wall_acc,
    int32_t* __restrict__ wall_hit_flags,
    int32_t* __restrict__ wall_queue_count,
    int32_t* __restrict__ wall_queue_overflow,
    int32_t* __restrict__ wall_queue_pid,
    double* __restrict__ wall_queue_r,
    double* __restrict__ wall_queue_z,
    double* __restrict__ wall_queue_vr,
    double* __restrict__ wall_queue_vt,
    double* __restrict__ wall_queue_vz,
    int32_t* __restrict__ birth_count,
    int32_t* __restrict__ birth_overflow,
    double* __restrict__ birth_r,
    double* __restrict__ birth_z,
    double* __restrict__ birth_e_vr,
    double* __restrict__ birth_e_vt,
    double* __restrict__ birth_e_vz,
    double* __restrict__ birth_i_vr,
    double* __restrict__ birth_i_vt,
    double* __restrict__ birth_i_vz,
    double* __restrict__ birth_weight,
    double* __restrict__ stats,
    const int32_t* __restrict__ tsc_fold_map
) {
    super_electron_step_tsc_smem_f32_impl(
        params, r, z, vr, vt, vz, alive,
        e_r, e_z, b_r, b_z, phi, tsc_fold_map,
        next_charge_acc, rho_e, sigma_e, wall_acc,
        wall_hit_flags, wall_queue_count, wall_queue_overflow, wall_queue_pid,
        wall_queue_r, wall_queue_z, wall_queue_vr, wall_queue_vt, wall_queue_vz,
        birth_count, birth_overflow, birth_r, birth_z,
        birth_e_vr, birth_e_vt, birth_e_vz,
        birth_i_vr, birth_i_vt, birth_i_vz, birth_weight, stats
    );
}

// ---------------------------------------------------------------------------
// Kernel 4: Commit MCC + direct multi-species birth queue into electron & ion SoA pools (fail-closed)
// ---------------------------------------------------------------------------
__global__ void super_commit_births_kernel(
    const int32_t* __restrict__ birth_count,
    int32_t birth_capacity,
    int32_t* __restrict__ slots,
    int32_t e_capacity,
    int32_t i_capacity,
    const double* __restrict__ birth_r,
    const double* __restrict__ birth_z,
    const double* __restrict__ birth_e_vr,
    const double* __restrict__ birth_e_vt,
    const double* __restrict__ birth_e_vz,
    const double* __restrict__ birth_i_vr,
    const double* __restrict__ birth_i_vt,
    const double* __restrict__ birth_i_vz,
    const double* __restrict__ birth_weight,
    const int32_t* __restrict__ birth_e_offset,
    const int32_t* __restrict__ birth_charge_state,
    const double* __restrict__ birth_e2_vr,
    const double* __restrict__ birth_e2_vt,
    const double* __restrict__ birth_e2_vz,
    const double* __restrict__ birth_e3_vr,
    const double* __restrict__ birth_e3_vt,
    const double* __restrict__ birth_e3_vz,
    double* __restrict__ e_r,
    double* __restrict__ e_z,
    double* __restrict__ e_vr,
    double* __restrict__ e_vt,
    double* __restrict__ e_vz,
    int32_t* __restrict__ e_alive,
    double* __restrict__ e_weight,
    int32_t* __restrict__ e_charge,
    double* __restrict__ i_r,
    double* __restrict__ i_z,
    double* __restrict__ i_vr,
    double* __restrict__ i_vt,
    double* __restrict__ i_vz,
    int32_t* __restrict__ i_alive,
    double* __restrict__ i_weight,
    int32_t* __restrict__ i_charge,
    int32_t* __restrict__ species_overflow
) {
    super_commit_births_impl<double>(
        birth_count, birth_capacity, slots, e_capacity, i_capacity,
        birth_r, birth_z, birth_e_vr, birth_e_vt, birth_e_vz,
        birth_i_vr, birth_i_vt, birth_i_vz, birth_weight,
        birth_e_offset, birth_charge_state,
        birth_e2_vr, birth_e2_vt, birth_e2_vz,
        birth_e3_vr, birth_e3_vt, birth_e3_vz,
        e_r, e_z, e_vr, e_vt, e_vz, e_alive, e_weight, e_charge,
        i_r, i_z, i_vr, i_vt, i_vz, i_alive, i_weight, i_charge,
        species_overflow
    );
}

// Kernel 4B: Commit MCC + direct multi-species birth queue into FP32 electron SoA & FP64 ion SoA pools
__global__ void super_commit_births_fp32_e_kernel(
    const int32_t* __restrict__ birth_count,
    int32_t birth_capacity,
    int32_t* __restrict__ slots,
    int32_t e_capacity,
    int32_t i_capacity,
    const double* __restrict__ birth_r,
    const double* __restrict__ birth_z,
    const double* __restrict__ birth_e_vr,
    const double* __restrict__ birth_e_vt,
    const double* __restrict__ birth_e_vz,
    const double* __restrict__ birth_i_vr,
    const double* __restrict__ birth_i_vt,
    const double* __restrict__ birth_i_vz,
    const double* __restrict__ birth_weight,
    const int32_t* __restrict__ birth_e_offset,
    const int32_t* __restrict__ birth_charge_state,
    const double* __restrict__ birth_e2_vr,
    const double* __restrict__ birth_e2_vt,
    const double* __restrict__ birth_e2_vz,
    const double* __restrict__ birth_e3_vr,
    const double* __restrict__ birth_e3_vt,
    const double* __restrict__ birth_e3_vz,
    float* __restrict__ e_r,
    float* __restrict__ e_z,
    float* __restrict__ e_vr,
    float* __restrict__ e_vt,
    float* __restrict__ e_vz,
    int32_t* __restrict__ e_alive,
    double* __restrict__ e_weight,
    int32_t* __restrict__ e_charge,
    double* __restrict__ i_r,
    double* __restrict__ i_z,
    double* __restrict__ i_vr,
    double* __restrict__ i_vt,
    double* __restrict__ i_vz,
    int32_t* __restrict__ i_alive,
    double* __restrict__ i_weight,
    int32_t* __restrict__ i_charge,
    int32_t* __restrict__ species_overflow
) {
    super_commit_births_impl<float>(
        birth_count, birth_capacity, slots, e_capacity, i_capacity,
        birth_r, birth_z, birth_e_vr, birth_e_vt, birth_e_vz,
        birth_i_vr, birth_i_vt, birth_i_vz, birth_weight,
        birth_e_offset, birth_charge_state,
        birth_e2_vr, birth_e2_vt, birth_e2_vz,
        birth_e3_vr, birth_e3_vt, birth_e3_vz,
        e_r, e_z, e_vr, e_vt, e_vz, e_alive, e_weight, e_charge,
        i_r, i_z, i_vr, i_vt, i_vz, i_alive, i_weight, i_charge,
        species_overflow
    );
}

__global__ void super_advance_slots_kernel(
    const int32_t* __restrict__ birth_count,
    const int32_t* __restrict__ birth_e_count,
    int32_t birth_capacity,
    int32_t* __restrict__ slots,
    int32_t e_capacity,
    int32_t i_capacity
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int raw_births = birth_count[0];
        int n_i = raw_births < birth_capacity ? raw_births : birth_capacity;
        int n_e = (birth_e_count != nullptr) ? birth_e_count[0] : n_i;
        int new_e = slots[0] + n_e;
        int new_i = slots[1] + n_i;
        slots[0] = new_e < e_capacity ? new_e : e_capacity;
        slots[1] = new_i < i_capacity ? new_i : i_capacity;
    }
}

}  // extern "C"
