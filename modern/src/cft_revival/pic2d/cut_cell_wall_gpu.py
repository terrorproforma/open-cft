# ruff: noqa: SIM102
"""T3.5: GPU Cut-Cell Analytic Particle Wall Intersection, Oblique Yamamura Sputtering & Sub-Cell SEE.

Provides CUDA-graph-capturable NVIDIA Warp primitives (``@wp.func`` / ``@wp.kernel``)
and a clean ``CutCellWallGPU`` bridge class ready to drop directly into ``WarpBackend``'s
push, sputtering, and secondary-electron-emission (SEE) pipeline.

Physics & Design Contracts
--------------------------
* **Zero staircasing error**: ``intersect_piecewise_cone_wp`` solves exact 2-D oriented
  segment-segment intersection against an arbitrary ``N_seg`` piecewise-linear axisymmetric
  wall polyline in ``O(N_seg)`` registers, returning ``(hit, t_hit, r_hit, z_hit, n_r, n_z,
  seg_idx, mat_id)`` where ``(n_r, n_z)`` is the exact **unit inward normal** pointing into
  the plasma half-space.
* **Exact oblique incidence angle**: ``theta_inc = arccos(|v_hat . n_hat|)`` is evaluated
  against the true tilted cone normal ``(n_r, n_z)`` rather than a staircased radial normal
  ``(-1, 0)``, eliminating large systematic errors in Yamamura sputtering (which peaks near
  ``60-75 deg``) and oblique Vaughan/Furman-Pivi SEE yields.
* **Exact sub-cell Lambertian SEE emission**: secondaries are born at ``(r_hit, z_hit)``
  nudged strictly along ``+n_inward`` into the plasma and launched in the exact local
  orthonormal basis ``(e_n, e_t, e_theta)`` so ``v_see . n_inward > 0`` holds for 100% of
  emitted electrons on arbitrarily tilted converging/diverging cones.
* **Exact tilted frustum surface-area sputtering**: per-segment and per-axial-bin erosion
  accumulation uses ``dA = 2 * pi * r_mid * sqrt(dr^2 + dz^2)``, capturing the exact
  ``1 / cos(alpha_wall)`` surface-area factor omitted by staircased cylindrical grids.
* **CUDA-graph capturable**: all device buffers are pre-allocated and all launch methods
  issue fixed-argument Warp kernels with zero host-device synchronization or allocation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite, pi
from typing import Any

import numpy as np

from .cut_cell import (
    WALL_MAT_AL2O3,
    WALL_MAT_BN,
    WALL_MAT_CONDUCTOR,
    CutCellGeometry,
    PiecewiseWallProfile,
    build_piecewise_wall_profile,
    resolve_wall_material_id,
)
from .models import (
    ELECTRON_MASS_KG,
    EV_J,
    XENON_MASS_KG,
    ChannelGeometry,
    Grid2D,
    PIC2DDeviceError,
    PIC2DValidationError,
)
from .see import SEEConfig
from .sputtering import (
    COS_THETA_MIN,
    MM_PER_M,
    NM_PER_M,
    SECONDS_PER_HOUR,
    SECONDS_PER_KHOUR,
    SP_E_PEAK_EV,
    SP_E_REF_EV,
    SP_F_ANGLE,
    SP_INCLUDE_FRONT_FACE,
    SP_P_E,
    SP_Q_E,
    SP_SIGMA_ANGLE,
    SP_SIZE,
    SP_THRESHOLD_EV,
    SP_YIELD_MULTIPLIER,
    SP_YIELD_SCALE,
    SputterConfig,
    resolve_sputter_material,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

# Indices inside the vec8d returned by intersect_piecewise_cone_wp
HIT_FLAG: int = 0
HIT_T: int = 1
HIT_R: int = 2
HIT_Z: int = 3
HIT_NR: int = 4
HIT_NZ: int = 5
HIT_SEG_IDX: int = 6
HIT_MAT_ID: int = 7

# SEE emission component codes returned by sample_see_lambertian_wp
SEE_COMP_NONE: int = -1
SEE_COMP_TRUE: int = 0
SEE_COMP_ELASTIC: int = 1
SEE_COMP_INELASTIC: int = 2

_TWO_THIRDS: float = 2.0 / 3.0
_TWO_PI: float = 2.0 * pi
_DEFAULT_SUBCELL_NUDGE_M: float = 1.0e-11
_DEFAULT_MAX_MAT_ID: int = 2  # 0=conductor, 1=Al2O3, 2=BN


def build_sputter_material_table(
    *,
    default_config: SputterConfig | None = None,
    material_configs: Mapping[int | str, SputterConfig] | None = None,
    max_mat_id: int = _DEFAULT_MAX_MAT_ID,
) -> np.ndarray:
    """Pack per-material Yamamura sputtering constants into a flat ``((max_mat_id + 1) * SP_SIZE,)`` float64 table.

    Row ``WALL_MAT_CONDUCTOR (0)`` defaults to zero yield (non-ceramic conductor).
    Rows ``WALL_MAT_AL2O3 (1)`` and ``WALL_MAT_BN (2)`` are populated with calibrated
    ``Al2O3`` and ``BN`` constants from ``sputtering.py``.
    """

    max_id = max(int(max_mat_id), _DEFAULT_MAX_MAT_ID)
    if material_configs is not None:
        for key in material_configs:
            max_id = max(max_id, resolve_wall_material_id(key))

    table = np.zeros((max_id + 1, SP_SIZE), dtype=np.float64)

    def _fill_row(row_idx: int, cfg: SputterConfig) -> None:
        mat = cfg.resolved_material()
        table[row_idx, SP_THRESHOLD_EV] = mat.threshold_ev
        table[row_idx, SP_YIELD_SCALE] = mat.yield_scale_m3_per_ion
        table[row_idx, SP_E_REF_EV] = mat.e_ref_ev
        table[row_idx, SP_P_E] = mat.p_e
        table[row_idx, SP_E_PEAK_EV] = mat.e_peak_ev
        table[row_idx, SP_Q_E] = mat.q_e
        table[row_idx, SP_F_ANGLE] = mat.f_angle
        table[row_idx, SP_SIGMA_ANGLE] = mat.sigma_angle
        table[row_idx, SP_YIELD_MULTIPLIER] = cfg.yield_multiplier if cfg.enabled else 0.0
        table[row_idx, SP_INCLUDE_FRONT_FACE] = 1.0 if cfg.include_front_face else 0.0

    # Built-in defaults for Al2O3 and BN using default_config's multiplier / enabled flag.
    mult_default = 1.0 if default_config is None else default_config.yield_multiplier
    enabled_default = True if default_config is None else default_config.enabled
    inc_ff_default = False if default_config is None else default_config.include_front_face
    _fill_row(
        WALL_MAT_AL2O3,
        SputterConfig(
            enabled=enabled_default,
            material="Al2O3",
            yield_multiplier=mult_default,
            include_front_face=inc_ff_default,
        ),
    )
    _fill_row(
        WALL_MAT_BN,
        SputterConfig(
            enabled=enabled_default,
            material="BN",
            yield_multiplier=mult_default,
            include_front_face=inc_ff_default,
        ),
    )

    if default_config is not None:
        mat_name = resolve_sputter_material(default_config.material).name
        _fill_row(resolve_wall_material_id(mat_name), default_config)

    if material_configs is not None:
        for key, cfg in material_configs.items():
            _fill_row(resolve_wall_material_id(key), cfg)

    return table.ravel()


@dataclass(frozen=True, slots=True)
class CutCellWallBatchResult:
    """Host-side batch outputs from ``CutCellWallGPU.process_batch``."""

    hit: np.ndarray
    t_hit: np.ndarray
    r_hit: np.ndarray
    z_hit: np.ndarray
    n_r: np.ndarray
    n_z: np.ndarray
    seg_idx: np.ndarray
    mat_id: np.ndarray
    theta_inc_rad: np.ndarray
    cos_inc: np.ndarray
    sputter_yield_m3: np.ndarray
    see_count: np.ndarray
    see_yield: np.ndarray
    see_r: np.ndarray
    see_z: np.ndarray
    see_vr: np.ndarray
    see_vt: np.ndarray
    see_vz: np.ndarray
    see_component: np.ndarray


if wp is not None:
    from .sputtering import sputter_volume_m3_wp
    from .warp_backend import F64, PARTICLE_BLOCK, kinetic_energy, padded_dim
    from .warp_see import (
        P_ELASTIC,
        P_INELASTIC,
        P_MAX_EMITTED,
        P_THERMAL,
        see_params_array,
        see_yields,
    )

    vec2d = wp.types.vector(length=2, dtype=wp.float64)
    vec3d = wp.types.vector(length=3, dtype=wp.float64)
    vec6d = wp.types.vector(length=6, dtype=wp.float64)
    vec8d = wp.types.vector(length=8, dtype=wp.float64)

    @wp.func
    def intersect_piecewise_cone_wp(
        r0: F64,
        z0: F64,
        r1: F64,
        z1: F64,
        seg_r0: wp.array(dtype=F64),
        seg_z0: wp.array(dtype=F64),
        seg_r1: wp.array(dtype=F64),
        seg_z1: wp.array(dtype=F64),
        seg_mat_id: wp.array(dtype=wp.int32),
        n_seg: int,
    ) -> vec8d:
        """Exact analytic ray intersection against an ``n_seg`` piecewise-linear axisymmetric wall.

        Solves ``(r0, z0) + t * (dr_p, dz_p) = (r_a, z_a) + s * (dr_w, dz_w)`` in ``O(n_seg)``
        registers with zero staircasing error.  Only outward crossings from the plasma side into
        the wall (``dP . n_inward < 0``) are accepted; the earliest crossing ``t_hit in [0, 1]``
        wins.

        Returns ``vec8d(hit, t_hit, r_hit, z_hit, n_r, n_z, seg_idx, mat_id)`` where
        ``(n_r, n_z)`` is the exact **unit inward normal** pointing into the plasma half-space.
        On miss, returns ``vec8d(0, 1, r1, z1, 0, 0, -1, -1)``.
        """

        dr_p = r1 - r0
        dz_p = z1 - z0
        best_t = F64(2.0)
        best_nr = F64(0.0)
        best_nz = F64(0.0)
        best_seg = wp.int32(-1)
        best_mat = wp.int32(-1)

        t_tol = F64(1.0e-13)
        s_tol = F64(1.0e-12)

        for k in range(n_seg):
            ra = seg_r0[k]
            za = seg_z0[k]
            dr_w = seg_r1[k] - ra
            dz_w = seg_z1[k] - za
            seg_len = wp.sqrt(dr_w * dr_w + dz_w * dz_w)
            if seg_len > F64(0.0):
                # denom = -seg_len * (dP . n_inward); positive strictly when moving into the wall.
                denom = dr_p * dz_w - dz_p * dr_w
                if denom > F64(0.0):
                    qr = ra - r0
                    qz = za - z0
                    t_num = qr * dz_w - qz * dr_w
                    s_num = qr * dz_p - qz * dr_p
                    t_raw = t_num / denom
                    s_raw = s_num / denom
                    if t_raw >= -t_tol:
                        if t_raw <= F64(1.0) + t_tol:
                            if s_raw >= -s_tol:
                                if s_raw <= F64(1.0) + s_tol:
                                    t_c = wp.clamp(t_raw, F64(0.0), F64(1.0))
                                    if t_c < best_t:
                                        inv_len = F64(1.0) / seg_len
                                        best_t = t_c
                                        best_nr = -dz_w * inv_len
                                        best_nz = dr_w * inv_len
                                        best_seg = k
                                        best_mat = seg_mat_id[k]

        if best_seg >= 0:
            r_hit = r0 + best_t * dr_p
            z_hit = z0 + best_t * dz_p
            return vec8d(
                F64(1.0),
                best_t,
                r_hit,
                z_hit,
                best_nr,
                best_nz,
                F64(best_seg),
                F64(best_mat),
            )
        return vec8d(
            F64(0.0),
            F64(1.0),
            r1,
            z1,
            F64(0.0),
            F64(0.0),
            F64(-1.0),
            F64(-1.0),
        )

    @wp.func
    def exact_incidence_cos_wp(vr: F64, vt: F64, vz: F64, n_r: F64, n_z: F64) -> F64:
        """Exact ``cos(theta_inc) = |v_hat . n_hat|`` relative to the tilted wall normal ``(n_r, n_z)``."""

        speed = wp.sqrt(vr * vr + vt * vt + vz * vz)
        n_mag = wp.sqrt(n_r * n_r + n_z * n_z)
        denom = speed * n_mag
        if denom <= F64(0.0):
            return F64(1.0)
        return wp.clamp(wp.abs(vr * n_r + vz * n_z) / denom, F64(0.0), F64(1.0))

    @wp.func
    def exact_incidence_angle_wp(vr: F64, vt: F64, vz: F64, n_r: F64, n_z: F64) -> F64:
        """Exact incidence angle ``theta_inc = arccos(|v_hat . n_hat|)`` in ``[0, pi / 2]``."""

        return wp.acos(exact_incidence_cos_wp(vr, vt, vz, n_r, n_z))

    @wp.func
    def sputter_volume_from_table_wp(
        energy_ev: F64,
        cos_theta: F64,
        mat_id: int,
        sputter_table: wp.array(dtype=F64),
        n_materials: int,
    ) -> F64:
        """Multi-material Yamamura volumetric sputter yield ``m^3 / ion`` indexed by ``mat_id``."""

        if mat_id < 0 or mat_id >= n_materials:
            return F64(0.0)
        base = mat_id * SP_SIZE
        mult = sputter_table[base + SP_YIELD_MULTIPLIER]
        if mult <= F64(0.0):
            return F64(0.0)
        e_th = sputter_table[base + SP_THRESHOLD_EV]
        if energy_ev <= e_th:
            return F64(0.0)
        c = wp.min(cos_theta, F64(1.0))
        if c <= F64(COS_THETA_MIN):
            return F64(0.0)
        u = e_th / energy_ev
        one_minus_u = F64(1.0) - u
        y0 = (
            sputter_table[base + SP_YIELD_SCALE]
            * (F64(1.0) - wp.pow(u, F64(_TWO_THIRDS)))
            * one_minus_u
            * one_minus_u
            * wp.pow(energy_ev / sputter_table[base + SP_E_REF_EV], sputter_table[base + SP_P_E])
            / (
                F64(1.0)
                + wp.pow(energy_ev / sputter_table[base + SP_E_PEAK_EV], sputter_table[base + SP_Q_E])
            )
        )
        inv_c = F64(1.0) / c
        f_ang = wp.pow(c, -sputter_table[base + SP_F_ANGLE]) * wp.exp(
            -sputter_table[base + SP_SIGMA_ANGLE] * (inv_c - F64(1.0))
        )
        return mult * y0 * f_ang

    @wp.func
    def yamamura_sputter_yield_single_wp(
        vr: F64,
        vt: F64,
        vz: F64,
        n_r: F64,
        n_z: F64,
        mass_kg: F64,
        params: wp.array(dtype=F64),
    ) -> F64:
        """Single-material oblique Yamamura yield delegating to ``sputtering.sputter_volume_m3_wp``."""

        cos_theta = exact_incidence_cos_wp(vr, vt, vz, n_r, n_z)
        energy_ev = kinetic_energy(vr, vt, vz, mass_kg) / F64(EV_J)
        return sputter_volume_m3_wp(energy_ev, cos_theta, params)

    @wp.func
    def orient_local_to_cyl_wp(
        v_n: F64,
        v_t1: F64,
        v_t2: F64,
        n_r: F64,
        n_z: F64,
    ) -> vec3d:
        """Map local wall-frame velocity ``(v_n, v_t1, v_t2)`` to cylindrical ``(v_r, v_theta, v_z)``.

        Uses the exact orthonormal basis ``e_n = (n_r, 0, n_z)`` (inward normal into plasma),
        ``e_t1 = (n_z, 0, -n_r)`` (in-plane wall tangent), and ``e_t2 = (0, 1, 0)`` (azimuthal).
        Guarantees ``v . e_n == v_n`` and ``|v|^2 == v_n^2 + v_t1^2 + v_t2^2`` identically.
        """

        v_r = v_n * n_r + v_t1 * n_z
        v_theta = v_t2
        v_z = v_n * n_z - v_t1 * n_r
        return vec3d(v_r, v_theta, v_z)

    @wp.func
    def specular_reflect_inward_wp(vr: F64, vz: F64, n_r: F64, n_z: F64) -> vec2d:
        """Specular reflection ``v' = v - 2 (v . n) n`` across tilted wall normal ``(n_r, n_z)``."""

        norm = wp.sqrt(n_r * n_r + n_z * n_z)
        if norm <= F64(0.0):
            return vec2d(vr, vz)
        un_r = n_r / norm
        un_z = n_z / norm
        v_dot_n = vr * un_r + vz * un_z
        return vec2d(vr - F64(2.0) * v_dot_n * un_r, vz - F64(2.0) * v_dot_n * un_z)

    @wp.func
    def sample_see_lambertian_wp(
        r_hit: F64,
        z_hit: F64,
        n_r: F64,
        n_z: F64,
        impact_speed: F64,
        p_elastic: F64,
        p_inelastic: F64,
        v_thermal: F64,
        nudge_m: F64,
        u_c: F64,
        u1: F64,
        u2: F64,
        u3: F64,
        u4: F64,
        u5: F64,
    ) -> vec6d:
        """Sub-cell Lambertian SEE emission launched from ``(r_hit, z_hit)`` along inward normal ``(n_r, n_z)``.

        Returns ``vec6d(r_birth, z_birth, vr_see, vt_see, vz_see, component_code)`` with
        ``r_birth, z_birth`` nudged strictly into the plasma along ``+n_inward`` and
        ``v_see . n_inward > 0`` guaranteed for 100% of draws across elastic, inelastic,
        and flux-weighted half-Maxwellian true secondary components.
        """

        r_birth = wp.max(r_hit + nudge_m * n_r, F64(0.0))
        z_birth = z_hit + nudge_m * n_z

        v_n = F64(0.0)
        v_t1 = F64(0.0)
        v_t2 = F64(0.0)
        comp = F64(SEE_COMP_TRUE)

        if u_c < p_elastic + p_inelastic and impact_speed > F64(0.0):
            speed_k = impact_speed
            comp = F64(SEE_COMP_ELASTIC)
            if u_c >= p_elastic:
                u3_in = wp.clamp(u3, F64(1.0e-30), F64(1.0))
                speed_k = wp.sqrt(u3_in) * impact_speed
                comp = F64(SEE_COMP_INELASTIC)
            u1_c = wp.clamp(u1, F64(1.0e-24), F64(1.0))
            cos_t = wp.sqrt(u1_c)
            sin_t = wp.sqrt(wp.max(F64(1.0) - u1_c, F64(0.0)))
            phi = F64(_TWO_PI) * u2
            v_n = speed_k * cos_t
            v_t1 = speed_k * sin_t * wp.cos(phi)
            v_t2 = speed_k * sin_t * wp.sin(phi)
        else:
            # Flux-weighted half-Maxwellian: Rayleigh normal speed (strictly > 0) + Gaussian tangents
            # produces an exact Lambertian cosine polar distribution into the plasma half-space.
            u3_s = wp.clamp(u3, F64(1.0e-30), F64(1.0) - F64(1.0e-15))
            u4_s = wp.clamp(u4, F64(1.0e-30), F64(1.0))
            v_n = v_thermal * wp.sqrt(F64(-2.0) * wp.log(u3_s))
            rad = wp.sqrt(F64(-2.0) * wp.log(u4_s))
            phi = F64(_TWO_PI) * u5
            v_t1 = v_thermal * rad * wp.cos(phi)
            v_t2 = v_thermal * rad * wp.sin(phi)

        v_cyl = orient_local_to_cyl_wp(v_n, v_t1, v_t2, n_r, n_z)
        return vec6d(r_birth, z_birth, v_cyl[0], v_cyl[1], v_cyl[2], comp)

    @wp.func
    def see_yield_oblique_wp(
        vr: F64,
        vt: F64,
        vz: F64,
        n_r: F64,
        n_z: F64,
        mass_kg: F64,
        see_params: wp.array(dtype=F64),
    ) -> vec3d:
        """Exact oblique Vaughan (+ optional Sydorenko bump) SEE yields ``(total, elastic, inelastic)``."""

        theta_inc = exact_incidence_angle_wp(vr, vt, vz, n_r, n_z)
        energy_ev = kinetic_energy(vr, vt, vz, mass_kg) / F64(EV_J)
        return see_yields(energy_ev, theta_inc, see_params)

    @wp.kernel
    def cut_cell_wall_intersect_sputter_kernel(
        r0: wp.array(dtype=F64),
        z0: wp.array(dtype=F64),
        r1: wp.array(dtype=F64),
        z1: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        weight_mult: wp.array(dtype=F64),
        weighted: int,
        n_particles: int,
        seg_r0: wp.array(dtype=F64),
        seg_z0: wp.array(dtype=F64),
        seg_r1: wp.array(dtype=F64),
        seg_z1: wp.array(dtype=F64),
        seg_mat_id: wp.array(dtype=wp.int32),
        seg_area_m2: wp.array(dtype=F64),
        n_seg: int,
        bin_area_m2: wp.array(dtype=F64),
        n_bins: int,
        z_min_m: F64,
        dz_bin_m: F64,
        sputter_table: wp.array(dtype=F64),
        n_materials: int,
        mass_kg: F64,
        base_weight: F64,
        accumulate_sputter: int,
        out_hit: wp.array(dtype=wp.int32),
        out_t_hit: wp.array(dtype=F64),
        out_r_hit: wp.array(dtype=F64),
        out_z_hit: wp.array(dtype=F64),
        out_nr: wp.array(dtype=F64),
        out_nz: wp.array(dtype=F64),
        out_seg_idx: wp.array(dtype=wp.int32),
        out_mat_id: wp.array(dtype=wp.int32),
        out_theta_inc: wp.array(dtype=F64),
        out_cos_inc: wp.array(dtype=F64),
        out_sputter_yield_m3: wp.array(dtype=F64),
        seg_eroded_vol_m3: wp.array(dtype=F64),
        seg_eroded_depth_m: wp.array(dtype=F64),
        seg_impacts: wp.array(dtype=F64),
        bin_eroded_vol_m3: wp.array(dtype=F64),
        bin_eroded_depth_m: wp.array(dtype=F64),
        bin_impacts: wp.array(dtype=F64),
    ):
        """Batch analytic ray-cone intersection + exact oblique Yamamura sputtering accumulation."""

        p = wp.tid()
        if p >= n_particles:
            return

        res = intersect_piecewise_cone_wp(
            r0[p], z0[p], r1[p], z1[p], seg_r0, seg_z0, seg_r1, seg_z1, seg_mat_id, n_seg
        )
        hit = int(res[HIT_FLAG])
        t_h = res[HIT_T]
        r_h = res[HIT_R]
        z_h = res[HIT_Z]
        nr_h = res[HIT_NR]
        nz_h = res[HIT_NZ]
        seg_i = int(res[HIT_SEG_IDX])
        mat_i = int(res[HIT_MAT_ID])

        out_hit[p] = hit
        out_t_hit[p] = t_h
        out_r_hit[p] = r_h
        out_z_hit[p] = z_h
        out_nr[p] = nr_h
        out_nz[p] = nz_h
        out_seg_idx[p] = seg_i
        out_mat_id[p] = mat_i

        if hit == 0:
            out_theta_inc[p] = F64(0.0)
            out_cos_inc[p] = F64(1.0)
            out_sputter_yield_m3[p] = F64(0.0)
            return

        vr_p = vr[p]
        vt_p = vt[p]
        vz_p = vz[p]
        cos_inc = exact_incidence_cos_wp(vr_p, vt_p, vz_p, nr_h, nz_h)
        theta_inc = wp.acos(cos_inc)
        out_cos_inc[p] = cos_inc
        out_theta_inc[p] = theta_inc

        energy_ev = kinetic_energy(vr_p, vt_p, vz_p, mass_kg) / F64(EV_J)
        vol_per_ion = sputter_volume_from_table_wp(
            energy_ev, cos_inc, mat_i, sputter_table, n_materials
        )
        out_sputter_yield_m3[p] = vol_per_ion

        if accumulate_sputter != 0:
            w_mult = weight_mult[p] if weighted != 0 else F64(1.0)
            vol_macro = base_weight * w_mult * vol_per_ion
            if seg_i >= 0 and seg_i < n_seg:
                wp.atomic_add(seg_impacts, seg_i, w_mult)
                if vol_macro > F64(0.0):
                    wp.atomic_add(seg_eroded_vol_m3, seg_i, vol_macro)
                    a_seg = seg_area_m2[seg_i]
                    if a_seg > F64(0.0):
                        wp.atomic_add(seg_eroded_depth_m, seg_i, vol_macro / a_seg)
            if n_bins > 0 and dz_bin_m > F64(0.0):
                col = wp.clamp(int(wp.floor((z_h - z_min_m) / dz_bin_m)), 0, n_bins - 1)
                wp.atomic_add(bin_impacts, col, w_mult)
                if vol_macro > F64(0.0):
                    wp.atomic_add(bin_eroded_vol_m3, col, vol_macro)
                    a_bin = bin_area_m2[col]
                    if a_bin > F64(0.0):
                        wp.atomic_add(bin_eroded_depth_m, col, vol_macro / a_bin)

    @wp.kernel
    def cut_cell_see_emit_kernel(
        hit_arr: wp.array(dtype=wp.int32),
        r_hit_arr: wp.array(dtype=F64),
        z_hit_arr: wp.array(dtype=F64),
        nr_arr: wp.array(dtype=F64),
        nz_arr: wp.array(dtype=F64),
        mat_id_arr: wp.array(dtype=wp.int32),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        n_particles: int,
        primary_mass_kg: F64,
        see_params: wp.array(dtype=F64),
        seed_buf: wp.array(dtype=wp.int32),
        nudge_m: F64,
        force_emit: int,
        emit_on_conductor: int,
        out_see_count: wp.array(dtype=wp.int32),
        out_see_yield: wp.array(dtype=F64),
        out_see_r: wp.array(dtype=F64),
        out_see_z: wp.array(dtype=F64),
        out_see_vr: wp.array(dtype=F64),
        out_see_vt: wp.array(dtype=F64),
        out_see_vz: wp.array(dtype=F64),
        out_see_component: wp.array(dtype=wp.int32),
    ):
        """Batch sub-cell SEE emission from ``(r_hit, z_hit)`` along the true inward cone normal."""

        p = wp.tid()
        if p >= n_particles:
            return

        if hit_arr[p] == 0:
            out_see_count[p] = 0
            out_see_yield[p] = F64(0.0)
            out_see_r[p] = F64(0.0)
            out_see_z[p] = F64(0.0)
            out_see_vr[p] = F64(0.0)
            out_see_vt[p] = F64(0.0)
            out_see_vz[p] = F64(0.0)
            out_see_component[p] = SEE_COMP_NONE
            return

        if emit_on_conductor == 0 and mat_id_arr[p] == WALL_MAT_CONDUCTOR:
            out_see_count[p] = 0
            out_see_yield[p] = F64(0.0)
            out_see_r[p] = F64(0.0)
            out_see_z[p] = F64(0.0)
            out_see_vr[p] = F64(0.0)
            out_see_vt[p] = F64(0.0)
            out_see_vz[p] = F64(0.0)
            out_see_component[p] = SEE_COMP_NONE
            return

        vr_p = vr[p]
        vt_p = vt[p]
        vz_p = vz[p]
        nr_h = nr_arr[p]
        nz_h = nz_arr[p]

        speed = wp.sqrt(vr_p * vr_p + vt_p * vt_p + vz_p * vz_p)
        yields = see_yield_oblique_wp(vr_p, vt_p, vz_p, nr_h, nz_h, primary_mass_kg, see_params)
        delta = yields[0]
        p_elastic = F64(0.0)
        p_inelastic = F64(0.0)
        if delta > F64(0.0):
            p_elastic = yields[1] / delta
            p_inelastic = yields[2] / delta
        else:
            p_elastic = see_params[P_ELASTIC]
            p_inelastic = see_params[P_INELASTIC]

        rng = wp.rand_init(seed_buf[0], p)
        u0 = F64(wp.randf(rng))
        n_emit = 0
        if force_emit != 0:
            n_emit = 1
        else:
            base = wp.floor(delta)
            n_emit = int(base)
            if u0 < delta - base:
                n_emit = n_emit + 1
            n_emit = wp.min(n_emit, int(see_params[P_MAX_EMITTED]))

        out_see_count[p] = n_emit
        out_see_yield[p] = delta

        if n_emit <= 0:
            out_see_r[p] = F64(0.0)
            out_see_z[p] = F64(0.0)
            out_see_vr[p] = F64(0.0)
            out_see_vt[p] = F64(0.0)
            out_see_vz[p] = F64(0.0)
            out_see_component[p] = SEE_COMP_NONE
            return

        u_c = F64(wp.randf(rng))
        u1 = F64(wp.randf(rng))
        u2 = F64(wp.randf(rng))
        u3 = F64(wp.randf(rng))
        u4 = F64(wp.randf(rng))
        u5 = F64(wp.randf(rng))

        birth = sample_see_lambertian_wp(
            r_hit_arr[p],
            z_hit_arr[p],
            nr_h,
            nz_h,
            speed,
            p_elastic,
            p_inelastic,
            see_params[P_THERMAL],
            nudge_m,
            u_c,
            u1,
            u2,
            u3,
            u4,
            u5,
        )
        out_see_r[p] = birth[0]
        out_see_z[p] = birth[1]
        out_see_vr[p] = birth[2]
        out_see_vt[p] = birth[3]
        out_see_vz[p] = birth[4]
        out_see_component[p] = int(birth[5])


class CutCellWallGPU:
    """CUDA-graph-capturable Warp GPU/CPU bridge for analytic cut-cell wall impacts, sputtering & SEE.

    Processes particle segments ``(r0, z0) -> (r1, z1)`` and velocities ``(vr, vt, vz)``
    against a ``PiecewiseWallProfile`` on either ``"cuda:0"`` or ``"cpu"`` with exact
    analytic ray-cone intersection, exact tilted incidence angles, exact tilted frustum
    surface-area sputtering accumulation, and exact sub-cell Lambertian SEE birth states.
    """

    def __init__(
        self,
        geometry: ChannelGeometry | Grid2D | CutCellGeometry | PiecewiseWallProfile,
        *,
        device: Any = "cpu",
        wall_material: str | int = "Al2O3",
        cone_material: str | int | None = None,
        sputter_config: SputterConfig | None = None,
        sputter_materials: Mapping[int | str, SputterConfig] | None = None,
        see_config: SEEConfig | None = None,
        axial_bins: int | None = None,
        capacity: int = 1024,
        nudge_m: float = _DEFAULT_SUBCELL_NUDGE_M,
    ) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is required for CutCellWallGPU")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise PIC2DValidationError("capacity must be a positive integer")
        if not isfinite(nudge_m) or nudge_m <= 0.0:
            raise PIC2DValidationError("nudge_m must be finite and positive")

        if isinstance(geometry, PiecewiseWallProfile):
            profile = geometry
        else:
            effective_wall_mat = (
                sputter_config.material
                if (sputter_config is not None and wall_material == "Al2O3" and cone_material is None)
                else wall_material
            )
            profile = build_piecewise_wall_profile(
                geometry,
                wall_material=effective_wall_mat,
                cone_material=cone_material,
                axial_bins=axial_bins,
            )

        self.profile: PiecewiseWallProfile = profile
        self.device = wp.get_device(device)
        self.nudge_m: float = float(nudge_m)
        self.capacity: int = int(capacity)

        self.sputter_config = (
            sputter_config
            if sputter_config is not None
            else SputterConfig(enabled=True, material="Al2O3")
        )
        self.see_config = (
            see_config
            if see_config is not None
            else SEEConfig(enabled=True, material="Al2O3")
        )

        # Upload compact piecewise-linear wall geometry to device.
        self.n_segments: int = profile.n_segments
        self.n_bins: int = profile.axial_bins
        self.d_seg_r0 = wp.array(profile.r0_m, dtype=wp.float64, device=self.device)
        self.d_seg_z0 = wp.array(profile.z0_m, dtype=wp.float64, device=self.device)
        self.d_seg_r1 = wp.array(profile.r1_m, dtype=wp.float64, device=self.device)
        self.d_seg_z1 = wp.array(profile.z1_m, dtype=wp.float64, device=self.device)
        self.d_seg_mat_id = wp.array(profile.mat_id, dtype=wp.int32, device=self.device)
        self.d_seg_area_m2 = wp.array(profile.area_m2, dtype=wp.float64, device=self.device)
        self.d_bin_area_m2 = wp.array(profile.bin_area_m2, dtype=wp.float64, device=self.device)

        # Upload multi-material Yamamura sputtering parameter table and SEE parameters.
        max_mat = int(np.max(profile.mat_id)) if profile.n_segments > 0 else _DEFAULT_MAX_MAT_ID
        sput_tbl = build_sputter_material_table(
            default_config=self.sputter_config,
            material_configs=sputter_materials,
            max_mat_id=max_mat,
        )
        self.n_materials: int = sput_tbl.size // SP_SIZE
        self.d_sputter_table = wp.array(sput_tbl, dtype=wp.float64, device=self.device)
        self.d_see_params = see_params_array(self.see_config, None, self.device)
        self.d_seed = wp.array(np.array([12345], dtype=np.int32), dtype=wp.int32, device=self.device)

        # Per-segment and per-axial-bin sputtering accumulators.
        self.d_seg_eroded_vol_m3 = wp.zeros(self.n_segments, dtype=wp.float64, device=self.device)
        self.d_seg_eroded_depth_m = wp.zeros(self.n_segments, dtype=wp.float64, device=self.device)
        self.d_seg_impacts = wp.zeros(self.n_segments, dtype=wp.float64, device=self.device)
        self.d_bin_eroded_vol_m3 = wp.zeros(self.n_bins, dtype=wp.float64, device=self.device)
        self.d_bin_eroded_depth_m = wp.zeros(self.n_bins, dtype=wp.float64, device=self.device)
        self.d_bin_impacts = wp.zeros(self.n_bins, dtype=wp.float64, device=self.device)

        # Pre-allocated dummy & output batch buffers (zero allocation inside CUDA graphs).
        self._dummy_f64 = wp.ones(1, dtype=wp.float64, device=self.device)
        self._allocate_batch_buffers(self.capacity)

    def _allocate_batch_buffers(self, capacity: int) -> None:
        dev = self.device
        self.capacity = int(capacity)
        self.d_hit = wp.zeros(self.capacity, dtype=wp.int32, device=dev)
        self.d_t_hit = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.d_r_hit = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.d_z_hit = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.d_nr = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.d_nz = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.d_seg_idx = wp.zeros(self.capacity, dtype=wp.int32, device=dev)
        self.d_mat_id = wp.zeros(self.capacity, dtype=wp.int32, device=dev)
        self.d_theta_inc = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.d_cos_inc = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.d_sputter_yield_m3 = wp.zeros(self.capacity, dtype=wp.float64, device=dev)

        self.d_see_count = wp.zeros(self.capacity, dtype=wp.int32, device=dev)
        self.d_see_yield = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.d_see_r = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.d_see_z = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.d_see_vr = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.d_see_vt = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.d_see_vz = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.d_see_component = wp.zeros(self.capacity, dtype=wp.int32, device=dev)

    def ensure_capacity(self, n_particles: int) -> None:
        """Grow pre-allocated batch buffers if needed (call outside CUDA graph capture)."""

        if int(n_particles) > self.capacity:
            self._allocate_batch_buffers(int(n_particles))

    def set_seed(self, seed: int) -> None:
        """Update the device RNG seed for SEE emission (call outside CUDA graph capture)."""

        seed_arr = np.array([int(seed) & 0x7FFFFFFF], dtype=np.int32)
        wp.copy(self.d_seed, wp.array(seed_arr, dtype=wp.int32, device="cpu"))

    def reset_accumulators(self) -> None:
        """Zero per-segment and per-axial-bin sputtering accumulators (graph-capturable)."""

        self.d_seg_eroded_vol_m3.zero_()
        self.d_seg_eroded_depth_m.zero_()
        self.d_seg_impacts.zero_()
        self.d_bin_eroded_vol_m3.zero_()
        self.d_bin_eroded_depth_m.zero_()
        self.d_bin_impacts.zero_()

    def launch_intersect_and_sputter(
        self,
        r0: Any,
        z0: Any,
        r1: Any,
        z1: Any,
        vr: Any,
        vt: Any,
        vz: Any,
        n_particles: int,
        *,
        mass_kg: float = XENON_MASS_KG,
        base_weight: float = 1.0,
        weight_mult: Any | None = None,
        accumulate_sputter: bool = True,
    ) -> None:
        """Launch analytic ray-cone intersection & oblique Yamamura sputtering kernel (CUDA-graph-capturable)."""

        n_p = int(n_particles)
        if n_p <= 0:
            return
        if n_p > self.capacity:
            raise PIC2DValidationError(
                f"n_particles ({n_p}) exceeds pre-allocated capacity ({self.capacity}); call ensure_capacity first"
            )
        weighted = 1 if weight_mult is not None else 0
        w_arr = weight_mult if weight_mult is not None else self._dummy_f64
        wp.launch(
            cut_cell_wall_intersect_sputter_kernel,
            dim=padded_dim(n_p, PARTICLE_BLOCK),
            block_dim=PARTICLE_BLOCK,
            inputs=[
                r0,
                z0,
                r1,
                z1,
                vr,
                vt,
                vz,
                w_arr,
                weighted,
                n_p,
                self.d_seg_r0,
                self.d_seg_z0,
                self.d_seg_r1,
                self.d_seg_z1,
                self.d_seg_mat_id,
                self.d_seg_area_m2,
                self.n_segments,
                self.d_bin_area_m2,
                self.n_bins,
                self.profile.z_min_m,
                self.profile.dz_bin_m,
                self.d_sputter_table,
                self.n_materials,
                float(mass_kg),
                float(base_weight),
                1 if accumulate_sputter else 0,
                self.d_hit,
                self.d_t_hit,
                self.d_r_hit,
                self.d_z_hit,
                self.d_nr,
                self.d_nz,
                self.d_seg_idx,
                self.d_mat_id,
                self.d_theta_inc,
                self.d_cos_inc,
                self.d_sputter_yield_m3,
                self.d_seg_eroded_vol_m3,
                self.d_seg_eroded_depth_m,
                self.d_seg_impacts,
                self.d_bin_eroded_vol_m3,
                self.d_bin_eroded_depth_m,
                self.d_bin_impacts,
            ],
            device=self.device,
        )

    def launch_see_emit(
        self,
        vr: Any,
        vt: Any,
        vz: Any,
        n_particles: int,
        *,
        primary_mass_kg: float = ELECTRON_MASS_KG,
        force_emit: bool = False,
        emit_on_conductor: bool = False,
    ) -> None:
        """Launch sub-cell Lambertian SEE emission kernel from last intersection outputs (CUDA-graph-capturable)."""

        n_p = int(n_particles)
        if n_p <= 0:
            return
        if n_p > self.capacity:
            raise PIC2DValidationError(
                f"n_particles ({n_p}) exceeds pre-allocated capacity ({self.capacity}); call ensure_capacity first"
            )
        wp.launch(
            cut_cell_see_emit_kernel,
            dim=padded_dim(n_p, PARTICLE_BLOCK),
            block_dim=PARTICLE_BLOCK,
            inputs=[
                self.d_hit,
                self.d_r_hit,
                self.d_z_hit,
                self.d_nr,
                self.d_nz,
                self.d_mat_id,
                vr,
                vt,
                vz,
                n_p,
                float(primary_mass_kg),
                self.d_see_params,
                self.d_seed,
                self.nudge_m,
                1 if force_emit else 0,
                1 if emit_on_conductor else 0,
                self.d_see_count,
                self.d_see_yield,
                self.d_see_r,
                self.d_see_z,
                self.d_see_vr,
                self.d_see_vt,
                self.d_see_vz,
                self.d_see_component,
            ],
            device=self.device,
        )

    def launch_step(
        self,
        r0: Any,
        z0: Any,
        r1: Any,
        z1: Any,
        vr: Any,
        vt: Any,
        vz: Any,
        n_particles: int,
        *,
        sputter_mass_kg: float = XENON_MASS_KG,
        see_primary_mass_kg: float = ELECTRON_MASS_KG,
        base_weight: float = 1.0,
        weight_mult: Any | None = None,
        accumulate_sputter: bool = True,
        run_see: bool = True,
        force_see_emit: bool = False,
        emit_on_conductor: bool = False,
    ) -> None:
        """Graph-capturable combined launch: analytic intersection + sputtering + sub-cell SEE."""

        self.launch_intersect_and_sputter(
            r0,
            z0,
            r1,
            z1,
            vr,
            vt,
            vz,
            n_particles,
            mass_kg=sputter_mass_kg,
            base_weight=base_weight,
            weight_mult=weight_mult,
            accumulate_sputter=accumulate_sputter,
        )
        if run_see:
            self.launch_see_emit(
                vr,
                vt,
                vz,
                n_particles,
                primary_mass_kg=see_primary_mass_kg,
                force_emit=force_see_emit,
                emit_on_conductor=emit_on_conductor,
            )

    def _to_device_f64(self, arr: Any) -> Any:
        if isinstance(arr, wp.array):
            return arr
        np_arr = np.ascontiguousarray(arr, dtype=np.float64)
        return wp.array(np_arr, dtype=wp.float64, device=self.device)

    def process_batch(
        self,
        r0: np.ndarray | Any,
        z0: np.ndarray | Any,
        r1: np.ndarray | Any,
        z1: np.ndarray | Any,
        vr: np.ndarray | Any,
        vt: np.ndarray | Any,
        vz: np.ndarray | Any,
        *,
        sputter_mass_kg: float = XENON_MASS_KG,
        see_primary_mass_kg: float = ELECTRON_MASS_KG,
        base_weight: float = 1.0,
        weight_mult: np.ndarray | Any | None = None,
        accumulate_sputter: bool = True,
        run_see: bool = True,
        force_see_emit: bool = False,
        emit_on_conductor: bool = False,
        seed: int | None = None,
    ) -> CutCellWallBatchResult:
        """Process a batch of particle trajectories on CPU or CUDA and return host results."""

        d_r0 = self._to_device_f64(r0)
        d_z0 = self._to_device_f64(z0)
        d_r1 = self._to_device_f64(r1)
        d_z1 = self._to_device_f64(z1)
        d_vr = self._to_device_f64(vr)
        d_vt = self._to_device_f64(vt)
        d_vz = self._to_device_f64(vz)
        d_w = None if weight_mult is None else self._to_device_f64(weight_mult)

        n_p = int(d_r0.shape[0])
        for name, a in (
            ("z0", d_z0),
            ("r1", d_r1),
            ("z1", d_z1),
            ("vr", d_vr),
            ("vt", d_vt),
            ("vz", d_vz),
        ):
            if int(a.shape[0]) != n_p:
                raise PIC2DValidationError(f"{name} length {a.shape[0]} does not match r0 length {n_p}")
        if d_w is not None and int(d_w.shape[0]) != n_p:
            raise PIC2DValidationError(
                f"weight_mult length {d_w.shape[0]} does not match r0 length {n_p}"
            )

        self.ensure_capacity(max(n_p, 1))
        if seed is not None:
            self.set_seed(seed)

        self.launch_step(
            d_r0,
            d_z0,
            d_r1,
            d_z1,
            d_vr,
            d_vt,
            d_vz,
            n_p,
            sputter_mass_kg=sputter_mass_kg,
            see_primary_mass_kg=see_primary_mass_kg,
            base_weight=base_weight,
            weight_mult=d_w,
            accumulate_sputter=accumulate_sputter,
            run_see=run_see,
            force_see_emit=force_see_emit,
            emit_on_conductor=emit_on_conductor,
        )
        wp.synchronize_device(self.device)
        return self.readback_batch(n_p)

    def readback_batch(self, n_particles: int) -> CutCellWallBatchResult:
        """Download the first ``n_particles`` entries of the device batch output buffers."""

        n_p = int(n_particles)
        return CutCellWallBatchResult(
            hit=np.asarray(self.d_hit.numpy()[:n_p], dtype=np.int32),
            t_hit=np.asarray(self.d_t_hit.numpy()[:n_p], dtype=np.float64),
            r_hit=np.asarray(self.d_r_hit.numpy()[:n_p], dtype=np.float64),
            z_hit=np.asarray(self.d_z_hit.numpy()[:n_p], dtype=np.float64),
            n_r=np.asarray(self.d_nr.numpy()[:n_p], dtype=np.float64),
            n_z=np.asarray(self.d_nz.numpy()[:n_p], dtype=np.float64),
            seg_idx=np.asarray(self.d_seg_idx.numpy()[:n_p], dtype=np.int32),
            mat_id=np.asarray(self.d_mat_id.numpy()[:n_p], dtype=np.int32),
            theta_inc_rad=np.asarray(self.d_theta_inc.numpy()[:n_p], dtype=np.float64),
            cos_inc=np.asarray(self.d_cos_inc.numpy()[:n_p], dtype=np.float64),
            sputter_yield_m3=np.asarray(self.d_sputter_yield_m3.numpy()[:n_p], dtype=np.float64),
            see_count=np.asarray(self.d_see_count.numpy()[:n_p], dtype=np.int32),
            see_yield=np.asarray(self.d_see_yield.numpy()[:n_p], dtype=np.float64),
            see_r=np.asarray(self.d_see_r.numpy()[:n_p], dtype=np.float64),
            see_z=np.asarray(self.d_see_z.numpy()[:n_p], dtype=np.float64),
            see_vr=np.asarray(self.d_see_vr.numpy()[:n_p], dtype=np.float64),
            see_vt=np.asarray(self.d_see_vt.numpy()[:n_p], dtype=np.float64),
            see_vz=np.asarray(self.d_see_vz.numpy()[:n_p], dtype=np.float64),
            see_component=np.asarray(self.d_see_component.numpy()[:n_p], dtype=np.int32),
        )

    def sputter_summary_cpu(
        self,
        elapsed_time_s: float,
        wall_thickness_m: float | None = None,
    ) -> dict[str, Any]:
        """Download per-segment and per-axial-bin tilted-area sputtering erosion summary."""

        elapsed = float(elapsed_time_s)
        if not isfinite(elapsed) or elapsed < 0.0:
            raise PIC2DValidationError("elapsed_time_s must be finite and non-negative")
        thickness = (
            float(self.sputter_config.wall_thickness_m)
            if wall_thickness_m is None
            else float(wall_thickness_m)
        )
        if not isfinite(thickness) or thickness <= 0.0:
            raise PIC2DValidationError("wall_thickness_m must be finite and positive")

        wp.synchronize_device(self.device)
        seg_vol = np.asarray(self.d_seg_eroded_vol_m3.numpy(), dtype=np.float64)
        seg_depth = np.asarray(self.d_seg_eroded_depth_m.numpy(), dtype=np.float64)
        seg_imp = np.asarray(self.d_seg_impacts.numpy(), dtype=np.float64)
        bin_vol = np.asarray(self.d_bin_eroded_vol_m3.numpy(), dtype=np.float64)
        bin_depth = np.asarray(self.d_bin_eroded_depth_m.numpy(), dtype=np.float64)
        bin_imp = np.asarray(self.d_bin_impacts.numpy(), dtype=np.float64)

        total_vol = float(np.sum(seg_vol))
        if elapsed == 0.0 and total_vol > 0.0:
            raise PIC2DValidationError("elapsed_time_s must be positive when eroded volume is non-zero")

        if elapsed > 0.0:
            seg_rate_m_s = seg_depth / elapsed
            bin_rate_m_s = bin_depth / elapsed
        else:
            seg_rate_m_s = np.zeros_like(seg_depth)
            bin_rate_m_s = np.zeros_like(bin_depth)

        peak_bin = int(np.argmax(bin_rate_m_s)) if bin_rate_m_s.size > 0 else 0
        peak_m_s = float(bin_rate_m_s[peak_bin]) if bin_rate_m_s.size > 0 else 0.0
        lifetime_hr = (
            (thickness / peak_m_s) / SECONDS_PER_HOUR if peak_m_s > 0.0 else float("inf")
        )

        # True tilted vs staircased axial-projected surface area ratio: 1 / cos(alpha_wall)
        dz_seg = np.abs(self.profile.z1_m - self.profile.z0_m)
        stair_seg_area = pi * (self.profile.r0_m + self.profile.r1_m) * dz_seg
        with np.errstate(divide="ignore", invalid="ignore"):
            area_tilt_factor = np.where(
                stair_seg_area > 0.0, self.profile.area_m2 / stair_seg_area, np.inf
            )

        return {
            "seg_area_m2": self.profile.area_m2.copy(),
            "seg_area_tilt_factor": area_tilt_factor,
            "seg_eroded_vol_m3": seg_vol,
            "seg_eroded_depth_m": seg_depth,
            "seg_erosion_m_s": seg_rate_m_s,
            "seg_erosion_nm_s": seg_rate_m_s * NM_PER_M,
            "seg_erosion_mm_khr": seg_rate_m_s * (MM_PER_M * SECONDS_PER_KHOUR),
            "seg_impacts": seg_imp,
            "bin_area_m2": self.profile.bin_area_m2.copy(),
            "bin_eroded_vol_m3": bin_vol,
            "bin_eroded_depth_m": bin_depth,
            "bin_erosion_m_s": bin_rate_m_s,
            "bin_erosion_nm_s": bin_rate_m_s * NM_PER_M,
            "bin_erosion_mm_khr": bin_rate_m_s * (MM_PER_M * SECONDS_PER_KHOUR),
            "bin_impacts": bin_imp,
            "peak_bin": peak_bin,
            "peak_erosion_m_s": peak_m_s,
            "peak_erosion_nm_s": peak_m_s * NM_PER_M,
            "peak_erosion_mm_khr": peak_m_s * (MM_PER_M * SECONDS_PER_KHOUR),
            "total_eroded_vol_m3": total_vol,
            "total_impacts": float(np.sum(seg_imp)),
            "lifetime_hr": float(lifetime_hr),
            "elapsed_time_s": elapsed,
            "wall_thickness_m": thickness,
        }


__all__ = [
    "HIT_FLAG",
    "HIT_MAT_ID",
    "HIT_NR",
    "HIT_NZ",
    "HIT_R",
    "HIT_SEG_IDX",
    "HIT_T",
    "HIT_Z",
    "SEE_COMP_ELASTIC",
    "SEE_COMP_INELASTIC",
    "SEE_COMP_NONE",
    "SEE_COMP_TRUE",
    "WALL_MAT_AL2O3",
    "WALL_MAT_BN",
    "WALL_MAT_CONDUCTOR",
    "CutCellWallBatchResult",
    "CutCellWallGPU",
    "build_sputter_material_table",
]

if wp is not None:
    __all__.extend(
        [
            "cut_cell_see_emit_kernel",
            "cut_cell_wall_intersect_sputter_kernel",
            "exact_incidence_angle_wp",
            "exact_incidence_cos_wp",
            "intersect_piecewise_cone_wp",
            "orient_local_to_cyl_wp",
            "sample_see_lambertian_wp",
            "see_yield_oblique_wp",
            "specular_reflect_inward_wp",
            "sputter_volume_from_table_wp",
            "yamamura_sputter_yield_single_wp",
        ]
    )
