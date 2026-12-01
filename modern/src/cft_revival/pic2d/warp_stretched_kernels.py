"""NVIDIA Warp (CPU / CUDA) kernels for Tier 2.2 non-uniform stretched meshes.

All kernels in this module are launched ONLY when ``masks.stretched_grid`` is
active (``WarpBackend.stretched_active == True``), leaving the standard uniform
fast path in ``warp_backend.py``, ``bspline_tsc.py``, and ``warp_ecsim_step.py``
with zero runtime overhead and 100% bit-identical arithmetic.

Every particle kernel maps physical ``(r, z)`` via the exact O(1) closed-form
inverse coordinate map ``wp_map_inverse_1d`` / ``wp_stretched_cell_index_1d``
from ``stretched_mesh.py`` (no binary search):

* **CIC (bilinear) deposition & gather**: exact physical cell fractions
  ``s = (r - r_nodes[i]) / dr_cells[i]``, ``t = (z - z_nodes[j]) / dz_cells[j]``
  matching ``build_stretched_mesh_masks.shape_volume_m3`` and reproducing any
  physically linear field ``c0 + c_r * r + c_z * z`` to machine precision.
* **TSC (quadratic B-spline) deposition & gather**: exact logical index
  coordinates ``u_r = nr * xi(r)``, ``u_z = nz * eta(z)`` with the static
  ``fold_map`` and exact C^0 discrete TSC spacing ``dx_tsc / du`` so linear
  potentials and total charge are conserved to machine precision.
* **Nodal electric field ``-grad(phi)``**: exact 2nd-order non-uniform Lagrange
  3-point finite differences on ``(r_nodes, z_nodes)`` matching
  ``poisson.electric_field_nodes`` to roundoff.
* **Full Exact ECsim predictor & mass-matrix matvec**: stretched cell lookup
  with local ``1 / dr_cells[i]`` and ``1 / dz_cells[j]`` gradient stencils.
* **CUDA step-graph capture**: all arguments are fixed device arrays / scalars,
  so ``WarpBackend`` captures the complete stretched step with zero recaptures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .models import PIC2DDeviceError
from .stretched_mesh import StretchedGrid2D

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


@dataclass(frozen=True, slots=True)
class StretchedDeviceMesh:
    """Device-resident stretched mesh arrays and analytical inverse-map parameters."""

    sgrid: StretchedGrid2D
    r_nodes: Any
    z_nodes: Any
    dr_cells: Any
    dz_cells: Any
    r_max: float
    z_min: float
    z_max: float
    r_kind: int
    r_strength: float
    r_anchor: float
    z_kind: int
    z_strength: float
    z_anchor: float

    @classmethod
    def from_stretched_grid(cls, sgrid: StretchedGrid2D, device: Any) -> "StretchedDeviceMesh":
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        r_spec = sgrid.stretch.effective_radial
        z_spec = sgrid.stretch.effective_axial
        f64 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.float64).ravel(), dtype=wp.float64, device=device)  # noqa: E731
        geom = sgrid.geometry
        return cls(
            sgrid=sgrid,
            r_nodes=f64(sgrid.r_nodes),
            z_nodes=f64(sgrid.z_nodes),
            dr_cells=f64(sgrid.dr_cells),
            dz_cells=f64(sgrid.dz_cells),
            r_max=float(geom.max_radius_m),
            z_min=float(geom.z_min_m),
            z_max=float(geom.domain_z_max_m),
            r_kind=int(r_spec.kind_code),
            r_strength=float(r_spec.strength),
            r_anchor=float(r_spec.anchor_fraction),
            z_kind=int(z_spec.kind_code),
            z_strength=float(z_spec.strength),
            z_anchor=float(z_spec.anchor_fraction),
        )


if wp is not None:
    F64 = wp.float64

    from .bspline_tsc import tsc_dweights_vec, tsc_indices_1d, tsc_weights_vec
    from .magnetized_pusher import exact_angle_boris_wp
    from .stretched_mesh import wp_map_inverse_1d, wp_stretched_cell_index_1d
    from .warp_backend import (
        IEDF_BINS,
        SEED_STREAMS,
        STATS_ION_PLUME,
        STATS_PZ_COLLISIONS,
        STATS_PZ_ELECTRIC,
        STATS_PZ_IMPULSE,
        THETA_BINS,
        isotropic,
        kinetic_energy,
        relativistic_boris,
        rotate_about_field,
        sigma_lookup,
    )

    @wp.func
    def wp_stretched_frac_1d(
        x: F64,
        x_min: F64,
        idx: int,
        kind: int,
        strength: F64,
        nodes: wp.array(dtype=F64),
        d_cells: wp.array(dtype=F64),
    ) -> F64:
        """Exact physical cell fraction in ``[0, 1]``; reduces bitwise to uniform when ``strength == 0``."""

        if kind == 0 or strength <= F64(1.0e-12):
            return (x - x_min) / d_cells[0] - F64(idx)
        return wp.clamp((x - nodes[idx]) / d_cells[idx], F64(0.0), F64(1.0))

    @wp.func
    def wp_stretched_tsc_spacing_1d(
        k: int,
        d: F64,
        n_cells: int,
        d_cells: wp.array(dtype=F64),
    ) -> F64:
        """Exact C^0 discrete TSC coordinate spacing ``dx_tsc / du``."""

        if k <= 0:
            return d_cells[0]
        if k >= n_cells:
            return d_cells[n_cells - 1]
        return (F64(0.5) - d) * d_cells[k - 1] + (F64(0.5) + d) * d_cells[k]

    # ------------------------------------------------------------------ deposition
    @wp.kernel
    def deposit_cic_stretched_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        charge_state: wp.array(dtype=wp.int32),
        weight_mult: wp.array(dtype=F64),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        r_nodes: wp.array(dtype=F64),
        z_nodes: wp.array(dtype=F64),
        dr_cells: wp.array(dtype=F64),
        dz_cells: wp.array(dtype=F64),
        r_max: F64,
        z_min: F64,
        z_max: F64,
        r_kind: int,
        r_strength: F64,
        r_anchor: F64,
        z_kind: int,
        z_strength: F64,
        z_anchor: F64,
        nr: int,
        nz: int,
        scale: F64,
        has_q: int,
        weighted: int,
        accumulator: wp.array(dtype=wp.int64),
    ):
        """Exact O(1) fixed-point bilinear CIC charge deposition on a stretched mesh."""

        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        rp = r[p]
        zp = z[p]
        i = wp_stretched_cell_index_1d(rp, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
        j = wp_stretched_cell_index_1d(zp, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
        s = wp_stretched_frac_1d(rp, F64(0.0), i, r_kind, r_strength, r_nodes, dr_cells)
        t = wp_stretched_frac_1d(zp, z_min, j, z_kind, z_strength, z_nodes, dz_cells)
        w00 = (F64(1.0) - s) * (F64(1.0) - t)
        w10 = s * (F64(1.0) - t)
        w01 = (F64(1.0) - s) * t
        w11 = s * t
        stride = nz + 1
        base = i * stride + j
        qm = wp.int64(wp.max(charge_state[p], 1)) if has_q != 0 else wp.int64(1)
        wp_scale = weight_mult[p] * scale if weighted != 0 else scale
        wp.atomic_add(accumulator, base, wp.int64(wp.rint(w00 * wp_scale)) * qm)
        wp.atomic_add(accumulator, base + stride, wp.int64(wp.rint(w10 * wp_scale)) * qm)
        wp.atomic_add(accumulator, base + 1, wp.int64(wp.rint(w01 * wp_scale)) * qm)
        wp.atomic_add(accumulator, base + stride + 1, wp.int64(wp.rint(w11 * wp_scale)) * qm)

    @wp.kernel
    def deposit_tsc_stretched_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        charge_state: wp.array(dtype=wp.int32),
        weight_mult: wp.array(dtype=F64),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        r_max: F64,
        z_min: F64,
        z_max: F64,
        r_kind: int,
        r_strength: F64,
        r_anchor: F64,
        z_kind: int,
        z_strength: F64,
        z_anchor: F64,
        nr: int,
        nz: int,
        scale: F64,
        has_q: int,
        weighted: int,
        fold_map: wp.array(dtype=wp.int32),
        accumulator: wp.array(dtype=wp.int64),
    ):
        """Exact O(1) 9-point fixed-point TSC deposition in logical stretched coordinates."""

        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        xi = wp_map_inverse_1d(r[p], F64(0.0), r_max, r_kind, r_strength, r_anchor)
        eta = wp_map_inverse_1d(z[p], z_min, z_max, z_kind, z_strength, z_anchor)
        ur = wp.clamp(xi * F64(nr), F64(0.0), F64(nr))
        uz = wp.clamp(eta * F64(nz), F64(0.0), F64(nz))
        kr = wp.clamp(int(wp.floor(ur + F64(0.5))), 0, nr)
        kz = wp.clamp(int(wp.floor(uz + F64(0.5))), 0, nz)
        dr_off = ur - F64(kr)
        dz_off = uz - F64(kz)
        ir = tsc_indices_1d(kr, nr + 1, 1)
        jz = tsc_indices_1d(kz, nz + 1, 0)
        wr = tsc_weights_vec(dr_off)
        wz = tsc_weights_vec(dz_off)
        qm = wp.int64(wp.max(charge_state[p], 1)) if has_q != 0 else wp.int64(1)
        wp_scale = weight_mult[p] * scale if weighted != 0 else scale
        stride = nz + 1
        for a in range(3):
            row = ir[a] * stride
            wra = wr[a]
            for b in range(3):
                counts = wp.int64(wp.rint((wra * wz[b]) * wp_scale)) * qm
                if counts != wp.int64(0):
                    dst = fold_map[row + jz[b]]
                    wp.atomic_add(accumulator, dst, counts)

    @wp.kernel
    def deposit_moment_stretched_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        r_nodes: wp.array(dtype=F64),
        z_nodes: wp.array(dtype=F64),
        dr_cells: wp.array(dtype=F64),
        dz_cells: wp.array(dtype=F64),
        r_max: F64,
        z_min: F64,
        z_max: F64,
        r_kind: int,
        r_strength: F64,
        r_anchor: F64,
        z_kind: int,
        z_strength: F64,
        z_anchor: F64,
        nr: int,
        nz: int,
        weight_sum: wp.array(dtype=F64),
        vr_sum: wp.array(dtype=F64),
        vt_sum: wp.array(dtype=F64),
        vz_sum: wp.array(dtype=F64),
        v2_sum: wp.array(dtype=F64),
        weight_mult: wp.array(dtype=F64),
        weighted: int,
    ):
        """Stretched-mesh bilinear electron moment deposition (diagnostics / peak-Debye gate)."""

        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        rp = r[p]
        zp = z[p]
        i = wp_stretched_cell_index_1d(rp, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
        j = wp_stretched_cell_index_1d(zp, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
        s = wp_stretched_frac_1d(rp, F64(0.0), i, r_kind, r_strength, r_nodes, dr_cells)
        t = wp_stretched_frac_1d(zp, z_min, j, z_kind, z_strength, z_nodes, dz_cells)
        stride = nz + 1
        base = i * stride + j
        w_p = weight_mult[p] if weighted != 0 else F64(1.0)
        v2 = vr[p] * vr[p] + vt[p] * vt[p] + vz[p] * vz[p]
        for k in range(4):
            di = k % 2
            dj = k // 2
            w = F64(0.0)
            if k == 0:
                w = (F64(1.0) - s) * (F64(1.0) - t) * w_p
            elif k == 1:
                w = s * (F64(1.0) - t) * w_p
            elif k == 2:
                w = (F64(1.0) - s) * t * w_p
            else:
                w = s * t * w_p
            n = base + di * stride + dj
            wp.atomic_add(weight_sum, n, w)
            wp.atomic_add(vr_sum, n, w * vr[p])
            wp.atomic_add(vt_sum, n, w * vt[p])
            wp.atomic_add(vz_sum, n, w * vz[p])
            wp.atomic_add(v2_sum, n, w * v2)

    # ------------------------------------------------------------------ nodal E-field
    @wp.kernel
    def efield_stretched_kernel(
        phi: wp.array(dtype=F64),
        code_r: wp.array(dtype=wp.int32),
        code_z: wp.array(dtype=wp.int32),
        r_nodes: wp.array(dtype=F64),
        z_nodes: wp.array(dtype=F64),
        nz: int,
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
    ):
        """Exact 2nd-order non-uniform Lagrange finite-difference ``E = -grad(phi)``."""

        n = wp.tid()
        stride = nz + 1
        i = n / stride
        j = n - i * stride

        cr = code_r[n]
        val_r = F64(0.0)
        if cr == 1:
            hm = r_nodes[i] - r_nodes[i - 1]
            hp = r_nodes[i + 1] - r_nodes[i]
            hs = hm + hp
            val_r = -(
                (hp / (hm * hs)) * (phi[n] - phi[n - stride])
                + (hm / (hp * hs)) * (phi[n + stride] - phi[n])
            )
        elif cr == 2:
            h1 = r_nodes[i + 1] - r_nodes[i]
            h2 = r_nodes[i + 2] - r_nodes[i]
            val_r = -(
                (h2 / (h1 * (h2 - h1))) * (phi[n + stride] - phi[n])
                - (h1 / (h2 * (h2 - h1))) * (phi[n + 2 * stride] - phi[n])
            )
        elif cr == 3:
            h1 = r_nodes[i + 1] - r_nodes[i]
            val_r = -(phi[n + stride] - phi[n]) / h1
        elif cr == 4:
            h1 = r_nodes[i] - r_nodes[i - 1]
            h2 = r_nodes[i] - r_nodes[i - 2]
            val_r = -(
                (h2 / (h1 * (h2 - h1))) * (phi[n] - phi[n - stride])
                - (h1 / (h2 * (h2 - h1))) * (phi[n] - phi[n - 2 * stride])
            )
        elif cr == 5:
            h1 = r_nodes[i] - r_nodes[i - 1]
            val_r = -(phi[n] - phi[n - stride]) / h1
        e_r[n] = val_r

        cz = code_z[n]
        val_z = F64(0.0)
        if cz == 1:
            hm = z_nodes[j] - z_nodes[j - 1]
            hp = z_nodes[j + 1] - z_nodes[j]
            hs = hm + hp
            val_z = -(
                (hp / (hm * hs)) * (phi[n] - phi[n - 1])
                + (hm / (hp * hs)) * (phi[n + 1] - phi[n])
            )
        elif cz == 2:
            h1 = z_nodes[j + 1] - z_nodes[j]
            h2 = z_nodes[j + 2] - z_nodes[j]
            val_z = -(
                (h2 / (h1 * (h2 - h1))) * (phi[n + 1] - phi[n])
                - (h1 / (h2 * (h2 - h1))) * (phi[n + 2] - phi[n])
            )
        elif cz == 3:
            h1 = z_nodes[j + 1] - z_nodes[j]
            val_z = -(phi[n + 1] - phi[n]) / h1
        elif cz == 4:
            h1 = z_nodes[j] - z_nodes[j - 1]
            h2 = z_nodes[j] - z_nodes[j - 2]
            val_z = -(
                (h2 / (h1 * (h2 - h1))) * (phi[n] - phi[n - 1])
                - (h1 / (h2 * (h2 - h1))) * (phi[n] - phi[n - 2])
            )
        elif cz == 5:
            h1 = z_nodes[j] - z_nodes[j - 1]
            val_z = -(phi[n] - phi[n - 1]) / h1
        e_z[n] = val_z

    # ------------------------------------------------------------------ particle push + gather + boundary
    @wp.kernel
    def push_stretched_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        charge_state: wp.array(dtype=wp.int32),
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
        b_r: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64),
        r_nodes: wp.array(dtype=F64),
        z_nodes: wp.array(dtype=F64),
        dr_cells: wp.array(dtype=F64),
        dz_cells: wp.array(dtype=F64),
        r_max: F64,
        z_min: F64,
        z_max: F64,
        r_kind: int,
        r_strength: F64,
        r_anchor: F64,
        z_kind: int,
        z_strength: F64,
        z_anchor: F64,
        nr: int,
        nz: int,
        plasma_cell: wp.array(dtype=wp.int32),
        top_cell: wp.array(dtype=wp.int32),
        plasma_node: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        charge: F64,
        mass: F64,
        weight: F64,
        dt: F64,
        scale: F64,
        charge_sign: wp.int64,
        wall_accumulator: wp.array(dtype=wp.int64),
        stats: wp.array(dtype=F64),
        count_slot: int,
        energy_slot: int,
        accumulate: int,
        wall_columns: wp.array(dtype=F64),
        wall_column_energy: wp.array(dtype=F64),
        exit_bins: wp.array(dtype=F64),
        has_plume: int,
        z_exit: F64,
        r_outer: F64,
        r_exit: F64,
        pz_slot: int,
        body_slot: int,
        is_ion: int,
        side_bins: wp.array(dtype=F64),
        theta_bins: wp.array(dtype=F64),
        iedf_bins: wp.array(dtype=F64),
        iedf_scale: F64,
        theta_scale: F64,
        wall_hit: wp.array(dtype=wp.int32),
        recycle_cell: wp.array(dtype=wp.int64),
        recycle_units: int,
        phi: wp.array(dtype=F64),
        ec_gather: int,
        fold_map: wp.array(dtype=wp.int32),
        shape_order: int,
        pusher_mode: int,
        max_sub_omega_ce_dt: F64,
        max_substeps: int,
        weight_mult: wp.array(dtype=F64),
        weighted: int,
        wcount_slot: int,
    ):
        """Stretched-mesh particle field gather, relativistic Boris/ECsim/subcycled push, and boundary classification."""

        p = wp.tid()
        active = 0
        if p < slots[slot]:
            if alive[p] != 0:
                active = 1
        work = F64(0.0)
        speed2 = F64(0.0)
        dpz = F64(0.0)
        epz = F64(0.0)
        if active != 0:
            rp = r[p]
            zp = z[p]
            i = wp_stretched_cell_index_1d(rp, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
            j = wp_stretched_cell_index_1d(zp, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
            s = wp.clamp((rp - r_nodes[i]) / dr_cells[i], F64(0.0), F64(1.0))
            t = wp.clamp((zp - z_nodes[j]) / dz_cells[j], F64(0.0), F64(1.0))
            w00 = (F64(1.0) - s) * (F64(1.0) - t)
            w10 = s * (F64(1.0) - t)
            w01 = (F64(1.0) - s) * t
            w11 = s * t
            stride = nz + 1
            n00 = i * stride + j
            n10 = n00 + stride
            n01 = n00 + 1
            n11 = n10 + 1

            if shape_order == 2:
                ur = wp.clamp(
                    wp_map_inverse_1d(rp, F64(0.0), r_max, r_kind, r_strength, r_anchor) * F64(nr),
                    F64(0.0),
                    F64(nr),
                )
                uz = wp.clamp(
                    wp_map_inverse_1d(zp, z_min, z_max, z_kind, z_strength, z_anchor) * F64(nz),
                    F64(0.0),
                    F64(nz),
                )
                kr = wp.clamp(int(wp.floor(ur + F64(0.5))), 0, nr)
                kz = wp.clamp(int(wp.floor(uz + F64(0.5))), 0, nz)
                dr_off = ur - F64(kr)
                dz_off = uz - F64(kz)
                ir_t = tsc_indices_1d(kr, nr + 1, 1)
                jz_t = tsc_indices_1d(kz, nz + 1, 0)
                wr_t = tsc_weights_vec(dr_off)
                wz_t = tsc_weights_vec(dz_off)
                inv_dr_tsc = F64(1.0) / wp_stretched_tsc_spacing_1d(kr, dr_off, nr, dr_cells)
                inv_dz_tsc = F64(1.0) / wp_stretched_tsc_spacing_1d(kz, dz_off, nz, dz_cells)
                dwr_t = tsc_dweights_vec(dr_off, inv_dr_tsc)
                dwz_t = tsc_dweights_vec(dz_off, inv_dz_tsc)
                r0 = ir_t[0] * stride
                r1 = ir_t[1] * stride
                r2 = ir_t[2] * stride
                j0 = jz_t[0]
                j1 = jz_t[1]
                j2 = jz_t[2]
                tp00 = phi[fold_map[r0 + j0]]
                tp10 = phi[fold_map[r1 + j0]]
                tp20 = phi[fold_map[r2 + j0]]
                tp01 = phi[fold_map[r0 + j1]]
                tp11 = phi[fold_map[r1 + j1]]
                tp21 = phi[fold_map[r2 + j1]]
                tp02 = phi[fold_map[r0 + j2]]
                tp12 = phi[fold_map[r1 + j2]]
                tp22 = phi[fold_map[r2 + j2]]
                grad_r = (
                    wz_t[0] * (dwr_t[0] * (tp00 - tp10) + dwr_t[2] * (tp20 - tp10))
                    + wz_t[1] * (dwr_t[0] * (tp01 - tp11) + dwr_t[2] * (tp21 - tp11))
                    + wz_t[2] * (dwr_t[0] * (tp02 - tp12) + dwr_t[2] * (tp22 - tp12))
                )
                if rp <= F64(0.0):
                    grad_r = F64(0.0)
                tq0 = wr_t[0] * tp00 + wr_t[1] * tp10 + wr_t[2] * tp20
                tq1 = wr_t[0] * tp01 + wr_t[1] * tp11 + wr_t[2] * tp21
                tq2 = wr_t[0] * tp02 + wr_t[1] * tp12 + wr_t[2] * tp22
                grad_z = dwz_t[0] * (tq0 - tq1) + dwz_t[2] * (tq2 - tq1)
                ex = -grad_r
                ez = -grad_z
            elif ec_gather != 0:
                p00 = phi[n00]
                p10 = phi[n10]
                p01 = phi[n01]
                p11 = phi[n11]
                ex = -((F64(1.0) - t) * (p10 - p00) + t * (p11 - p01)) / dr_cells[i]
                ez = -((F64(1.0) - s) * (p01 - p00) + s * (p11 - p10)) / dz_cells[j]
            else:
                ex = w00 * e_r[n00] + w10 * e_r[n10] + w01 * e_r[n01] + w11 * e_r[n11]
                ez = w00 * e_z[n00] + w10 * e_z[n10] + w01 * e_z[n01] + w11 * e_z[n11]

            bx = w00 * b_r[n00] + w10 * b_r[n10] + w01 * b_r[n01] + w11 * b_r[n11]
            bz = w00 * b_z[n00] + w10 * b_z[n10] + w01 * b_z[n01] + w11 * b_z[n11]
            vx0 = vr[p]
            vy0 = vt[p]
            vz0 = vz[p]
            w_p = weight_mult[p] if weighted != 0 else F64(1.0)
            mass_weight = mass * weight * w_p
            k_before = kinetic_energy(vx0, vy0, vz0, mass_weight)
            q_int = wp.max(charge_state[p], 1)
            q_eff = charge * F64(q_int)
            q_sign_eff = charge_sign * wp.int64(q_int)

            if ec_gather == 2:
                hk = q_eff * dt / (F64(2.0) * mass)
                br_b = hk * bx
                bz_b = hk * bz
                inv_d = F64(1.0) / (F64(1.0) + br_b * br_b + bz_b * bz_b)
                ux = vx0 + hk * ex
                uy = vy0
                uz_v = vz0 + hk * ez
                vbar_r = ((F64(1.0) + br_b * br_b) * ux + bz_b * uy + (br_b * bz_b) * uz_v) * inv_d
                vbar_t = (-bz_b * ux + uy + br_b * uz_v) * inv_d
                vbar_z = ((br_b * bz_b) * ux - br_b * uy + (F64(1.0) + bz_b * bz_b) * uz_v) * inv_d
                vx_n1 = F64(2.0) * vbar_r - vx0
                vy_n1 = F64(2.0) * vbar_t - vy0
                vz_n1 = F64(2.0) * vbar_z - vz0
                x_new = rp + vbar_r * dt
                y_new = vbar_t * dt
                r_new = wp.sqrt(x_new * x_new + y_new * y_new)
                cos_a = F64(1.0)
                sin_a = F64(0.0)
                if r_new > F64(0.0):
                    cos_a = x_new / r_new
                    sin_a = y_new / r_new
                vr_new = vx_n1 * cos_a + vy_n1 * sin_a
                vt_new = -vx_n1 * sin_a + vy_n1 * cos_a
                vz_new = vz_n1
                z_new = zp + vbar_z * dt
            elif pusher_mode == 1:
                v = exact_angle_boris_wp(vx0, vy0, vz0, ex, ez, bx, bz, q_eff, mass, dt)
                x_new = rp + v[0] * dt
                y_new = v[1] * dt
                r_new = wp.sqrt(x_new * x_new + y_new * y_new)
                cos_a = F64(1.0)
                sin_a = F64(0.0)
                if r_new > F64(0.0):
                    cos_a = x_new / r_new
                    sin_a = y_new / r_new
                vr_new = v[0] * cos_a + v[1] * sin_a
                vt_new = -v[0] * sin_a + v[1] * cos_a
                vz_new = v[2]
                z_new = zp + vz_new * dt
            elif pusher_mode == 2:
                c_sub = F64(299792458.0)
                inv_c2_sub = F64(1.0) / (c_sub * c_sub)
                sp2_0 = vx0 * vx0 + vy0 * vy0 + vz0 * vz0
                gamma0 = F64(1.0) / wp.sqrt(F64(1.0) - sp2_0 * inv_c2_sub)
                b_mag0 = wp.sqrt(bx * bx + bz * bz)
                omega_dt = wp.abs(q_eff) * b_mag0 * wp.abs(dt) / (mass * gamma0)
                n_sub = wp.clamp(int(wp.ceil(omega_dt / max_sub_omega_ce_dt)), 1, max_substeps)
                dt_sub = dt / F64(n_sub)
                half_dt_sub = F64(0.5) * dt_sub
                rs = rp
                zs = zp
                vrs = vx0
                vts = vy0
                vzs = vz0
                xs = rs + vrs * half_dt_sub
                ys = vts * half_dt_sub
                r_tmp = wp.sqrt(xs * xs + ys * ys)
                ca = F64(1.0)
                sa = F64(0.0)
                if r_tmp > F64(0.0):
                    ca = xs / r_tmp
                    sa = ys / r_tmp
                vr_tmp = vrs * ca + vts * sa
                vt_tmp = -vrs * sa + vts * ca
                rs = r_tmp
                zs = zs + vzs * half_dt_sub
                vrs = vr_tmp
                vts = vt_tmp
                hit_b = 0
                if zs < z_min or zs >= z_max or rs >= r_max or (has_plume != 0 and zs >= z_exit and rs >= r_outer):
                    hit_b = 1
                else:
                    fi_0 = wp_stretched_cell_index_1d(rs, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                    jj_0 = wp_stretched_cell_index_1d(zs, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                    if plasma_cell[fi_0 * nz + jj_0] == 0:
                        hit_b = 1
                for ks in range(n_sub):
                    if hit_b != 0:
                        break
                    is_c = wp_stretched_cell_index_1d(rs, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                    js_c = wp_stretched_cell_index_1d(zs, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                    ss_c = wp.clamp((rs - r_nodes[is_c]) / dr_cells[is_c], F64(0.0), F64(1.0))
                    ts_c = wp.clamp((zs - z_nodes[js_c]) / dz_cells[js_c], F64(0.0), F64(1.0))
                    ns00 = is_c * stride + js_c
                    ns10 = ns00 + stride
                    ws00 = (F64(1.0) - ss_c) * (F64(1.0) - ts_c)
                    ws10 = ss_c * (F64(1.0) - ts_c)
                    ws01 = (F64(1.0) - ss_c) * ts_c
                    ws11 = ss_c * ts_c
                    bx_k = ws00 * b_r[ns00] + ws10 * b_r[ns10] + ws01 * b_r[ns00 + 1] + ws11 * b_r[ns10 + 1]
                    bz_k = ws00 * b_z[ns00] + ws10 * b_z[ns10] + ws01 * b_z[ns00 + 1] + ws11 * b_z[ns10 + 1]
                    if ec_gather != 0 or shape_order == 2:
                        ex_k = -((F64(1.0) - ts_c) * (phi[ns10] - phi[ns00]) + ts_c * (phi[ns10 + 1] - phi[ns00 + 1])) / dr_cells[is_c]
                        ez_k = -((F64(1.0) - ss_c) * (phi[ns00 + 1] - phi[ns00]) + ss_c * (phi[ns10 + 1] - phi[ns10])) / dz_cells[js_c]
                    else:
                        ex_k = ws00 * e_r[ns00] + ws10 * e_r[ns10] + ws01 * e_r[ns00 + 1] + ws11 * e_r[ns10 + 1]
                        ez_k = ws00 * e_z[ns00] + ws10 * e_z[ns10] + ws01 * e_z[ns00 + 1] + ws11 * e_z[ns10 + 1]
                    vk = exact_angle_boris_wp(vrs, vts, vzs, ex_k, ez_k, bx_k, bz_k, q_eff, mass, dt_sub)
                    vrs = vk[0]
                    vts = vk[1]
                    vzs = vk[2]
                    d_dt = dt_sub
                    if ks == n_sub - 1:
                        d_dt = half_dt_sub
                    xs = rs + vrs * d_dt
                    ys = vts * d_dt
                    r_tmp = wp.sqrt(xs * xs + ys * ys)
                    ca = F64(1.0)
                    sa = F64(0.0)
                    if r_tmp > F64(0.0):
                        ca = xs / r_tmp
                        sa = ys / r_tmp
                    vr_tmp = vrs * ca + vts * sa
                    vt_tmp = -vrs * sa + vts * ca
                    rs = r_tmp
                    zs = zs + vzs * d_dt
                    vrs = vr_tmp
                    vts = vt_tmp
                    if zs < z_min or zs >= z_max or rs >= r_max or (has_plume != 0 and zs >= z_exit and rs >= r_outer):
                        break
                    fi_s = wp_stretched_cell_index_1d(rs, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                    jj_s = wp_stretched_cell_index_1d(zs, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                    if plasma_cell[fi_s * nz + jj_s] == 0:
                        break
                r_new = rs
                z_new = zs
                vr_new = vrs
                vt_new = vts
                vz_new = vzs
            else:
                v = relativistic_boris(vx0, vy0, vz0, ex, ez, bx, bz, q_eff, mass, dt)
                x_new = rp + v[0] * dt
                y_new = v[1] * dt
                r_new = wp.sqrt(x_new * x_new + y_new * y_new)
                cos_a = F64(1.0)
                sin_a = F64(0.0)
                if r_new > F64(0.0):
                    cos_a = x_new / r_new
                    sin_a = y_new / r_new
                vr_new = v[0] * cos_a + v[1] * sin_a
                vt_new = -v[0] * sin_a + v[1] * cos_a
                vz_new = v[2]
                z_new = zp + vz_new * dt

            k_after = kinetic_energy(vr_new, vt_new, vz_new, mass_weight)
            work = k_after - k_before
            speed2 = vr_new * vr_new + vt_new * vt_new + vz_new * vz_new
            dpz = mass_weight * (vz_new - vz0)
            epz = q_eff * weight * w_p * dt * ez

            # Stretched-mesh boundary classification
            code = 0
            if z_new < z_min:
                code = 1
            elif z_new >= z_max:
                code = 2
            elif has_plume != 0 and z_new >= z_exit and r_new >= r_outer:
                code = 2
            else:
                if r_new >= r_max:
                    code = 3
                    if r_new >= r_max + dr_cells[nr - 1]:
                        code = 4
                else:
                    fi = wp_stretched_cell_index_1d(r_new, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                    jj = wp_stretched_cell_index_1d(z_new, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                    if plasma_cell[fi * nz + jj] == 0:
                        code = 3

            if code == 0:
                r[p] = r_new
                z[p] = z_new
                vr[p] = vr_new
                vt[p] = vt_new
                vz[p] = vz_new
            else:
                alive[p] = 0
                if code == 4:
                    wp.atomic_add(stats, 2, F64(1.0))
                else:
                    wp.atomic_add(stats, count_slot + code - 1, F64(1.0))
                    wp.atomic_add(stats, wcount_slot + code - 1, w_p)
                    wp.atomic_add(stats, energy_slot + code - 1, k_after)
                    wp.atomic_add(stats, pz_slot + code - 1, mass_weight * vz_new)
                    if code == 3 and has_plume != 0 and zp >= z_exit and r_new >= r_exit:
                        wp.atomic_add(stats, body_slot, w_p)
                    elif recycle_units > 0 and code != 2:
                        wp.atomic_add(recycle_cell, i * nz + j, wp.int64(wp.rint(F64(recycle_units) * w_p)))
                    if code == 3:
                        rc = wp.clamp(r_new, F64(0.0), r_max)
                        zc = wp.clamp(z_new, z_min, z_max)
                        ii = wp_stretched_cell_index_1d(rc, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                        jw = wp_stretched_cell_index_1d(zc, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                        ss = wp.clamp((rc - r_nodes[ii]) / dr_cells[ii], F64(0.0), F64(1.0))
                        tt = wp.clamp((zc - z_nodes[jw]) / dz_cells[jw], F64(0.0), F64(1.0))
                        m00 = ii * stride + jw
                        m10 = m00 + stride
                        m01 = m00 + 1
                        m11 = m10 + 1
                        a00 = F64(0.0)
                        a10 = F64(0.0)
                        a01 = F64(0.0)
                        a11 = F64(0.0)
                        if plasma_node[m00] != 0:
                            a00 = (F64(1.0) - ss) * (F64(1.0) - tt)
                        if plasma_node[m10] != 0:
                            a10 = ss * (F64(1.0) - tt)
                        if plasma_node[m01] != 0:
                            a01 = (F64(1.0) - ss) * tt
                        if plasma_node[m11] != 0:
                            a11 = ss * tt
                        total = a00 + a10 + a01 + a11
                        if total <= F64(0.0):
                            wp.atomic_add(stats, 2, F64(1.0))
                        else:
                            wall_hit[p] = 1
                            wp_wall = w_p * scale
                            wp.atomic_add(wall_accumulator, m00, wp.int64(wp.rint(a00 / total * wp_wall)) * q_sign_eff)
                            wp.atomic_add(wall_accumulator, m10, wp.int64(wp.rint(a10 / total * wp_wall)) * q_sign_eff)
                            wp.atomic_add(wall_accumulator, m01, wp.int64(wp.rint(a01 / total * wp_wall)) * q_sign_eff)
                            wp.atomic_add(wall_accumulator, m11, wp.int64(wp.rint(a11 / total * wp_wall)) * q_sign_eff)
                            if accumulate != 0:
                                wp.atomic_add(wall_columns, jw, w_p)
                                wp.atomic_add(wall_column_energy, jw, k_after)
                    elif code == 2:
                        if accumulate != 0:
                            if z_new >= z_max:
                                rc_e = wp.clamp(r_new, F64(0.0), r_max)
                                bin_index = wp_stretched_cell_index_1d(rc_e, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                                wp.atomic_add(exit_bins, bin_index, w_p)
                            else:
                                zc_s = wp.clamp(z_new, z_min, z_max)
                                side_index = wp_stretched_cell_index_1d(zc_s, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                                wp.atomic_add(side_bins, side_index, w_p)
                            if is_ion != 0:
                                theta = wp.degrees(wp.atan2(r_new, wp.max(z_new - z_exit, F64(0.0))))
                                wp.atomic_add(theta_bins, wp.clamp(int(theta * theta_scale), 0, THETA_BINS - 1), w_p)
                                energy_ev = k_after / (weight * w_p * F64(1.602176634e-19))
                                wp.atomic_add(iedf_bins, wp.clamp(int(energy_ev * iedf_scale), 0, IEDF_BINS - 1), w_p)

        block_work = wp.tile_sum(wp.tile(work))
        wp.tile_atomic_add(stats, block_work, offset=0)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=STATS_PZ_IMPULSE)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(epz)), offset=STATS_PZ_ELECTRIC)
        block_speed = wp.tile_extract(wp.tile_max(wp.tile(speed2)), 0)
        if p % wp.block_dim() == 0:
            wp.atomic_max(stats, 1, block_speed)

    # ------------------------------------------------------------------ Bohm / local ECDI
    @wp.kernel
    def bohm_stretched_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        seed_table: wp.array(dtype=wp.int32),
        counter: wp.array(dtype=wp.int32),
        b_r: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64),
        r_nodes: wp.array(dtype=F64),
        z_nodes: wp.array(dtype=F64),
        dr_cells: wp.array(dtype=F64),
        dz_cells: wp.array(dtype=F64),
        r_max: F64,
        z_min: F64,
        z_max: F64,
        r_kind: int,
        r_strength: F64,
        r_anchor: F64,
        z_kind: int,
        z_strength: F64,
        z_anchor: F64,
        nr: int,
        nz: int,
        alpha_dt_e_over_m: F64,
        stats: wp.array(dtype=F64),
        tally_slot: int,
        mass_weight: F64,
        mode: int,
        alpha_z: wp.array(dtype=F64),
        use_alpha_z: int,
        dt_e_over_m: F64,
        e_weight: wp.array(dtype=F64),
        weighted: int,
        alpha_2d: wp.array(dtype=F64),
        use_alpha_2d: int,
    ):
        """Stretched-mesh Bohm / local ECDI scattering gathering B and d_alpha_node in stretched coordinates."""

        p = wp.tid()
        hit = F64(0.0)
        dpz = F64(0.0)
        active = 0
        if p < slots[0]:
            if alive[p] != 0:
                active = 1
        if active != 0:
            rp = r[p]
            zp = z[p]
            i = wp_stretched_cell_index_1d(rp, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
            j = wp_stretched_cell_index_1d(zp, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
            s = wp.clamp((rp - r_nodes[i]) / dr_cells[i], F64(0.0), F64(1.0))
            t = wp.clamp((zp - z_nodes[j]) / dz_cells[j], F64(0.0), F64(1.0))
            stride = nz + 1
            n00 = i * stride + j
            w00 = (F64(1.0) - s) * (F64(1.0) - t)
            w10 = s * (F64(1.0) - t)
            w01 = (F64(1.0) - s) * t
            w11 = s * t
            bx = w00 * b_r[n00] + w10 * b_r[n00 + stride] + w01 * b_r[n00 + 1] + w11 * b_r[n00 + stride + 1]
            bz = w00 * b_z[n00] + w10 * b_z[n00 + stride] + w01 * b_z[n00 + 1] + w11 * b_z[n00 + stride + 1]
            rate_coeff = alpha_dt_e_over_m
            if use_alpha_2d != 0:
                alpha_local = (
                    w00 * alpha_2d[n00]
                    + w10 * alpha_2d[n00 + stride]
                    + w01 * alpha_2d[n00 + 1]
                    + w11 * alpha_2d[n00 + stride + 1]
                )
                rate_coeff = alpha_local * dt_e_over_m
            elif use_alpha_z != 0:
                alpha_local = (F64(1.0) - t) * alpha_z[j] + t * alpha_z[j + 1]
                rate_coeff = alpha_local * dt_e_over_m
            probability = F64(1.0) - wp.exp(-rate_coeff * wp.sqrt(bx * bx + bz * bz))
            seed = seed_table[SEED_STREAMS * counter[0] + 2]
            state = wp.rand_init(seed, p)
            u0 = F64(wp.randf(state))
            if u0 < probability:
                u1 = F64(wp.randf(state))
                if mode == 0:
                    speed = wp.sqrt(vr[p] * vr[p] + vt[p] * vt[p] + vz[p] * vz[p])
                    u2 = F64(wp.randf(state))
                    v = isotropic(speed, u1, u2)
                else:
                    v = rotate_about_field(vr[p], vt[p], vz[p], bx, bz, F64(6.283185307179586) * u1)
                w_p = e_weight[p] if weighted != 0 else F64(1.0)
                dpz = mass_weight * w_p * (v[2] - vz[p])
                vr[p] = v[0]
                vt[p] = v[1]
                vz[p] = v[2]
                hit = F64(1.0)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(hit)), offset=tally_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=STATS_PZ_COLLISIONS)

    # ------------------------------------------------------------------ MCC & spawn
    @wp.kernel
    def mcc_stretched_kernel(
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        seed_table: wp.array(dtype=wp.int32),
        counter: wp.array(dtype=wp.int32),
        probability: F64,
        nu_max: F64,
        neutral_density_ctrl: wp.array(dtype=F64),
        table: wp.array(dtype=F64),
        points: int,
        step_ev: F64,
        max_ev: F64,
        exc_thresholds: wp.array(dtype=F64),
        n_exc: int,
        exc_level_slot: int,
        threshold_ion: F64,
        b_ev: F64,
        ion_thermal: F64,
        ionize: wp.array(dtype=wp.int32),
        sec_vr: wp.array(dtype=F64),
        sec_vt: wp.array(dtype=F64),
        sec_vz: wp.array(dtype=F64),
        ion_vr: wp.array(dtype=F64),
        ion_vt: wp.array(dtype=F64),
        ion_vz: wp.array(dtype=F64),
        stats: wp.array(dtype=F64),
        tally_slot: int,
        flag_bound: int,
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        shape_cell: wp.array(dtype=F64),
        has_plume: int,
        z_exit: F64,
        r_nodes: wp.array(dtype=F64),
        z_nodes: wp.array(dtype=F64),
        r_max: F64,
        z_min: F64,
        z_max: F64,
        r_kind: int,
        r_strength: F64,
        r_anchor: F64,
        z_kind: int,
        z_strength: F64,
        z_anchor: F64,
        nr: int,
        nz: int,
        mass_weight: F64,
        ion_mass_weight: F64,
        ke_born_slot: int,
        pz_born_slot: int,
        spatial: int,
        density_cell: wp.array(dtype=F64),
        drift_r: wp.array(dtype=F64),
        drift_t: wp.array(dtype=F64),
        drift_z: wp.array(dtype=F64),
        thermal_cell: wp.array(dtype=F64),
        sink_iz: wp.array(dtype=wp.int64),
        sink_exc: wp.array(dtype=wp.int64),
        branching_units: wp.array(dtype=wp.int64),
        sink_unit: int,
        meta_on: int,
        meta_density_cell: wp.array(dtype=F64),
        meta_table: wp.array(dtype=F64),
        meta_points: int,
        meta_step_ev: F64,
        meta_max_ev: F64,
        meta_threshold: F64,
        meta_energy: F64,
        sink_miz: wp.array(dtype=wp.int64),
        sink_msuper: wp.array(dtype=wp.int64),
        stepwise_slot: int,
        superelastic_slot: int,
        e_weight: wp.array(dtype=F64),
        weighted: int,
    ):
        """Stretched-mesh null-collision electron MCC using exact stretched cell lookup."""

        p = wp.tid()
        if p < flag_bound:
            ionize[p] = 0
        candidate = F64(0.0)
        outcome = 4
        dpz = F64(0.0)
        plume_birth = F64(0.0)
        ke_born = F64(0.0)
        pz_born = F64(0.0)
        active = 0
        if p < slots[0]:
            if alive[p] != 0:
                active = 1
        if active != 0:
            seed = seed_table[SEED_STREAMS * counter[0]]
            state = wp.rand_init(seed, p)
            u0 = F64(wp.randf(state))
            if u0 < probability:
                candidate = F64(1.0)
                w_p = e_weight[p] if weighted != 0 else F64(1.0)
                vx = vr[p]
                vy = vt[p]
                vzp = vz[p]
                speed2 = vx * vx + vy * vy + vzp * vzp
                speed = wp.sqrt(speed2)
                m_e = F64(9.1093837139e-31)
                ev = F64(1.602176634e-19)
                energy = F64(0.5) * m_e * speed2 / ev
                neutral_density = neutral_density_ctrl[0]
                density = neutral_density
                cell = int(0)
                if has_plume != 0 or spatial != 0:
                    ci = wp_stretched_cell_index_1d(r[p], F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                    cj = wp_stretched_cell_index_1d(z[p], z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                    cell = ci * nz + cj
                if spatial != 0:
                    density = density_cell[cell]
                elif has_plume != 0:
                    density = neutral_density * shape_cell[cell]
                nu0 = density * sigma_lookup(table, points, step_ev, max_ev, energy, 0) * speed
                nu1 = F64(0.0)
                for k in range(n_exc):
                    nu_k = density * sigma_lookup(table, points, step_ev, max_ev, energy, 1 + k) * speed
                    if energy < exc_thresholds[k]:
                        nu_k = F64(0.0)
                    nu1 += nu_k
                nu2 = density * sigma_lookup(table, points, step_ev, max_ev, energy, 1 + n_exc) * speed
                if energy < threshold_ion:
                    nu2 = F64(0.0)
                selector = F64(wp.randf(state)) * nu_max
                c1 = nu0
                c2 = nu0 + nu1
                c3 = c2 + nu2
                c4 = c3
                c5 = c3
                if meta_on != 0:
                    n_m = meta_density_cell[cell]
                    nu_step = n_m * sigma_lookup(meta_table, meta_points, meta_step_ev, meta_max_ev, energy, 0) * speed
                    if energy < meta_threshold:
                        nu_step = F64(0.0)
                    nu_super = n_m * sigma_lookup(meta_table, meta_points, meta_step_ev, meta_max_ev, energy, 1) * speed
                    c4 = c3 + nu_step
                    c5 = c4 + nu_super
                u2 = F64(wp.randf(state))
                u3 = F64(wp.randf(state))
                if selector < c1:
                    v = isotropic(speed, u2, u3)
                    vr[p] = v[0]
                    vt[p] = v[1]
                    vz[p] = v[2]
                    outcome = 0
                elif selector < c2:
                    level = int(0)
                    if n_exc > 1:
                        acc = F64(c1)
                        chosen = int(-1)
                        for k in range(n_exc):
                            nu_k = density * sigma_lookup(table, points, step_ev, max_ev, energy, 1 + k) * speed
                            if energy < exc_thresholds[k]:
                                nu_k = F64(0.0)
                            acc += nu_k
                            if chosen < 0 and selector < acc:
                                chosen = k
                        if chosen < 0:
                            chosen = n_exc - 1
                        level = chosen
                        wp.atomic_add(stats, exc_level_slot + level, F64(1.0))
                    remaining = wp.max(energy - exc_thresholds[level], F64(0.0))
                    v = isotropic(wp.sqrt(F64(2.0) * remaining * ev / m_e), u2, u3)
                    vr[p] = v[0]
                    vt[p] = v[1]
                    vz[p] = v[2]
                    outcome = 1
                    if meta_on != 0:
                        wp.atomic_add(sink_exc, cell, wp.int64(wp.rint(F64(branching_units[level]) * w_p)))
                elif selector < c5:
                    if selector >= c4:
                        gained = energy + meta_energy
                        v = isotropic(wp.sqrt(F64(2.0) * gained * ev / m_e), u2, u3)
                        vr[p] = v[0]
                        vt[p] = v[1]
                        vz[p] = v[2]
                        outcome = 6
                        wp.atomic_add(sink_msuper, cell, wp.int64(wp.rint(F64(sink_unit) * w_p)))
                    else:
                        threshold = threshold_ion
                        if selector >= c3:
                            threshold = meta_threshold
                        available = wp.max(energy - threshold, F64(0.0))
                        u4 = F64(wp.randf(state))
                        secondary = b_ev * wp.tan(u4 * wp.atan(available / (F64(2.0) * b_ev)))
                        secondary = wp.clamp(secondary, F64(0.0), available)
                        primary = available - secondary
                        v = isotropic(wp.sqrt(F64(2.0) * primary * ev / m_e), u2, u3)
                        vr[p] = v[0]
                        vt[p] = v[1]
                        vz[p] = v[2]
                        u5 = F64(wp.randf(state))
                        u6 = F64(wp.randf(state))
                        sv = isotropic(wp.sqrt(F64(2.0) * secondary * ev / m_e), u5, u6)
                        sec_vr[p] = sv[0]
                        sec_vt[p] = sv[1]
                        sec_vz[p] = sv[2]
                        u7 = wp.max(F64(wp.randf(state)), F64(1.0e-30))
                        u8 = F64(wp.randf(state))
                        u9 = wp.max(F64(wp.randf(state)), F64(1.0e-30))
                        u10 = F64(wp.randf(state))
                        rad1 = wp.sqrt(F64(-2.0) * wp.log(u7))
                        rad2 = wp.sqrt(F64(-2.0) * wp.log(u9))
                        th = ion_thermal
                        ur_g = F64(0.0)
                        ut_g = F64(0.0)
                        uz_g = F64(0.0)
                        if spatial != 0:
                            ur_g = drift_r[cell]
                            ut_g = drift_t[cell]
                            uz_g = drift_z[cell]
                            if thermal_cell[cell] > F64(0.0):
                                th = thermal_cell[cell]
                        ivr = ur_g + th * rad1 * wp.cos(F64(6.283185307179586) * u8)
                        ivt = ut_g + th * rad1 * wp.sin(F64(6.283185307179586) * u8)
                        ivz = uz_g + th * rad2 * wp.cos(F64(6.283185307179586) * u10)
                        ion_vr[p] = ivr
                        ion_vt[p] = ivt
                        ion_vz[p] = ivz
                        ionize[p] = 1
                        outcome = 2
                        if selector >= c3:
                            outcome = 5
                            wp.atomic_add(sink_miz, cell, wp.int64(wp.rint(F64(sink_unit) * w_p)))
                        elif spatial != 0:
                            wp.atomic_add(sink_iz, cell, wp.int64(wp.rint(F64(sink_unit) * w_p)))
                        if has_plume != 0 and z[p] >= z_exit:
                            plume_birth = w_p
                        ke_born = kinetic_energy(ivr, ivt, ivz, ion_mass_weight * w_p)
                        pz_born = (ion_mass_weight * ivz + mass_weight * sv[2]) * w_p
                else:
                    outcome = 3
                if outcome != 3:
                    dpz = mass_weight * w_p * (vz[p] - vzp)
        e_flag = F64(0.0)
        x_flag = F64(0.0)
        i_flag = F64(0.0)
        n_flag = F64(0.0)
        s_flag = F64(0.0)
        q_flag = F64(0.0)
        if outcome == 0:
            e_flag = F64(1.0)
        elif outcome == 1:
            x_flag = F64(1.0)
        elif outcome == 2:
            i_flag = F64(1.0)
        elif outcome == 3:
            n_flag = F64(1.0)
        elif outcome == 5:
            i_flag = F64(1.0)
            s_flag = F64(1.0)
        elif outcome == 6:
            q_flag = F64(1.0)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(candidate)), offset=tally_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(e_flag)), offset=tally_slot + 1)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(x_flag)), offset=tally_slot + 2)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(i_flag)), offset=tally_slot + 3)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(n_flag)), offset=tally_slot + 4)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=STATS_PZ_COLLISIONS)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(plume_birth)), offset=STATS_ION_PLUME)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(ke_born)), offset=ke_born_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pz_born)), offset=pz_born_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(s_flag)), offset=stepwise_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(q_flag)), offset=superelastic_slot)

    @wp.kernel
    def spawn_stretched_kernel(
        ionize: wp.array(dtype=wp.int32),
        offsets: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        e_capacity: int,
        i_capacity: int,
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        sec_vr: wp.array(dtype=F64),
        sec_vt: wp.array(dtype=F64),
        sec_vz: wp.array(dtype=F64),
        ion_vr: wp.array(dtype=F64),
        ion_vt: wp.array(dtype=F64),
        ion_vz: wp.array(dtype=F64),
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
        e_vr: wp.array(dtype=F64),
        e_vt: wp.array(dtype=F64),
        e_vz: wp.array(dtype=F64),
        e_alive: wp.array(dtype=wp.int32),
        e_charge: wp.array(dtype=wp.int32),
        i_r: wp.array(dtype=F64),
        i_z: wp.array(dtype=F64),
        i_vr: wp.array(dtype=F64),
        i_vt: wp.array(dtype=F64),
        i_vz: wp.array(dtype=F64),
        i_alive: wp.array(dtype=wp.int32),
        i_charge: wp.array(dtype=wp.int32),
        stats: wp.array(dtype=F64),
        overflow_slot: int,
        r_nodes: wp.array(dtype=F64),
        z_nodes: wp.array(dtype=F64),
        dr_cells: wp.array(dtype=F64),
        dz_cells: wp.array(dtype=F64),
        r_max: F64,
        z_min: F64,
        z_max: F64,
        r_kind: int,
        r_strength: F64,
        r_anchor: F64,
        z_kind: int,
        z_strength: F64,
        z_anchor: F64,
        nr: int,
        nz: int,
        scale: F64,
        ion_accumulator: wp.array(dtype=wp.int64),
        accumulate: int,
        ionization_map: wp.array(dtype=F64),
        e_weight: wp.array(dtype=F64),
        i_weight: wp.array(dtype=F64),
        weighted: int,
    ):
        """Stretched-mesh ionization birth spawn + incremental born-ion fixed-point deposit."""

        p = wp.tid()
        if p >= slots[0] or ionize[p] == 0:
            return
        k = offsets[p]
        de = slots[0] + k
        di = slots[1] + k
        if de >= e_capacity or di >= i_capacity:
            wp.atomic_add(stats, overflow_slot, F64(1.0))
            return
        rp = r[p]
        zp = z[p]
        w_p = e_weight[p] if weighted != 0 else F64(1.0)
        e_r[de] = rp
        e_z[de] = zp
        e_vr[de] = sec_vr[p]
        e_vt[de] = sec_vt[p]
        e_vz[de] = sec_vz[p]
        e_alive[de] = 1
        e_charge[de] = 1
        e_weight[de] = w_p
        i_r[di] = rp
        i_z[di] = zp
        i_vr[di] = ion_vr[p]
        i_vt[di] = ion_vt[p]
        i_vz[di] = ion_vz[p]
        i_alive[di] = 1
        i_charge[di] = 1
        i_weight[di] = w_p
        i = wp_stretched_cell_index_1d(rp, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
        j = wp_stretched_cell_index_1d(zp, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
        s = wp_stretched_frac_1d(rp, F64(0.0), i, r_kind, r_strength, r_nodes, dr_cells)
        t = wp_stretched_frac_1d(zp, z_min, j, z_kind, z_strength, z_nodes, dz_cells)
        w00 = (F64(1.0) - s) * (F64(1.0) - t)
        w10 = s * (F64(1.0) - t)
        w01 = (F64(1.0) - s) * t
        w11 = s * t
        stride = nz + 1
        base = i * stride + j
        wp_scale = w_p * scale
        wp.atomic_add(ion_accumulator, base, wp.int64(wp.rint(w00 * wp_scale)))
        wp.atomic_add(ion_accumulator, base + stride, wp.int64(wp.rint(w10 * wp_scale)))
        wp.atomic_add(ion_accumulator, base + 1, wp.int64(wp.rint(w01 * wp_scale)))
        wp.atomic_add(ion_accumulator, base + stride + 1, wp.int64(wp.rint(w11 * wp_scale)))
        if accumulate != 0:
            wp.atomic_add(ionization_map, base, w00 * w_p)
            wp.atomic_add(ionization_map, base + stride, w10 * w_p)
            wp.atomic_add(ionization_map, base + 1, w01 * w_p)
            wp.atomic_add(ionization_map, base + stride + 1, w11 * w_p)

    # ------------------------------------------------------------------ Full Exact ECsim
    @wp.kernel
    def ecsim_prod_predict_and_cond_stretched_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        b_r: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64),
        r_nodes: wp.array(dtype=F64),
        z_nodes: wp.array(dtype=F64),
        dr_cells: wp.array(dtype=F64),
        dz_cells: wp.array(dtype=F64),
        r_max: F64,
        z_min: F64,
        z_max: F64,
        r_kind: int,
        r_strength: F64,
        r_anchor: F64,
        z_kind: int,
        z_strength: F64,
        z_anchor: F64,
        nr: int,
        nz: int,
        half_kick: F64,
        qw_theta_dt: F64,
        mass_coeff: F64,
        weight_mult: wp.array(dtype=F64),
        weighted: int,
        d_jhat_div: wp.array(dtype=F64),
        d_cond_r: wp.array(dtype=F64),
        d_cond_z: wp.array(dtype=F64),
    ):
        """Stretched-mesh ECsim implicit-midpoint predictor and effective edge conductances."""

        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        rp = r[p]
        zp = z[p]
        i = wp_stretched_cell_index_1d(rp, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
        j = wp_stretched_cell_index_1d(zp, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
        s = wp_stretched_frac_1d(rp, F64(0.0), i, r_kind, r_strength, r_nodes, dr_cells)
        t = wp_stretched_frac_1d(zp, z_min, j, z_kind, z_strength, z_nodes, dz_cells)
        stride = nz + 1
        n00 = i * stride + j
        n10 = n00 + stride
        n01 = n00 + 1
        n11 = n10 + 1

        w00 = (F64(1.0) - s) * (F64(1.0) - t)
        w10 = s * (F64(1.0) - t)
        w01 = (F64(1.0) - s) * t
        w11 = s * t
        br = w00 * b_r[n00] + w10 * b_r[n10] + w01 * b_r[n01] + w11 * b_r[n11]
        bz = w00 * b_z[n00] + w10 * b_z[n10] + w01 * b_z[n01] + w11 * b_z[n11]

        beta_r = half_kick * br
        beta_z = half_kick * bz
        inv_d = F64(1.0) / (F64(1.0) + beta_r * beta_r + beta_z * beta_z)
        a_rr = (F64(1.0) + beta_r * beta_r) * inv_d
        a_rt = beta_z * inv_d
        a_rz = (beta_r * beta_z) * inv_d
        a_zt = -beta_r * inv_d
        a_zz = (F64(1.0) + beta_z * beta_z) * inv_d

        vx0 = vr[p]
        vy0 = vt[p]
        vz0 = vz[p]
        vhat_r = a_rr * vx0 + a_rt * vy0 + a_rz * vz0
        vhat_z = a_rz * vx0 + a_zt * vy0 + a_zz * vz0

        inv_dr = F64(1.0) / dr_cells[i]
        inv_dz = F64(1.0) / dz_cells[j]
        gr00 = -(F64(1.0) - t) * inv_dr
        gr10 = (F64(1.0) - t) * inv_dr
        gr01 = -t * inv_dr
        gr11 = t * inv_dr
        gz00 = -(F64(1.0) - s) * inv_dz
        gz10 = -s * inv_dz
        gz01 = (F64(1.0) - s) * inv_dz
        gz11 = s * inv_dz

        w_p = weight_mult[p] if weighted != 0 else F64(1.0)
        jr = qw_theta_dt * w_p * vhat_r
        jz = qw_theta_dt * w_p * vhat_z
        wp.atomic_add(d_jhat_div, n00, gr00 * jr + gz00 * jz)
        wp.atomic_add(d_jhat_div, n10, gr10 * jr + gz10 * jz)
        wp.atomic_add(d_jhat_div, n01, gr01 * jr + gz01 * jz)
        wp.atomic_add(d_jhat_div, n11, gr11 * jr + gz11 * jz)

        wr = mass_coeff * w_p * a_rr * inv_dr * inv_dr
        wz = mass_coeff * w_p * a_zz * inv_dz * inv_dz
        wp.atomic_add(d_cond_r, i * stride + j, wr * (F64(1.0) - t))
        wp.atomic_add(d_cond_r, i * stride + (j + 1), wr * t)
        wp.atomic_add(d_cond_z, i * nz + j, wz * (F64(1.0) - s))
        wp.atomic_add(d_cond_z, (i + 1) * nz + j, wz * s)

    @wp.kernel
    def ecsim_prod_mass_matvec_stretched_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        b_r: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64),
        r_nodes: wp.array(dtype=F64),
        z_nodes: wp.array(dtype=F64),
        dr_cells: wp.array(dtype=F64),
        dz_cells: wp.array(dtype=F64),
        r_max: F64,
        z_min: F64,
        z_max: F64,
        r_kind: int,
        r_strength: F64,
        r_anchor: F64,
        z_kind: int,
        z_strength: F64,
        z_anchor: F64,
        nr: int,
        nz: int,
        half_kick: F64,
        mass_coeff: F64,
        phi: wp.array(dtype=F64),
        out: wp.array(dtype=F64),
    ):
        """Exact matrix-free particle mass-matrix contribution ``out += M_imp @ phi`` on a stretched mesh."""

        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        rp = r[p]
        zp = z[p]
        i = wp_stretched_cell_index_1d(rp, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
        j = wp_stretched_cell_index_1d(zp, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
        s = wp_stretched_frac_1d(rp, F64(0.0), i, r_kind, r_strength, r_nodes, dr_cells)
        t = wp_stretched_frac_1d(zp, z_min, j, z_kind, z_strength, z_nodes, dz_cells)
        stride = nz + 1
        n00 = i * stride + j
        n10 = n00 + stride
        n01 = n00 + 1
        n11 = n10 + 1

        w00 = (F64(1.0) - s) * (F64(1.0) - t)
        w10 = s * (F64(1.0) - t)
        w01 = (F64(1.0) - s) * t
        w11 = s * t
        br = w00 * b_r[n00] + w10 * b_r[n10] + w01 * b_r[n01] + w11 * b_r[n11]
        bz = w00 * b_z[n00] + w10 * b_z[n10] + w01 * b_z[n01] + w11 * b_z[n11]

        beta_r = half_kick * br
        beta_z = half_kick * bz
        inv_d = F64(1.0) / (F64(1.0) + beta_r * beta_r + beta_z * beta_z)
        a_rr = (F64(1.0) + beta_r * beta_r) * inv_d
        a_rz = (beta_r * beta_z) * inv_d
        a_zz = (F64(1.0) + beta_z * beta_z) * inv_d

        inv_dr = F64(1.0) / dr_cells[i]
        inv_dz = F64(1.0) / dz_cells[j]
        gr00 = -(F64(1.0) - t) * inv_dr
        gr10 = (F64(1.0) - t) * inv_dr
        gr01 = -t * inv_dr
        gr11 = t * inv_dr
        gz00 = -(F64(1.0) - s) * inv_dz
        gz10 = -s * inv_dz
        gz01 = (F64(1.0) - s) * inv_dz
        gz11 = s * inv_dz

        p00 = phi[n00]
        p10 = phi[n10]
        p01 = phi[n01]
        p11 = phi[n11]
        gr_phi = gr00 * p00 + gr10 * p10 + gr01 * p01 + gr11 * p11
        gz_phi = gz00 * p00 + gz10 * p10 + gz01 * p01 + gz11 * p11

        wr = mass_coeff * (a_rr * gr_phi + a_rz * gz_phi)
        wz = mass_coeff * (a_rz * gr_phi + a_zz * gz_phi)
        wp.atomic_add(out, n00, gr00 * wr + gz00 * wz)
        wp.atomic_add(out, n10, gr10 * wr + gz10 * wz)
        wp.atomic_add(out, n01, gr01 * wr + gz01 * wz)
        wp.atomic_add(out, n11, gr11 * wr + gz11 * wz)


__all__ = ["StretchedDeviceMesh"]
if wp is not None:
    __all__.extend(
        [
            "bohm_stretched_kernel",
            "deposit_cic_stretched_kernel",
            "deposit_moment_stretched_kernel",
            "deposit_tsc_stretched_kernel",
            "ecsim_prod_mass_matvec_stretched_kernel",
            "ecsim_prod_predict_and_cond_stretched_kernel",
            "efield_stretched_kernel",
            "mcc_stretched_kernel",
            "push_stretched_kernel",
            "spawn_stretched_kernel",
            "wp_stretched_tsc_spacing_1d",
        ]
    )
