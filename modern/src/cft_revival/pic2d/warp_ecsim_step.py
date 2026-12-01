"""GPU/Warp production Full Exact ECsim predictor & field-solve driver for ``WarpBackend``.

Provides the device-resident implicit-midpoint ECsim kernels and driver that plug
directly into ``WarpBackend.step``:

1. ``ecsim_predict_and_cond_kernel`` — single pass over alive electrons computing:
   * exact inverse Boris rotation tensor ``alpha_p(beta_p)``,
   * predicted midpoint velocity ``v_hat = alpha_p @ v^n``,
   * predicted midpoint current divergence ``theta * dt * q_e * W * G_p^T v_hat``
     accumulated into ``d_jhat_div`` (anchored to ``masks.charge_to_source``), and
   * magnetically-weighted SPD effective edge conductances ``(cond_r_eff, cond_z_eff)``
     spectrally equivalent to ``A_vac + M_imp`` (automatically capturing magnetic
     suppression ``alpha_rr = (1 + beta_r^2)/(1 + |beta|^2)``).
2. ``WarpProductionECsim`` — combines the exact Gauss-law charge anchor
   ``(q_e + q_i) * ratio + surface`` with the predicted midpoint current divergence
   ``d_jhat_div`` and solves for ``phi^{n+theta}`` using either:
   * CUDA-graphed ``WarpECsimMG`` (on-device Galerkin rebuild + 4-iter MG-PCG blocks,
     zero host sync per iteration), or
   * exact particle-level matrix-free ``M_imp`` Flexible-PCG preconditioned by
     CUDA-graphed ``WarpECsimMG`` (``ecsim_solver="mass-matrix"``).
"""

from __future__ import annotations

from math import ceil, isfinite, log10, sqrt
from typing import Any

import numpy as np

from .mesh import MeshMasks
from .models import (
    BoundaryPotentials,
    PIC2DConvergenceError,
    PIC2DDeviceError,
    PoissonConfig2D,
)
from .poisson import boundary_potential_array
from .warp_poisson_ecsim_mg import (
    ECsimMGConfig,
    WarpECsimMG,
    ecsim_mg_axpy_f64_kernel,
    ecsim_mg_matvec_all_kernel,
    ecsim_mg_rhs_with_boundary_kernel,
    ecsim_mg_sub_f64_kernel,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


if wp is not None:
    F64 = wp.float64

    @wp.kernel
    def ecsim_prod_predict_and_cond_kernel(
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
        dr: F64,
        dz: F64,
        z_min: F64,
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
        """Accumulate implicit-midpoint predicted current divergence and effective conductances."""

        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        fr = r[p] / dr
        fz = (z[p] - z_min) / dz
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = wp.clamp(fr - F64(i), F64(0.0), F64(1.0))
        t = wp.clamp(fz - F64(j), F64(0.0), F64(1.0))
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

        inv_dr = F64(1.0) / dr
        inv_dz = F64(1.0) / dz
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
    def ecsim_prod_mass_matvec_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        b_r: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64),
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        half_kick: F64,
        mass_coeff: F64,
        phi: wp.array(dtype=F64),
        out: wp.array(dtype=F64),
    ):
        """Exact matrix-free particle mass-matrix contribution ``out += M_imp @ phi``."""

        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        fr = r[p] / dr
        fz = (z[p] - z_min) / dz
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = wp.clamp(fr - F64(i), F64(0.0), F64(1.0))
        t = wp.clamp(fz - F64(j), F64(0.0), F64(1.0))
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

        inv_dr = F64(1.0) / dr
        inv_dz = F64(1.0) / dz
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

    @wp.kernel
    def ecsim_prod_source_kernel(
        q_e: wp.array(dtype=F64),
        q_i: wp.array(dtype=F64),
        ratio: wp.array(dtype=F64),
        surface: wp.array(dtype=F64),
        jhat_div: wp.array(dtype=F64),
        source_out: wp.array(dtype=F64),
    ):
        """Form open-boundary Gauss-anchored ECsim RHS source on all nodes."""

        n = wp.tid()
        source_out[n] = (q_e[n] + q_i[n] + jhat_div[n]) * ratio[n] + surface[n]

    @wp.kernel
    def ecsim_prod_mask_unknown_kernel(
        unknown: wp.array(dtype=wp.int32),
        buf: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if unknown[n] == 0:
            buf[n] = F64(0.0)


class WarpProductionECsim:
    """Device-resident Full Exact ECsim & MG-accelerated Modified-Poisson solver for ``WarpBackend``."""

    def __init__(
        self,
        masks: MeshMasks,
        potentials: BoundaryPotentials,
        poisson_config: PoissonConfig2D,
        device: Any,
        *,
        exact_ecsim: bool,
        implicit_theta: float = 0.5,
        use_mass_matrix: bool = False,
        use_graph: bool = True,
        fixed_iterations: int | None = None,
        precond_update_interval: int = 5,
    ) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        self.masks = masks
        self.device = device
        self.exact_ecsim = bool(exact_ecsim)
        self.implicit_theta = float(implicit_theta)
        self.use_mass_matrix = bool(use_mass_matrix) and self.exact_ecsim
        self.precond_update_interval = max(1, int(precond_update_interval))
        if fixed_iterations is None:
            rel_tol = max(float(poisson_config.relative_tolerance), 1.0e-15)
            # Each FP32-V-cycle-preconditioned FP64 CG iteration reduces residual ~1.75 decades
            self.fixed_iterations = max(3, min(8, int(ceil(-log10(rel_tol) / 1.75))))
        else:
            self.fixed_iterations = max(1, int(fixed_iterations))
        self.polish_count = 0
        self.last_verified_residual = 0.0
        self.last_verified_tolerance = 0.0
        self.nr, self.nz = masks.grid.cell_shape
        self.node_count = int(np.prod(masks.grid.node_shape))

        mg_cfg = ECsimMGConfig(
            relative_tolerance=poisson_config.relative_tolerance,
            absolute_tolerance=poisson_config.absolute_tolerance,
            max_iterations=min(max(poisson_config.max_iterations, 40), 200),
            pre_sweeps=2,
            post_sweeps=2,
            smoother="rbgs",
            solver_mode="fcg",
        )
        self.mg = WarpECsimMG(
            masks,
            device,
            mg_cfg,
            use_graph=use_graph,
            device_coarsest=True,
            coarsest_gs_sweeps=24,
            block_iterations=4,
        )
        self.d_base_cond_r = wp.array(
            np.ascontiguousarray(masks.cond_r, dtype=np.float64).ravel(), dtype=wp.float64, device=device
        )
        self.d_base_cond_z = wp.array(
            np.ascontiguousarray(masks.cond_z, dtype=np.float64).ravel(), dtype=wp.float64, device=device
        )
        self.d_plasma_cond_r = wp.array(
            np.ascontiguousarray(masks.plasma_cond_r, dtype=np.float64).ravel(), dtype=wp.float64, device=device
        )
        self.d_plasma_cond_z = wp.array(
            np.ascontiguousarray(masks.plasma_cond_z, dtype=np.float64).ravel(), dtype=wp.float64, device=device
        )
        self.d_plasma_node = wp.array(
            np.ascontiguousarray(masks.plasma_node, dtype=np.int32).ravel(), dtype=wp.int32, device=device
        )
        inv_vol = np.zeros(masks.grid.node_shape, dtype=np.float64)
        inv_vol[masks.plasma_node] = 1.0 / masks.shape_volume_m3[masks.plasma_node]
        self.d_inv_shape_vol = wp.array(inv_vol.ravel(), dtype=wp.float64, device=device)
        self.d_chi = wp.zeros(self.node_count, dtype=wp.float64, device=device)
        self.d_cond_r_eff = wp.zeros(masks.cond_r.size, dtype=wp.float64, device=device)
        self.d_cond_z_eff = wp.zeros(masks.cond_z.size, dtype=wp.float64, device=device)
        self.d_boundary = wp.array(
            np.ascontiguousarray(boundary_potential_array(masks, potentials), dtype=np.float64).ravel(),
            dtype=wp.float64,
            device=device,
        )
        self.d_jhat_div = wp.zeros(self.node_count, dtype=wp.float64, device=device)
        self.d_source = wp.zeros(self.node_count, dtype=wp.float64, device=device)
        self.d_ratio_one = wp.ones(self.node_count, dtype=wp.float64, device=device)
        self._has_warm_start = False
        self._stretched_mesh: Any = None
        if getattr(masks, "stretched_grid", None) is not None:
            from .warp_stretched_kernels import StretchedDeviceMesh

            self._stretched_mesh = StretchedDeviceMesh.from_stretched_grid(masks.stretched_grid, device)

    def reset_warm_start(self) -> None:
        self._has_warm_start = False
        self.mg.d_x.zero_()

    def seed_warm_start_from_phi(self, phi_dev: Any) -> None:
        """Seed ``self.mg.d_x`` interior unknowns from an existing potential array (e.g. checkpoint)."""

        wp.copy(self.mg.d_x, phi_dev)
        # Zero Dirichlet nodes in d_x so A * d_x matches interior-unknown convention
        wp.launch(
            ecsim_mg_sub_f64_kernel,
            dim=self.node_count,
            inputs=[self.mg.d_x, self.d_jhat_div, self.mg.unknown, self.mg.d_x],
            device=self.device,
        )
        self._has_warm_start = True

    def solve_modified_mg_sequence(
        self,
        q_e: Any,
        q_i: Any,
        ratio: Any,
        surface: Any,
        chi_scale: float,
        phi_out: Any,
        *,
        update_precond: bool = True,
    ) -> None:
        """Graph-capturable zero-sync fixed-cycle ECsim-MG solve (raw launches, warm-started).

        Writes directly into ``self.mg.d_cond_r/z`` (exact FP64 operator every step),
        optionally refreshes FP32 Galerkin preconditioner stencils on GPU, runs
        ``self.fixed_iterations`` warm-started MG-PCG iterations in FP64 with FP32
        V-cycle preconditioning, and writes full ``phi_out`` with Dirichlet boundaries.
        """

        from .warp_backend import (
            apply_dirichlet_kernel,
            ecsim_chi_kernel,
            ecsim_cond_r_kernel,
            ecsim_cond_z_kernel,
        )

        dev = self.device
        wp.launch(
            ecsim_chi_kernel,
            dim=self.node_count,
            inputs=[q_e, self.d_inv_shape_vol, self.d_plasma_node, float(chi_scale), self.d_chi],
            device=dev,
        )
        wp.launch(
            ecsim_cond_r_kernel,
            dim=self.masks.cond_r.size,
            inputs=[self.d_base_cond_r, self.d_plasma_cond_r, self.d_chi, self.nz, self.mg.d_cond_r],
            device=dev,
        )
        wp.launch(
            ecsim_cond_z_kernel,
            dim=self.masks.cond_z.size,
            inputs=[self.d_base_cond_z, self.d_plasma_cond_z, self.d_chi, self.nz, self.mg.d_cond_z],
            device=dev,
        )
        if update_precond:
            self.mg._update_operator_device_sequence()
        wp.launch(
            ecsim_prod_source_kernel,
            dim=self.node_count,
            inputs=[q_e, q_i, ratio, surface, self.d_jhat_div, self.d_source],
            device=dev,
        )
        wp.launch(
            ecsim_mg_matvec_all_kernel,
            dim=self.node_count,
            inputs=[self.d_boundary, self.mg.d_cond_r, self.mg.d_cond_z, self.nr, self.nz, self.mg.d_ax],
            device=dev,
        )
        wp.launch(
            ecsim_mg_rhs_with_boundary_kernel,
            dim=self.node_count,
            inputs=[self.d_source, self.mg.d_ax, self.mg.unknown, self.mg.d_rhs],
            device=dev,
        )
        self.mg._init_pcg_sequence()
        self.mg._fixed_pcg_sequence(self.fixed_iterations)
        wp.launch(
            apply_dirichlet_kernel,
            dim=self.node_count,
            inputs=[self.mg.d_x, self.d_boundary, self.mg.unknown, phi_out],
            device=dev,
        )

    def solve_exact_ecsim_mg_sequence(
        self,
        electrons: Any,
        slots: Any,
        e_dim: int,
        b_r: Any,
        b_z: Any,
        q_e: Any,
        q_i: Any,
        ratio: Any,
        surface: Any,
        charge_c: float,
        mass_kg: float,
        macro_weight: float,
        dt_s: float,
        phi_out: Any,
        *,
        weighted: bool = False,
        update_precond: bool = True,
    ) -> None:
        """Graph-capturable zero-sync Full Exact ECsim solve (anisotropic magnetized predictor + MG-PCG)."""

        from .warp_backend import apply_dirichlet_kernel

        dev = self.device
        grid = self.masks.grid
        theta = self.implicit_theta
        half_kick = charge_c * dt_s / (2.0 * mass_kg)
        qw_theta_dt = charge_c * macro_weight * theta * dt_s
        mass_coeff = (0.5 * theta * dt_s * dt_s) * (charge_c * charge_c * macro_weight / mass_kg)

        self.d_jhat_div.zero_()
        wp.copy(self.mg.d_cond_r, self.d_base_cond_r)
        wp.copy(self.mg.d_cond_z, self.d_base_cond_z)
        if e_dim > 0:
            if self._stretched_mesh is not None:
                from .warp_stretched_kernels import ecsim_prod_predict_and_cond_stretched_kernel

                sm = self._stretched_mesh
                wp.launch(
                    ecsim_prod_predict_and_cond_stretched_kernel,
                    dim=e_dim,
                    inputs=[
                        electrons.r,
                        electrons.z,
                        electrons.vr,
                        electrons.vt,
                        electrons.vz,
                        electrons.alive_flags,
                        slots,
                        0,
                        b_r,
                        b_z,
                        sm.r_nodes,
                        sm.z_nodes,
                        sm.dr_cells,
                        sm.dz_cells,
                        sm.r_max,
                        sm.z_min,
                        sm.z_max,
                        sm.r_kind,
                        sm.r_strength,
                        sm.r_anchor,
                        sm.z_kind,
                        sm.z_strength,
                        sm.z_anchor,
                        self.nr,
                        self.nz,
                        half_kick,
                        qw_theta_dt,
                        mass_coeff,
                        electrons.weight_mult,
                        1 if weighted else 0,
                        self.d_jhat_div,
                        self.mg.d_cond_r,
                        self.mg.d_cond_z,
                    ],
                    device=dev,
                )
            else:
                wp.launch(
                    ecsim_prod_predict_and_cond_kernel,
                    dim=e_dim,
                    inputs=[
                        electrons.r,
                        electrons.z,
                        electrons.vr,
                        electrons.vt,
                        electrons.vz,
                        electrons.alive_flags,
                        slots,
                        0,
                        b_r,
                        b_z,
                        grid.dr_m,
                        grid.dz_m,
                        grid.geometry.z_min_m,
                        self.nr,
                        self.nz,
                        half_kick,
                        qw_theta_dt,
                        mass_coeff,
                        electrons.weight_mult,
                        1 if weighted else 0,
                        self.d_jhat_div,
                        self.mg.d_cond_r,
                        self.mg.d_cond_z,
                    ],
                    device=dev,
                )
        if update_precond:
            self.mg._update_operator_device_sequence()
        wp.launch(
            ecsim_prod_source_kernel,
            dim=self.node_count,
            inputs=[q_e, q_i, ratio, surface, self.d_jhat_div, self.d_source],
            device=dev,
        )
        wp.launch(
            ecsim_mg_matvec_all_kernel,
            dim=self.node_count,
            inputs=[self.d_boundary, self.mg.d_cond_r, self.mg.d_cond_z, self.nr, self.nz, self.mg.d_ax],
            device=dev,
        )
        wp.launch(
            ecsim_mg_rhs_with_boundary_kernel,
            dim=self.node_count,
            inputs=[self.d_source, self.mg.d_ax, self.mg.unknown, self.mg.d_rhs],
            device=dev,
        )
        self.mg._init_pcg_sequence()
        self.mg._fixed_pcg_sequence(self.fixed_iterations)
        wp.launch(
            apply_dirichlet_kernel,
            dim=self.node_count,
            inputs=[self.mg.d_x, self.d_boundary, self.mg.unknown, phi_out],
            device=dev,
        )

    def queue_residual_check(self) -> None:
        """Queue device-side FP64 true residual computation before a host sync."""

        self.mg._queue_true_residual_sequence()

    def verify(self, phi_out: Any) -> tuple[float, float]:
        """Verify true FP64 residual at sync; self-heal polish via full solve if above tolerance."""

        scalars = self.mg.d_scalars.numpy()
        rhs_norm = float(np.sqrt(max(float(scalars[6]), 0.0)))
        true_res = float(np.sqrt(max(float(scalars[5]), 0.0)))
        tol = max(self.mg.config.absolute_tolerance, self.mg.config.relative_tolerance * rhs_norm)
        if not np.isfinite(true_res):
            raise PIC2DConvergenceError("WarpProductionECsim fixed-cycle residual became nonfinite")
        if true_res > tol:
            # Refresh preconditioner to exact current operator before self-healing polish
            self.mg._update_operator_device_sequence()
            _, true_res, tol = self.mg.solve_device(
                self.d_source, self.d_boundary, phi_out, warm_start=True
            )
            self.polish_count += 1
        self.last_verified_residual = true_res
        self.last_verified_tolerance = tol
        return true_res, tol

    def solve_modified_mg(
        self,
        q_e: Any,
        q_i: Any,
        ratio: Any,
        surface: Any,
        chi_scale: float,
        phi_out: Any,
    ) -> tuple[int, float, float]:
        """Solve Barnes/ECsim modified Poisson on GPU via CUDA-graphed ``WarpECsimMG``."""

        from .warp_backend import (
            apply_dirichlet_kernel,
            ecsim_chi_kernel,
            ecsim_cond_r_kernel,
            ecsim_cond_z_kernel,
        )

        dev = self.device
        wp.launch(
            ecsim_chi_kernel,
            dim=self.node_count,
            inputs=[q_e, self.d_inv_shape_vol, self.d_plasma_node, float(chi_scale), self.d_chi],
            device=dev,
        )
        wp.launch(
            ecsim_cond_r_kernel,
            dim=self.masks.cond_r.size,
            inputs=[self.d_base_cond_r, self.d_plasma_cond_r, self.d_chi, self.nz, self.d_cond_r_eff],
            device=dev,
        )
        wp.launch(
            ecsim_cond_z_kernel,
            dim=self.masks.cond_z.size,
            inputs=[self.d_base_cond_z, self.d_plasma_cond_z, self.d_chi, self.nz, self.d_cond_z_eff],
            device=dev,
        )
        self.mg.update_operator_device(self.d_cond_r_eff, self.d_cond_z_eff)
        self.d_jhat_div.zero_()
        wp.launch(
            ecsim_prod_source_kernel,
            dim=self.node_count,
            inputs=[q_e, q_i, ratio, surface, self.d_jhat_div, self.d_source],
            device=dev,
        )
        iters, res, tol = self.mg.solve_device(
            self.d_source, self.d_boundary, phi_out, warm_start=self._has_warm_start
        )
        self._has_warm_start = True
        return iters, res, tol

    def solve_exact_ecsim(
        self,
        electrons: Any,
        slots: Any,
        e_dim: int,
        b_r: Any,
        b_z: Any,
        q_e: Any,
        q_i: Any,
        ratio: Any,
        surface: Any,
        charge_c: float,
        mass_kg: float,
        macro_weight: float,
        dt_s: float,
        phi_out: Any,
        *,
        weighted: bool = False,
    ) -> tuple[int, float, float]:
        """Solve Full Exact ECsim implicit-midpoint field system for ``phi^{n+theta}`` on GPU."""

        dev = self.device
        grid = self.masks.grid
        theta = self.implicit_theta
        half_kick = charge_c * dt_s / (2.0 * mass_kg)
        qw_theta_dt = charge_c * macro_weight * theta * dt_s
        mass_coeff = (0.5 * theta * dt_s * dt_s) * (charge_c * charge_c * macro_weight / mass_kg)

        self.d_jhat_div.zero_()
        wp.copy(self.d_cond_r_eff, self.d_base_cond_r)
        wp.copy(self.d_cond_z_eff, self.d_base_cond_z)
        if e_dim > 0:
            if self._stretched_mesh is not None:
                from .warp_stretched_kernels import ecsim_prod_predict_and_cond_stretched_kernel

                sm = self._stretched_mesh
                wp.launch(
                    ecsim_prod_predict_and_cond_stretched_kernel,
                    dim=e_dim,
                    inputs=[
                        electrons.r,
                        electrons.z,
                        electrons.vr,
                        electrons.vt,
                        electrons.vz,
                        electrons.alive_flags,
                        slots,
                        0,
                        b_r,
                        b_z,
                        sm.r_nodes,
                        sm.z_nodes,
                        sm.dr_cells,
                        sm.dz_cells,
                        sm.r_max,
                        sm.z_min,
                        sm.z_max,
                        sm.r_kind,
                        sm.r_strength,
                        sm.r_anchor,
                        sm.z_kind,
                        sm.z_strength,
                        sm.z_anchor,
                        self.nr,
                        self.nz,
                        half_kick,
                        qw_theta_dt,
                        mass_coeff,
                        electrons.weight_mult,
                        1 if weighted else 0,
                        self.d_jhat_div,
                        self.d_cond_r_eff,
                        self.d_cond_z_eff,
                    ],
                    device=dev,
                )
            else:
                wp.launch(
                    ecsim_prod_predict_and_cond_kernel,
                    dim=e_dim,
                    inputs=[
                        electrons.r,
                        electrons.z,
                        electrons.vr,
                        electrons.vt,
                        electrons.vz,
                        electrons.alive_flags,
                        slots,
                        0,
                        b_r,
                        b_z,
                        grid.dr_m,
                        grid.dz_m,
                        grid.geometry.z_min_m,
                        self.nr,
                        self.nz,
                        half_kick,
                        qw_theta_dt,
                        mass_coeff,
                        electrons.weight_mult,
                        1 if weighted else 0,
                        self.d_jhat_div,
                        self.d_cond_r_eff,
                        self.d_cond_z_eff,
                    ],
                    device=dev,
                )

        self.mg.update_operator_device(self.d_cond_r_eff, self.d_cond_z_eff)
        wp.launch(
            ecsim_prod_source_kernel,
            dim=self.node_count,
            inputs=[q_e, q_i, ratio, surface, self.d_jhat_div, self.d_source],
            device=dev,
        )

        if not self.use_mass_matrix:
            iters, res, tol = self.mg.solve_device(
                self.d_source, self.d_boundary, phi_out, warm_start=self._has_warm_start
            )
            self._has_warm_start = True
            return iters, res, tol

        # Exact matrix-free particle M_imp Flexible-PCG preconditioned by CUDA-graphed WarpECsimMG
        return self._solve_exact_mass_matrix_fcg(
            electrons, slots, e_dim, b_r, b_z, half_kick, mass_coeff, phi_out
        )

    def _apply_exact_op(
        self,
        vec_in: Any,
        vec_out: Any,
        electrons: Any,
        slots: Any,
        e_dim: int,
        b_r: Any,
        b_z: Any,
        half_kick: float,
        mass_coeff: float,
        mask_unknown: bool,
    ) -> None:
        dev = self.device
        grid = self.masks.grid
        wp.launch(
            ecsim_mg_matvec_all_kernel,
            dim=self.node_count,
            inputs=[vec_in, self.d_base_cond_r, self.d_base_cond_z, self.nr, self.nz, vec_out],
            device=dev,
        )
        if e_dim > 0:
            if self._stretched_mesh is not None:
                from .warp_stretched_kernels import ecsim_prod_mass_matvec_stretched_kernel

                sm = self._stretched_mesh
                wp.launch(
                    ecsim_prod_mass_matvec_stretched_kernel,
                    dim=e_dim,
                    inputs=[
                        electrons.r,
                        electrons.z,
                        electrons.alive_flags,
                        slots,
                        0,
                        b_r,
                        b_z,
                        sm.r_nodes,
                        sm.z_nodes,
                        sm.dr_cells,
                        sm.dz_cells,
                        sm.r_max,
                        sm.z_min,
                        sm.z_max,
                        sm.r_kind,
                        sm.r_strength,
                        sm.r_anchor,
                        sm.z_kind,
                        sm.z_strength,
                        sm.z_anchor,
                        self.nr,
                        self.nz,
                        half_kick,
                        mass_coeff,
                        vec_in,
                        vec_out,
                    ],
                    device=dev,
                )
            else:
                wp.launch(
                    ecsim_prod_mass_matvec_kernel,
                    dim=e_dim,
                    inputs=[
                        electrons.r,
                        electrons.z,
                        electrons.alive_flags,
                        slots,
                        0,
                        b_r,
                        b_z,
                        grid.dr_m,
                        grid.dz_m,
                        grid.geometry.z_min_m,
                        self.nr,
                        self.nz,
                        half_kick,
                        mass_coeff,
                        vec_in,
                        vec_out,
                    ],
                    device=dev,
                )
        if mask_unknown:
            wp.launch(
                ecsim_prod_mask_unknown_kernel,
                dim=self.node_count,
                inputs=[self.mg.unknown, vec_out],
                device=dev,
            )

    def _solve_exact_mass_matrix_fcg(
        self,
        electrons: Any,
        slots: Any,
        e_dim: int,
        b_r: Any,
        b_z: Any,
        half_kick: float,
        mass_coeff: float,
        phi_out: Any,
    ) -> tuple[int, float, float]:
        from .warp_backend import apply_dirichlet_kernel

        mg = self.mg
        dev = self.device
        # Boundary lift: rhs = source - (A_vac + M_imp) * boundary
        self._apply_exact_op(
            self.d_boundary, mg.d_ax, electrons, slots, e_dim, b_r, b_z, half_kick, mass_coeff, False
        )
        wp.launch(
            ecsim_mg_sub_f64_kernel,
            dim=self.node_count,
            inputs=[self.d_source, mg.d_ax, mg.unknown, mg.d_rhs],
            device=dev,
        )
        if not self._has_warm_start:
            mg.d_x.zero_()
        rhs_norm = sqrt(max(mg._dot_f64(mg.d_rhs, mg.d_rhs), 0.0))
        tolerance = max(mg.config.absolute_tolerance, mg.config.relative_tolerance * rhs_norm)
        self._apply_exact_op(
            mg.d_x, mg.d_ax, electrons, slots, e_dim, b_r, b_z, half_kick, mass_coeff, True
        )
        wp.launch(
            ecsim_mg_sub_f64_kernel,
            dim=self.node_count,
            inputs=[mg.d_rhs, mg.d_ax, mg.unknown, mg.d_r],
            device=dev,
        )
        mg._dot_to_slot(mg.d_r, mg.d_r, 5)
        true_res = sqrt(max(float(mg.d_scalars.numpy()[5]), 0.0))
        iterations = 0
        window = mg.config.fcg_window
        ring = mg._ring
        restarts = 0
        while true_res > tolerance and iterations < mg.config.max_iterations and restarts <= 3:
            hist_len = 0
            d_hist: list[float] = []
            while iterations < mg.config.max_iterations:
                iterations += 1
                mg._dot_to_slot(mg.d_r, mg.d_r, 5)
                mg._precondition_from_slot_raw(mg.d_r, mg.d_z, 5)
                slot_idx = hist_len % ring
                p_cur = mg._p_bufs[slot_idx]
                q_cur = mg._q_bufs[slot_idx]
                wp.copy(p_cur, mg.d_z)
                active_hist = min(hist_len, window)
                for h in range(active_hist):
                    idx = (hist_len - active_hist + h) % ring
                    beta = -mg._dot_f64(mg.d_z, mg._q_bufs[idx]) / d_hist[h]
                    wp.launch(
                        ecsim_mg_axpy_f64_kernel,
                        dim=self.node_count,
                        inputs=[p_cur, beta, mg._p_bufs[idx]],
                        device=dev,
                    )
                self._apply_exact_op(
                    p_cur, q_cur, electrons, slots, e_dim, b_r, b_z, half_kick, mass_coeff, True
                )
                denom = mg._dot_f64(p_cur, q_cur)
                if not isfinite(denom) or denom <= 0.0:
                    wp.copy(p_cur, mg.d_z)
                    self._apply_exact_op(
                        p_cur, q_cur, electrons, slots, e_dim, b_r, b_z, half_kick, mass_coeff, True
                    )
                    denom = mg._dot_f64(p_cur, q_cur)
                    if not isfinite(denom) or denom <= 0.0:
                        raise PIC2DConvergenceError("WarpProductionECsim exact mass-matrix FCG lost SPD")
                    hist_len = 0
                    d_hist.clear()
                alpha = mg._dot_f64(p_cur, mg.d_r) / denom
                wp.launch(ecsim_mg_axpy_f64_kernel, dim=self.node_count, inputs=[mg.d_x, alpha, p_cur], device=dev)
                wp.launch(ecsim_mg_axpy_f64_kernel, dim=self.node_count, inputs=[mg.d_r, -alpha, q_cur], device=dev)
                cur_norm = sqrt(max(mg._dot_f64(mg.d_r, mg.d_r), 0.0))
                if not isfinite(cur_norm):
                    raise PIC2DConvergenceError("WarpProductionECsim residual became nonfinite")
                if cur_norm <= tolerance:
                    break
                hist_len += 1
                d_hist.append(denom)
                if len(d_hist) > window:
                    d_hist.pop(0)
            self._apply_exact_op(
                mg.d_x, mg.d_ax, electrons, slots, e_dim, b_r, b_z, half_kick, mass_coeff, True
            )
            wp.launch(
                ecsim_mg_sub_f64_kernel,
                dim=self.node_count,
                inputs=[mg.d_rhs, mg.d_ax, mg.unknown, mg.d_r],
                device=dev,
            )
            true_res = sqrt(max(mg._dot_f64(mg.d_r, mg.d_r), 0.0))
            restarts += 1
        if not isfinite(true_res) or true_res > tolerance:
            raise PIC2DConvergenceError(
                f"WarpProductionECsim exact mass-matrix solve failed: iters={iterations}, res={true_res:.3e}, tol={tolerance:.3e}"
            )
        wp.launch(
            apply_dirichlet_kernel,
            dim=self.node_count,
            inputs=[mg.d_x, self.d_boundary, mg.unknown, phi_out],
            device=dev,
        )
        self._has_warm_start = True
        return iterations, true_res, tolerance


__all__ = ["WarpProductionECsim"]
