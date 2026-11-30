# ruff: noqa: SIM102, SIM114
"""Production Mixed-Precision FP32-Compute + Fused Push-Deposit Kernels for ``WarpBackend``.

Exploits Blackwell/Ada/Hopper FP32 throughput (64:1 FP32:FP64 ALU ratio on RTX 5090
``sm_120``) and eliminates the full-population charge-deposition pass every step by
fusing the next step's exact ``int64`` charge deposit directly into the surviving-particle
push kernel while ``(r_new, z_new)`` are live in registers.

Supports the entire production CFT feature matrix seamlessly:
* MC / Lewis EC / Exact ECsim midpoint / 2nd-order Quadratic B-Spline (TSC) gather
* Cancellation-free FP32 relativistic Boris, Exact-Angle Rodrigues, and Sub-Cycled pushers
* Variable-weight macro-particles (Impact #6) and multi-charge-state ions
* Dielectric wall charging (exact ``int64``), SEE wall-hit flags, neutral recycling,
  plume histograms, and FP64 block-tile energy/momentum ledger reductions
* Tail-only incremental deposition for newly spawned/injected/SEE electrons
"""

from __future__ import annotations

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


if wp is not None:
    F32 = wp.float32
    F64 = wp.float64

    from .bspline_tsc import tsc_indices_1d
    from .warp_mixed_precision import relativistic_boris_fp32

    @wp.func
    def _tsc_weights_f32(d: F32) -> wp.vec3f:
        hm = F32(0.5) - d
        hp = F32(0.5) + d
        return wp.vec3f(F32(0.5) * (hm * hm), F32(0.75) - d * d, F32(0.5) * (hp * hp))

    @wp.func
    def _tsc_dweights_f32(d: F32, inv_dx: F32) -> wp.vec3f:
        hm = F32(0.5) - d
        hp = F32(0.5) + d
        return wp.vec3f(-hm * inv_dx, F32(-2.0) * d * inv_dx, hp * inv_dx)

    @wp.func
    def _sinc_f32(theta: F32) -> F32:
        if wp.abs(theta) < F32(1.0e-3):
            t2 = theta * theta
            return F32(1.0) - t2 * (F32(1.0 / 6.0) - t2 * F32(1.0 / 120.0))
        return wp.sin(theta) / theta

    @wp.func
    def _cosc_f32(theta: F32) -> F32:
        if wp.abs(theta) < F32(1.0e-3):
            t2 = theta * theta
            return theta * (F32(0.5) - t2 * (F32(1.0 / 24.0) - t2 * F32(1.0 / 720.0)))
        sh = wp.sin(F32(0.5) * theta)
        return (F32(2.0) * sh * sh) / theta

    @wp.func
    def exact_angle_boris_f32(
        vx: F32,
        vy: F32,
        vz: F32,
        ex: F32,
        ez: F32,
        bx: F32,
        bz: F32,
        qm_dt: F32,
    ) -> wp.vec3f:
        """Cancellation-free FP32 exact-angle relativistic Boris push."""

        inv_c2 = F32(1.1126500560536185e-17)
        speed2 = vx * vx + vy * vy + vz * vz
        b2 = wp.min(speed2 * inv_c2, F32(0.9999999))
        inv_g = wp.sqrt(F32(1.0) - b2)
        gm1 = b2 / (inv_g * (F32(1.0) + inv_g))
        ux = vx + gm1 * vx
        uy = vy + gm1 * vy
        uz = vz + gm1 * vz

        b_mag = wp.sqrt(bx * bx + bz * bz)
        bhx = F32(0.0)
        bhz = F32(0.0)
        if b_mag > F32(0.0):
            inv_b = F32(1.0) / b_mag
            bhx = bx * inv_b
            bhz = bz * inv_b

        u_par = ux * bhx + uz * bhz
        u_par_x = u_par * bhx
        u_par_z = u_par * bhz
        u_perp_x = ux - u_par_x
        u_perp_y = uy
        u_perp_z = uz - u_par_z

        uxb_x = u_perp_y * bhz
        uxb_y = u_perp_z * bhx - u_perp_x * bhz
        uxb_z = -u_perp_y * bhx

        e_par = ex * bhx + ez * bhz
        e_par_x = e_par * bhx
        e_par_z = e_par * bhz
        e_perp_x = ex - e_par_x
        e_perp_z = ez - e_par_z
        exb_y = ez * bhx - ex * bhz

        half_qm_dt = F32(0.5) * qm_dt
        u_mid_par_x = u_par_x + half_qm_dt * e_par_x
        u_mid_par_z = u_par_z + half_qm_dt * e_par_z
        u0_sq = (
            u_mid_par_x * u_mid_par_x
            + u_mid_par_z * u_mid_par_z
            + u_perp_x * u_perp_x
            + u_perp_y * u_perp_y
            + u_perp_z * u_perp_z
        )
        gamma_0 = wp.sqrt(F32(1.0) + u0_sq * inv_c2)
        half_theta = (half_qm_dt * b_mag) / gamma_0
        f1_h = _sinc_f32(half_theta)
        f2_h = _cosc_f32(half_theta)
        cos_h = wp.cos(half_theta)
        sin_h = wp.sin(half_theta)

        u_mid_x = u_mid_par_x + cos_h * u_perp_x + sin_h * uxb_x + half_qm_dt * f1_h * e_perp_x
        u_mid_y = cos_h * u_perp_y + sin_h * uxb_y + half_qm_dt * f2_h * exb_y
        u_mid_z = u_mid_par_z + cos_h * u_perp_z + sin_h * uxb_z + half_qm_dt * f1_h * e_perp_z
        gamma_m = wp.sqrt(F32(1.0) + (u_mid_x * u_mid_x + u_mid_y * u_mid_y + u_mid_z * u_mid_z) * inv_c2)

        theta = (qm_dt * b_mag) / gamma_m
        f1 = _sinc_f32(theta)
        f2 = _cosc_f32(theta)
        cos_t = wp.cos(theta)
        sin_t = wp.sin(theta)

        ux_n = u_par_x + qm_dt * e_par_x + cos_t * u_perp_x + sin_t * uxb_x + qm_dt * f1 * e_perp_x
        uy_n = cos_t * u_perp_y + sin_t * uxb_y + qm_dt * f2 * exb_y
        uz_n = u_par_z + qm_dt * e_par_z + cos_t * u_perp_z + sin_t * uxb_z + qm_dt * f1 * e_perp_z
        un2_c2 = (ux_n * ux_n + uy_n * uy_n + uz_n * uz_n) * inv_c2
        gamma_n = wp.sqrt(F32(1.0) + un2_c2)
        if un2_c2 < F32(0.5):
            frac = (un2_c2 / (F32(1.0) + gamma_n)) / gamma_n
            return wp.vec3f(ux_n - frac * ux_n, uy_n - frac * uy_n, uz_n - frac * uz_n)
        inv_gn = F32(1.0) / gamma_n
        return wp.vec3f(ux_n * inv_gn, uy_n * inv_gn, uz_n * inv_gn)

    @wp.func
    def _gather_b_f32(
        b_r: wp.array(dtype=F32),
        b_z: wp.array(dtype=F32),
        rp: F32,
        zp: F32,
        inv_dr: F32,
        inv_dz: F32,
        z_min: F32,
        nr: int,
        nz: int,
    ) -> wp.vec2f:
        fr = wp.clamp(rp * inv_dr, F32(0.0), F32(nr))
        fz = wp.clamp((zp - z_min) * inv_dz, F32(0.0), F32(nz))
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = fr - F32(i)
        t = fz - F32(j)
        om_s = F32(1.0) - s
        om_t = F32(1.0) - t
        stride = nz + 1
        n00 = i * stride + j
        n10 = n00 + stride
        br = om_s * om_t * b_r[n00] + s * om_t * b_r[n10] + om_s * t * b_r[n00 + 1] + s * t * b_r[n10 + 1]
        bz = om_s * om_t * b_z[n00] + s * om_t * b_z[n10] + om_s * t * b_z[n00 + 1] + s * t * b_z[n10 + 1]
        return wp.vec2f(br, bz)

    @wp.func
    def _ke_f64_from_f32(vx: F32, vy: F32, vz: F32, mass_weight: F64) -> F64:
        c2 = F64(299792458.0) * F64(299792458.0)
        vxd = F64(vx)
        vyd = F64(vy)
        vzd = F64(vz)
        speed2 = vxd * vxd + vyd * vyd + vzd * vzd
        gm1 = speed2 / c2 / (F64(1.0) + wp.sqrt(F64(1.0) - speed2 / c2))
        return gm1 * mass_weight * c2

    @wp.kernel
    def cast_dynamic_fields_f64_to_f32_kernel(
        phi_f64: wp.array(dtype=F64),
        e_r_f64: wp.array(dtype=F64),
        e_z_f64: wp.array(dtype=F64),
        phi_f32: wp.array(dtype=F32),
        e_r_f32: wp.array(dtype=F32),
        e_z_f32: wp.array(dtype=F32),
    ):
        n = wp.tid()
        phi_f32[n] = F32(phi_f64[n])
        e_r_f32[n] = F32(e_r_f64[n])
        e_z_f32[n] = F32(e_z_f64[n])

    @wp.kernel
    def copy_slot_kernel(slots: wp.array(dtype=wp.int32), slot: int, out: wp.array(dtype=wp.int32)):
        out[0] = slots[slot]

    @wp.kernel
    def deposit_tail_f64_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        charge_state: wp.array(dtype=wp.int32),
        weight_mult: wp.array(dtype=F64),
        weighted: int,
        start_slot: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        scale: F64,
        fold_map: wp.array(dtype=wp.int32),
        shape_order: int,
        accumulator: wp.array(dtype=wp.int64),
    ):
        """Incrementally deposit newly spawned/injected/SEE electrons at slots [start_slot[0], slots[slot])."""

        p = start_slot[0] + wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        qm = wp.int64(wp.max(charge_state[p], 1))
        wp_scale = (weight_mult[p] * scale) if weighted != 0 else scale
        stride = nz + 1
        if shape_order == 2:
            ur = wp.clamp(r[p] / dr, F64(0.0), F64(nr))
            uz = wp.clamp((z[p] - z_min) / dz, F64(0.0), F64(nz))
            kr = wp.clamp(int(wp.floor(ur + F64(0.5))), 0, nr)
            kz = wp.clamp(int(wp.floor(uz + F64(0.5))), 0, nz)
            dr_off = ur - F64(kr)
            dz_off = uz - F64(kz)
            ir = tsc_indices_1d(kr, nr + 1, 1)
            jz = tsc_indices_1d(kz, nz + 1, 0)
            hm_r = F64(0.5) - dr_off
            hp_r = F64(0.5) + dr_off
            wr = wp.vec3d(F64(0.5) * hm_r * hm_r, F64(0.75) - dr_off * dr_off, F64(0.5) * hp_r * hp_r)
            hm_z = F64(0.5) - dz_off
            hp_z = F64(0.5) + dz_off
            wz = wp.vec3d(F64(0.5) * hm_z * hm_z, F64(0.75) - dz_off * dz_off, F64(0.5) * hp_z * hp_z)
            for a in range(3):
                row = ir[a] * stride
                wra = wr[a]
                for b in range(3):
                    counts = wp.int64(wp.rint((wra * wz[b]) * wp_scale)) * qm
                    if counts != wp.int64(0):
                        wp.atomic_add(accumulator, fold_map[row + jz[b]], counts)
        else:
            fr = r[p] / dr
            fz = (z[p] - z_min) / dz
            i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
            j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
            s = fr - F64(i)
            t = fz - F64(j)
            w00 = (F64(1.0) - s) * (F64(1.0) - t)
            w10 = s * (F64(1.0) - t)
            w01 = (F64(1.0) - s) * t
            w11 = s * t
            base = i * stride + j
            wp.atomic_add(accumulator, base, wp.int64(wp.rint(w00 * wp_scale)) * qm)
            wp.atomic_add(accumulator, base + stride, wp.int64(wp.rint(w10 * wp_scale)) * qm)
            wp.atomic_add(accumulator, base + 1, wp.int64(wp.rint(w01 * wp_scale)) * qm)
            wp.atomic_add(accumulator, base + stride + 1, wp.int64(wp.rint(w11 * wp_scale)) * qm)

    @wp.kernel
    def fused_push_deposit_fp32_prod_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        charge_state: wp.array(dtype=wp.int32),
        e_r_f32: wp.array(dtype=F32),
        e_z_f32: wp.array(dtype=F32),
        b_r_f32: wp.array(dtype=F32),
        b_z_f32: wp.array(dtype=F32),
        dr: F32,
        dz: F32,
        z_min: F32,
        z_max: F32,
        nr: int,
        nz: int,
        plasma_cell: wp.array(dtype=wp.int32),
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
        z_exit: F32,
        r_outer: F32,
        r_exit: F32,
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
        phi_f32: wp.array(dtype=F32),
        ec_gather: int,
        fold_map: wp.array(dtype=wp.int32),
        shape_order: int,
        pusher_mode: int,
        max_sub_omega_ce_dt: F32,
        max_substeps: int,
        weight_mult: wp.array(dtype=F64),
        weighted: int,
        fuse_deposit: int,
        next_charge_acc: wp.array(dtype=wp.int64),
        pz_impulse_slot: int,
        pz_electric_slot: int,
        wcount_slot: int,
    ):
        """Production FP32-compute push with optional fused next-step int64 charge deposit."""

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
            inv_dr = F32(1.0) / dr
            inv_dz = F32(1.0) / dz
            rp = F32(r[p])
            zp = F32(z[p])
            fr = rp * inv_dr
            fz = (zp - z_min) * inv_dz
            i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
            j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
            s = fr - F32(i)
            t = fz - F32(j)
            om_s = F32(1.0) - s
            om_t = F32(1.0) - t
            w00 = om_s * om_t
            w10 = s * om_t
            w01 = om_s * t
            w11 = s * t
            stride = nz + 1
            n00 = i * stride + j
            n10 = n00 + stride
            n01 = n00 + 1
            n11 = n10 + 1

            if shape_order == 2:
                ur = wp.clamp(fr, F32(0.0), F32(nr))
                uz = wp.clamp(fz, F32(0.0), F32(nz))
                kr = wp.clamp(int(wp.floor(ur + F32(0.5))), 0, nr)
                kz = wp.clamp(int(wp.floor(uz + F32(0.5))), 0, nz)
                dr_off = ur - F32(kr)
                dz_off = uz - F32(kz)
                ir_t = tsc_indices_1d(kr, nr + 1, 1)
                jz_t = tsc_indices_1d(kz, nz + 1, 0)
                wr_t = _tsc_weights_f32(dr_off)
                wz_t = _tsc_weights_f32(dz_off)
                dwr_t = _tsc_dweights_f32(dr_off, inv_dr)
                dwz_t = _tsc_dweights_f32(dz_off, inv_dz)
                r0 = ir_t[0] * stride
                r1 = ir_t[1] * stride
                r2 = ir_t[2] * stride
                j0 = jz_t[0]
                j1 = jz_t[1]
                j2 = jz_t[2]
                tp00 = phi_f32[fold_map[r0 + j0]]
                tp10 = phi_f32[fold_map[r1 + j0]]
                tp20 = phi_f32[fold_map[r2 + j0]]
                tp01 = phi_f32[fold_map[r0 + j1]]
                tp11 = phi_f32[fold_map[r1 + j1]]
                tp21 = phi_f32[fold_map[r2 + j1]]
                tp02 = phi_f32[fold_map[r0 + j2]]
                tp12 = phi_f32[fold_map[r1 + j2]]
                tp22 = phi_f32[fold_map[r2 + j2]]
                grad_r = (
                    wz_t[0] * (dwr_t[0] * (tp00 - tp10) + dwr_t[2] * (tp20 - tp10))
                    + wz_t[1] * (dwr_t[0] * (tp01 - tp11) + dwr_t[2] * (tp21 - tp11))
                    + wz_t[2] * (dwr_t[0] * (tp02 - tp12) + dwr_t[2] * (tp22 - tp12))
                )
                if rp <= F32(0.0):
                    grad_r = F32(0.0)
                tq0 = wr_t[0] * tp00 + wr_t[1] * tp10 + wr_t[2] * tp20
                tq1 = wr_t[0] * tp01 + wr_t[1] * tp11 + wr_t[2] * tp21
                tq2 = wr_t[0] * tp02 + wr_t[1] * tp12 + wr_t[2] * tp22
                grad_z = dwz_t[0] * (tq0 - tq1) + dwz_t[2] * (tq2 - tq1)
                ex = -grad_r
                ez = -grad_z
            elif ec_gather != 0:
                p00 = phi_f32[n00]
                p10 = phi_f32[n10]
                p01 = phi_f32[n01]
                p11 = phi_f32[n11]
                ex = -(om_t * (p10 - p00) + t * (p11 - p01)) * inv_dr
                ez = -(om_s * (p01 - p00) + s * (p11 - p10)) * inv_dz
            else:
                ex = w00 * e_r_f32[n00] + w10 * e_r_f32[n10] + w01 * e_r_f32[n01] + w11 * e_r_f32[n11]
                ez = w00 * e_z_f32[n00] + w10 * e_z_f32[n10] + w01 * e_z_f32[n01] + w11 * e_z_f32[n11]

            bx = w00 * b_r_f32[n00] + w10 * b_r_f32[n10] + w01 * b_r_f32[n01] + w11 * b_r_f32[n11]
            bz = w00 * b_z_f32[n00] + w10 * b_z_f32[n10] + w01 * b_z_f32[n01] + w11 * b_z_f32[n11]

            vx0 = F32(vr[p])
            vy0 = F32(vt[p])
            vz0 = F32(vz[p])
            w_p = weight_mult[p] if weighted != 0 else F64(1.0)
            mass_weight = mass * weight * w_p
            k_before = _ke_f64_from_f32(vx0, vy0, vz0, mass_weight)
            q_int = wp.max(charge_state[p], 1)
            q_eff_f64 = charge * F64(q_int)
            q_sign_eff = charge_sign * wp.int64(q_int)
            dt_f32 = F32(dt)
            qm_dt_f32 = F32((q_eff_f64 * dt) / mass)
            hk_f32 = F32(0.5) * qm_dt_f32

            if ec_gather == 2:
                br_b = hk_f32 * bx
                bz_b = hk_f32 * bz
                inv_d = F32(1.0) / (F32(1.0) + br_b * br_b + bz_b * bz_b)
                ux = vx0 + hk_f32 * ex
                uy = vy0
                uz = vz0 + hk_f32 * ez
                vbar_r = ((F32(1.0) + br_b * br_b) * ux + bz_b * uy + (br_b * bz_b) * uz) * inv_d
                vbar_t = (-bz_b * ux + uy + br_b * uz) * inv_d
                vbar_z = ((br_b * bz_b) * ux - br_b * uy + (F32(1.0) + bz_b * bz_b) * uz) * inv_d
                vx_n1 = F32(2.0) * vbar_r - vx0
                vy_n1 = F32(2.0) * vbar_t - vy0
                vz_n1 = F32(2.0) * vbar_z - vz0
                x_new = rp + vbar_r * dt_f32
                y_new = vbar_t * dt_f32
                r_new = wp.sqrt(x_new * x_new + y_new * y_new)
                cos_a = F32(1.0)
                sin_a = F32(0.0)
                if r_new > F32(0.0):
                    inv_r = F32(1.0) / r_new
                    cos_a = x_new * inv_r
                    sin_a = y_new * inv_r
                vr_new = vx_n1 * cos_a + vy_n1 * sin_a
                vt_new = -vx_n1 * sin_a + vy_n1 * cos_a
                vz_new = vz_n1
                z_new = zp + vbar_z * dt_f32
            elif pusher_mode == 1:
                v = exact_angle_boris_f32(vx0, vy0, vz0, ex, ez, bx, bz, qm_dt_f32)
                x_new = rp + v[0] * dt_f32
                y_new = v[1] * dt_f32
                r_new = wp.sqrt(x_new * x_new + y_new * y_new)
                cos_a = F32(1.0)
                sin_a = F32(0.0)
                if r_new > F32(0.0):
                    inv_r = F32(1.0) / r_new
                    cos_a = x_new * inv_r
                    sin_a = y_new * inv_r
                vr_new = v[0] * cos_a + v[1] * sin_a
                vt_new = -v[0] * sin_a + v[1] * cos_a
                vz_new = v[2]
                z_new = zp + vz_new * dt_f32
            elif pusher_mode == 2:
                inv_c2_s = F32(1.1126500560536185e-17)
                sp2_0 = vx0 * vx0 + vy0 * vy0 + vz0 * vz0
                gamma0 = F32(1.0) / wp.sqrt(F32(1.0) - wp.min(sp2_0 * inv_c2_s, F32(0.9999999)))
                b_mag0 = wp.sqrt(bx * bx + bz * bz)
                omega_dt = wp.abs(qm_dt_f32) * b_mag0 / gamma0
                n_sub = wp.clamp(int(wp.ceil(omega_dt / max_sub_omega_ce_dt)), 1, max_substeps)
                inv_nsub = F32(1.0) / F32(n_sub)
                dt_sub = dt_f32 * inv_nsub
                half_dt_sub = F32(0.5) * dt_sub
                qm_dt_sub = qm_dt_f32 * inv_nsub
                rs = rp
                zs = zp
                vrs = vx0
                vts = vy0
                vzs = vz0
                xs = rs + vrs * half_dt_sub
                ys = vts * half_dt_sub
                r_tmp = wp.sqrt(xs * xs + ys * ys)
                ca = F32(1.0)
                sa = F32(0.0)
                if r_tmp > F32(0.0):
                    inv_rt = F32(1.0) / r_tmp
                    ca = xs * inv_rt
                    sa = ys * inv_rt
                vr_tmp = vrs * ca + vts * sa
                vt_tmp = -vrs * sa + vts * ca
                rs = r_tmp
                zs = zs + vzs * half_dt_sub
                vrs = vr_tmp
                vts = vt_tmp
                hit_b = 0
                if zs < z_min or zs >= z_max or (has_plume != 0 and zs >= z_exit and rs >= r_outer):
                    hit_b = 1
                else:
                    fi_0 = int(wp.floor(rs * inv_dr))
                    jj_0 = wp.clamp(int(wp.floor((zs - z_min) * inv_dz)), 0, nz - 1)
                    if fi_0 < 0 or fi_0 >= nr or plasma_cell[fi_0 * nz + jj_0] == 0:
                        hit_b = 1
                for ks in range(n_sub):
                    if hit_b != 0:
                        break
                    bk = _gather_b_f32(b_r_f32, b_z_f32, rs, zs, inv_dr, inv_dz, z_min, nr, nz)
                    # Re-gather E(rs, zs) at substep midpoint to conserve energy through steep sheaths!
                    frs = wp.clamp(rs * inv_dr, F32(0.0), F32(nr))
                    fzs = wp.clamp((zs - z_min) * inv_dz, F32(0.0), F32(nz))
                    is_c = wp.clamp(int(wp.floor(frs)), 0, nr - 1)
                    js_c = wp.clamp(int(wp.floor(fzs)), 0, nz - 1)
                    ss_c = frs - F32(is_c)
                    ts_c = fzs - F32(js_c)
                    ns00 = is_c * stride + js_c
                    ns10 = ns00 + stride
                    if ec_gather != 0 or shape_order == 2:
                        ex_k = -((F32(1.0) - ts_c) * (phi_f32[ns10] - phi_f32[ns00]) + ts_c * (phi_f32[ns10 + 1] - phi_f32[ns00 + 1])) * inv_dr
                        ez_k = -((F32(1.0) - ss_c) * (phi_f32[ns00 + 1] - phi_f32[ns00]) + ss_c * (phi_f32[ns10 + 1] - phi_f32[ns10])) * inv_dz
                    else:
                        ex_k = (F32(1.0) - ss_c) * (F32(1.0) - ts_c) * e_r_f32[ns00] + ss_c * (F32(1.0) - ts_c) * e_r_f32[ns10] + (F32(1.0) - ss_c) * ts_c * e_r_f32[ns00 + 1] + ss_c * ts_c * e_r_f32[ns10 + 1]
                        ez_k = (F32(1.0) - ss_c) * (F32(1.0) - ts_c) * e_z_f32[ns00] + ss_c * (F32(1.0) - ts_c) * e_z_f32[ns10] + (F32(1.0) - ss_c) * ts_c * e_z_f32[ns00 + 1] + ss_c * ts_c * e_z_f32[ns10 + 1]
                    vk = exact_angle_boris_f32(vrs, vts, vzs, ex_k, ez_k, bk[0], bk[1], qm_dt_sub)
                    vrs = vk[0]
                    vts = vk[1]
                    vzs = vk[2]
                    d_dt = dt_sub
                    if ks == n_sub - 1:
                        d_dt = half_dt_sub
                    xs = rs + vrs * d_dt
                    ys = vts * d_dt
                    r_tmp = wp.sqrt(xs * xs + ys * ys)
                    ca = F32(1.0)
                    sa = F32(0.0)
                    if r_tmp > F32(0.0):
                        inv_rt = F32(1.0) / r_tmp
                        ca = xs * inv_rt
                        sa = ys * inv_rt
                    vr_tmp = vrs * ca + vts * sa
                    vt_tmp = -vrs * sa + vts * ca
                    rs = r_tmp
                    zs = zs + vzs * d_dt
                    vrs = vr_tmp
                    vts = vt_tmp
                    # Stop subcycling immediately if the particle hits a boundary or solid wall
                    if zs < z_min or zs >= z_max or (has_plume != 0 and zs >= z_exit and rs >= r_outer):
                        break
                    fi_s = int(wp.floor(rs * inv_dr))
                    jj_s = wp.clamp(int(wp.floor((zs - z_min) * inv_dz)), 0, nz - 1)
                    if fi_s < 0 or fi_s >= nr or plasma_cell[fi_s * nz + jj_s] == 0:
                        break
                r_new = rs
                z_new = zs
                vr_new = vrs
                vt_new = vts
                vz_new = vzs
            else:
                v = relativistic_boris_fp32(vx0, vy0, vz0, ex, ez, bx, bz, hk_f32)
                x_new = rp + v[0] * dt_f32
                y_new = v[1] * dt_f32
                r_new = wp.sqrt(x_new * x_new + y_new * y_new)
                cos_a = F32(1.0)
                sin_a = F32(0.0)
                if r_new > F32(0.0):
                    inv_r = F32(1.0) / r_new
                    cos_a = x_new * inv_r
                    sin_a = y_new * inv_r
                vr_new = v[0] * cos_a + v[1] * sin_a
                vt_new = -v[0] * sin_a + v[1] * cos_a
                vz_new = v[2]
                z_new = zp + vz_new * dt_f32

            k_after = _ke_f64_from_f32(vr_new, vt_new, vz_new, mass_weight)
            work = k_after - k_before
            vr_d = F64(vr_new)
            vt_d = F64(vt_new)
            vz_d = F64(vz_new)
            speed2 = vr_d * vr_d + vt_d * vt_d + vz_d * vz_d
            dpz = mass_weight * (vz_d - F64(vz0))
            epz = q_eff_f64 * weight * w_p * dt * F64(ez)

            code = 0
            if z_new < z_min:
                code = 1
            elif z_new >= z_max:
                code = 2
            elif has_plume != 0 and z_new >= z_exit and r_new >= r_outer:
                code = 2
            else:
                fi = int(wp.floor(r_new * inv_dr))
                jj = wp.clamp(int(wp.floor((z_new - z_min) * inv_dz)), 0, nz - 1)
                inside = 0
                if fi >= 0 and fi < nr:
                    if plasma_cell[fi * nz + jj] != 0:
                        inside = 1
                if inside == 0:
                    code = 3
                    if fi > nr:
                        code = 4

            if code == 0:
                r[p] = F64(r_new)
                z[p] = F64(z_new)
                vr[p] = vr_d
                vt[p] = vt_d
                vz[p] = vz_d
                # Fused next-step exact int64 charge deposition directly from live registers!
                if fuse_deposit != 0:
                    qm = wp.int64(q_int)
                    wp_scale = w_p * scale
                    if shape_order == 2:
                        ur_n = wp.clamp(r_new * inv_dr, F32(0.0), F32(nr))
                        uz_n = wp.clamp((z_new - z_min) * inv_dz, F32(0.0), F32(nz))
                        kr_n = wp.clamp(int(wp.floor(ur_n + F32(0.5))), 0, nr)
                        kz_n = wp.clamp(int(wp.floor(uz_n + F32(0.5))), 0, nz)
                        dr_on = ur_n - F32(kr_n)
                        dz_on = uz_n - F32(kz_n)
                        ir_n = tsc_indices_1d(kr_n, nr + 1, 1)
                        jz_n = tsc_indices_1d(kz_n, nz + 1, 0)
                        wr_n = _tsc_weights_f32(dr_on)
                        wz_n = _tsc_weights_f32(dz_on)
                        for a in range(3):
                            row_n = ir_n[a] * stride
                            wra_n = F64(wr_n[a])
                            for b in range(3):
                                cnt = wp.int64(wp.rint((wra_n * F64(wz_n[b])) * wp_scale)) * qm
                                if cnt != wp.int64(0):
                                    wp.atomic_add(next_charge_acc, fold_map[row_n + jz_n[b]], cnt)
                    else:
                        fr_n = r_new * inv_dr
                        fz_n = (z_new - z_min) * inv_dz
                        in_c = wp.clamp(int(wp.floor(fr_n)), 0, nr - 1)
                        jn_c = wp.clamp(int(wp.floor(fz_n)), 0, nz - 1)
                        sn = F64(fr_n - F32(in_c))
                        tn = F64(fz_n - F32(jn_c))
                        bn = in_c * stride + jn_c
                        wp.atomic_add(next_charge_acc, bn, wp.int64(wp.rint(((F64(1.0) - sn) * (F64(1.0) - tn)) * wp_scale)) * qm)
                        wp.atomic_add(next_charge_acc, bn + stride, wp.int64(wp.rint((sn * (F64(1.0) - tn)) * wp_scale)) * qm)
                        wp.atomic_add(next_charge_acc, bn + 1, wp.int64(wp.rint(((F64(1.0) - sn) * tn) * wp_scale)) * qm)
                        wp.atomic_add(next_charge_acc, bn + stride + 1, wp.int64(wp.rint((sn * tn) * wp_scale)) * qm)
            else:
                alive[p] = 0
                if code == 4:
                    wp.atomic_add(stats, 2, F64(1.0))
                else:
                    wp.atomic_add(stats, count_slot + code - 1, F64(1.0))
                    wp.atomic_add(stats, wcount_slot + code - 1, w_p)
                    wp.atomic_add(stats, energy_slot + code - 1, k_after)
                    wp.atomic_add(stats, pz_slot + code - 1, mass_weight * vz_d)
                    if code == 3 and has_plume != 0 and zp >= z_exit and r_new >= r_exit:
                        wp.atomic_add(stats, body_slot, w_p)
                    elif recycle_units > 0 and code != 2:
                        wp.atomic_add(recycle_cell, i * nz + j, wp.int64(wp.rint(F64(recycle_units) * w_p)))
                    if code == 3:
                        gr = wp.clamp(r_new * inv_dr, F32(0.0), F32(nr) - F32(1.0e-6))
                        gz = wp.clamp((z_new - z_min) * inv_dz, F32(0.0), F32(nz) - F32(1.0e-6))
                        ii = wp.clamp(int(wp.floor(gr)), 0, nr - 1)
                        jw = wp.clamp(int(wp.floor(gz)), 0, nz - 1)
                        ss = F64(gr - F32(ii))
                        tt = F64(gz - F32(jw))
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
                        total = (a00 + a10) + (a01 + a11)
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
                                col = wp.clamp(int((z_new - z_min) * inv_dz), 0, nz - 1)
                                wp.atomic_add(wall_columns, col, w_p)
                                wp.atomic_add(wall_column_energy, col, k_after)
                    elif code == 2:
                        if accumulate != 0:
                            if z_new >= z_max:
                                bin_index = wp.clamp(int(r_new * inv_dr), 0, nr - 1)
                                wp.atomic_add(exit_bins, bin_index, w_p)
                            else:
                                side_index = wp.clamp(int((z_new - z_min) * inv_dz), 0, nz - 1)
                                wp.atomic_add(side_bins, side_index, w_p)
                            if is_ion != 0:
                                theta = wp.degrees(wp.atan2(F64(r_new), wp.max(F64(z_new - z_exit), F64(0.0))))
                                wp.atomic_add(theta_bins, wp.clamp(int(theta * theta_scale), 0, 89), w_p)
                                energy_ev = k_after / (weight * w_p * F64(1.602176634e-19))
                                wp.atomic_add(iedf_bins, wp.clamp(int(energy_ev * iedf_scale), 0, 255), w_p)

        block_work = wp.tile_sum(wp.tile(work))
        wp.tile_atomic_add(stats, block_work, offset=0)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=pz_impulse_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(epz)), offset=pz_electric_slot)
        block_speed = wp.tile_extract(wp.tile_max(wp.tile(speed2)), 0)
        if p % wp.block_dim() == 0:
            wp.atomic_max(stats, 1, block_speed)


__all__ = [
    "cast_dynamic_fields_f64_to_f32_kernel",
    "copy_slot_kernel",
    "deposit_tail_f64_kernel",
    "exact_angle_boris_f32",
    "fused_push_deposit_fp32_prod_kernel",
]
