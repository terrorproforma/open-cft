"""Benchmark P6: LANDMARK 2D Radial-Azimuthal Penning Crossed-Field Spoke PIC Benchmark.

Implements the standardized 2D3V Cartesian ``(x, y)`` square-cavity Penning
crossed-field discharge benchmark from:

    W. Villafana, F. Petronio, A. C. Denig, M. J. Jimenez, D. Eremin,
    L. Garrigues, F. Taccogna, A. Alvarez-Laguna, A. Boeuf, A. Bourdon,
    P. Chabert, A. Tavant, O. Vermorel, et al.,
    "2D radial-azimuthal particle-in-cell benchmark for E x B discharges,"
    Plasma Sources Sci. Technol. 30(7), 075002 (2021),
    DOI: 10.1088/1361-6595/ac0a4a;

    J. Carlsson, I. Kaganovich, A. Powis, Y. Raitses, I. Romadanov, and
    A. Smolyakov, "Validation and analysis of two-dimensional particle-in-cell
    simulations of a Penning discharge," Phys. Plasmas 25, 061201 (2018),
    DOI: 10.1063/1.5012088;

    A. T. Powis, J. A. Carlsson, I. D. Kaganovich, Y. Raitses, and A. Smolyakov,
    "Scaling of spoke rotation frequency within a Penning discharge,"
    Phys. Plasmas 25, 072110 (2018) & Powis et al. (2025).

Engine architecture (NVIDIA Warp CUDA + CPU parity):
* Exact 2D Dirichlet-x / Dirichlet-y Poisson solver via paired-row Type-I Discrete
  Sine Transform (DST-I) mapped onto a pure-Warp Stockham radix-2 FFT (with
  exact direct DST-I fallback for non-power-of-2 ``ny``) + coalesced real
  batched Thomas tridiagonal solve in ``x``, achieving ``< 1e-13`` FP64 discrete
  residual on both CPU and CUDA with zero host-device synchronization.
* Whole-step CUDA Graph capture (``wp.capture_begin`` / ``wp.capture_end``).
* Fused exact Boris rotation push (magnetized electrons + weakly magnetized Xe+
  ions) + optional isotropic electron-neutral elastic scattering (``nu_en``) +
  4-wall absorbing grounded boundaries + exact ``int64`` fixed-point (``2^40``)
  CIC charge deposition (0-ULP total charge conservation).
* Lazy GPU stream compaction via ``wp.utils.array_scan``.
* Full azimuthal Fourier spoke diagnostics (``m = 1, 2, 3, 4``) on the annular
  ring ``r in [0.8, 1.8] cm``: rotating ``m = 1`` spoke phase ``theta_1(t)``,
  spoke frequency ``f_spoke`` (kHz), spoke phase velocity vs ``E x B`` drift,
  central plasma potential ``phi_0``, radial profiles, and anomalous cross-field
  electron flux / effective Hall parameter.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from math import erf, exp, floor, isfinite, log, pi, sqrt
from numbers import Real
from typing import Any, Literal

import numpy as np

from .cuda_tile_engine import (
    TileSmem2DEngine,
    tile_smem_2d_available,
)
from .models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    XENON_MASS_KG,
    PIC2DConvergenceError,
    PIC2DDeviceError,
    PIC2DValidationError,
)

try:
    import warp as wp
    import warp.utils as wp_utils
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]
    wp_utils = None  # type: ignore[assignment]


FIXED_POINT_BITS: int = 40
FIXED_POINT_SCALE_INT: int = 1 << FIXED_POINT_BITS
FIXED_POINT_SCALE: float = float(FIXED_POINT_SCALE_INT)


#: Published LANDMARK / Carlsson-Powis-Villafana 2D Penning Crossed-Field Spoke Reference.
VILLAFANA_PENNING_REF: dict[str, Any] = {
    "citation": (
        "Villafana et al. (2021), PSST 30(7), 075002; "
        "Carlsson et al. (2018), Phys. Plasmas 25, 061201; "
        "Powis et al. (2018, 2025)"
    ),
    "doi_villafana2021": "10.1088/1361-6595/ac0a4a",
    "doi_carlsson2018": "10.1063/1.5012088",
    "doi_powis2018": "10.1063/1.5038733",
    "nominal_params": {
        "l_m": 5.0e-2,
        "b_z_t": 10.0e-3,
        "r0_m": 0.5e-2,
        "te0_ev": 5.0,
        "ti0_ev": 0.05,
        "ion_species": "Xe+",
        "ion_mass_kg": XENON_MASS_KG,
        "annulus_r_min_m": 0.8e-2,
        "annulus_r_max_m": 1.8e-2,
    },
    "spoke_observables": {
        "dominant_mode": 1,
        "f_spoke_khz_nominal": 30.0,
        "f_spoke_khz_range": [15.0, 45.0],
        "v_spoke_m_per_s_range": [1.2e3, 4.0e3],
        "v_spoke_over_v_exb_range": [0.05, 0.60],
        "phi_center_abs_v_range": [5.0, 80.0],
        "m1_relative_amp_threshold": 0.05,
        "bohm_hall_parameter_ref": 16.0,
    },
}


def _finite_real(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar, not {type(value).__name__}")
    out = float(value)
    if not isfinite(out):
        raise PIC2DValidationError(f"{name} must be finite")
    return out


def _positive_real(name: str, value: object) -> float:
    out = _finite_real(name, value)
    if out <= 0.0:
        raise PIC2DValidationError(f"{name} must be positive")
    return out


def _nonneg_real(name: str, value: object) -> float:
    out = _finite_real(name, value)
    if out < 0.0:
        raise PIC2DValidationError(f"{name} must be non-negative")
    return out


def _int_min(name: str, value: object, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer")
    out = int(value)
    if out < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}")
    return out


def _resolve_device(device: str | Any) -> Any:
    if wp is None:
        raise PIC2DDeviceError("NVIDIA Warp is required for LandmarkPenning2DSolver")
    wp.init()
    if not isinstance(device, str):
        return device
    req = device.strip().lower()
    if req == "auto":
        return wp.get_device("cuda:0") if wp.is_cuda_available() else wp.get_device("cpu")
    if req == "cuda":
        req = "cuda:0"
    try:
        return wp.get_device(req)
    except (RuntimeError, ValueError) as exc:
        raise PIC2DDeviceError(f"Warp device {device!r} is unavailable") from exc


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def ceil_int(val: float) -> int:
    i = floor(val)
    return i if float(i) >= val else i + 1


# =============================================================================
# Configuration & Analytic Source Helpers
# =============================================================================


@dataclass(frozen=True, slots=True)
class LandmarkPenning2DConfig:
    """Typed, validated configuration for the 2D Penning Crossed-Field Spoke PIC Benchmark."""

    nx: int = 256
    ny: int = 256
    l_m: float = 5.0e-2
    b_z_t: float = 10.0e-3
    n0_m3: float = 1.0e15
    te0_ev: float = 5.0
    ti0_ev: float = 0.05
    r0_m: float = 0.5e-2
    s0_m3_per_s: float = 5.0e21
    beam_electron_ratio: float = 0.50
    nu_en_hz: float = 1.0e6
    ppc: int = 32
    dt_s: float = 20.0e-12
    ion_mass_kg: float = XENON_MASS_KG
    magnetize_ions: bool = True
    init_profile: Literal["gaussian", "uniform"] = "gaussian"
    annulus_r_min_m: float = 0.8e-2
    annulus_r_max_m: float = 1.8e-2
    n_radial_bins: int = 64
    capacity_factor: float = 4.5
    compact_interval: int = 256
    use_cuda_graph: bool = True
    seed: int = 2021
    device: str = "auto"

    def __post_init__(self) -> None:
        nx = _int_min("nx", self.nx, 4)
        ny = _int_min("ny", self.ny, 4)
        l_m = _positive_real("l_m", self.l_m)
        _finite_real("b_z_t", self.b_z_t)
        _positive_real("n0_m3", self.n0_m3)
        _positive_real("te0_ev", self.te0_ev)
        _positive_real("ti0_ev", self.ti0_ev)
        r0 = _positive_real("r0_m", self.r0_m)
        if r0 >= 0.49 * l_m:
            raise PIC2DValidationError("r0_m must be strictly smaller than 0.49 * l_m")
        _nonneg_real("s0_m3_per_s", self.s0_m3_per_s)
        _nonneg_real("beam_electron_ratio", self.beam_electron_ratio)
        _nonneg_real("nu_en_hz", self.nu_en_hz)
        _int_min("ppc", self.ppc, 1)
        _positive_real("dt_s", self.dt_s)
        _positive_real("ion_mass_kg", self.ion_mass_kg)
        if self.init_profile not in ("gaussian", "uniform"):
            raise PIC2DValidationError(f"unsupported init_profile {self.init_profile!r}")
        r_min = _nonneg_real("annulus_r_min_m", self.annulus_r_min_m)
        r_max = _positive_real("annulus_r_max_m", self.annulus_r_max_m)
        if not (0.0 <= r_min < r_max <= 0.5 * l_m):
            raise PIC2DValidationError(
                "annulus bounds must satisfy 0 <= annulus_r_min_m < annulus_r_max_m <= l_m / 2"
            )
        _int_min("n_radial_bins", self.n_radial_bins, 4)
        cap = _positive_real("capacity_factor", self.capacity_factor)
        if cap < 1.25:
            raise PIC2DValidationError("capacity_factor must be >= 1.25")
        _int_min("compact_interval", self.compact_interval, 1)
        _int_min("seed", self.seed, 0)
        object.__setattr__(self, "nx", nx)
        object.__setattr__(self, "ny", ny)
        object.__setattr__(self, "l_m", l_m)

    @property
    def dx_m(self) -> float:
        return self.l_m / float(self.nx)

    @property
    def dy_m(self) -> float:
        return self.l_m / float(self.ny)

    @property
    def initial_particles_per_species(self) -> int:
        return int(self.nx * self.ny * self.ppc)

    @property
    def macro_weight(self) -> float:
        """Real particles per meter in unresolved axial z per macro-particle [m^-1]."""
        return self.n0_m3 * self.dx_m * self.dy_m / float(self.ppc)

    @property
    def ionization_total_rate_per_m(self) -> float:
        """Exact 2D integral of ``S(r) = S_0 exp(-(r/r_0)^2)`` over ``[-L/2, L/2]^2`` [s^-1 m^-1]."""
        erf_val = erf((0.5 * self.l_m) / self.r0_m)
        return self.s0_m3_per_s * pi * (self.r0_m * self.r0_m) * (erf_val * erf_val)

    @property
    def ion_pairs_per_step(self) -> float:
        """Expected Gaussian beam ionization macro-particle pairs injected per time step."""
        return self.ionization_total_rate_per_m * self.dt_s / self.macro_weight

    @property
    def beam_electrons_per_step(self) -> float:
        """Expected axial cathode-beam primary electrons injected per time step."""
        return self.beam_electron_ratio * self.ion_pairs_per_step

    @property
    def omega_ce_rad_per_s(self) -> float:
        return abs(ELEMENTARY_CHARGE_C * self.b_z_t / ELECTRON_MASS_KG)

    @property
    def classical_hall_param(self) -> float:
        if self.nu_en_hz <= 0.0:
            return float("inf")
        return self.omega_ce_rad_per_s / self.nu_en_hz

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["dx_m"] = self.dx_m
        data["dy_m"] = self.dy_m
        data["macro_weight"] = self.macro_weight
        data["ionization_total_rate_per_m"] = self.ionization_total_rate_per_m
        data["ion_pairs_per_step"] = self.ion_pairs_per_step
        data["initial_particles_per_species"] = self.initial_particles_per_species
        data["omega_ce_rad_per_s"] = self.omega_ce_rad_per_s
        return data


def penning_ionization_source_rate(
    r_m: float | np.ndarray,
    config: LandmarkPenning2DConfig | None = None,
) -> float | np.ndarray:
    """Evaluate central Gaussian ionization source ``S(r) = S_0 * exp(-(r / r_0)^2)`` [m^-3 s^-1]."""
    cfg = config if config is not None else LandmarkPenning2DConfig()
    inv_r0_sq = 1.0 / (cfg.r0_m * cfg.r0_m)
    if np.ndim(r_m) == 0:
        rf = float(r_m)
        return cfg.s0_m3_per_s * exp(-(rf * rf) * inv_r0_sq)
    ra = np.asarray(r_m, dtype=np.float64)
    return cfg.s0_m3_per_s * np.exp(-(ra * ra) * inv_r0_sq)


def sample_penning_ionization_xy(
    u_r: float | np.ndarray,
    u_theta: float | np.ndarray,
    config: LandmarkPenning2DConfig | None = None,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Exact inverse-CDF polar sampler for truncated 2D Gaussian ``S(r)`` in ``[-L/2, +L/2]^2``."""
    cfg = config if config is not None else LandmarkPenning2DConfig()
    r_max = 0.48 * cfg.l_m
    u_min = exp(-((r_max / cfg.r0_m) ** 2))
    if np.ndim(u_r) == 0 and np.ndim(u_theta) == 0:
        ur_c = min(max(float(u_r), 0.0), 1.0)
        ut_c = min(max(float(u_theta), 0.0), 1.0)
        u_eff = u_min + (1.0 - u_min) * ur_c
        r = cfg.r0_m * sqrt(max(0.0, -log(u_eff)))
        th = 2.0 * pi * ut_c
        return r * float(np.cos(th)), r * float(np.sin(th))
    ur_a = np.clip(np.asarray(u_r, dtype=np.float64), 0.0, 1.0)
    ut_a = np.clip(np.asarray(u_theta, dtype=np.float64), 0.0, 1.0)
    u_eff = u_min + (1.0 - u_min) * ur_a
    r = cfg.r0_m * np.sqrt(np.maximum(0.0, -np.log(u_eff)))
    th = 2.0 * pi * ut_a
    return r * np.cos(th), r * np.sin(th)


# =============================================================================
# NVIDIA Warp Kernels (CUDA + CPU Parity)
# =============================================================================

if wp is not None:
    F64 = wp.float64
    I64 = wp.int64
    I32 = wp.int32

    @wp.func
    def _deposit_cic_fp_2d(
        x: F64,
        y: F64,
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        fp_grid: wp.array(dtype=I64),
    ):
        fx = x * inv_dx
        i = wp.clamp(int(wp.floor(fx)), 0, nx - 1)
        s = wp.clamp(fx - F64(i), F64(0.0), F64(1.0))

        fy = y * inv_dy
        j = wp.clamp(int(wp.floor(fy)), 0, ny - 1)
        t = wp.clamp(fy - F64(j), F64(0.0), F64(1.0))

        om_s = F64(1.0) - s
        om_t = F64(1.0) - t
        fp_scale = F64(1099511627776.0)
        fp_one = I64(1099511627776)
        q00 = I64(wp.rint(om_s * om_t * fp_scale))
        q10 = I64(wp.rint(s * om_t * fp_scale))
        q01 = I64(wp.rint(om_s * t * fp_scale))
        q11 = fp_one - q00 - q10 - q01

        ny1 = ny + 1
        row0 = i * ny1
        row1 = row0 + ny1
        if q00 != I64(0):
            wp.atomic_add(fp_grid, row0 + j, q00)
        if q10 != I64(0):
            wp.atomic_add(fp_grid, row1 + j, q10)
        if q01 != I64(0):
            wp.atomic_add(fp_grid, row0 + j + 1, q01)
        if q11 != I64(0):
            wp.atomic_add(fp_grid, row1 + j + 1, q11)

    @wp.func
    def _gather_e_cic_2d(
        x: F64,
        y: F64,
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        ex_grid: wp.array(dtype=F64),
        ey_grid: wp.array(dtype=F64),
    ) -> wp.vec2d:
        fx = x * inv_dx
        i = wp.clamp(int(wp.floor(fx)), 0, nx - 1)
        s = wp.clamp(fx - F64(i), F64(0.0), F64(1.0))

        fy = y * inv_dy
        j = wp.clamp(int(wp.floor(fy)), 0, ny - 1)
        t = wp.clamp(fy - F64(j), F64(0.0), F64(1.0))

        om_s = F64(1.0) - s
        om_t = F64(1.0) - t
        w00 = om_s * om_t
        w10 = s * om_t
        w01 = om_s * t
        w11 = s * t

        ny1 = ny + 1
        row0 = i * ny1
        row1 = row0 + ny1
        ex_p = (
            w00 * ex_grid[row0 + j]
            + w10 * ex_grid[row1 + j]
            + w01 * ex_grid[row0 + j + 1]
            + w11 * ex_grid[row1 + j + 1]
        )
        ey_p = (
            w00 * ey_grid[row0 + j]
            + w10 * ey_grid[row1 + j]
            + w01 * ey_grid[row0 + j + 1]
            + w11 * ey_grid[row1 + j + 1]
        )
        return wp.vec2d(ex_p, ey_p)

    # ----------------------------------------------------------------- DST-I & 2D Dirichlet Poisson Kernels

    @wp.kernel
    def _stockham_fft_stage_penning_kernel(
        in_re: wp.array(dtype=F64),
        in_im: wp.array(dtype=F64),
        out_re: wp.array(dtype=F64),
        out_im: wp.array(dtype=F64),
        fft_len: int,
        half: int,
        n_groups: int,
        sign: F64,
    ):
        """One DIT Stockham auto-sort radix-2 butterfly stage across paired rows."""
        tid = wp.tid()
        half_m = fft_len >> 1
        row = tid // half_m
        t = tid - row * half_m
        k = t // n_groups
        g = t - k * n_groups
        two_ng = n_groups << 1
        row_off = row * fft_len

        in0 = row_off + k * two_ng + g
        in1 = in0 + n_groups
        u_re = in_re[in0]
        u_im = in_im[in0]
        v_re = in_re[in1]
        v_im = in_im[in1]

        angle = sign * F64(3.14159265358979323846) * F64(k) / F64(half)
        wr = wp.cos(angle)
        wi = wp.sin(angle)
        t_re = wr * v_re - wi * v_im
        t_im = wr * v_im + wi * v_re

        out0 = row_off + k * n_groups + g
        out1 = row_off + (k + half) * n_groups + g
        out_re[out0] = u_re + t_re
        out_im[out0] = u_im + t_im
        out_re[out1] = u_re - t_re
        out_im[out1] = u_im - t_im

    @wp.kernel
    def _dst1_pack_pairs_kernel(
        in_int: wp.array(dtype=F64),
        re_out: wp.array(dtype=F64),
        im_out: wp.array(dtype=F64),
        n_int_x: int,
        n_int_y: int,
        ny: int,
    ):
        """Pack two real interior rows into one odd-symmetric complex buffer of length 2*ny."""
        tid = wp.tid()
        fft_len = ny << 1
        pair = tid // fft_len
        n = tid - pair * fft_len
        if n == 0 or n == ny:
            re_out[tid] = F64(0.0)
            im_out[tid] = F64(0.0)
            return

        r0 = pair << 1
        r1 = r0 + 1
        if n < ny:
            j = n - 1
            re_out[tid] = in_int[r0 * n_int_y + j]
            if r1 < n_int_x:
                im_out[tid] = in_int[r1 * n_int_y + j]
            else:
                im_out[tid] = F64(0.0)
        else:
            j = (fft_len - n) - 1
            re_out[tid] = -in_int[r0 * n_int_y + j]
            if r1 < n_int_x:
                im_out[tid] = -in_int[r1 * n_int_y + j]
            else:
                im_out[tid] = F64(0.0)

    @wp.kernel
    def _dst1_unpack_pairs_to_hat_kernel(
        re_in: wp.array(dtype=F64),
        im_in: wp.array(dtype=F64),
        hat_out: wp.array(dtype=F64),
        n_int_y: int,
        ny: int,
    ):
        """Extract paired real DST-I modes (scaled by 2) from complex length-2*ny FFT output."""
        tid = wp.tid()
        i = tid // n_int_y
        k = tid - i * n_int_y
        pair = i >> 1
        src_idx = pair * (ny << 1) + (k + 1)
        if (i & 1) == 0:
            hat_out[tid] = -im_in[src_idx]
        else:
            hat_out[tid] = re_in[src_idx]

    @wp.kernel
    def _dst1_unpack_pairs_to_phi_full_kernel(
        re_in: wp.array(dtype=F64),
        im_in: wp.array(dtype=F64),
        phi_full: wp.array(dtype=F64),
        nx: int,
        ny: int,
        inv_2ny: F64,
    ):
        """Unpack paired inverse DST-I solution into full (nx+1)x(ny+1) grid with zero walls."""
        tid = wp.tid()
        ny1 = ny + 1
        i = tid // ny1
        j = tid - i * ny1
        if i == 0 or i == nx or j == 0 or j == ny:
            phi_full[tid] = F64(0.0)
            return
        r = i - 1
        pair = r >> 1
        src_idx = pair * (ny << 1) + j
        if (r & 1) == 0:
            phi_full[tid] = -im_in[src_idx] * inv_2ny
        else:
            phi_full[tid] = re_in[src_idx] * inv_2ny

    @wp.kernel
    def _dst1_direct_kernel(
        in_int: wp.array(dtype=F64),
        sin_tab: wp.array(dtype=F64),
        out_int: wp.array(dtype=F64),
        n_int_y: int,
        scale: F64,
    ):
        """Exact direct DST-I along y for arbitrary (non-power-of-2) ny."""
        tid = wp.tid()
        row = tid // n_int_y
        k = tid - row * n_int_y
        row_off = row * n_int_y
        tab_off = k * n_int_y
        acc = F64(0.0)
        for j in range(n_int_y):
            acc = acc + in_int[row_off + j] * sin_tab[tab_off + j]
        out_int[tid] = acc * scale

    @wp.kernel
    def _unpack_int_to_phi_full_kernel(
        sol_int: wp.array(dtype=F64),
        phi_full: wp.array(dtype=F64),
        nx: int,
        ny: int,
    ):
        tid = wp.tid()
        ny1 = ny + 1
        i = tid // ny1
        j = tid - i * ny1
        if i == 0 or i == nx or j == 0 or j == ny:
            phi_full[tid] = F64(0.0)
        else:
            phi_full[tid] = sol_int[(i - 1) * (ny - 1) + (j - 1)]

    @wp.kernel
    def _thomas_real_x_kernel(
        hat_arr: wp.array(dtype=F64),
        tri_cprime: wp.array(dtype=F64),
        tri_inv_denom: wp.array(dtype=F64),
        off_diag: F64,
        n_int_x: int,
        n_int_y: int,
    ):
        """Coalesced batched real Thomas tridiagonal solve in x for every DST-I mode k."""
        k = wp.tid()
        prev = hat_arr[k] * tri_inv_denom[k]
        hat_arr[k] = prev

        for i in range(1, n_int_x):
            idx = i * n_int_y + k
            prev = (hat_arr[idx] - off_diag * prev) * tri_inv_denom[idx]
            hat_arr[idx] = prev

        nxt = prev
        for step in range(1, n_int_x):
            i = n_int_x - 1 - step
            idx = i * n_int_y + k
            nxt = hat_arr[idx] - tri_cprime[idx] * nxt
            hat_arr[idx] = nxt

    @wp.kernel
    def _fp_to_rhs_dirichlet_kernel(
        ne_fp: wp.array(dtype=I64),
        ni_fp: wp.array(dtype=I64),
        rhs_int: wp.array(dtype=F64),
        ny: int,
        coeff: F64,
    ):
        tid = wp.tid()
        n_int_y = ny - 1
        i = tid // n_int_y
        j = tid - i * n_int_y
        g_idx = (i + 1) * (ny + 1) + (j + 1)
        rhs_int[tid] = coeff * F64(ni_fp[g_idx] - ne_fp[g_idx])

    @wp.kernel
    def _compute_efield_dirichlet_kernel(
        phi_full: wp.array(dtype=F64),
        ex_full: wp.array(dtype=F64),
        ey_full: wp.array(dtype=F64),
        nx: int,
        ny: int,
        inv_dx: F64,
        inv_2dx: F64,
        inv_dy: F64,
        inv_2dy: F64,
    ):
        tid = wp.tid()
        ny1 = ny + 1
        i = tid // ny1
        j = tid - i * ny1
        row = i * ny1

        if i == 0:
            ex_full[tid] = -(phi_full[row + ny1 + j] - phi_full[row + j]) * inv_dx
        elif i == nx:
            ex_full[tid] = -(phi_full[row + j] - phi_full[row - ny1 + j]) * inv_dx
        else:
            ex_full[tid] = -(phi_full[row + ny1 + j] - phi_full[row - ny1 + j]) * inv_2dx

        if j == 0:
            ey_full[tid] = -(phi_full[row + 1] - phi_full[row]) * inv_dy
        elif j == ny:
            ey_full[tid] = -(phi_full[row + ny] - phi_full[row + ny - 1]) * inv_dy
        else:
            ey_full[tid] = -(phi_full[row + j + 1] - phi_full[row + j - 1]) * inv_2dy

    # ----------------------------------------------------------------- Particle Kernels

    @wp.kernel
    def _zero_fp_grids_penning_kernel(
        ne_fp: wp.array(dtype=I64),
        ni_fp: wp.array(dtype=I64),
    ):
        tid = wp.tid()
        ne_fp[tid] = I64(0)
        ni_fp[tid] = I64(0)

    @wp.kernel
    def _deposit_species_penning_kernel(
        px: wp.array(dtype=F64),
        py: wp.array(dtype=F64),
        state_i32: wp.array(dtype=I32),
        tail_slot: int,
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        fp_grid: wp.array(dtype=I64),
    ):
        p = wp.tid()
        if p >= state_i32[tail_slot]:
            return
        x = px[p]
        if x < F64(0.0):
            return
        _deposit_cic_fp_2d(x, py[p], inv_dx, inv_dy, nx, ny, fp_grid)

    @wp.kernel
    def _half_step_back_boris_penning_kernel(
        px: wp.array(dtype=F64),
        py: wp.array(dtype=F64),
        vx: wp.array(dtype=F64),
        vy: wp.array(dtype=F64),
        n_count: int,
        ex_grid: wp.array(dtype=F64),
        ey_grid: wp.array(dtype=F64),
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        h_half_back: F64,
        tz_half_back: F64,
        sz_half_back: F64,
    ):
        """Half-step backward Boris velocity stagger v^{-1/2} at t = 0."""
        p = wp.tid()
        if p >= n_count:
            return
        x = px[p]
        if x < F64(0.0):
            return
        e_vec = _gather_e_cic_2d(x, py[p], inv_dx, inv_dy, nx, ny, ex_grid, ey_grid)
        vxm = vx[p] + h_half_back * e_vec[0]
        vym = vy[p] + h_half_back * e_vec[1]
        vxp_t = vxm + vym * tz_half_back
        vyp_t = vym - vxm * tz_half_back
        vxp = vxm + vyp_t * sz_half_back
        vyp = vym - vxp_t * sz_half_back
        vx[p] = vxp + h_half_back * e_vec[0]
        vy[p] = vyp + h_half_back * e_vec[1]

    @wp.kernel
    def _push_deposit_electrons_penning_kernel(
        px: wp.array(dtype=F64),
        py: wp.array(dtype=F64),
        vx: wp.array(dtype=F64),
        vy: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        state_i32: wp.array(dtype=I32),
        ex_grid: wp.array(dtype=F64),
        ey_grid: wp.array(dtype=F64),
        ne_fp: wp.array(dtype=I64),
        counters_i32: wp.array(dtype=I32),
        l_m: F64,
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        dt: F64,
        h_e: F64,
        tz_e: F64,
        sz_e: F64,
        p_coll_en: F64,
        seed_base: int,
    ):
        """Fused magnetized electron Boris push + optional e-n elastic scattering + 4-wall absorb + int64 deposit."""
        p = wp.tid()
        if p >= state_i32[1]:
            return
        x = px[p]
        if x < F64(0.0):
            return
        y = py[p]

        e_vec = _gather_e_cic_2d(x, y, inv_dx, inv_dy, nx, ny, ex_grid, ey_grid)
        vxm = vx[p] + h_e * e_vec[0]
        vym = vy[p] + h_e * e_vec[1]
        vxp_t = vxm + vym * tz_e
        vyp_t = vym - vxm * tz_e
        vxp = vxm + vyp_t * sz_e
        vyp = vym - vxp_t * sz_e
        vx_new = vxp + h_e * e_vec[0]
        vy_new = vyp + h_e * e_vec[1]

        if p_coll_en > F64(0.0):
            step_id = state_i32[0]
            rng = wp.rand_init(seed_base + step_id * 5 + 3, p)
            if F64(wp.randf(rng)) < p_coll_en:
                vz_old = vz[p]
                vmag = wp.sqrt(vx_new * vx_new + vy_new * vy_new + vz_old * vz_old)
                cos_chi = F64(1.0) - F64(2.0) * F64(wp.randf(rng))
                sin_chi = wp.sqrt(wp.max(F64(0.0), F64(1.0) - cos_chi * cos_chi))
                phi_sc = F64(6.28318530717958647692) * F64(wp.randf(rng))
                vx_new = vmag * sin_chi * wp.cos(phi_sc)
                vy_new = vmag * sin_chi * wp.sin(phi_sc)
                vz[p] = vmag * cos_chi
                wp.atomic_add(counters_i32, 2, I32(1))

        x_new = x + vx_new * dt
        y_new = y + vy_new * dt
        if x_new <= F64(0.0) or x_new >= l_m or y_new <= F64(0.0) or y_new >= l_m:
            px[p] = F64(-1.0)
            wp.atomic_add(counters_i32, 0, I32(1))
            return

        px[p] = x_new
        py[p] = y_new
        vx[p] = vx_new
        vy[p] = vy_new
        _deposit_cic_fp_2d(x_new, y_new, inv_dx, inv_dy, nx, ny, ne_fp)

    @wp.kernel
    def _push_deposit_ions_penning_kernel(
        px: wp.array(dtype=F64),
        py: wp.array(dtype=F64),
        vx: wp.array(dtype=F64),
        vy: wp.array(dtype=F64),
        state_i32: wp.array(dtype=I32),
        ex_grid: wp.array(dtype=F64),
        ey_grid: wp.array(dtype=F64),
        ni_fp: wp.array(dtype=I64),
        counters_i32: wp.array(dtype=I32),
        l_m: F64,
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        dt: F64,
        h_i: F64,
        tz_i: F64,
        sz_i: F64,
    ):
        """Fused weakly-magnetized/unmagnetized Xe+ Boris push + 4-wall absorb + int64 deposit."""
        p = wp.tid()
        if p >= state_i32[2]:
            return
        x = px[p]
        if x < F64(0.0):
            return
        y = py[p]

        e_vec = _gather_e_cic_2d(x, y, inv_dx, inv_dy, nx, ny, ex_grid, ey_grid)
        vxm = vx[p] + h_i * e_vec[0]
        vym = vy[p] + h_i * e_vec[1]
        vxp_t = vxm + vym * tz_i
        vyp_t = vym - vxm * tz_i
        vxp = vxm + vyp_t * sz_i
        vyp = vym - vxp_t * sz_i
        vx_new = vxp + h_i * e_vec[0]
        vy_new = vyp + h_i * e_vec[1]

        x_new = x + vx_new * dt
        y_new = y + vy_new * dt
        if x_new <= F64(0.0) or x_new >= l_m or y_new <= F64(0.0) or y_new >= l_m:
            px[p] = F64(-1.0)
            wp.atomic_add(counters_i32, 1, I32(1))
            return

        px[p] = x_new
        py[p] = y_new
        vx[p] = vx_new
        vy[p] = vy_new
        _deposit_cic_fp_2d(x_new, y_new, inv_dx, inv_dy, nx, ny, ni_fp)

    # ----------------------------------------------------------------- Injection & Bookkeeping Kernels

    @wp.kernel
    def _prepare_injection_penning_kernel(
        state_i32: wp.array(dtype=I32),
        acc_f64: wp.array(dtype=F64),
        ion_pairs_per_step: F64,
        beam_e_per_step: F64,
    ):
        acc = acc_f64[0] + ion_pairs_per_step
        n_ion = int(wp.floor(acc))
        acc_f64[0] = acc - F64(n_ion)
        state_i32[5] = I32(n_ion)

        acc_b = acc_f64[1] + beam_e_per_step
        n_beam = int(wp.floor(acc_b))
        acc_f64[1] = acc_b - F64(n_beam)
        state_i32[6] = I32(n_beam)

    @wp.kernel
    def _inject_and_deposit_penning_kernel(
        ex_x: wp.array(dtype=F64),
        ex_y: wp.array(dtype=F64),
        ex_vx: wp.array(dtype=F64),
        ex_vy: wp.array(dtype=F64),
        ex_vz: wp.array(dtype=F64),
        ix_x: wp.array(dtype=F64),
        ix_y: wp.array(dtype=F64),
        ix_vx: wp.array(dtype=F64),
        ix_vy: wp.array(dtype=F64),
        ix_vz: wp.array(dtype=F64),
        state_i32: wp.array(dtype=I32),
        ne_fp: wp.array(dtype=I64),
        ni_fp: wp.array(dtype=I64),
        e_cap: int,
        i_cap: int,
        inj_stride: int,
        seed_base: int,
        half_l: F64,
        r0_m: F64,
        u_min_trunc: F64,
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        v_th_e: F64,
        v_th_i: F64,
    ):
        """Spawn central Gaussian beam ionization e-/Xe+ pairs + primary beam electrons."""
        tid = wp.tid()
        step_id = state_i32[0]
        e_base = state_i32[1]
        i_base = state_i32[2]
        n_ion = state_i32[5]
        n_beam = state_i32[6]

        k = tid
        while k < n_ion:
            rng = wp.rand_init(seed_base + step_id * 5 + 1, k)
            u_r = wp.clamp(F64(wp.randf(rng)), F64(1.0e-7), F64(1.0))
            u_th = F64(wp.randf(rng))
            u_eff = u_min_trunc + (F64(1.0) - u_min_trunc) * u_r
            rad = r0_m * wp.sqrt(wp.max(F64(0.0), -wp.log(u_eff)))
            th = F64(6.28318530717958647692) * u_th
            xp = half_l + rad * wp.cos(th)
            yp = half_l + rad * wp.sin(th)

            evx = F64(wp.randn(rng)) * v_th_e
            evy = F64(wp.randn(rng)) * v_th_e
            evz = F64(wp.randn(rng)) * v_th_e

            ivx = F64(wp.randn(rng)) * v_th_i
            ivy = F64(wp.randn(rng)) * v_th_i
            ivz = F64(wp.randn(rng)) * v_th_i

            e_idx = e_base + k
            i_idx = i_base + k
            if e_idx < e_cap and i_idx < i_cap:
                ex_x[e_idx] = xp
                ex_y[e_idx] = yp
                ex_vx[e_idx] = evx
                ex_vy[e_idx] = evy
                ex_vz[e_idx] = evz
                _deposit_cic_fp_2d(xp, yp, inv_dx, inv_dy, nx, ny, ne_fp)

                ix_x[i_idx] = xp
                ix_y[i_idx] = yp
                ix_vx[i_idx] = ivx
                ix_vy[i_idx] = ivy
                ix_vz[i_idx] = ivz
                _deposit_cic_fp_2d(xp, yp, inv_dx, inv_dy, nx, ny, ni_fp)
            else:
                wp.atomic_max(state_i32, 7, I32(1))
            k = k + inj_stride

        k = tid
        while k < n_beam:
            rng = wp.rand_init(seed_base + step_id * 5 + 2, k)
            u_r = wp.clamp(F64(wp.randf(rng)), F64(1.0e-7), F64(1.0))
            u_th = F64(wp.randf(rng))
            u_eff = u_min_trunc + (F64(1.0) - u_min_trunc) * u_r
            rad = r0_m * wp.sqrt(wp.max(F64(0.0), -wp.log(u_eff)))
            th = F64(6.28318530717958647692) * u_th
            xp = half_l + rad * wp.cos(th)
            yp = half_l + rad * wp.sin(th)

            evx = F64(wp.randn(rng)) * v_th_e
            evy = F64(wp.randn(rng)) * v_th_e
            evz = F64(wp.randn(rng)) * v_th_e

            e_idx = e_base + n_ion + k
            if e_idx < e_cap:
                ex_x[e_idx] = xp
                ex_y[e_idx] = yp
                ex_vx[e_idx] = evx
                ex_vy[e_idx] = evy
                ex_vz[e_idx] = evz
                _deposit_cic_fp_2d(xp, yp, inv_dx, inv_dy, nx, ny, ne_fp)
            else:
                wp.atomic_max(state_i32, 7, I32(1))
            k = k + inj_stride

    @wp.kernel
    def _finalize_step_penning_kernel(
        state_i32: wp.array(dtype=I32),
        counters_i32: wp.array(dtype=I32),
        cum_counters_i64: wp.array(dtype=I64),
        e_cap: int,
        i_cap: int,
    ):
        n_ew = counters_i32[0]
        n_iw = counters_i32[1]
        n_en_coll = counters_i32[2]
        n_ion = state_i32[5]
        n_beam = state_i32[6]

        new_e_tail = state_i32[1] + n_ion + n_beam
        new_i_tail = state_i32[2] + n_ion
        if new_e_tail > e_cap:
            new_e_tail = e_cap
            state_i32[7] = I32(1)
        if new_i_tail > i_cap:
            new_i_tail = i_cap
            state_i32[7] = I32(1)

        state_i32[1] = I32(new_e_tail)
        state_i32[2] = I32(new_i_tail)
        state_i32[3] = state_i32[3] + n_ion + n_beam - n_ew
        state_i32[4] = state_i32[4] + n_ion - n_iw
        state_i32[0] = state_i32[0] + I32(1)

        cum_counters_i64[0] = cum_counters_i64[0] + I64(n_ew)
        cum_counters_i64[1] = cum_counters_i64[1] + I64(n_iw)
        cum_counters_i64[2] = cum_counters_i64[2] + I64(n_ion)
        cum_counters_i64[3] = cum_counters_i64[3] + I64(n_en_coll)

        counters_i32[0] = I32(0)
        counters_i32[1] = I32(0)
        counters_i32[2] = I32(0)

    # ----------------------------------------------------------------- Compaction & Moments Kernels

    @wp.kernel
    def _mark_alive_penning_kernel(
        px: wp.array(dtype=F64),
        n_tail: int,
        flags: wp.array(dtype=I32),
    ):
        p = wp.tid()
        flags[p] = I32(1) if (p < n_tail and px[p] >= F64(0.0)) else I32(0)

    @wp.kernel
    def _scatter_compact_penning_kernel(
        src_x: wp.array(dtype=F64),
        src_y: wp.array(dtype=F64),
        src_vx: wp.array(dtype=F64),
        src_vy: wp.array(dtype=F64),
        src_vz: wp.array(dtype=F64),
        flags: wp.array(dtype=I32),
        dst_idx: wp.array(dtype=I32),
        dst_x: wp.array(dtype=F64),
        dst_y: wp.array(dtype=F64),
        dst_vx: wp.array(dtype=F64),
        dst_vy: wp.array(dtype=F64),
        dst_vz: wp.array(dtype=F64),
    ):
        p = wp.tid()
        if flags[p] != I32(0):
            d = dst_idx[p]
            dst_x[d] = src_x[p]
            dst_y[d] = src_y[p]
            dst_vx[d] = src_vx[p]
            dst_vy[d] = src_vy[p]
            dst_vz[d] = src_vz[p]

    @wp.kernel
    def _accumulate_moments_penning_kernel(
        px: wp.array(dtype=F64),
        py: wp.array(dtype=F64),
        vx: wp.array(dtype=F64),
        vy: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        n_tail: int,
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        cnt_grid: wp.array(dtype=F64),
        vx_grid: wp.array(dtype=F64),
        vy_grid: wp.array(dtype=F64),
        vz_grid: wp.array(dtype=F64),
        v2_grid: wp.array(dtype=F64),
        ke_sum: wp.array(dtype=F64),
    ):
        """Accumulate NGP node velocity moments (count, vx, vy, vz, v^2) on GPU."""
        p = wp.tid()
        if p >= n_tail:
            return
        x = px[p]
        if x < F64(0.0):
            return
        y = py[p]
        i = wp.clamp(int(wp.rint(x * inv_dx)), 0, nx)
        j = wp.clamp(int(wp.rint(y * inv_dy)), 0, ny)
        idx = i * (ny + 1) + j
        vxp = vx[p]
        vyp = vy[p]
        vzp = vz[p]
        v2 = vxp * vxp + vyp * vyp + vzp * vzp
        wp.atomic_add(cnt_grid, idx, F64(1.0))
        wp.atomic_add(vx_grid, idx, vxp)
        wp.atomic_add(vy_grid, idx, vyp)
        wp.atomic_add(vz_grid, idx, vzp)
        wp.atomic_add(v2_grid, idx, v2)
        wp.atomic_add(ke_sum, 0, v2)


# =============================================================================
# Exact 2D Dirichlet-x / Dirichlet-y GPU Poisson Solver (Pure NVIDIA Warp DST-I)
# =============================================================================


class Dirichlet2DPoisson:
    """Exact 2D Cartesian Dirichlet-x / Dirichlet-y Poisson solver on NVIDIA Warp.

    Solves the 5-point finite-difference system on interior nodes
    ``i = 1 .. nx - 1``, ``j = 1 .. ny - 1`` with grounded Dirichlet boundaries
    ``phi = 0`` on all 4 walls (``i in {0, nx}`` or ``j in {0, ny}``):

    .. math::

        -\\frac{\\phi_{i-1,j} - 2\\phi_{i,j} + \\phi_{i+1,j}}{\\Delta x^2}
        -\\frac{\\phi_{i,j-1} - 2\\phi_{i,j} + \\phi_{i,j+1}}{\\Delta y^2}
        = \\frac{\\rho_{i,j}}{\\varepsilon_0}

    Uses an exact Type-I Discrete Sine Transform (DST-I) along ``y`` — mapped
    for power-of-2 ``ny`` onto a paired-row odd-symmetric Stockham radix-2 FFT
    of length ``2 * ny`` (two real rows per complex FFT), and falling back to an
    exact precomputed sine table for arbitrary non-power-of-2 ``ny`` — coupled
    with a coalesced batched real Thomas tridiagonal solve in ``x``. Achieves
    ``< 1e-13`` discrete FP64 residual on both CPU and CUDA with zero host sync
    and full CUDA Graph capture compatibility.
    """

    def __init__(self, nx: int, ny: int, dx_m: float, dy_m: float, device: str | Any = "auto") -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is required for Dirichlet2DPoisson")
        self.nx = _int_min("nx", nx, 2)
        self.ny = _int_min("ny", ny, 2)
        self.dx_m = _positive_real("dx_m", dx_m)
        self.dy_m = _positive_real("dy_m", dy_m)
        self.n_int_x = self.nx - 1
        self.n_int_y = self.ny - 1
        self.n_int_tot = self.n_int_x * self.n_int_y
        self.n_nodes = (self.nx + 1) * (self.ny + 1)
        self.device = _resolve_device(device)
        self.is_pow2 = _is_power_of_two(self.ny)
        self.fft_len = 2 * self.ny
        self.log2_fft = self.fft_len.bit_length() - 1 if self.is_pow2 else 0
        self.n_pairs = (self.n_int_x + 1) // 2
        self._tile_engine: Any = None
        if self.device.is_cuda and self.is_pow2 and 16 <= self.ny <= 512 and tile_smem_2d_available():
            try:
                self._tile_engine = TileSmem2DEngine.get(int(self.device.ordinal))
            except Exception:
                self._tile_engine = None

        self.inv_dx2 = 1.0 / (self.dx_m * self.dx_m)
        self.inv_dy2 = 1.0 / (self.dy_m * self.dy_m)
        self.off_diag = -self.inv_dx2

        # Exact discrete Dirichlet y-Laplacian eigenvalues:
        # lambda_k = (4 / dy^2) sin^2(pi * k / (2 * ny)), k = 1 .. ny - 1
        k_modes = np.arange(1, self.ny, dtype=np.float64)
        lam_y_host = (4.0 * self.inv_dy2) * np.sin((0.5 * pi / float(self.ny)) * k_modes) ** 2
        self.lam_y_dev = wp.array(lam_y_host, dtype=wp.float64, device=self.device)

        # Precompute Thomas forward-sweep coefficients in (n_int_x, n_int_y) coalesced layout
        cprime = np.zeros((self.n_int_x, self.n_int_y), dtype=np.float64)
        inv_denom = np.zeros((self.n_int_x, self.n_int_y), dtype=np.float64)
        b0 = 2.0 * self.inv_dx2 + lam_y_host
        inv_denom[0, :] = 1.0 / b0
        cprime[0, :] = self.off_diag * inv_denom[0, :]
        for i in range(1, self.n_int_x):
            denom = b0 - self.off_diag * cprime[i - 1, :]
            inv_denom[i, :] = 1.0 / denom
            cprime[i, :] = self.off_diag * inv_denom[i, :]
        self.tri_cprime_dev = wp.array(cprime.ravel(), dtype=wp.float64, device=self.device)
        self.tri_inv_denom_dev = wp.array(inv_denom.ravel(), dtype=wp.float64, device=self.device)

        self.hat_buf = wp.zeros(self.n_int_tot, dtype=wp.float64, device=self.device)

        if self.is_pow2:
            n_fft_tot = self.n_pairs * self.fft_len
            self.re_a = wp.zeros(n_fft_tot, dtype=wp.float64, device=self.device)
            self.im_a = wp.zeros(n_fft_tot, dtype=wp.float64, device=self.device)
            self.re_b = wp.zeros(n_fft_tot, dtype=wp.float64, device=self.device)
            self.im_b = wp.zeros(n_fft_tot, dtype=wp.float64, device=self.device)
            self.sin_tab_dev = None
            self._sol_int_tmp = None
        else:
            ang = (pi / float(self.ny)) * np.outer(k_modes, k_modes)
            self.sin_tab_dev = wp.array(np.sin(ang).ravel(), dtype=wp.float64, device=self.device)
            self._sol_int_tmp = wp.zeros(self.n_int_tot, dtype=wp.float64, device=self.device)
            self.re_a = None
            self.im_a = None
            self.re_b = None
            self.im_b = None

    def _launch_paired_fft(self) -> tuple[Any, Any]:
        assert wp is not None
        dev = self.device
        src_re, src_im = self.re_a, self.im_a
        dst_re, dst_im = self.re_b, self.im_b
        bfly_dim = self.n_pairs * (self.fft_len // 2)
        for s in range(self.log2_fft):
            half = 1 << s
            n_groups = self.fft_len >> (s + 1)
            wp.launch(
                _stockham_fft_stage_penning_kernel,
                dim=bfly_dim,
                inputs=[src_re, src_im, dst_re, dst_im, self.fft_len, half, n_groups, -1.0],
                device=dev,
            )
            src_re, dst_re = dst_re, src_re
            src_im, dst_im = dst_im, src_im
        return src_re, src_im

    def launch_solve_from_rhs(self, rhs_int_dev: Any, phi_full_dev: Any) -> None:
        """Solve 2D Dirichlet-Dirichlet Poisson on GPU directly from interior ``rhs_int_dev``."""
        assert wp is not None
        if self._tile_engine is not None:
            self._tile_engine.solve_dirichlet_2d_poisson(
                rhs_int_dev,
                self.hat_buf,
                self.tri_cprime_dev,
                self.tri_inv_denom_dev,
                phi_full_dev,
                nx=self.nx,
                ny=self.ny,
                off_diag=self.off_diag,
                lam_y=self.lam_y_dev,
            )
            return
        dev = self.device
        if self.is_pow2:
            n_fft_tot = self.n_pairs * self.fft_len
            # 1. Forward DST-I along y (paired real rows -> length 2*ny odd complex FFT)
            wp.launch(
                _dst1_pack_pairs_kernel,
                dim=n_fft_tot,
                inputs=[rhs_int_dev, self.re_a, self.im_a, self.n_int_x, self.n_int_y, self.ny],
                device=dev,
            )
            re_k, im_k = self._launch_paired_fft()
            wp.launch(
                _dst1_unpack_pairs_to_hat_kernel,
                dim=self.n_int_tot,
                inputs=[re_k, im_k, self.hat_buf, self.n_int_y, self.ny],
                device=dev,
            )
            # 2. Exact real batched Thomas solve in x
            wp.launch(
                _thomas_real_x_kernel,
                dim=self.n_int_y,
                inputs=[
                    self.hat_buf,
                    self.tri_cprime_dev,
                    self.tri_inv_denom_dev,
                    self.off_diag,
                    self.n_int_x,
                    self.n_int_y,
                ],
                device=dev,
            )
            # 3. Inverse DST-I along y and unpack into full (nx+1)x(ny+1) grid with zero walls
            wp.launch(
                _dst1_pack_pairs_kernel,
                dim=n_fft_tot,
                inputs=[self.hat_buf, self.re_a, self.im_a, self.n_int_x, self.n_int_y, self.ny],
                device=dev,
            )
            re_out, im_out = self._launch_paired_fft()
            wp.launch(
                _dst1_unpack_pairs_to_phi_full_kernel,
                dim=self.n_nodes,
                inputs=[re_out, im_out, phi_full_dev, self.nx, self.ny, 1.0 / float(2 * self.ny)],
                device=dev,
            )
        else:
            wp.launch(
                _dst1_direct_kernel,
                dim=self.n_int_tot,
                inputs=[rhs_int_dev, self.sin_tab_dev, self.hat_buf, self.n_int_y, 1.0],
                device=dev,
            )
            wp.launch(
                _thomas_real_x_kernel,
                dim=self.n_int_y,
                inputs=[
                    self.hat_buf,
                    self.tri_cprime_dev,
                    self.tri_inv_denom_dev,
                    self.off_diag,
                    self.n_int_x,
                    self.n_int_y,
                ],
                device=dev,
            )
            wp.launch(
                _dst1_direct_kernel,
                dim=self.n_int_tot,
                inputs=[self.hat_buf, self.sin_tab_dev, self._sol_int_tmp, self.n_int_y, 2.0 / float(self.ny)],
                device=dev,
            )
            wp.launch(
                _unpack_int_to_phi_full_kernel,
                dim=self.n_nodes,
                inputs=[self._sol_int_tmp, phi_full_dev, self.nx, self.ny],
                device=dev,
            )

    def solve_numpy(self, rho_xy: np.ndarray) -> np.ndarray:
        """Convenience host-array wrapper returning ``phi`` of shape ``(nx + 1, ny + 1)``."""
        assert wp is not None
        rho = np.asarray(rho_xy, dtype=np.float64)
        if rho.shape != (self.nx + 1, self.ny + 1):
            raise PIC2DValidationError(
                f"rho_xy must have shape {(self.nx + 1, self.ny + 1)}, got {rho.shape}"
            )
        rhs_int = np.ascontiguousarray(rho[1 : self.nx, 1 : self.ny] / EPSILON_0_F_PER_M, dtype=np.float64)
        rhs_dev = wp.array(rhs_int.ravel(), dtype=wp.float64, device=self.device)
        phi_dev = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.device)
        self.launch_solve_from_rhs(rhs_dev, phi_dev)
        wp.synchronize_device(self.device)
        return phi_dev.numpy().reshape(self.nx + 1, self.ny + 1).copy()

    def residual_linf(self, phi_xy: np.ndarray, rho_xy: np.ndarray) -> float:
        """Compute exact discrete infinity-norm relative residual on interior nodes + walls."""
        phi = np.asarray(phi_xy, dtype=np.float64)
        rho = np.asarray(rho_xy, dtype=np.float64)
        rhs = rho[1 : self.nx, 1 : self.ny] / EPSILON_0_F_PER_M
        p_int = phi[1 : self.nx, 1 : self.ny]
        lap_x = (phi[0 : self.nx - 1, 1 : self.ny] - 2.0 * p_int + phi[2 : self.nx + 1, 1 : self.ny]) * self.inv_dx2
        lap_y = (phi[1 : self.nx, 0 : self.ny - 1] - 2.0 * p_int + phi[1 : self.nx, 2 : self.ny + 1]) * self.inv_dy2
        lhs = -(lap_x + lap_y)
        res = float(np.max(np.abs(lhs - rhs)))
        bc_err = max(
            float(np.max(np.abs(phi[0, :]))),
            float(np.max(np.abs(phi[-1, :]))),
            float(np.max(np.abs(phi[:, 0]))),
            float(np.max(np.abs(phi[:, -1]))),
        )
        op_scale = max(self.inv_dx2, self.inv_dy2) * float(np.max(np.abs(phi)))
        denom = max(float(np.max(np.abs(rhs))), float(np.max(np.abs(lhs))), op_scale, 1.0)
        return max(res / denom, bc_err / max(float(np.max(np.abs(phi))), 1.0))


# =============================================================================
# Diagnostics & Run Result Dataclasses
# =============================================================================


@dataclass(slots=True)
class PenningSnapshot2D:
    """2D ``(nx + 1, ny + 1)`` field and plasma moment snapshot."""

    step: int
    time_s: float
    x_m: np.ndarray
    y_m: np.ndarray
    phi_xy: np.ndarray
    e_x_xy: np.ndarray
    e_y_xy: np.ndarray
    ne_xy: np.ndarray
    ni_xy: np.ndarray
    te_xy: np.ndarray
    ve_x_xy: np.ndarray
    ve_y_xy: np.ndarray


@dataclass(slots=True)
class PenningRadialProfile:
    """Azimuthally averaged 1D radial profiles over ``r in [0, L/2]``."""

    r_m: np.ndarray
    ni_r: np.ndarray
    ne_r: np.ndarray
    phi_r: np.ndarray
    er_r: np.ndarray
    te_r: np.ndarray
    v_exb_r: np.ndarray


@dataclass(slots=True)
class PenningRunResult:
    """Complete Penning spoke simulation output including mode history, profiles, and telemetry."""

    config: dict[str, Any]
    device: str
    total_steps: int
    duration_s: float
    elapsed_s: float
    steps_per_sec: float
    mean_total_particles: float
    ns_per_particle_step: float
    compactions: int
    graph_captures: int
    history: list[dict[str, float]]
    avg_radial_profile: PenningRadialProfile
    final_snapshot_2d: PenningSnapshot2D
    summary: dict[str, float]


# =============================================================================
# Azimuthal Spoke Mode Decomposition & Frequency Extraction
# =============================================================================


def compute_annular_spoke_modes(
    snap: PenningSnapshot2D,
    r_min_m: float,
    r_max_m: float,
    b_z_t: float,
) -> dict[str, float]:
    """Compute azimuthal Fourier modes ``m = 1, 2, 3, 4`` and anomalous transport on an annulus."""
    xx, yy = np.meshgrid(snap.x_m, snap.y_m, indexing="ij")
    rr = np.hypot(xx, yy)
    theta = np.arctan2(yy, xx)
    ring = (rr >= r_min_m) & (rr <= r_max_m)
    if not np.any(ring):
        ring = rr > 0.0

    ni_ring = snap.ni_xy[ring]
    ne_ring = snap.ne_xy[ring]
    phi_ring = snap.phi_xy[ring]
    th_ring = theta[ring]
    cos_th = np.cos(th_ring)
    sin_th = np.sin(th_ring)

    n_ring = float(ni_ring.size)
    ni_mean = float(np.mean(ni_ring))
    ne_mean = float(np.mean(ne_ring))
    ni_norm = max(ni_mean, 1.0e-30)

    out: dict[str, float] = {
        "ring_ni_mean_m3": ni_mean,
        "ring_ne_mean_m3": ne_mean,
        "ring_phi_mean_v": float(np.mean(phi_ring)),
    }

    for m in (1, 2, 3, 4):
        c_m = np.cos(float(m) * th_ring)
        s_m = np.sin(float(m) * th_ring)
        # Density mode m: crest phase theta_m = atan2(sum n sin(m*theta), sum n cos(m*theta)) / m
        # (for m=1, theta_1 is the direct physical azimuth of the spoke peak)
        a_n = (2.0 / n_ring) * float(np.sum(ni_ring * c_m))
        b_n = (2.0 / n_ring) * float(np.sum(ni_ring * s_m))
        amp_n = sqrt(a_n * a_n + b_n * b_n)
        phase_n = float(np.arctan2(b_n, a_n))

        a_p = (2.0 / n_ring) * float(np.sum(phi_ring * c_m))
        b_p = (2.0 / n_ring) * float(np.sum(phi_ring * s_m))
        amp_p = sqrt(a_p * a_p + b_p * b_p)
        phase_p = float(np.arctan2(b_p, a_p))

        out[f"m{m}_amp"] = amp_n / ni_norm
        out[f"m{m}_ni_amp_m3"] = amp_n
        out[f"m{m}_phase_rad"] = phase_n
        out[f"phi_m{m}_amp_v"] = amp_p
        out[f"phi_m{m}_phase_rad"] = phase_p

    # Radial & azimuthal electric fields and E x B drift on the annulus
    ex_ring = snap.e_x_xy[ring]
    ey_ring = snap.e_y_xy[ring]
    er_ring = ex_ring * cos_th + ey_ring * sin_th
    eth_ring = -ex_ring * sin_th + ey_ring * cos_th

    er_mean = float(np.mean(er_ring))
    er_rms = float(np.sqrt(np.mean(er_ring * er_ring)))
    eth_rms = float(np.sqrt(np.mean(eth_ring * eth_ring)))

    bz_safe = b_z_t if abs(b_z_t) > 1.0e-12 else 1.0e-12
    v_exb_mean = abs(er_mean) / abs(bz_safe)
    v_exb_rms = er_rms / abs(bz_safe)

    # Anomalous cross-field radial electron flux from azimuthal E_theta x B fluctuations:
    # v_{r,ExB} = +E_theta / B_z  =>  Gamma_{e,r}^{anom} = <n_e * E_theta / B_z>
    gamma_e_anom = float(np.mean(ne_ring * (eth_ring / bz_safe)))

    # Direct kinetic radial and azimuthal electron fluxes on the ring
    ve_r_ring = snap.ve_x_xy[ring] * cos_th + snap.ve_y_xy[ring] * sin_th
    ve_th_ring = -snap.ve_x_xy[ring] * sin_th + snap.ve_y_xy[ring] * cos_th
    gamma_e_r_kinetic = float(np.mean(ne_ring * ve_r_ring))
    gamma_e_th_kinetic = float(np.mean(ne_ring * ve_th_ring))

    out["er_ring_mean_vm"] = er_mean
    out["er_ring_rms_vm"] = er_rms
    out["etheta_ring_rms_vm"] = eth_rms
    out["v_exb_ring_m_per_s"] = v_exb_mean
    out["v_exb_ring_rms_m_per_s"] = v_exb_rms
    out["gamma_e_anom_m2s"] = gamma_e_anom
    out["gamma_e_r_kinetic_m2s"] = gamma_e_r_kinetic
    out["gamma_e_th_kinetic_m2s"] = gamma_e_th_kinetic
    return out


def estimate_spoke_frequency_from_history(
    history: list[dict[str, float]],
    r_mid_m: float,
    *,
    start_step: int = 0,
) -> dict[str, float]:
    """Extract ``m = 1`` spoke rotation frequency (kHz) and phase speed from mode time series."""
    win = [h for h in history if int(h["step"]) >= start_step and h["step"] > 0.0]
    if len(win) < 3:
        win = [h for h in history if h["step"] > 0.0]
    if len(win) < 2:
        return {
            "f_spoke_khz": 0.0,
            "f_spoke_signed_khz": 0.0,
            "f_spoke_fft_khz": 0.0,
            "omega_spoke_rad_per_s": 0.0,
            "v_spoke_m_per_s": 0.0,
            "v_spoke_over_v_exb": 0.0,
            "phase_r2": 0.0,
        }

    t_s = np.array([h["time_s"] for h in win], dtype=np.float64)
    phase = np.array([h["m1_phase_rad"] for h in win], dtype=np.float64)
    amp = np.array([h["m1_amp"] for h in win], dtype=np.float64)
    unwrapped = np.unwrap(phase)

    # Amplitude-weighted linear regression of unwrapped phase theta_1(t) = omega * t + c
    w = np.maximum(amp * amp, 1.0e-12)
    w_sum = float(np.sum(w))
    t_bar = float(np.sum(w * t_s) / w_sum)
    p_bar = float(np.sum(w * unwrapped) / w_sum)
    dt = t_s - t_bar
    dp = unwrapped - p_bar
    denom = float(np.sum(w * dt * dt))
    omega = float(np.sum(w * dt * dp) / denom) if denom > 1.0e-30 else 0.0

    # Goodness of linear rotation fit R^2
    pred = omega * dt
    ss_res = float(np.sum(w * (dp - pred) ** 2))
    ss_tot = float(np.sum(w * dp * dp))
    r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1.0e-30 else 0.0

    f_signed_khz = (omega / (2.0 * pi)) * 1.0e-3
    f_abs_khz = abs(f_signed_khz)
    v_spoke = abs(omega) * r_mid_m

    # Spectral peak cross-check from complex m=1 mode signal C_1(t) = A_1 * exp(i * theta_1)
    f_fft_khz = f_abs_khz
    if t_s.size >= 8:
        dt_mean = float(np.mean(np.diff(t_s)))
        if dt_mean > 0.0:
            sig = amp * np.exp(1j * phase)
            sig = sig - np.mean(sig)
            spec = np.abs(np.fft.fft(sig))
            freqs = np.fft.fftfreq(sig.size, d=dt_mean)
            # Exclude DC bin 0
            spec[0] = 0.0
            idx_pk = int(np.argmax(spec))
            f_fft_khz = abs(float(freqs[idx_pk])) * 1.0e-3

    v_exb_vals = np.array([h.get("v_exb_ring_rms_m_per_s", 0.0) for h in win], dtype=np.float64)
    v_exb_ref = float(np.mean(v_exb_vals))
    ratio = v_spoke / v_exb_ref if v_exb_ref > 1.0e-12 else 0.0

    return {
        "f_spoke_khz": f_abs_khz,
        "f_spoke_signed_khz": f_signed_khz,
        "f_spoke_fft_khz": f_fft_khz,
        "omega_spoke_rad_per_s": omega,
        "v_spoke_m_per_s": v_spoke,
        "v_spoke_over_v_exb": ratio,
        "phase_r2": r2,
    }


# =============================================================================
# Main GPU-Resident LANDMARK 2D Penning Crossed-Field Spoke PIC Solver
# =============================================================================


class LandmarkPenning2DSolver:
    """GPU-resident NVIDIA Warp 2D3V radial-azimuthal Penning crossed-field spoke PIC engine.

    Implements the Villafana et al. (2021) / Carlsson et al. (2018) / Powis et al. (2025)
    square grounded conducting Penning cavity benchmark with:
    * Zero per-step host-device synchronization (all counters & injections on GPU).
    * CUDA Graph capture over full steps for near-zero kernel launch overhead.
    * Exact 2D Dirichlet-Dirichlet DST-I Poisson solver (< 1e-13 FP64 residual).
    * Fused Boris push + optional e-n elastic collisions + exact ``int64`` fixed-point
      (``2^40``) CIC charge deposition (0-ULP total charge conservation).
    * Lazy GPU stream compaction via ``wp.utils.array_scan``.
    """

    def __init__(self, config: LandmarkPenning2DConfig | None = None) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is required for LandmarkPenning2DSolver")
        self.config = config if config is not None else LandmarkPenning2DConfig()
        self.device = _resolve_device(self.config.device)
        self.is_cuda = bool(getattr(self.device, "is_cuda", str(self.device).startswith("cuda")))

        cfg = self.config
        self.nx = cfg.nx
        self.ny = cfg.ny
        self.dx = cfg.dx_m
        self.dy = cfg.dy_m
        self.inv_dx = 1.0 / self.dx
        self.inv_dy = 1.0 / self.dy
        self.inv_2dx = 0.5 * self.inv_dx
        self.inv_2dy = 0.5 * self.inv_dy
        self.n_nodes = (self.nx + 1) * (self.ny + 1)
        self.n_int_nodes = (self.nx - 1) * (self.ny - 1)
        self.half_l = 0.5 * cfg.l_m

        # Species thermal & Boris constants
        self.v_th_e = sqrt(cfg.te0_ev * EV_J / ELECTRON_MASS_KG)
        self.v_th_i = sqrt(cfg.ti0_ev * EV_J / cfg.ion_mass_kg)
        self.h_e = (-ELEMENTARY_CHARGE_C * cfg.dt_s) / (2.0 * ELECTRON_MASS_KG)
        self.tz_e = self.h_e * cfg.b_z_t
        self.sz_e = (2.0 * self.tz_e) / (1.0 + self.tz_e * self.tz_e)

        self.h_i = (ELEMENTARY_CHARGE_C * cfg.dt_s) / (2.0 * cfg.ion_mass_kg)
        self.tz_i = (self.h_i * cfg.b_z_t) if cfg.magnetize_ions else 0.0
        self.sz_i = (2.0 * self.tz_i) / (1.0 + self.tz_i * self.tz_i)

        # Electron-neutral elastic collision probability per step
        self.p_coll_en = (1.0 - exp(-cfg.nu_en_hz * cfg.dt_s)) if cfg.nu_en_hz > 0.0 else 0.0

        # Gaussian source truncation bound u_min = exp(-(0.48*L / r0)^2)
        r_max_inj = 0.48 * cfg.l_m
        self.u_min_trunc = exp(-((r_max_inj / cfg.r0_m) ** 2))

        self.macro_weight = cfg.macro_weight
        self.ion_pairs_per_step = cfg.ion_pairs_per_step
        self.beam_electrons_per_step = cfg.beam_electrons_per_step
        self.rho_fp_to_rhs = (
            ELEMENTARY_CHARGE_C
            * self.macro_weight
            / (self.dx * self.dy * EPSILON_0_F_PER_M * FIXED_POINT_SCALE)
        )
        self.fp_to_density = self.macro_weight / (self.dx * self.dy * FIXED_POINT_SCALE)

        # Exact 2D Dirichlet-Dirichlet DST-I Poisson solver
        self.poisson = Dirichlet2DPoisson(self.nx, self.ny, self.dx, self.dy, device=self.device)

        # Grid arrays
        self.ne_fp = wp.zeros(self.n_nodes, dtype=wp.int64, device=self.device)
        self.ni_fp = wp.zeros(self.n_nodes, dtype=wp.int64, device=self.device)
        self.rhs_int = wp.zeros(self.n_int_nodes, dtype=wp.float64, device=self.device)
        self.phi = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.device)
        self.e_x = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.device)
        self.e_y = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.device)

        # Precompute centered grid coordinates and radial bin indices for fast diagnostics
        self._x_m = np.linspace(-self.half_l, self.half_l, self.nx + 1, dtype=np.float64)
        self._y_m = np.linspace(-self.half_l, self.half_l, self.ny + 1, dtype=np.float64)
        xx, yy = np.meshgrid(self._x_m, self._y_m, indexing="ij")
        self._rr_2d = np.hypot(xx, yy)
        self._cos_th_2d = np.where(self._rr_2d > 0.0, xx / np.maximum(self._rr_2d, 1.0e-30), 1.0)
        self._sin_th_2d = np.where(self._rr_2d > 0.0, yy / np.maximum(self._rr_2d, 1.0e-30), 0.0)
        self._r_edges = np.linspace(0.0, self.half_l, cfg.n_radial_bins + 1, dtype=np.float64)
        self._r_centers = 0.5 * (self._r_edges[:-1] + self._r_edges[1:])
        self._r_bin_idx = np.clip(
            np.digitize(self._rr_2d.ravel(), self._r_edges) - 1, 0, cfg.n_radial_bins - 1
        )
        self._r_bin_counts = np.bincount(self._r_bin_idx, minlength=cfg.n_radial_bins).astype(np.float64)
        self._center_mask = self._rr_2d <= max(cfg.r0_m, 2.0 * max(self.dx, self.dy))

        # Moment diagnostic scratch grids (allocated on demand)
        self._diag_grids: tuple[Any, ...] | None = None

        # Particle buffers
        n0 = cfg.initial_particles_per_species
        self.e_cap = max(int(ceil_int(n0 * cfg.capacity_factor)), n0 + 16384)
        self.i_cap = max(int(ceil_int(n0 * cfg.capacity_factor)), n0 + 16384)
        self._alloc_particles(self.e_cap, self.i_cap)

        # Compaction scratch pool (allocated on demand)
        self._scratch_cap = 0
        self._sc_flags: Any = None
        self._sc_scan: Any = None
        self._sc_x: Any = None
        self._sc_y: Any = None
        self._sc_vx: Any = None
        self._sc_vy: Any = None
        self._sc_vz: Any = None

        # GPU state & counters
        # state_i32: [step, e_tail, i_tail, e_alive, i_alive, n_ion_step, unused, overflow_flag]
        self.state_i32 = wp.zeros(8, dtype=wp.int32, device=self.device)
        # counters_i32: [n_e_wall, n_i_wall, n_en_coll, unused]
        self.counters_i32 = wp.zeros(4, dtype=wp.int32, device=self.device)
        # cum_counters_i64: [cum_e_wall, cum_i_wall, cum_ion_pairs, cum_en_coll]
        self.cum_counters_i64 = wp.zeros(4, dtype=wp.int64, device=self.device)
        self.acc_f64 = wp.zeros(2, dtype=wp.float64, device=self.device)

        self.inj_launch_dim = max(1024, min(65536, 16 * max(1, int(ceil_int(self.ion_pairs_per_step)))))

        # Host-mirrored tracking
        self._step_host = 0
        self._ne_tail_host = n0
        self._ni_tail_host = n0
        self._ne_alive_host = n0
        self._ni_alive_host = n0
        self._last_diag_step = 0
        self._compactions = 0
        self._graph_captures = 0

        # CUDA graph cache
        self._step_graph: Any = None
        self._graph_e_dim: int = 0
        self._graph_i_dim: int = 0

        # General-purpose 32x32 Tile-SMEM + SMEM FP64 E-field + concurrent stream engine
        self._tile_engine: Any = None
        self._wl_e: Any = None
        self._wl_i: Any = None
        self._s_main: Any = None
        self._s_ion: Any = None
        self._s_aux: Any = None
        self._ev_efield: Any = None
        self._ev_ion: Any = None
        self._ev_aux: Any = None
        if self.is_cuda and tile_smem_2d_available():
            try:
                self._tile_engine = TileSmem2DEngine.get(int(self.device.ordinal))
                tcfg = TileSmem2DEngine.recommend_config(n0)
                self._wl_e = self._tile_engine.create_worklist(self.nx, self.ny, config=tcfg)
                self._wl_i = self._tile_engine.create_worklist(self.nx, self.ny, config=tcfg)
                self._s_main = wp.get_stream(self.device)
                self._s_ion = wp.Stream(self.device)
                self._s_aux = wp.Stream(self.device)
                self._ev_efield = wp.Event(self.device)
                self._ev_ion = wp.Event(self.device)
                self._ev_aux = wp.Event(self.device)
            except Exception:
                self._tile_engine = None

        self._use_tile_smem_push = bool(self._tile_engine is not None and n0 >= 1_500_000)
        self._initialize_plasma()
        if self._use_tile_smem_push:
            self._tile_sort_species("electron")
            self._tile_sort_species("ion")

    def _alloc_particles(self, e_cap: int, i_cap: int) -> None:
        assert wp is not None
        dev = self.device
        self.e_cap = int(e_cap)
        self.i_cap = int(i_cap)
        self.ex_x = wp.full(self.e_cap, -1.0, dtype=wp.float64, device=dev)
        self.ex_y = wp.zeros(self.e_cap, dtype=wp.float64, device=dev)
        self.ex_vx = wp.zeros(self.e_cap, dtype=wp.float64, device=dev)
        self.ex_vy = wp.zeros(self.e_cap, dtype=wp.float64, device=dev)
        self.ex_vz = wp.zeros(self.e_cap, dtype=wp.float64, device=dev)

        self.ix_x = wp.full(self.i_cap, -1.0, dtype=wp.float64, device=dev)
        self.ix_y = wp.zeros(self.i_cap, dtype=wp.float64, device=dev)
        self.ix_vx = wp.zeros(self.i_cap, dtype=wp.float64, device=dev)
        self.ix_vy = wp.zeros(self.i_cap, dtype=wp.float64, device=dev)
        self.ix_vz = wp.zeros(self.i_cap, dtype=wp.float64, device=dev)

    def _invalidate_graph(self) -> None:
        self._step_graph = None
        self._graph_e_dim = 0
        self._graph_i_dim = 0

    def _initialize_plasma(self) -> None:
        """Initialize strictly axisymmetric neutral plasma (n_e = n_i) + leapfrog velocity stagger."""
        assert wp is not None
        cfg = self.config
        n0 = cfg.initial_particles_per_species
        rng = np.random.default_rng(cfg.seed)

        if cfg.init_profile == "uniform":
            cell_ix = np.repeat(np.arange(self.nx, dtype=np.float64), self.ny * cfg.ppc)
            cell_iy = np.tile(np.repeat(np.arange(self.ny, dtype=np.float64), cfg.ppc), self.nx)
            ux = rng.uniform(1.0e-7, 1.0 - 1.0e-7, size=n0)
            uy = rng.uniform(1.0e-7, 1.0 - 1.0e-7, size=n0)
            x0 = (cell_ix + ux) * self.dx
            y0 = (cell_iy + uy) * self.dy
        else:
            # Strictly axisymmetric initial mixture: 70% central Gaussian column (sigma = 2 * r0)
            # + 30% uniform low-density background, placed with matched e-/Xe+ positions so
            # rho(t = 0) == 0 everywhere and initial azimuthal asymmetry is pure thermal noise.
            n_col = int(0.70 * n0)
            n_bg = n0 - n_col
            sigma_col = min(2.0 * cfg.r0_m, 0.30 * cfg.l_m)
            r_max = 0.48 * cfg.l_m
            u_min = exp(-((r_max / sigma_col) ** 2))
            u_r = rng.uniform(1.0e-7, 1.0, size=n_col)
            u_th = rng.uniform(0.0, 1.0, size=n_col)
            rad = sigma_col * np.sqrt(np.maximum(0.0, -np.log(u_min + (1.0 - u_min) * u_r)))
            th = 2.0 * pi * u_th
            x_col = self.half_l + rad * np.cos(th)
            y_col = self.half_l + rad * np.sin(th)

            x_bg = rng.uniform(1.0e-7 * cfg.l_m, (1.0 - 1.0e-7) * cfg.l_m, size=n_bg)
            y_bg = rng.uniform(1.0e-7 * cfg.l_m, (1.0 - 1.0e-7) * cfg.l_m, size=n_bg)

            x0 = np.concatenate([x_col, x_bg])
            y0 = np.concatenate([y_col, y_bg])

        e_vx0 = rng.normal(0.0, self.v_th_e, size=n0)
        e_vy0 = rng.normal(0.0, self.v_th_e, size=n0)
        e_vz0 = rng.normal(0.0, self.v_th_e, size=n0)

        i_vx0 = rng.normal(0.0, self.v_th_i, size=n0)
        i_vy0 = rng.normal(0.0, self.v_th_i, size=n0)
        i_vz0 = rng.normal(0.0, self.v_th_i, size=n0)

        dev = self.device
        wp.copy(self.ex_x, wp.array(x0, dtype=wp.float64, device=dev), count=n0)
        wp.copy(self.ex_y, wp.array(y0, dtype=wp.float64, device=dev), count=n0)
        wp.copy(self.ex_vx, wp.array(e_vx0, dtype=wp.float64, device=dev), count=n0)
        wp.copy(self.ex_vy, wp.array(e_vy0, dtype=wp.float64, device=dev), count=n0)
        wp.copy(self.ex_vz, wp.array(e_vz0, dtype=wp.float64, device=dev), count=n0)

        wp.copy(self.ix_x, wp.array(x0, dtype=wp.float64, device=dev), count=n0)
        wp.copy(self.ix_y, wp.array(y0, dtype=wp.float64, device=dev), count=n0)
        wp.copy(self.ix_vx, wp.array(i_vx0, dtype=wp.float64, device=dev), count=n0)
        wp.copy(self.ix_vy, wp.array(i_vy0, dtype=wp.float64, device=dev), count=n0)
        wp.copy(self.ix_vz, wp.array(i_vz0, dtype=wp.float64, device=dev), count=n0)

        init_state = np.array([0, n0, n0, n0, n0, 0, 0, 0], dtype=np.int32)
        wp.copy(self.state_i32, wp.array(init_state, dtype=wp.int32, device=dev))
        self.counters_i32.zero_()
        self.cum_counters_i64.zero_()
        self.acc_f64.zero_()

        # Initial charge deposition & field solve at t = 0
        self.ne_fp.zero_()
        self.ni_fp.zero_()
        wp.launch(
            _deposit_species_penning_kernel,
            dim=n0,
            inputs=[self.ex_x, self.ex_y, self.state_i32, 1, self.inv_dx, self.inv_dy, self.nx, self.ny, self.ne_fp],
            device=dev,
        )
        wp.launch(
            _deposit_species_penning_kernel,
            dim=n0,
            inputs=[self.ix_x, self.ix_y, self.state_i32, 2, self.inv_dx, self.inv_dy, self.nx, self.ny, self.ni_fp],
            device=dev,
        )
        self._launch_poisson_and_efield()

        # Half-step backward velocity stagger v^{-1/2} for exact leapfrog Boris
        he_hb = -0.5 * self.h_e
        tze_hb = he_hb * cfg.b_z_t
        sze_hb = (2.0 * tze_hb) / (1.0 + tze_hb * tze_hb)
        wp.launch(
            _half_step_back_boris_penning_kernel,
            dim=n0,
            inputs=[
                self.ex_x,
                self.ex_y,
                self.ex_vx,
                self.ex_vy,
                n0,
                self.e_x,
                self.e_y,
                self.inv_dx,
                self.inv_dy,
                self.nx,
                self.ny,
                he_hb,
                tze_hb,
                sze_hb,
            ],
            device=dev,
        )

        hi_hb = -0.5 * self.h_i
        tzi_hb = (hi_hb * cfg.b_z_t) if cfg.magnetize_ions else 0.0
        szi_hb = (2.0 * tzi_hb) / (1.0 + tzi_hb * tzi_hb)
        wp.launch(
            _half_step_back_boris_penning_kernel,
            dim=n0,
            inputs=[
                self.ix_x,
                self.ix_y,
                self.ix_vx,
                self.ix_vy,
                n0,
                self.e_x,
                self.e_y,
                self.inv_dx,
                self.inv_dy,
                self.nx,
                self.ny,
                hi_hb,
                tzi_hb,
                szi_hb,
            ],
            device=dev,
        )
        wp.synchronize_device(dev)

    # ----------------------------------------------------------------- Step Launchers

    def _launch_poisson_and_efield(self) -> None:
        assert wp is not None
        dev = self.device
        wp.launch(
            _fp_to_rhs_dirichlet_kernel,
            dim=self.n_int_nodes,
            inputs=[self.ne_fp, self.ni_fp, self.rhs_int, self.ny, self.rho_fp_to_rhs],
            device=dev,
        )
        self.poisson.launch_solve_from_rhs(self.rhs_int, self.phi)
        wp.launch(
            _compute_efield_dirichlet_kernel,
            dim=self.n_nodes,
            inputs=[
                self.phi,
                self.e_x,
                self.e_y,
                self.nx,
                self.ny,
                self.inv_dx,
                self.inv_2dx,
                self.inv_dy,
                self.inv_2dy,
            ],
            device=dev,
        )

    def _launch_one_step(self, e_dim: int, i_dim: int) -> None:
        assert wp is not None
        dev = self.device
        cfg = self.config

        # 1. Exact 2D Dirichlet-Dirichlet DST-I Poisson + E-field
        self._launch_poisson_and_efield()

        # 2. Zero charge accumulators for fused next-step deposit
        wp.launch(_zero_fp_grids_penning_kernel, dim=self.n_nodes, inputs=[self.ne_fp, self.ni_fp], device=dev)

        # 3 & 4. Fused electron + ion push & exact int64 CIC deposit
        if self._tile_engine is not None:
            self._s_main.record_event(self._ev_efield)
            self._s_ion.wait_event(self._ev_efield)
            if self._use_tile_smem_push:
                self._s_aux.wait_event(self._ev_efield)
                self._tile_engine.push_deposit_cartesian_f64(
                    self._wl_e,
                    self.ex_x, self.ex_y, self.ex_vx, self.ex_vy, self.ex_vz,
                    self.e_x, self.e_y, self.ne_fp,
                    self.counters_i32, self.state_i32, 1,
                    lx=cfg.l_m, ly=cfg.l_m, inv_dx=self.inv_dx, inv_dy=self.inv_dy,
                    y_periodic=False, bfield_mode=1, dt=cfg.dt_s, h_qm=self.h_e,
                    bz_const=cfg.b_z_t, p_coll_en=self.p_coll_en, rng_seed=cfg.seed,
                    ctr_xmin_slot=0, ctr_xmax_slot=0, ctr_coll_slot=2,
                    stream=self._s_main, tail_stream=self._s_aux,
                )
                self._tile_engine.push_deposit_cartesian_f64(
                    self._wl_i,
                    self.ix_x, self.ix_y, self.ix_vx, self.ix_vy, None,
                    self.e_x, self.e_y, self.ni_fp,
                    self.counters_i32, self.state_i32, 2,
                    lx=cfg.l_m, ly=cfg.l_m, inv_dx=self.inv_dx, inv_dy=self.inv_dy,
                    y_periodic=False, bfield_mode=1 if abs(self.tz_i) > 0.0 else 0,
                    dt=cfg.dt_s, h_qm=self.h_i, bz_const=cfg.b_z_t,
                    ctr_xmin_slot=1, ctr_xmax_slot=1, ctr_coll_slot=2,
                    stream=self._s_ion, tail_stream=self._s_aux,
                )
                self._s_ion.record_event(self._ev_ion)
                self._s_aux.record_event(self._ev_aux)
                self._s_main.wait_event(self._ev_ion)
                self._s_main.wait_event(self._ev_aux)
            else:
                self._tile_engine.push_deposit_warp_agg_cartesian_f64(
                    self.ex_x, self.ex_y, self.ex_vx, self.ex_vy, self.ex_vz,
                    self.e_x, self.e_y, self.ne_fp,
                    self.counters_i32, self.state_i32, 1,
                    nx=self.nx, ny=self.ny, lx=cfg.l_m, ly=cfg.l_m,
                    inv_dx=self.inv_dx, inv_dy=self.inv_dy,
                    y_periodic=False, bfield_mode=1, dt=cfg.dt_s, h_qm=self.h_e,
                    bz_const=cfg.b_z_t, p_coll_en=self.p_coll_en, rng_seed=cfg.seed,
                    ctr_xmin_slot=0, ctr_xmax_slot=0, ctr_coll_slot=2,
                    stream=self._s_main,
                )
                self._tile_engine.push_deposit_warp_agg_cartesian_f64(
                    self.ix_x, self.ix_y, self.ix_vx, self.ix_vy, None,
                    self.e_x, self.e_y, self.ni_fp,
                    self.counters_i32, self.state_i32, 2,
                    nx=self.nx, ny=self.ny, lx=cfg.l_m, ly=cfg.l_m,
                    inv_dx=self.inv_dx, inv_dy=self.inv_dy,
                    y_periodic=False, bfield_mode=1 if abs(self.tz_i) > 0.0 else 0,
                    dt=cfg.dt_s, h_qm=self.h_i, bz_const=cfg.b_z_t,
                    ctr_xmin_slot=1, ctr_xmax_slot=1, ctr_coll_slot=2,
                    stream=self._s_ion,
                )
                self._s_ion.record_event(self._ev_ion)
                self._s_main.wait_event(self._ev_ion)
        else:
            # 3. Fused electron Boris push + optional e-n collision + 4-wall absorb + int64 deposit
            wp.launch(
                _push_deposit_electrons_penning_kernel,
                dim=e_dim,
                inputs=[
                    self.ex_x,
                    self.ex_y,
                    self.ex_vx,
                    self.ex_vy,
                    self.ex_vz,
                    self.state_i32,
                    self.e_x,
                    self.e_y,
                    self.ne_fp,
                    self.counters_i32,
                    cfg.l_m,
                    self.inv_dx,
                    self.inv_dy,
                    self.nx,
                    self.ny,
                    cfg.dt_s,
                    self.h_e,
                    self.tz_e,
                    self.sz_e,
                    self.p_coll_en,
                    cfg.seed,
                ],
                device=dev,
            )

            # 4. Fused Xe+ ion Boris push + 4-wall absorb + int64 deposit
            wp.launch(
                _push_deposit_ions_penning_kernel,
                dim=i_dim,
                inputs=[
                    self.ix_x,
                    self.ix_y,
                    self.ix_vx,
                    self.ix_vy,
                    self.state_i32,
                    self.e_x,
                    self.e_y,
                    self.ni_fp,
                    self.counters_i32,
                    cfg.l_m,
                    self.inv_dx,
                    self.inv_dy,
                    self.nx,
                    self.ny,
                    cfg.dt_s,
                    self.h_i,
                    self.tz_i,
                    self.sz_i,
                ],
                device=dev,
            )

        # 5. Central Gaussian beam ionization & primary beam electron counts on GPU
        wp.launch(
            _prepare_injection_penning_kernel,
            dim=1,
            inputs=[self.state_i32, self.acc_f64, self.ion_pairs_per_step, self.beam_electrons_per_step],
            device=dev,
        )

        # 6. Spawn & immediately deposit central Gaussian e-/Xe+ pairs
        wp.launch(
            _inject_and_deposit_penning_kernel,
            dim=self.inj_launch_dim,
            inputs=[
                self.ex_x,
                self.ex_y,
                self.ex_vx,
                self.ex_vy,
                self.ex_vz,
                self.ix_x,
                self.ix_y,
                self.ix_vx,
                self.ix_vy,
                self.ix_vz,
                self.state_i32,
                self.ne_fp,
                self.ni_fp,
                self.e_cap,
                self.i_cap,
                self.inj_launch_dim,
                cfg.seed,
                self.half_l,
                cfg.r0_m,
                self.u_min_trunc,
                self.inv_dx,
                self.inv_dy,
                self.nx,
                self.ny,
                self.v_th_e,
                self.v_th_i,
            ],
            device=dev,
        )

        # 7. Scalar bookkeeping
        wp.launch(
            _finalize_step_penning_kernel,
            dim=1,
            inputs=[self.state_i32, self.counters_i32, self.cum_counters_i64, self.e_cap, self.i_cap],
            device=dev,
        )

    # ----------------------------------------------------------------- Compaction & Capacity Management

    def _ensure_compact_scratch(self, min_cap: int) -> None:
        assert wp is not None
        if self._scratch_cap >= min_cap:
            return
        dev = self.device
        cap = int(min_cap)
        self._sc_flags = wp.zeros(cap, dtype=wp.int32, device=dev)
        self._sc_scan = wp.zeros(cap, dtype=wp.int32, device=dev)
        self._sc_x = wp.full(cap, -1.0, dtype=wp.float64, device=dev)
        self._sc_y = wp.zeros(cap, dtype=wp.float64, device=dev)
        self._sc_vx = wp.zeros(cap, dtype=wp.float64, device=dev)
        self._sc_vy = wp.zeros(cap, dtype=wp.float64, device=dev)
        self._sc_vz = wp.zeros(cap, dtype=wp.float64, device=dev)
        self._scratch_cap = cap

    def _tile_sort_species(self, species: Literal["electron", "ion"]) -> int:
        """100% GPU fused spatial tile-sort + dead compaction + worklist build."""
        assert wp is not None and self._tile_engine is not None
        if species == "electron":
            n_tail = self._ne_tail_host
            wl = self._wl_e
            tail_slot = 1
            px, py, vx, vy, vz = self.ex_x, self.ex_y, self.ex_vx, self.ex_vy, self.ex_vz
        else:
            n_tail = self._ni_tail_host
            wl = self._wl_i
            tail_slot = 2
            px, py, vx, vy, vz = self.ix_x, self.ix_y, self.ix_vx, self.ix_vy, self.ix_vz

        if n_tail <= 0:
            wl.meta_i32.zero_()
            return 0
        self._ensure_compact_scratch(n_tail)
        self._tile_engine.sort_species_f64(
            wl,
            px, py, vx, vy, vz, None,
            self._sc_x, self._sc_y, self._sc_vx, self._sc_vy, self._sc_vz, None,
            self.state_i32, tail_slot,
            inv_dx=self.inv_dx, inv_dy=self.inv_dy, update_tail=True,
        )
        n_alive = int(wl.meta_i32.numpy()[1])
        if n_alive > 0:
            wp.copy(px, self._sc_x, count=n_alive)
            wp.copy(py, self._sc_y, count=n_alive)
            wp.copy(vx, self._sc_vx, count=n_alive)
            wp.copy(vy, self._sc_vy, count=n_alive)
            wp.copy(vz, self._sc_vz, count=n_alive)
        return n_alive

    def _compact_species(self, species: Literal["electron", "ion"]) -> int:
        if self._tile_engine is not None:
            return self._tile_sort_species(species)
        assert wp is not None and wp_utils is not None
        dev = self.device
        if species == "electron":
            n_tail = self._ne_tail_host
            px, py, vx, vy, vz = self.ex_x, self.ex_y, self.ex_vx, self.ex_vy, self.ex_vz
        else:
            n_tail = self._ni_tail_host
            px, py, vx, vy, vz = self.ix_x, self.ix_y, self.ix_vx, self.ix_vy, self.ix_vz

        if n_tail <= 0:
            return 0

        self._ensure_compact_scratch(n_tail)
        flags = self._sc_flags[:n_tail]
        scan = self._sc_scan[:n_tail]

        wp.launch(_mark_alive_penning_kernel, dim=n_tail, inputs=[px, n_tail, flags], device=dev)
        wp_utils.array_scan(flags, scan, inclusive=False)
        wp.launch(
            _scatter_compact_penning_kernel,
            dim=n_tail,
            inputs=[
                px,
                py,
                vx,
                vy,
                vz,
                flags,
                scan,
                self._sc_x,
                self._sc_y,
                self._sc_vx,
                self._sc_vy,
                self._sc_vz,
            ],
            device=dev,
        )

        last_flag = int(flags[n_tail - 1 : n_tail].numpy()[0])
        last_scan = int(scan[n_tail - 1 : n_tail].numpy()[0])
        n_alive = last_scan + last_flag

        if n_alive > 0:
            wp.copy(px, self._sc_x, count=n_alive)
            wp.copy(py, self._sc_y, count=n_alive)
            wp.copy(vx, self._sc_vx, count=n_alive)
            wp.copy(vy, self._sc_vy, count=n_alive)
            wp.copy(vz, self._sc_vz, count=n_alive)

        return n_alive

    def _grow_species(self, species: Literal["electron", "ion"], new_cap: int) -> None:
        assert wp is not None
        dev = self.device
        new_cap = int(new_cap)
        nx_a = wp.full(new_cap, -1.0, dtype=wp.float64, device=dev)
        ny_a = wp.zeros(new_cap, dtype=wp.float64, device=dev)
        nvx = wp.zeros(new_cap, dtype=wp.float64, device=dev)
        nvy = wp.zeros(new_cap, dtype=wp.float64, device=dev)
        nvz = wp.zeros(new_cap, dtype=wp.float64, device=dev)
        if species == "electron":
            n_copy = min(self._ne_tail_host, self.e_cap)
            if n_copy > 0:
                wp.copy(nx_a, self.ex_x, count=n_copy)
                wp.copy(ny_a, self.ex_y, count=n_copy)
                wp.copy(nvx, self.ex_vx, count=n_copy)
                wp.copy(nvy, self.ex_vy, count=n_copy)
                wp.copy(nvz, self.ex_vz, count=n_copy)
            self.ex_x, self.ex_y, self.ex_vx, self.ex_vy, self.ex_vz = nx_a, ny_a, nvx, nvy, nvz
            self.e_cap = new_cap
        else:
            n_copy = min(self._ni_tail_host, self.i_cap)
            if n_copy > 0:
                wp.copy(nx_a, self.ix_x, count=n_copy)
                wp.copy(ny_a, self.ix_y, count=n_copy)
                wp.copy(nvx, self.ix_vx, count=n_copy)
                wp.copy(nvy, self.ix_vy, count=n_copy)
                wp.copy(nvz, self.ix_vz, count=n_copy)
            self.ix_x, self.ix_y, self.ix_vx, self.ix_vy, self.ix_vz = nx_a, ny_a, nvx, nvy, nvz
            self.i_cap = new_cap
        self._invalidate_graph()

    def _sync_state_from_device(self) -> np.ndarray:
        assert wp is not None
        st = self.state_i32.numpy()
        self._step_host = int(st[0])
        self._ne_tail_host = int(st[1])
        self._ni_tail_host = int(st[2])
        self._ne_alive_host = int(st[3])
        self._ni_alive_host = int(st[4])
        if int(st[7]) != 0:
            raise PIC2DConvergenceError(
                f"Particle buffer capacity exceeded at step {self._step_host}: "
                f"e_tail={self._ne_tail_host}/{self.e_cap}, i_tail={self._ni_tail_host}/{self.i_cap}. "
                "Increase capacity_factor or reduce compact_interval."
            )
        return st

    def compact(self, *, force: bool = False) -> bool:
        """Compact dead particle slots on GPU and auto-grow buffers if needed."""
        assert wp is not None
        st = self._sync_state_from_device()
        e_dead = self._ne_tail_host - self._ne_alive_host
        i_dead = self._ni_tail_host - self._ni_alive_host
        need_e = (
            force
            or (e_dead > max(2048, int(0.08 * self._ne_tail_host)))
            or (self._ne_tail_host > int(0.82 * self.e_cap))
        )
        need_i = (
            force
            or (i_dead > max(2048, int(0.08 * self._ni_tail_host)))
            or (self._ni_tail_host > int(0.82 * self.i_cap))
        )
        did = False
        sorted_e = False
        sorted_i = False
        if need_e and e_dead > 0:
            n_alive_e = self._compact_species("electron")
            self._ne_tail_host = n_alive_e
            self._ne_alive_host = n_alive_e
            st[1] = np.int32(n_alive_e)
            st[3] = np.int32(n_alive_e)
            did = True
            sorted_e = True
        if need_i and i_dead > 0:
            n_alive_i = self._compact_species("ion")
            self._ni_tail_host = n_alive_i
            self._ni_alive_host = n_alive_i
            st[2] = np.int32(n_alive_i)
            st[4] = np.int32(n_alive_i)
            did = True
            sorted_i = True
        if self._use_tile_smem_push:
            if not sorted_e:
                n_alive_e = self._tile_sort_species("electron")
                self._ne_tail_host = self._ne_alive_host = n_alive_e
                st[1] = np.int32(n_alive_e)
                st[3] = np.int32(n_alive_e)
            if not sorted_i:
                n_alive_i = self._tile_sort_species("ion")
                self._ni_tail_host = self._ni_alive_host = n_alive_i
                st[2] = np.int32(n_alive_i)
                st[4] = np.int32(n_alive_i)
            wp.copy(self.state_i32, wp.array(st, dtype=wp.int32, device=self.device))
            if did:
                self._compactions += 1
        elif did:
            wp.copy(self.state_i32, wp.array(st, dtype=wp.int32, device=self.device))
            self._compactions += 1

        if self._ne_tail_host > int(0.75 * self.e_cap):
            self._grow_species("electron", max(int(self.e_cap * 1.6), self._ne_tail_host + 65536))
        if self._ni_tail_host > int(0.75 * self.i_cap):
            self._grow_species("ion", max(int(self.i_cap * 1.6), self._ni_tail_host + 65536))
        return did

    def _compute_launch_dims(self, batch_steps: int) -> tuple[int, int]:
        per_step_e = max(8, int(ceil_int((self.ion_pairs_per_step + self.beam_electrons_per_step) * 2.0 + 2.0)))
        per_step_i = max(8, int(ceil_int(self.ion_pairs_per_step * 2.0 + 2.0)))
        need_e = self._ne_tail_host + per_step_e * batch_steps + 2048
        need_i = self._ni_tail_host + per_step_i * batch_steps + 2048

        if need_e > self.e_cap:
            self.compact(force=True)
            need_e = self._ne_tail_host + per_step_e * batch_steps + 2048
            if need_e > self.e_cap:
                self._grow_species("electron", max(int(self.e_cap * 1.6), need_e + 65536))
        if need_i > self.i_cap:
            self.compact(force=True)
            need_i = self._ni_tail_host + per_step_i * batch_steps + 2048
            if need_i > self.i_cap:
                self._grow_species("ion", max(int(self.i_cap * 1.6), need_i + 65536))

        if self._graph_e_dim >= need_e and self._graph_e_dim <= self.e_cap and self._graph_e_dim <= int(need_e * 1.35 + 16384):
            e_dim = self._graph_e_dim
        else:
            e_dim = min(self.e_cap, max(need_e, int(need_e * 1.15)))
            e_dim = min(self.e_cap, ((e_dim + 255) // 256) * 256)

        if self._graph_i_dim >= need_i and self._graph_i_dim <= self.i_cap and self._graph_i_dim <= int(need_i * 1.35 + 16384):
            i_dim = self._graph_i_dim
        else:
            i_dim = min(self.i_cap, max(need_i, int(need_i * 1.15)))
            i_dim = min(self.i_cap, ((i_dim + 255) // 256) * 256)

        return max(1, e_dim), max(1, i_dim)

    def step(self, n_steps: int = 1) -> None:
        """Advance the simulation by ``n_steps`` time steps (CUDA-graphed in batches)."""
        assert wp is not None
        n_steps = _int_min("n_steps", n_steps, 0)
        if n_steps == 0:
            return

        remaining = n_steps
        max_batch = max(1, int(self.config.compact_interval))
        use_graph = bool(self.is_cuda and self.config.use_cuda_graph)

        while remaining > 0:
            batch = min(remaining, max_batch)
            e_dim, i_dim = self._compute_launch_dims(batch)

            if use_graph:
                if self._step_graph is None or self._graph_e_dim != e_dim or self._graph_i_dim != i_dim:
                    if self._graph_captures == 0:
                        self._launch_one_step(e_dim, i_dim)
                        wp.synchronize_device(self.device)
                        remaining -= 1
                        batch -= 1
                        if batch <= 0:
                            self._sync_state_from_device()
                            self.compact(force=False)
                            continue
                    wp.capture_begin(device=self.device)
                    try:
                        self._launch_one_step(e_dim, i_dim)
                    finally:
                        self._step_graph = wp.capture_end(device=self.device)
                    self._graph_e_dim = e_dim
                    self._graph_i_dim = i_dim
                    self._graph_captures += 1

                for _ in range(batch):
                    wp.capture_launch(self._step_graph)
            else:
                for _ in range(batch):
                    self._launch_one_step(e_dim, i_dim)

            remaining -= batch
            self._sync_state_from_device()
            self.compact(force=False)

    # ----------------------------------------------------------------- Diagnostics & Snapshots

    def _ensure_diag_grids(self) -> tuple[Any, ...]:
        assert wp is not None
        if self._diag_grids is None:
            dev = self.device
            self._diag_grids = (
                wp.zeros(self.n_nodes, dtype=wp.float64, device=dev),  # cnt
                wp.zeros(self.n_nodes, dtype=wp.float64, device=dev),  # vx
                wp.zeros(self.n_nodes, dtype=wp.float64, device=dev),  # vy
                wp.zeros(self.n_nodes, dtype=wp.float64, device=dev),  # vz
                wp.zeros(self.n_nodes, dtype=wp.float64, device=dev),  # v2
                wp.zeros(1, dtype=wp.float64, device=dev),  # ke_sum
            )
        return self._diag_grids

    def snapshot_2d(self, *, refresh_fields: bool = True) -> PenningSnapshot2D:
        """Extract full 2D ``(nx + 1, ny + 1)`` field and moment arrays."""
        assert wp is not None
        dev = self.device
        self._sync_state_from_device()
        if refresh_fields:
            self._launch_poisson_and_efield()

        cnt_g, vx_g, vy_g, vz_g, v2_g, ke_g = self._ensure_diag_grids()
        for arr in (cnt_g, vx_g, vy_g, vz_g, v2_g, ke_g):
            arr.zero_()

        if self._ne_tail_host > 0:
            wp.launch(
                _accumulate_moments_penning_kernel,
                dim=self._ne_tail_host,
                inputs=[
                    self.ex_x,
                    self.ex_y,
                    self.ex_vx,
                    self.ex_vy,
                    self.ex_vz,
                    self._ne_tail_host,
                    self.inv_dx,
                    self.inv_dy,
                    self.nx,
                    self.ny,
                    cnt_g,
                    vx_g,
                    vy_g,
                    vz_g,
                    v2_g,
                    ke_g,
                ],
                device=dev,
            )
        wp.synchronize_device(dev)

        shape = (self.nx + 1, self.ny + 1)
        e_cnt = cnt_g.numpy().reshape(shape).copy()
        e_vx = vx_g.numpy().reshape(shape).copy()
        e_vy = vy_g.numpy().reshape(shape).copy()
        e_vz = vz_g.numpy().reshape(shape).copy()
        e_v2 = v2_g.numpy().reshape(shape).copy()

        safe_ec = np.maximum(e_cnt, 1.0)
        mean_vx_e = np.where(e_cnt > 0.0, e_vx / safe_ec, 0.0)
        mean_vy_e = np.where(e_cnt > 0.0, e_vy / safe_ec, 0.0)
        mean_vz_e = np.where(e_cnt > 0.0, e_vz / safe_ec, 0.0)
        mean_v2_e = np.where(e_cnt > 0.0, e_v2 / safe_ec, 0.0)
        var_v2_e = np.maximum(0.0, mean_v2_e - (mean_vx_e**2 + mean_vy_e**2 + mean_vz_e**2))
        te_xy = np.where(e_cnt > 0.0, (ELECTRON_MASS_KG / (3.0 * EV_J)) * var_v2_e, 0.0)

        # Densities from exact int64 fixed-point arrays (edges have half area, corners quarter)
        ne_raw = self.ne_fp.numpy().reshape(shape).astype(np.float64) * self.fp_to_density
        ni_raw = self.ni_fp.numpy().reshape(shape).astype(np.float64) * self.fp_to_density
        ne_raw[0, :] *= 2.0
        ne_raw[-1, :] *= 2.0
        ne_raw[:, 0] *= 2.0
        ne_raw[:, -1] *= 2.0
        ni_raw[0, :] *= 2.0
        ni_raw[-1, :] *= 2.0
        ni_raw[:, 0] *= 2.0
        ni_raw[:, -1] *= 2.0

        phi_xy = self.phi.numpy().reshape(shape).copy()
        ex_xy = self.e_x.numpy().reshape(shape).copy()
        ey_xy = self.e_y.numpy().reshape(shape).copy()

        return PenningSnapshot2D(
            step=self._step_host,
            time_s=self._step_host * self.config.dt_s,
            x_m=self._x_m.copy(),
            y_m=self._y_m.copy(),
            phi_xy=phi_xy,
            e_x_xy=ex_xy,
            e_y_xy=ey_xy,
            ne_xy=ne_raw,
            ni_xy=ni_raw,
            te_xy=te_xy,
            ve_x_xy=mean_vx_e,
            ve_y_xy=mean_vy_e,
        )

    def radial_profile_from_snapshot(self, snap: PenningSnapshot2D) -> PenningRadialProfile:
        """Compute azimuthally averaged radial profiles binned over ``r in [0, L/2]``."""
        nb = self.config.n_radial_bins
        idx = self._r_bin_idx
        cnt = np.maximum(self._r_bin_counts, 1.0)

        ni_r = np.bincount(idx, weights=snap.ni_xy.ravel(), minlength=nb) / cnt
        ne_r = np.bincount(idx, weights=snap.ne_xy.ravel(), minlength=nb) / cnt
        phi_r = np.bincount(idx, weights=snap.phi_xy.ravel(), minlength=nb) / cnt

        er_2d = snap.e_x_xy * self._cos_th_2d + snap.e_y_xy * self._sin_th_2d
        er_r = np.bincount(idx, weights=er_2d.ravel(), minlength=nb) / cnt

        # Density-weighted electron temperature per radial bin
        ne_w_sum = np.bincount(idx, weights=snap.ne_xy.ravel(), minlength=nb)
        te_w_sum = np.bincount(idx, weights=(snap.te_xy * snap.ne_xy).ravel(), minlength=nb)
        te_r = np.where(ne_w_sum > 0.0, te_w_sum / np.maximum(ne_w_sum, 1.0e-30), 0.0)

        bz_abs = max(abs(self.config.b_z_t), 1.0e-12)
        v_exb_r = np.abs(er_r) / bz_abs

        return PenningRadialProfile(
            r_m=self._r_centers.copy(),
            ni_r=ni_r,
            ne_r=ne_r,
            phi_r=phi_r,
            er_r=er_r,
            te_r=te_r,
            v_exb_r=v_exb_r,
        )

    def compute_diagnostics(
        self, *, reset_current_window: bool = True
    ) -> tuple[dict[str, float], PenningRadialProfile, PenningSnapshot2D]:
        """Compute scalar spoke & transport diagnostics, 1D radial profile, and 2D snapshot."""
        assert wp is not None
        snap = self.snapshot_2d(refresh_fields=True)
        rad = self.radial_profile_from_snapshot(snap)
        cfg = self.config

        cum = self.cum_counters_i64.numpy().astype(np.float64)
        n_win = max(1, self._step_host - self._last_diag_step)
        win_dt = float(n_win) * cfg.dt_s
        perimeter = 4.0 * cfg.l_m
        flux_scale = self.macro_weight / (perimeter * win_dt)

        gamma_e_wall = float(cum[0]) * flux_scale
        gamma_i_wall = float(cum[1]) * flux_scale
        ion_rate_meas = float(cum[2]) * self.macro_weight / win_dt
        en_coll_rate_hz = (
            float(cum[3]) / max(float(self._ne_alive_host) * win_dt, 1.0e-30)
            if self._ne_alive_host > 0
            else 0.0
        )

        if reset_current_window:
            self.cum_counters_i64.zero_()
            self._last_diag_step = self._step_host

        modes = compute_annular_spoke_modes(
            snap,
            r_min_m=cfg.annulus_r_min_m,
            r_max_m=cfg.annulus_r_max_m,
            b_z_t=cfg.b_z_t,
        )

        # Effective Hall parameter beta_eff = |J_{e,theta}| / |J_{e,r}| on the annulus
        r_mid = 0.5 * (cfg.annulus_r_min_m + cfg.annulus_r_max_m)
        gamma_e_r_wall_equiv = gamma_e_wall * (perimeter / (2.0 * pi * r_mid))
        gamma_e_r_eff = max(abs(modes["gamma_e_anom_m2s"]), abs(gamma_e_r_wall_equiv), 1.0e-30)
        effective_hall_param = abs(modes["gamma_e_th_kinetic_m2s"]) / gamma_e_r_eff

        phi_center_v = float(np.mean(snap.phi_xy[self._center_mask]))
        ni_center_m3 = float(np.mean(snap.ni_xy[self._center_mask]))
        te_mean_ev = (
            float(np.sum(snap.te_xy * snap.ne_xy) / np.maximum(np.sum(snap.ne_xy), 1.0e-30))
            if float(np.sum(snap.ne_xy)) > 0.0
            else 0.0
        )
        w_es_j = float(
            0.5
            * EPSILON_0_F_PER_M
            * np.sum(snap.e_x_xy[1:-1, 1:-1] ** 2 + snap.e_y_xy[1:-1, 1:-1] ** 2)
            * self.dx
            * self.dy
        )

        diag: dict[str, float] = {
            "step": float(self._step_host),
            "time_s": float(self._step_host * cfg.dt_s),
            "time_us": float(self._step_host * cfg.dt_s * 1.0e6),
            "n_e_alive": float(self._ne_alive_host),
            "n_i_alive": float(self._ni_alive_host),
            "total_particles": float(self._ne_alive_host + self._ni_alive_host),
            "total_charge_c": float(
                ELEMENTARY_CHARGE_C * self.macro_weight * (self._ni_alive_host - self._ne_alive_host)
            ),
            "phi_center_v": phi_center_v,
            "phi_max_v": float(np.max(snap.phi_xy)),
            "phi_min_v": float(np.min(snap.phi_xy)),
            "ni_center_m3": ni_center_m3,
            "ni_peak_m3": float(np.max(snap.ni_xy[1:-1, 1:-1])),
            "ne_peak_m3": float(np.max(snap.ne_xy[1:-1, 1:-1])),
            "te_mean_ev": te_mean_ev,
            "gamma_e_wall_m2s": gamma_e_wall,
            "gamma_i_wall_m2s": gamma_i_wall,
            "gamma_e_r_wall_equiv_m2s": gamma_e_r_wall_equiv,
            "ion_rate_measured_per_m_s": ion_rate_meas,
            "en_coll_rate_measured_hz": en_coll_rate_hz,
            "effective_hall_param": effective_hall_param,
            "w_es_j": w_es_j,
        }
        diag.update(modes)
        return diag, rad, snap

    def run(
        self,
        n_steps: int,
        *,
        diag_interval: int = 1000,
        avg_start_step: int | None = None,
        progress_cb: Any = None,
    ) -> PenningRunResult:
        """Run for ``n_steps`` steps, tracking spoke mode evolution and radial profiles."""
        n_steps = _int_min("n_steps", n_steps, 1)
        diag_interval = _int_min("diag_interval", diag_interval, 1)
        start_step = self._step_host
        target_step = start_step + n_steps
        if avg_start_step is None:
            avg_start_step = start_step + int(0.5 * n_steps)

        nb = self.config.n_radial_bins
        history: list[dict[str, float]] = []
        avg_count = 0
        acc_ni = np.zeros(nb, dtype=np.float64)
        acc_ne = np.zeros(nb, dtype=np.float64)
        acc_phi = np.zeros(nb, dtype=np.float64)
        acc_er = np.zeros(nb, dtype=np.float64)
        acc_te = np.zeros(nb, dtype=np.float64)
        acc_vexb = np.zeros(nb, dtype=np.float64)
        particle_sum = 0.0
        particle_samples = 0

        d0, rad, snap = self.compute_diagnostics(reset_current_window=True)
        history.append(d0)

        t0 = time.perf_counter()
        while self._step_host < target_step:
            chunk = min(diag_interval, target_step - self._step_host)
            self.step(chunk)
            d, rad, snap = self.compute_diagnostics(reset_current_window=True)
            history.append(d)
            particle_sum += d["total_particles"]
            particle_samples += 1

            if self._step_host >= avg_start_step:
                acc_ni += rad.ni_r
                acc_ne += rad.ne_r
                acc_phi += rad.phi_r
                acc_er += rad.er_r
                acc_te += rad.te_r
                acc_vexb += rad.v_exb_r
                avg_count += 1

            if progress_cb is not None:
                progress_cb(d, time.perf_counter() - t0)

        elapsed_s = max(time.perf_counter() - t0, 1.0e-9)
        steps_per_sec = float(n_steps) / elapsed_s
        mean_particles = particle_sum / max(1, particle_samples)
        ns_per_pstep = 1.0e9 / max(mean_particles * steps_per_sec, 1.0e-30)

        if avg_count == 0:
            avg_rad = rad
        else:
            inv_c = 1.0 / float(avg_count)
            avg_rad = PenningRadialProfile(
                r_m=rad.r_m.copy(),
                ni_r=acc_ni * inv_c,
                ne_r=acc_ne * inv_c,
                phi_r=acc_phi * inv_c,
                er_r=acc_er * inv_c,
                te_r=acc_te * inv_c,
                v_exb_r=acc_vexb * inv_c,
            )

        win_hist = [h for h in history if h["step"] >= float(avg_start_step) and h["step"] > float(start_step)]
        if not win_hist:
            win_hist = [history[-1]]

        r_mid = 0.5 * (self.config.annulus_r_min_m + self.config.annulus_r_max_m)
        freq_info = estimate_spoke_frequency_from_history(history, r_mid, start_step=avg_start_step)

        summary: dict[str, float] = {
            "phi_center_v": float(np.mean([h["phi_center_v"] for h in win_hist])),
            "phi_center_peak_abs_v": float(np.max([abs(h["phi_center_v"]) for h in history])),
            "ni_center_m3": float(np.mean([h["ni_center_m3"] for h in win_hist])),
            "ni_peak_m3": float(np.mean([h["ni_peak_m3"] for h in win_hist])),
            "te_mean_ev": float(np.mean([h["te_mean_ev"] for h in win_hist])),
            "m1_amp_initial": float(history[0]["m1_amp"]),
            "m1_amp_mean": float(np.mean([h["m1_amp"] for h in win_hist])),
            "m1_amp_max": float(np.max([h["m1_amp"] for h in history])),
            "m2_amp_mean": float(np.mean([h["m2_amp"] for h in win_hist])),
            "m3_amp_mean": float(np.mean([h["m3_amp"] for h in win_hist])),
            "m4_amp_mean": float(np.mean([h["m4_amp"] for h in win_hist])),
            "phi_m1_amp_v": float(np.mean([h["phi_m1_amp_v"] for h in win_hist])),
            "f_spoke_khz": freq_info["f_spoke_khz"],
            "f_spoke_signed_khz": freq_info["f_spoke_signed_khz"],
            "f_spoke_fft_khz": freq_info["f_spoke_fft_khz"],
            "v_spoke_m_per_s": freq_info["v_spoke_m_per_s"],
            "v_exb_ring_m_per_s": float(np.mean([h["v_exb_ring_rms_m_per_s"] for h in win_hist])),
            "v_spoke_over_v_exb": freq_info["v_spoke_over_v_exb"],
            "spoke_phase_r2": freq_info["phase_r2"],
            "gamma_e_wall_m2s": float(np.mean([h["gamma_e_wall_m2s"] for h in win_hist])),
            "gamma_i_wall_m2s": float(np.mean([h["gamma_i_wall_m2s"] for h in win_hist])),
            "gamma_e_anom_m2s": float(np.mean([h["gamma_e_anom_m2s"] for h in win_hist])),
            "effective_hall_param": float(np.mean([h["effective_hall_param"] for h in win_hist])),
            "classical_hall_param": float(self.config.classical_hall_param),
            "final_n_e_alive": float(self._ne_alive_host),
            "final_n_i_alive": float(self._ni_alive_host),
        }

        return PenningRunResult(
            config=self.config.to_dict(),
            device=str(self.device),
            total_steps=n_steps,
            duration_s=n_steps * self.config.dt_s,
            elapsed_s=elapsed_s,
            steps_per_sec=steps_per_sec,
            mean_total_particles=mean_particles,
            ns_per_particle_step=ns_per_pstep,
            compactions=self._compactions,
            graph_captures=self._graph_captures,
            history=history,
            avg_radial_profile=avg_rad,
            final_snapshot_2d=snap,
            summary=summary,
        )
