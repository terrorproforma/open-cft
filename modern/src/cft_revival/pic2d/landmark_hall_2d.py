"""Charoy et al. (2019) PSST 28, 105010 LANDMARK 2D Axial-Azimuthal Hall Thruster PIC Benchmark.

Implements the standardized 2D3V Cartesian axial-azimuthal ``(x, y)`` electrostatic
Particle-In-Cell Hall-thruster benchmark from:

    T. Charoy, J. P. Boeuf, A. Bourdon, J. A. Carlsson, P. Chabert, B. Cuenot,
    D. Eremin, L. Garrigues, K. Hara, I. D. Kaganovich, A. T. Powis,
    A. Smolyakov, D. Sydorenko, A. Tavant, O. Vermorel, and W. Villafana,
    "2D axial-azimuthal particle-in-cell benchmark for low-temperature partially
    magnetized plasmas," Plasma Sources Sci. Technol. 28(10), 105010 (2019),
    DOI: 10.1088/1361-6595/ab46c5.

Designed for high-throughput single-GPU execution on NVIDIA Warp (CUDA with
identical CPU fallback, whole-step CUDA Graph capture, zero per-step host-device
synchronization, fused push+deposit with exact ``int64`` fixed-point charge
conservation, and an exact O(N_x N_y log N_y) pure-Warp Stockham FFT + Thomas
tridiagonal Poisson solver) to enable head-to-head comparison against both the
7-code LANDMARK consensus and Marks & Gorodetsky (2025) WarpX H100 (43.2 h).

Supports:
* ``scheme="explicit_cic"``: Exact Charoy et al. (2019) Table 1 momentum-conserving
  explicit leapfrog Boris / CIC formulation (default ``500 x 256``, ``dt = 5 ps``).
* ``scheme="ecsim"``: Semi-implicit diagonal ECsim / direct-implicit susceptibility
  formulation solving ``-div((1 + chi(x, y)) grad phi) = rho_tilde / eps_0`` on
  GPU via PCG preconditioned by the exact ``y``-averaged ``(1 + <chi>_y(x))``
  FFT+Thomas direct inverse, enabling larger timesteps (``15-25 ps``) and
  coarser grids without finite-grid numerical heating.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from math import asin, cos, exp, floor, isfinite, pi, sqrt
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


#: Published Charoy et al. (2019) PSST 28, 105010 Case 1 (7-code LANDMARK consensus
#: averaged over steady state t = 16-20 us, Figs. 5-7 & Table 2) and Marks &
#: Gorodetsky (2025) J. Electric Propulsion 4:34 WarpX H100/V100 benchmark timings.
CHAROY_2019_REF: dict[str, Any] = {
    "citation": "Charoy et al. (2019), Plasma Sources Sci. Technol. 28(10), 105010",
    "doi": "10.1088/1361-6595/ab46c5",
    "warpx_citation": "Marks & Gorodetsky (2025), J. Electric Propulsion 4, 34",
    "warpx_doi": "10.1007/s44205-025-00133-1",
    "table1_params": {
        "lx_m": 2.5e-2,
        "ly_m": 1.28e-2,
        "nx": 500,
        "ny": 256,
        "dx_m": 5.0e-5,
        "dy_m": 5.0e-5,
        "dt_s": 5.0e-12,
        "duration_s": 20.0e-6,
        "total_steps": 4_000_000,
        "u0_v": 200.0,
        "phi_cathode_v": 0.0,
        "n0_m3": 5.0e16,
        "te0_ev": 10.0,
        "ti0_ev": 0.5,
        "ppc": 100,
        "x_bmax_m": 0.75e-2,
        "b_max_t": 10.0e-3,
        "b0_t": 6.0e-3,
        "bl_t": 1.0e-3,
        "sigma1_m": 0.625e-2,
        "sigma2_m": 0.625e-2,
        "x1_m": 0.25e-2,
        "x2_m": 1.0e-2,
        "jm_a_per_m2": 400.0,
        "x_cathode_inj_m": 2.4e-2,
    },
    "consensus_steady_state_16_20us": {
        "peak_ni_m3": 3.7e17,
        "peak_ni_range_m3": [3.4e17, 4.0e17],
        "peak_ni_x_m": 0.65e-2,
        "peak_ni_x_range_m": [0.58e-2, 0.72e-2],
        "peak_ex_v_per_m": 5.5e4,
        "peak_ex_range_v_per_m": [5.2e4, 5.8e4],
        "peak_ex_x_m": 0.75e-2,
        "peak_ex_x_range_m": [0.70e-2, 0.85e-2],
        "peak_te_ev": 55.0,
        "peak_te_range_ev": [52.0, 58.0],
        "exit_vix_m_per_s": 16500.0,
        "exit_vix_range_m_per_s": [15800.0, 17200.0],
        "j_discharge_a_per_m2": 330.0,
        "j_discharge_range_a_per_m2": [315.0, 345.0],
        "j_e_anode_range_a_per_m2": [315.0, 345.0],
        "j_i_cath_a_per_m2": 275.0,
        "j_i_cath_range_a_per_m2": [260.0, 290.0],
        "j_i_anode_a_per_m2": 125.0,
        "j_i_anode_range_a_per_m2": [110.0, 140.0],
        "ecdi_ey_rms_accel_range_v_per_m": [2.0e3, 1.5e4],
    },
    "warpx_marks2025": {
        "h100_wall_time_hours": 43.2,
        "h100_resampled_wall_time_hours": 36.0,
        "v100_wall_time_hours": 91.2,
        "steps": 4_000_000,
        "duration_us": 20.0,
        "grid": "500 x 256",
        "dt_ps": 5.0,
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


def _int_min(name: str, value: object, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer")
    out = int(value)
    if out < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}")
    return out


def _resolve_device(device: str | Any) -> Any:
    if wp is None:
        raise PIC2DDeviceError("NVIDIA Warp is required for LandmarkHall2DSolver")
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


@dataclass(frozen=True, slots=True)
class LandmarkHall2DConfig:
    """Typed, validated configuration for Charoy et al. (2019) 2D Hall Thruster PIC."""

    nx: int = 500
    ny: int = 256
    lx_m: float = 2.5e-2
    ly_m: float = 1.28e-2
    u0_v: float = 200.0
    phi_cathode_v: float = 0.0
    n0_m3: float = 5.0e16
    te0_ev: float = 10.0
    ti0_ev: float = 0.5
    ppc: int = 100
    dt_s: float = 5.0e-12
    x_bmax_m: float = 0.75e-2
    b_max_t: float = 10.0e-3
    b0_t: float = 6.0e-3
    bl_t: float = 1.0e-3
    sigma1_m: float = 0.625e-2
    sigma2_m: float = 0.625e-2
    x1_m: float = 0.25e-2
    x2_m: float = 1.0e-2
    jm_a_per_m2: float = 400.0
    x_cathode_inj_m: float = 2.4e-2
    ion_mass_kg: float = XENON_MASS_KG
    magnetize_ions: bool = False
    scheme: Literal["explicit_cic", "ecsim"] = "explicit_cic"
    injection_mode: Literal["charoy_anode", "quasi_neutral"] = "charoy_anode"
    ecsim_theta: float = 0.5
    ecsim_pcg_iters: int = 10
    capacity_factor: float = 4.5
    compact_interval: int = 256
    use_cuda_graph: bool = True
    seed: int = 2019
    device: str = "auto"

    def __post_init__(self) -> None:
        nx = _int_min("nx", self.nx, 4)
        ny = _int_min("ny", self.ny, 4)
        lx = _positive_real("lx_m", self.lx_m)
        ly = _positive_real("ly_m", self.ly_m)
        _finite_real("u0_v", self.u0_v)
        _finite_real("phi_cathode_v", self.phi_cathode_v)
        _positive_real("n0_m3", self.n0_m3)
        _positive_real("te0_ev", self.te0_ev)
        _positive_real("ti0_ev", self.ti0_ev)
        _int_min("ppc", self.ppc, 1)
        _positive_real("dt_s", self.dt_s)
        x_bmax = _positive_real("x_bmax_m", self.x_bmax_m)
        if not 0.0 < x_bmax < lx:
            raise PIC2DValidationError("x_bmax_m must lie strictly inside (0, lx_m)")
        _finite_real("b_max_t", self.b_max_t)
        _finite_real("b0_t", self.b0_t)
        _finite_real("bl_t", self.bl_t)
        _positive_real("sigma1_m", self.sigma1_m)
        _positive_real("sigma2_m", self.sigma2_m)
        x1 = _finite_real("x1_m", self.x1_m)
        x2 = _finite_real("x2_m", self.x2_m)
        if not (0.0 <= x1 < x2 <= lx):
            raise PIC2DValidationError("ionization bounds must satisfy 0 <= x1_m < x2_m <= lx_m")
        jm = _finite_real("jm_a_per_m2", self.jm_a_per_m2)
        if jm < 0.0:
            raise PIC2DValidationError("jm_a_per_m2 must be non-negative")
        x_cath = _finite_real("x_cathode_inj_m", self.x_cathode_inj_m)
        if not 0.0 < x_cath < lx:
            raise PIC2DValidationError("x_cathode_inj_m must lie strictly inside (0, lx_m)")
        _positive_real("ion_mass_kg", self.ion_mass_kg)
        if self.scheme not in ("explicit_cic", "ecsim"):
            raise PIC2DValidationError(f"unsupported scheme {self.scheme!r}")
        if self.injection_mode not in ("charoy_anode", "quasi_neutral"):
            raise PIC2DValidationError(f"unsupported injection_mode {self.injection_mode!r}")
        theta = _positive_real("ecsim_theta", self.ecsim_theta)
        if theta > 1.0:
            raise PIC2DValidationError("ecsim_theta must lie in (0, 1]")
        _int_min("ecsim_pcg_iters", self.ecsim_pcg_iters, 1)
        cap = _positive_real("capacity_factor", self.capacity_factor)
        if cap < 1.25:
            raise PIC2DValidationError("capacity_factor must be >= 1.25")
        _int_min("compact_interval", self.compact_interval, 1)
        _int_min("seed", self.seed, 0)
        object.__setattr__(self, "nx", nx)
        object.__setattr__(self, "ny", ny)
        object.__setattr__(self, "lx_m", lx)
        object.__setattr__(self, "ly_m", ly)

    @property
    def dx_m(self) -> float:
        return self.lx_m / float(self.nx)

    @property
    def dy_m(self) -> float:
        return self.ly_m / float(self.ny)

    @property
    def initial_particles_per_species(self) -> int:
        return int(self.nx * self.ny * self.ppc)

    @property
    def macro_weight(self) -> float:
        """Real particles per meter in unresolved z per macro-particle [m^-1]."""
        return self.n0_m3 * self.dx_m * self.dy_m / float(self.ppc)

    @property
    def ion_pairs_per_step(self) -> float:
        """Expected ionization electron-ion macro-particle pairs injected per step."""
        return self.jm_a_per_m2 * self.ly_m * self.dt_s / (ELEMENTARY_CHARGE_C * self.macro_weight)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["dx_m"] = self.dx_m
        data["dy_m"] = self.dy_m
        data["macro_weight"] = self.macro_weight
        data["ion_pairs_per_step"] = self.ion_pairs_per_step
        data["initial_particles_per_species"] = self.initial_particles_per_species
        return data


def magnetic_field_coeffs(config: LandmarkHall2DConfig | None = None) -> tuple[float, float, float, float]:
    """Return exact ``(a1, b1, a2, b2)`` for Charoy et al. (2019) Eq. (1)-(2)."""
    cfg = config if config is not None else LandmarkHall2DConfig()
    exp1 = exp(-(cfg.x_bmax_m * cfg.x_bmax_m) / (2.0 * cfg.sigma1_m * cfg.sigma1_m))
    a1 = (cfg.b_max_t - cfg.b0_t) / (1.0 - exp1)
    b1 = cfg.b_max_t - a1
    dx_r = cfg.lx_m - cfg.x_bmax_m
    exp2 = exp(-(dx_r * dx_r) / (2.0 * cfg.sigma2_m * cfg.sigma2_m))
    a2 = (cfg.b_max_t - cfg.bl_t) / (1.0 - exp2)
    b2 = cfg.b_max_t - a2
    return (a1, b1, a2, b2)


def magnetic_field_bz(
    x_m: float | np.ndarray,
    config: LandmarkHall2DConfig | None = None,
) -> float | np.ndarray:
    """Evaluate exact Charoy et al. (2019) Eq. (1)-(2) out-of-plane magnetic field ``B_z(x)`` [T]."""
    cfg = config if config is not None else LandmarkHall2DConfig()
    a1, b1, a2, b2 = magnetic_field_coeffs(cfg)
    inv_2s1_sq = 1.0 / (2.0 * cfg.sigma1_m * cfg.sigma1_m)
    inv_2s2_sq = 1.0 / (2.0 * cfg.sigma2_m * cfg.sigma2_m)
    if np.ndim(x_m) == 0:
        xf = float(x_m)
        dx = xf - cfg.x_bmax_m
        if xf <= cfg.x_bmax_m:
            return a1 * exp(-(dx * dx) * inv_2s1_sq) + b1
        return a2 * exp(-(dx * dx) * inv_2s2_sq) + b2
    xa = np.asarray(x_m, dtype=np.float64)
    dx = xa - cfg.x_bmax_m
    dx2 = dx * dx
    return np.where(
        xa <= cfg.x_bmax_m,
        a1 * np.exp(-dx2 * inv_2s1_sq) + b1,
        a2 * np.exp(-dx2 * inv_2s2_sq) + b2,
    )


def ionization_s0(config: LandmarkHall2DConfig | None = None) -> float:
    """Return exact peak volumetric ionization rate ``S_0`` [m^-3 s^-1] (Charoy 2019 Eq. 4)."""
    cfg = config if config is not None else LandmarkHall2DConfig()
    return (pi * cfg.jm_a_per_m2) / (2.0 * ELEMENTARY_CHARGE_C * (cfg.x2_m - cfg.x1_m))


def ionization_source_rate(
    x_m: float | np.ndarray,
    config: LandmarkHall2DConfig | None = None,
) -> float | np.ndarray:
    """Evaluate exact Charoy et al. (2019) Eq. (3)-(4) ionization source ``S(x)`` [m^-3 s^-1]."""
    cfg = config if config is not None else LandmarkHall2DConfig()
    s0 = ionization_s0(cfg)
    xm = 0.5 * (cfg.x1_m + cfg.x2_m)
    width = cfg.x2_m - cfg.x1_m
    if np.ndim(x_m) == 0:
        xf = float(x_m)
        if cfg.x1_m <= xf <= cfg.x2_m:
            return s0 * cos(pi * (xf - xm) / width)
        return 0.0
    xa = np.asarray(x_m, dtype=np.float64)
    mask = (xa >= cfg.x1_m) & (xa <= cfg.x2_m)
    out = np.zeros_like(xa, dtype=np.float64)
    out[mask] = s0 * np.cos(pi * (xa[mask] - xm) / width)
    return out


def sample_ionization_x(
    u: float | np.ndarray,
    config: LandmarkHall2DConfig | None = None,
) -> float | np.ndarray:
    """Exact inverse-CDF sampler for ``S(x)`` on ``[x1, x2]`` given ``u in [0, 1]``."""
    cfg = config if config is not None else LandmarkHall2DConfig()
    xm = 0.5 * (cfg.x1_m + cfg.x2_m)
    scale = (cfg.x2_m - cfg.x1_m) / pi
    if np.ndim(u) == 0:
        uc = min(max(float(u), 0.0), 1.0)
        return xm + scale * asin(2.0 * uc - 1.0)
    ua = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    return xm + scale * np.arcsin(2.0 * ua - 1.0)


# =============================================================================
# NVIDIA Warp Kernels (CUDA + CPU Parity)
# =============================================================================

if wp is not None:
    F64 = wp.float64
    I64 = wp.int64
    I32 = wp.int32

    @wp.func
    def _bz_eval(
        x: F64,
        x_bmax: F64,
        a1: F64,
        b1: F64,
        inv_2s1_sq: F64,
        a2: F64,
        b2: F64,
        inv_2s2_sq: F64,
    ) -> F64:
        dx = x - x_bmax
        dx2 = dx * dx
        if x <= x_bmax:
            return a1 * wp.exp(-dx2 * inv_2s1_sq) + b1
        return a2 * wp.exp(-dx2 * inv_2s2_sq) + b2

    @wp.func
    def _deposit_cic_fp(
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
        s = fx - F64(i)
        fy = y * inv_dy
        j = int(wp.floor(fy))
        t = fy - F64(j)
        j = j % ny
        if j < 0:
            j = j + ny
        j1 = j + 1
        if j1 >= ny:
            j1 = 0

        om_s = F64(1.0) - s
        om_t = F64(1.0) - t
        fp_scale = F64(1099511627776.0)
        fp_one = I64(1099511627776)
        q00 = I64(wp.rint(om_s * om_t * fp_scale))
        q10 = I64(wp.rint(s * om_t * fp_scale))
        q01 = I64(wp.rint(om_s * t * fp_scale))
        q11 = fp_one - q00 - q10 - q01

        row0 = i * ny
        row1 = row0 + ny
        if q00 != I64(0):
            wp.atomic_add(fp_grid, row0 + j, q00)
        if q10 != I64(0):
            wp.atomic_add(fp_grid, row1 + j, q10)
        if q01 != I64(0):
            wp.atomic_add(fp_grid, row0 + j1, q01)
        if q11 != I64(0):
            wp.atomic_add(fp_grid, row1 + j1, q11)

    @wp.func
    def _gather_e_cic(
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
        s = fx - F64(i)
        fy = y * inv_dy
        j = int(wp.floor(fy))
        t = fy - F64(j)
        j = j % ny
        if j < 0:
            j = j + ny
        j1 = j + 1
        if j1 >= ny:
            j1 = 0

        om_s = F64(1.0) - s
        om_t = F64(1.0) - t
        w00 = om_s * om_t
        w10 = s * om_t
        w01 = om_s * t
        w11 = s * t

        row0 = i * ny
        row1 = row0 + ny
        ex_p = (
            w00 * ex_grid[row0 + j]
            + w10 * ex_grid[row1 + j]
            + w01 * ex_grid[row0 + j1]
            + w11 * ex_grid[row1 + j1]
        )
        ey_p = (
            w00 * ey_grid[row0 + j]
            + w10 * ey_grid[row1 + j]
            + w01 * ey_grid[row0 + j1]
            + w11 * ey_grid[row1 + j1]
        )
        return wp.vec2d(ex_p, ey_p)

    # ----------------------------------------------------------------- FFT & Poisson Kernels

    @wp.kernel
    def _stockham_fft_stage_kernel(
        in_re: wp.array(dtype=F64),
        in_im: wp.array(dtype=F64),
        out_re: wp.array(dtype=F64),
        out_im: wp.array(dtype=F64),
        ny: int,
        half: int,
        n_groups: int,
        sign: F64,
    ):
        """One DIT Stockham auto-sort radix-2 butterfly stage across all interior rows."""
        tid = wp.tid()
        half_ny = ny >> 1
        row = tid // half_ny
        t = tid - row * half_ny
        k = t // n_groups
        g = t - k * n_groups
        two_ng = n_groups << 1
        row_off = row * ny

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
    def _dft_forward_real_kernel(
        rhs_in: wp.array(dtype=F64),
        cos_tab: wp.array(dtype=F64),
        sin_tab: wp.array(dtype=F64),
        out_re: wp.array(dtype=F64),
        out_im: wp.array(dtype=F64),
        ny: int,
    ):
        """Exact real-input forward DFT along y for arbitrary (non-power-of-2) ny."""
        tid = wp.tid()
        row = tid // ny
        k = tid - row * ny
        row_off = row * ny
        tab_off = k * ny
        s_re = F64(0.0)
        s_im = F64(0.0)
        for j in range(ny):
            val = rhs_in[row_off + j]
            s_re = s_re + val * cos_tab[tab_off + j]
            s_im = s_im - val * sin_tab[tab_off + j]
        out_re[tid] = s_re
        out_im[tid] = s_im

    @wp.kernel
    def _dft_inverse_real_kernel(
        in_re: wp.array(dtype=F64),
        in_im: wp.array(dtype=F64),
        cos_tab: wp.array(dtype=F64),
        sin_tab: wp.array(dtype=F64),
        out_real: wp.array(dtype=F64),
        ny: int,
        inv_ny: F64,
    ):
        """Exact inverse DFT along y returning the real interior solution."""
        tid = wp.tid()
        row = tid // ny
        j = tid - row * ny
        row_off = row * ny
        tab_off = j * ny
        acc = F64(0.0)
        for k in range(ny):
            acc = acc + in_re[row_off + k] * cos_tab[tab_off + k] - in_im[row_off + k] * sin_tab[tab_off + k]
        out_real[tid] = acc * inv_ny

    @wp.kernel
    def _thomas_const_x_kernel(
        re_arr: wp.array(dtype=F64),
        im_arr: wp.array(dtype=F64),
        tri_cprime: wp.array(dtype=F64),
        tri_inv_denom: wp.array(dtype=F64),
        off_diag: F64,
        n_int: int,
        ny: int,
    ):
        """Coalesced batched Thomas tridiagonal solve in x for every Fourier mode k."""
        k = wp.tid()
        inv_d0 = tri_inv_denom[k]
        prev_re = re_arr[k] * inv_d0
        prev_im = im_arr[k] * inv_d0
        re_arr[k] = prev_re
        im_arr[k] = prev_im

        for i in range(1, n_int):
            idx = i * ny + k
            inv_d = tri_inv_denom[idx]
            prev_re = (re_arr[idx] - off_diag * prev_re) * inv_d
            prev_im = (im_arr[idx] - off_diag * prev_im) * inv_d
            re_arr[idx] = prev_re
            im_arr[idx] = prev_im

        next_re = prev_re
        next_im = prev_im
        for step in range(1, n_int):
            i = n_int - 1 - step
            idx = i * ny + k
            cp = tri_cprime[idx]
            next_re = re_arr[idx] - cp * next_re
            next_im = im_arr[idx] - cp * next_im
            re_arr[idx] = next_re
            im_arr[idx] = next_im

    @wp.kernel
    def _thomas_var_x_kernel(
        re_arr: wp.array(dtype=F64),
        im_arr: wp.array(dtype=F64),
        eps_bar_x: wp.array(dtype=F64),
        lam_y: wp.array(dtype=F64),
        work_cprime: wp.array(dtype=F64),
        inv_dx2: F64,
        n_int: int,
        ny: int,
    ):
        """Variable-coefficient Thomas solve in x for y-averaged ECsim preconditioner."""
        k = wp.tid()
        lk = lam_y[k]

        # Row i = 0 corresponds to grid node ig = 1
        ep_m = F64(0.5) * (eps_bar_x[0] + eps_bar_x[1])
        ep_p = F64(0.5) * (eps_bar_x[1] + eps_bar_x[2])
        b0 = (ep_m + ep_p) * inv_dx2 + eps_bar_x[1] * lk
        c0 = -ep_p * inv_dx2
        inv_d = F64(1.0) / b0
        work_cprime[k] = c0 * inv_d
        prev_re = re_arr[k] * inv_d
        prev_im = im_arr[k] * inv_d
        re_arr[k] = prev_re
        im_arr[k] = prev_im

        for i in range(1, n_int):
            ig = i + 1
            ep_m = F64(0.5) * (eps_bar_x[ig - 1] + eps_bar_x[ig])
            ep_p = F64(0.5) * (eps_bar_x[ig] + eps_bar_x[ig + 1])
            ai = -ep_m * inv_dx2
            bi = (ep_m + ep_p) * inv_dx2 + eps_bar_x[ig] * lk
            ci = -ep_p * inv_dx2
            idx = i * ny + k
            cp_prev = work_cprime[(i - 1) * ny + k]
            inv_d = F64(1.0) / (bi - ai * cp_prev)
            work_cprime[idx] = ci * inv_d
            prev_re = (re_arr[idx] - ai * prev_re) * inv_d
            prev_im = (im_arr[idx] - ai * prev_im) * inv_d
            re_arr[idx] = prev_re
            im_arr[idx] = prev_im

        next_re = prev_re
        next_im = prev_im
        for step in range(1, n_int):
            i = n_int - 1 - step
            idx = i * ny + k
            cp = work_cprime[idx]
            next_re = re_arr[idx] - cp * next_re
            next_im = im_arr[idx] - cp * next_im
            re_arr[idx] = next_re
            im_arr[idx] = next_im

    @wp.kernel
    def _load_rhs_to_complex_kernel(
        rhs_int: wp.array(dtype=F64),
        re_out: wp.array(dtype=F64),
        im_out: wp.array(dtype=F64),
    ):
        tid = wp.tid()
        re_out[tid] = rhs_int[tid]
        im_out[tid] = F64(0.0)

    @wp.kernel
    def _unpack_phi_full_kernel(
        re_int: wp.array(dtype=F64),
        phi_full: wp.array(dtype=F64),
        nx: int,
        ny: int,
        scale: F64,
        u0_v: F64,
        phi_l_v: F64,
    ):
        tid = wp.tid()
        i = tid // ny
        j = tid - i * ny
        if i == 0:
            phi_full[tid] = u0_v
        elif i == nx:
            phi_full[tid] = phi_l_v
        else:
            phi_full[tid] = re_int[(i - 1) * ny + j] * scale

    @wp.kernel
    def _unpack_real_int_kernel(
        re_int: wp.array(dtype=F64),
        out_int: wp.array(dtype=F64),
        scale: F64,
    ):
        tid = wp.tid()
        out_int[tid] = re_int[tid] * scale

    @wp.kernel
    def _fp_to_rhs_explicit_kernel(
        ne_fp: wp.array(dtype=I64),
        ni_fp: wp.array(dtype=I64),
        rhs_int: wp.array(dtype=F64),
        nx: int,
        ny: int,
        coeff: F64,
        bc_left: F64,
        bc_right: F64,
    ):
        tid = wp.tid()
        i = tid // ny
        j = tid - i * ny
        ig = i + 1
        g_idx = ig * ny + j
        val = coeff * F64(ni_fp[g_idx] - ne_fp[g_idx])
        if i == 0:
            val = val + bc_left
        if i == nx - 2:
            val = val + bc_right
        rhs_int[tid] = val

    @wp.kernel
    def _compute_efield_kernel(
        phi_full: wp.array(dtype=F64),
        ex_full: wp.array(dtype=F64),
        ey_full: wp.array(dtype=F64),
        nx: int,
        ny: int,
        inv_dx: F64,
        inv_2dx: F64,
        inv_2dy: F64,
    ):
        tid = wp.tid()
        i = tid // ny
        j = tid - i * ny
        jm = j - 1
        if jm < 0:
            jm = ny - 1
        jp = j + 1
        if jp >= ny:
            jp = 0

        row = i * ny
        if i == 0:
            ex_full[tid] = -(phi_full[row + ny + j] - phi_full[row + j]) * inv_dx
        elif i == nx:
            ex_full[tid] = -(phi_full[row + j] - phi_full[row - ny + j]) * inv_dx
        else:
            ex_full[tid] = -(phi_full[row + ny + j] - phi_full[row - ny + j]) * inv_2dx

        ey_full[tid] = -(phi_full[row + jp] - phi_full[row + jm]) * inv_2dy

    # ----------------------------------------------------------------- ECsim PCG Kernels

    @wp.kernel
    def _compute_ecsim_eps_kernel(
        ne_fp: wp.array(dtype=I64),
        ni_fp: wp.array(dtype=I64),
        eps_full: wp.array(dtype=F64),
        nx: int,
        ny: int,
        dx: F64,
        x_bmax: F64,
        a1: F64,
        b1: F64,
        inv_2s1_sq: F64,
        a2: F64,
        b2: F64,
        inv_2s2_sq: F64,
        c_e_base: F64,
        c_i_base: F64,
        beta_e_coeff: F64,
    ):
        tid = wp.tid()
        i = tid // ny
        x_i = F64(i) * dx
        bz = _bz_eval(x_i, x_bmax, a1, b1, inv_2s1_sq, a2, b2, inv_2s2_sq)
        beta = beta_e_coeff * bz
        vol_mult = F64(2.0) if (i == 0 or i == nx) else F64(1.0)
        ne_loc = F64(ne_fp[tid]) * vol_mult
        ni_loc = F64(ni_fp[tid]) * vol_mult
        chi = (c_e_base * ne_loc) / (F64(1.0) + beta * beta) + c_i_base * ni_loc
        eps_full[tid] = F64(1.0) + chi

    @wp.kernel
    def _compute_eps_bar_x_kernel(
        eps_full: wp.array(dtype=F64),
        eps_bar_x: wp.array(dtype=F64),
        ny: int,
        inv_ny: F64,
    ):
        i = wp.tid()
        row = i * ny
        acc = F64(0.0)
        for j in range(ny):
            acc = acc + eps_full[row + j]
        eps_bar_x[i] = acc * inv_ny

    @wp.kernel
    def _ecsim_rhs_and_r0_kernel(
        ne_pred_fp: wp.array(dtype=I64),
        ni_pred_fp: wp.array(dtype=I64),
        eps_full: wp.array(dtype=F64),
        phi_full: wp.array(dtype=F64),
        rhs_int: wp.array(dtype=F64),
        r_int: wp.array(dtype=F64),
        nx: int,
        ny: int,
        coeff: F64,
        inv_dx2: F64,
        inv_dy2: F64,
        u0_v: F64,
        phi_l_v: F64,
    ):
        """Build ECsim variable-coefficient RHS (including Dirichlet BCs) and initial residual r = b - A phi."""
        tid = wp.tid()
        i = tid // ny
        j = tid - i * ny
        ig = i + 1
        row = ig * ny
        g_idx = row + j

        jm = j - 1
        if jm < 0:
            jm = ny - 1
        jp = j + 1
        if jp >= ny:
            jp = 0

        e_c = eps_full[g_idx]
        e_xm = F64(0.5) * (e_c + eps_full[row - ny + j])
        e_xp = F64(0.5) * (e_c + eps_full[row + ny + j])
        e_ym = F64(0.5) * (e_c + eps_full[row + jm])
        e_yp = F64(0.5) * (e_c + eps_full[row + jp])

        b_val = coeff * F64(ni_pred_fp[g_idx] - ne_pred_fp[g_idx])
        if i == 0:
            b_val = b_val + e_xm * inv_dx2 * u0_v
        if i == nx - 2:
            b_val = b_val + e_xp * inv_dx2 * phi_l_v
        rhs_int[tid] = b_val

        pc = phi_full[g_idx]
        p_xm = F64(0.0) if i == 0 else phi_full[row - ny + j]
        p_xp = F64(0.0) if i == nx - 2 else phi_full[row + ny + j]
        p_ym = phi_full[row + jm]
        p_yp = phi_full[row + jp]

        ap = (
            (e_xm * (pc - p_xm) + e_xp * (pc - p_xp)) * inv_dx2
            + (e_ym * (pc - p_ym) + e_yp * (pc - p_yp)) * inv_dy2
        )
        r_int[tid] = b_val - ap

    @wp.kernel
    def _ecsim_apply_a_int_kernel(
        p_int: wp.array(dtype=F64),
        eps_full: wp.array(dtype=F64),
        ap_int: wp.array(dtype=F64),
        nx: int,
        ny: int,
        inv_dx2: F64,
        inv_dy2: F64,
    ):
        """Apply homogeneous-BC variable-coefficient SPD operator A_chi to interior vector p_int."""
        tid = wp.tid()
        i = tid // ny
        j = tid - i * ny
        ig = i + 1
        row = ig * ny
        g_idx = row + j

        jm = j - 1
        if jm < 0:
            jm = ny - 1
        jp = j + 1
        if jp >= ny:
            jp = 0

        e_c = eps_full[g_idx]
        e_xm = F64(0.5) * (e_c + eps_full[row - ny + j])
        e_xp = F64(0.5) * (e_c + eps_full[row + ny + j])
        e_ym = F64(0.5) * (e_c + eps_full[row + jm])
        e_yp = F64(0.5) * (e_c + eps_full[row + jp])

        pc = p_int[tid]
        p_xm = F64(0.0) if i == 0 else p_int[tid - ny]
        p_xp = F64(0.0) if i == nx - 2 else p_int[tid + ny]
        p_ym = p_int[i * ny + jm]
        p_yp = p_int[i * ny + jp]

        ap_int[tid] = (
            (e_xm * (pc - p_xm) + e_xp * (pc - p_xp)) * inv_dx2
            + (e_ym * (pc - p_ym) + e_yp * (pc - p_yp)) * inv_dy2
        )

    @wp.kernel
    def _zero_scalar_f64_kernel(buf: wp.array(dtype=F64), slot: int):
        buf[slot] = F64(0.0)

    @wp.kernel
    def _dot_f64_kernel(
        a: wp.array(dtype=F64),
        b: wp.array(dtype=F64),
        out_buf: wp.array(dtype=F64),
        slot: int,
    ):
        tid = wp.tid()
        wp.atomic_add(out_buf, slot, a[tid] * b[tid])

    @wp.kernel
    def _pcg_init_p_kernel(
        z_int: wp.array(dtype=F64),
        p_int: wp.array(dtype=F64),
    ):
        tid = wp.tid()
        p_int[tid] = z_int[tid]

    @wp.kernel
    def _pcg_update_x_r_kernel(
        phi_full: wp.array(dtype=F64),
        r_int: wp.array(dtype=F64),
        p_int: wp.array(dtype=F64),
        ap_int: wp.array(dtype=F64),
        scalars: wp.array(dtype=F64),
        ny: int,
    ):
        tid = wp.tid()
        rz = scalars[0]
        pap = scalars[1]
        alpha = rz / pap if pap > F64(1.0e-300) else F64(0.0)
        i = tid // ny
        j = tid - i * ny
        g_idx = (i + 1) * ny + j
        phi_full[g_idx] = phi_full[g_idx] + alpha * p_int[tid]
        r_int[tid] = r_int[tid] - alpha * ap_int[tid]

    @wp.kernel
    def _pcg_update_p_kernel(
        z_int: wp.array(dtype=F64),
        p_int: wp.array(dtype=F64),
        scalars: wp.array(dtype=F64),
    ):
        tid = wp.tid()
        rz_old = scalars[0]
        rz_new = scalars[2]
        beta = rz_new / rz_old if rz_old > F64(1.0e-300) else F64(0.0)
        p_int[tid] = z_int[tid] + beta * p_int[tid]

    @wp.kernel
    def _pcg_swap_rz_kernel(scalars: wp.array(dtype=F64)):
        scalars[0] = scalars[2]
        scalars[1] = F64(0.0)
        scalars[2] = F64(0.0)

    @wp.kernel
    def _set_dirichlet_boundaries_kernel(
        phi_full: wp.array(dtype=F64),
        nx: int,
        ny: int,
        u0_v: F64,
        phi_l_v: F64,
    ):
        j = wp.tid()
        phi_full[j] = u0_v
        phi_full[nx * ny + j] = phi_l_v

    # ----------------------------------------------------------------- Particle Kernels

    @wp.kernel
    def _zero_fp_grids_kernel(
        ne_fp: wp.array(dtype=I64),
        ni_fp: wp.array(dtype=I64),
    ):
        tid = wp.tid()
        ne_fp[tid] = I64(0)
        ni_fp[tid] = I64(0)

    @wp.kernel
    def _deposit_species_only_kernel(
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
        _deposit_cic_fp(x, py[p], inv_dx, inv_dy, nx, ny, fp_grid)

    @wp.kernel
    def _half_step_back_electrons_kernel(
        px: wp.array(dtype=F64),
        py: wp.array(dtype=F64),
        vx: wp.array(dtype=F64),
        vy: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        n_count: int,
        ex_grid: wp.array(dtype=F64),
        ey_grid: wp.array(dtype=F64),
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        h_half_back: F64,
        x_bmax: F64,
        a1: F64,
        b1: F64,
        inv_2s1_sq: F64,
        a2: F64,
        b2: F64,
        inv_2s2_sq: F64,
    ):
        """Half-step backward Boris velocity stagger v^{-1/2} at t = 0."""
        p = wp.tid()
        if p >= n_count:
            return
        x = px[p]
        if x < F64(0.0):
            return
        e_vec = _gather_e_cic(x, py[p], inv_dx, inv_dy, nx, ny, ex_grid, ey_grid)
        bz = _bz_eval(x, x_bmax, a1, b1, inv_2s1_sq, a2, b2, inv_2s2_sq)
        vxm = vx[p] + h_half_back * e_vec[0]
        vym = vy[p] + h_half_back * e_vec[1]
        tz = h_half_back * bz
        sz = (F64(2.0) * tz) / (F64(1.0) + tz * tz)
        vxp_t = vxm + vym * tz
        vyp_t = vym - vxm * tz
        vxp = vxm + vyp_t * sz
        vyp = vym - vxp_t * sz
        vx[p] = vxp + h_half_back * e_vec[0]
        vy[p] = vyp + h_half_back * e_vec[1]

    @wp.kernel
    def _half_step_back_ions_kernel(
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
        qm_half_back: F64,
        magnetize_ions: int,
        x_bmax: F64,
        a1: F64,
        b1: F64,
        inv_2s1_sq: F64,
        a2: F64,
        b2: F64,
        inv_2s2_sq: F64,
    ):
        p = wp.tid()
        if p >= n_count:
            return
        x = px[p]
        if x < F64(0.0):
            return
        e_vec = _gather_e_cic(x, py[p], inv_dx, inv_dy, nx, ny, ex_grid, ey_grid)
        if magnetize_ions == 0:
            vx[p] = vx[p] + qm_half_back * e_vec[0]
            vy[p] = vy[p] + qm_half_back * e_vec[1]
        else:
            h = F64(0.5) * qm_half_back
            bz = _bz_eval(x, x_bmax, a1, b1, inv_2s1_sq, a2, b2, inv_2s2_sq)
            vxm = vx[p] + h * e_vec[0]
            vym = vy[p] + h * e_vec[1]
            tz = h * bz
            sz = (F64(2.0) * tz) / (F64(1.0) + tz * tz)
            vxp_t = vxm + vym * tz
            vyp_t = vym - vxm * tz
            vxp = vxm + vyp_t * sz
            vyp = vym - vxp_t * sz
            vx[p] = vxp + h * e_vec[0]
            vy[p] = vyp + h * e_vec[1]

    @wp.kernel
    def _push_deposit_electrons_explicit_kernel(
        px: wp.array(dtype=F64),
        py: wp.array(dtype=F64),
        vx: wp.array(dtype=F64),
        vy: wp.array(dtype=F64),
        state_i32: wp.array(dtype=I32),
        ex_grid: wp.array(dtype=F64),
        ey_grid: wp.array(dtype=F64),
        ne_fp: wp.array(dtype=I64),
        counters_i32: wp.array(dtype=I32),
        lx: F64,
        ly: F64,
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        dt: F64,
        h_e: F64,
        x_bmax: F64,
        a1: F64,
        b1: F64,
        inv_2s1_sq: F64,
        a2: F64,
        b2: F64,
        inv_2s2_sq: F64,
    ):
        """Fused magnetized Boris push + boundary absorption + next-step int64 CIC deposit."""
        p = wp.tid()
        if p >= state_i32[1]:
            return
        x = px[p]
        if x < F64(0.0):
            return
        y = py[p]

        e_vec = _gather_e_cic(x, y, inv_dx, inv_dy, nx, ny, ex_grid, ey_grid)
        bz = _bz_eval(x, x_bmax, a1, b1, inv_2s1_sq, a2, b2, inv_2s2_sq)

        vxm = vx[p] + h_e * e_vec[0]
        vym = vy[p] + h_e * e_vec[1]
        tz = h_e * bz
        sz = (F64(2.0) * tz) / (F64(1.0) + tz * tz)
        vxp_t = vxm + vym * tz
        vyp_t = vym - vxm * tz
        vxp = vxm + vyp_t * sz
        vyp = vym - vxp_t * sz
        vx_new = vxp + h_e * e_vec[0]
        vy_new = vyp + h_e * e_vec[1]

        x_new = x + vx_new * dt
        if x_new <= F64(0.0):
            px[p] = F64(-1.0)
            wp.atomic_add(counters_i32, 0, I32(1))
            return
        if x_new >= lx:
            px[p] = F64(-1.0)
            wp.atomic_add(counters_i32, 1, I32(1))
            return

        y_new = y + vy_new * dt
        y_new = y_new - ly * wp.floor(y_new / ly)
        if y_new >= ly or y_new < F64(0.0):
            y_new = F64(0.0)

        px[p] = x_new
        py[p] = y_new
        vx[p] = vx_new
        vy[p] = vy_new
        _deposit_cic_fp(x_new, y_new, inv_dx, inv_dy, nx, ny, ne_fp)

    @wp.kernel
    def _push_deposit_ions_explicit_kernel(
        px: wp.array(dtype=F64),
        py: wp.array(dtype=F64),
        vx: wp.array(dtype=F64),
        vy: wp.array(dtype=F64),
        state_i32: wp.array(dtype=I32),
        ex_grid: wp.array(dtype=F64),
        ey_grid: wp.array(dtype=F64),
        ni_fp: wp.array(dtype=I64),
        counters_i32: wp.array(dtype=I32),
        lx: F64,
        ly: F64,
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        dt: F64,
        qm_dt_i: F64,
        magnetize_ions: int,
        x_bmax: F64,
        a1: F64,
        b1: F64,
        inv_2s1_sq: F64,
        a2: F64,
        b2: F64,
        inv_2s2_sq: F64,
    ):
        """Fused unmagnetized (Charoy 2019 Sec. 2.1) or Boris ion push + next-step int64 deposit."""
        p = wp.tid()
        if p >= state_i32[2]:
            return
        x = px[p]
        if x < F64(0.0):
            return
        y = py[p]

        e_vec = _gather_e_cic(x, y, inv_dx, inv_dy, nx, ny, ex_grid, ey_grid)
        vx_new = F64(0.0)
        vy_new = F64(0.0)
        if magnetize_ions == 0:
            vx_new = vx[p] + qm_dt_i * e_vec[0]
            vy_new = vy[p] + qm_dt_i * e_vec[1]
        else:
            h_i = F64(0.5) * qm_dt_i
            bz = _bz_eval(x, x_bmax, a1, b1, inv_2s1_sq, a2, b2, inv_2s2_sq)
            vxm = vx[p] + h_i * e_vec[0]
            vym = vy[p] + h_i * e_vec[1]
            tz = h_i * bz
            sz = (F64(2.0) * tz) / (F64(1.0) + tz * tz)
            vxp_t = vxm + vym * tz
            vyp_t = vym - vxm * tz
            vxp = vxm + vyp_t * sz
            vyp = vym - vxp_t * sz
            vx_new = vxp + h_i * e_vec[0]
            vy_new = vyp + h_i * e_vec[1]

        x_new = x + vx_new * dt
        if x_new <= F64(0.0):
            px[p] = F64(-1.0)
            wp.atomic_add(counters_i32, 2, I32(1))
            return
        if x_new >= lx:
            px[p] = F64(-1.0)
            wp.atomic_add(counters_i32, 3, I32(1))
            return

        y_new = y + vy_new * dt
        y_new = y_new - ly * wp.floor(y_new / ly)
        if y_new >= ly or y_new < F64(0.0):
            y_new = F64(0.0)

        px[p] = x_new
        py[p] = y_new
        vx[p] = vx_new
        vy[p] = vy_new
        _deposit_cic_fp(x_new, y_new, inv_dx, inv_dy, nx, ny, ni_fp)

    # ----------------------------------------------------------------- ECsim Particle Kernels

    @wp.kernel
    def _predict_ecsim_electrons_kernel(
        px: wp.array(dtype=F64),
        py: wp.array(dtype=F64),
        vx: wp.array(dtype=F64),
        vy: wp.array(dtype=F64),
        state_i32: wp.array(dtype=I32),
        ne_pred_fp: wp.array(dtype=I64),
        lx: F64,
        ly: F64,
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        dt: F64,
        h_e: F64,
        x_bmax: F64,
        a1: F64,
        b1: F64,
        inv_2s1_sq: F64,
        a2: F64,
        b2: F64,
        inv_2s2_sq: F64,
    ):
        """Deposit ECsim free-streaming predicted electron charge at x_hat = x + dt * alpha * v^n."""
        p = wp.tid()
        if p >= state_i32[1]:
            return
        x = px[p]
        if x < F64(0.0):
            return
        y = py[p]
        bz = _bz_eval(x, x_bmax, a1, b1, inv_2s1_sq, a2, b2, inv_2s2_sq)
        beta = h_e * bz
        inv_den = F64(1.0) / (F64(1.0) + beta * beta)
        v0x = vx[p]
        v0y = vy[p]
        vhat_x = (v0x + beta * v0y) * inv_den
        vhat_y = (v0y - beta * v0x) * inv_den

        x_hat = x + vhat_x * dt
        if x_hat <= F64(0.0) or x_hat >= lx:
            return
        y_hat = y + vhat_y * dt
        y_hat = y_hat - ly * wp.floor(y_hat / ly)
        if y_hat >= ly or y_hat < F64(0.0):
            y_hat = F64(0.0)
        _deposit_cic_fp(x_hat, y_hat, inv_dx, inv_dy, nx, ny, ne_pred_fp)

    @wp.kernel
    def _predict_ecsim_ions_kernel(
        px: wp.array(dtype=F64),
        py: wp.array(dtype=F64),
        vx: wp.array(dtype=F64),
        vy: wp.array(dtype=F64),
        state_i32: wp.array(dtype=I32),
        ni_pred_fp: wp.array(dtype=I64),
        lx: F64,
        ly: F64,
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        dt: F64,
    ):
        """Deposit ECsim free-streaming predicted ion charge at x_hat = x + dt * v^n."""
        p = wp.tid()
        if p >= state_i32[2]:
            return
        x = px[p]
        if x < F64(0.0):
            return
        x_hat = x + vx[p] * dt
        if x_hat <= F64(0.0) or x_hat >= lx:
            return
        y_hat = py[p] + vy[p] * dt
        y_hat = y_hat - ly * wp.floor(y_hat / ly)
        if y_hat >= ly or y_hat < F64(0.0):
            y_hat = F64(0.0)
        _deposit_cic_fp(x_hat, y_hat, inv_dx, inv_dy, nx, ny, ni_pred_fp)

    @wp.kernel
    def _push_deposit_electrons_ecsim_kernel(
        px: wp.array(dtype=F64),
        py: wp.array(dtype=F64),
        vx: wp.array(dtype=F64),
        vy: wp.array(dtype=F64),
        state_i32: wp.array(dtype=I32),
        ex_grid: wp.array(dtype=F64),
        ey_grid: wp.array(dtype=F64),
        ne_fp: wp.array(dtype=I64),
        counters_i32: wp.array(dtype=I32),
        lx: F64,
        ly: F64,
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        dt: F64,
        h_e: F64,
        x_bmax: F64,
        a1: F64,
        b1: F64,
        inv_2s1_sq: F64,
        a2: F64,
        b2: F64,
        inv_2s2_sq: F64,
    ):
        """Exact implicit-midpoint ECsim electron push + next-step int64 deposit."""
        p = wp.tid()
        if p >= state_i32[1]:
            return
        x = px[p]
        if x < F64(0.0):
            return
        y = py[p]

        e_vec = _gather_e_cic(x, y, inv_dx, inv_dy, nx, ny, ex_grid, ey_grid)
        bz = _bz_eval(x, x_bmax, a1, b1, inv_2s1_sq, a2, b2, inv_2s2_sq)
        beta = h_e * bz
        inv_den = F64(1.0) / (F64(1.0) + beta * beta)
        v0x = vx[p]
        v0y = vy[p]
        rhs_x = v0x + h_e * e_vec[0]
        rhs_y = v0y + h_e * e_vec[1]
        vbar_x = (rhs_x + beta * rhs_y) * inv_den
        vbar_y = (rhs_y - beta * rhs_x) * inv_den
        vx_new = F64(2.0) * vbar_x - v0x
        vy_new = F64(2.0) * vbar_y - v0y

        x_new = x + vbar_x * dt
        if x_new <= F64(0.0):
            px[p] = F64(-1.0)
            wp.atomic_add(counters_i32, 0, I32(1))
            return
        if x_new >= lx:
            px[p] = F64(-1.0)
            wp.atomic_add(counters_i32, 1, I32(1))
            return

        y_new = y + vbar_y * dt
        y_new = y_new - ly * wp.floor(y_new / ly)
        if y_new >= ly or y_new < F64(0.0):
            y_new = F64(0.0)

        px[p] = x_new
        py[p] = y_new
        vx[p] = vx_new
        vy[p] = vy_new
        _deposit_cic_fp(x_new, y_new, inv_dx, inv_dy, nx, ny, ne_fp)

    @wp.kernel
    def _push_deposit_ions_ecsim_kernel(
        px: wp.array(dtype=F64),
        py: wp.array(dtype=F64),
        vx: wp.array(dtype=F64),
        vy: wp.array(dtype=F64),
        state_i32: wp.array(dtype=I32),
        ex_grid: wp.array(dtype=F64),
        ey_grid: wp.array(dtype=F64),
        ni_fp: wp.array(dtype=I64),
        counters_i32: wp.array(dtype=I32),
        lx: F64,
        ly: F64,
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        dt: F64,
        qm_dt_i: F64,
    ):
        """Implicit-midpoint unmagnetized ion push + next-step int64 deposit."""
        p = wp.tid()
        if p >= state_i32[2]:
            return
        x = px[p]
        if x < F64(0.0):
            return
        y = py[p]

        e_vec = _gather_e_cic(x, y, inv_dx, inv_dy, nx, ny, ex_grid, ey_grid)
        v0x = vx[p]
        v0y = vy[p]
        vx_new = v0x + qm_dt_i * e_vec[0]
        vy_new = v0y + qm_dt_i * e_vec[1]
        vbar_x = F64(0.5) * (v0x + vx_new)
        vbar_y = F64(0.5) * (v0y + vy_new)

        x_new = x + vbar_x * dt
        if x_new <= F64(0.0):
            px[p] = F64(-1.0)
            wp.atomic_add(counters_i32, 2, I32(1))
            return
        if x_new >= lx:
            px[p] = F64(-1.0)
            wp.atomic_add(counters_i32, 3, I32(1))
            return

        y_new = y + vbar_y * dt
        y_new = y_new - ly * wp.floor(y_new / ly)
        if y_new >= ly or y_new < F64(0.0):
            y_new = F64(0.0)

        px[p] = x_new
        py[p] = y_new
        vx[p] = vx_new
        vy[p] = vy_new
        _deposit_cic_fp(x_new, y_new, inv_dx, inv_dy, nx, ny, ni_fp)

    # ----------------------------------------------------------------- Injection & Bookkeeping Kernels

    @wp.kernel
    def _prepare_injection_counts_kernel(
        state_i32: wp.array(dtype=I32),
        counters_i32: wp.array(dtype=I32),
        acc_f64: wp.array(dtype=F64),
        ion_pairs_per_step: F64,
        injection_mode_int: int,
    ):
        acc = acc_f64[0] + ion_pairs_per_step
        n_ion = int(wp.floor(acc))
        acc_f64[0] = acc - F64(n_ion)

        n_ea = counters_i32[0]
        n_ec = counters_i32[1]
        n_ia = counters_i32[2]
        n_ic = counters_i32[3]
        n_cath = I32(0)
        if injection_mode_int == 0:
            # Charoy et al. (2019) Sec. 2.2: current continuity at anode
            n_cath = wp.max(I32(0), n_ea - n_ia)
        else:
            # Exact global quasi-neutrality enforcement
            n_cath = wp.max(I32(0), (n_ea - n_ia) + (n_ec - n_ic))

        state_i32[5] = I32(n_ion)
        state_i32[6] = n_cath

    @wp.kernel
    def _inject_and_deposit_kernel(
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
        x_m: F64,
        x_scale: F64,
        x_cath: F64,
        ly: F64,
        inv_dx: F64,
        inv_dy: F64,
        nx: int,
        ny: int,
        v_th_e: F64,
        v_th_i: F64,
    ):
        """Spawn exact inverse-CDF ionization pairs + cathode electrons and deposit immediately."""
        tid = wp.tid()
        step_id = state_i32[0]
        e_base = state_i32[1]
        i_base = state_i32[2]
        n_ion = state_i32[5]
        n_cath = state_i32[6]

        # 1. Prescribed ionization electron-ion pairs in [x1, x2]
        k = tid
        while k < n_ion:
            rng = wp.rand_init(seed_base + step_id * 3 + 1, k)
            u_x = wp.clamp(F64(wp.randf(rng)), F64(1.0e-7), F64(1.0 - 1.0e-7))
            u_y = wp.clamp(F64(wp.randf(rng)), F64(0.0), F64(1.0 - 1.0e-7))
            xp = x_m + x_scale * wp.asin(F64(2.0) * u_x - F64(1.0))
            yp = u_y * ly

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
                _deposit_cic_fp(xp, yp, inv_dx, inv_dy, nx, ny, ne_fp)

                ix_x[i_idx] = xp
                ix_y[i_idx] = yp
                ix_vx[i_idx] = ivx
                ix_vy[i_idx] = ivy
                ix_vz[i_idx] = ivz
                _deposit_cic_fp(xp, yp, inv_dx, inv_dy, nx, ny, ni_fp)
            else:
                wp.atomic_max(state_i32, 7, I32(1))
            k = k + inj_stride

        # 2. Cathode electrons at x = x_E = 2.4 cm (isotropic T_e = 10 eV)
        k = tid
        while k < n_cath:
            rng = wp.rand_init(seed_base + step_id * 3 + 2, k)
            u_y = wp.clamp(F64(wp.randf(rng)), F64(0.0), F64(1.0 - 1.0e-7))
            yp = u_y * ly
            evx = F64(wp.randn(rng)) * v_th_e
            evy = F64(wp.randn(rng)) * v_th_e
            evz = F64(wp.randn(rng)) * v_th_e

            e_idx = e_base + n_ion + k
            if e_idx < e_cap:
                ex_x[e_idx] = x_cath
                ex_y[e_idx] = yp
                ex_vx[e_idx] = evx
                ex_vy[e_idx] = evy
                ex_vz[e_idx] = evz
                _deposit_cic_fp(x_cath, yp, inv_dx, inv_dy, nx, ny, ne_fp)
            else:
                wp.atomic_max(state_i32, 7, I32(1))
            k = k + inj_stride

    @wp.kernel
    def _finalize_step_bookkeeping_kernel(
        state_i32: wp.array(dtype=I32),
        counters_i32: wp.array(dtype=I32),
        cum_counters_i64: wp.array(dtype=I64),
        e_cap: int,
        i_cap: int,
    ):
        n_ea = counters_i32[0]
        n_ec = counters_i32[1]
        n_ia = counters_i32[2]
        n_ic = counters_i32[3]
        n_ion = state_i32[5]
        n_cath = state_i32[6]

        new_e_tail = state_i32[1] + n_ion + n_cath
        new_i_tail = state_i32[2] + n_ion
        if new_e_tail > e_cap:
            new_e_tail = e_cap
            state_i32[7] = I32(1)
        if new_i_tail > i_cap:
            new_i_tail = i_cap
            state_i32[7] = I32(1)

        state_i32[1] = I32(new_e_tail)
        state_i32[2] = I32(new_i_tail)
        state_i32[3] = state_i32[3] + n_ion + n_cath - n_ea - n_ec
        state_i32[4] = state_i32[4] + n_ion - n_ia - n_ic
        state_i32[0] = state_i32[0] + I32(1)

        cum_counters_i64[0] = cum_counters_i64[0] + I64(n_ea)
        cum_counters_i64[1] = cum_counters_i64[1] + I64(n_ec)
        cum_counters_i64[2] = cum_counters_i64[2] + I64(n_ia)
        cum_counters_i64[3] = cum_counters_i64[3] + I64(n_ic)
        cum_counters_i64[4] = cum_counters_i64[4] + I64(n_cath)
        cum_counters_i64[5] = cum_counters_i64[5] + I64(n_ion)

        counters_i32[0] = I32(0)
        counters_i32[1] = I32(0)
        counters_i32[2] = I32(0)
        counters_i32[3] = I32(0)

    # ----------------------------------------------------------------- Compaction & Diagnostics Kernels

    @wp.kernel
    def _mark_alive_kernel(
        px: wp.array(dtype=F64),
        n_tail: int,
        flags: wp.array(dtype=I32),
    ):
        p = wp.tid()
        flags[p] = I32(1) if (p < n_tail and px[p] >= F64(0.0)) else I32(0)

    @wp.kernel
    def _scatter_compact_kernel(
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
    def _accumulate_moments_2d_kernel(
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
        """Accumulate NGP cell/node velocity moments (count, vx, vy, vz, v^2) on GPU."""
        p = wp.tid()
        if p >= n_tail:
            return
        x = px[p]
        if x < F64(0.0):
            return
        y = py[p]
        i = wp.clamp(int(wp.rint(x * inv_dx)), 0, nx)
        j = int(wp.rint(y * inv_dy)) % ny
        if j < 0:
            j = j + ny
        idx = i * ny + j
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
# Exact 2D Periodic-y, Dirichlet-x GPU Poisson Solver (Pure NVIDIA Warp)
# =============================================================================


class PeriodicYDirichletXPoisson2D:
    """Exact 2D Cartesian Poisson solver: Dirichlet in ``x``, strictly periodic in ``y``.

    Solves the 5-point finite-difference system on interior nodes
    ``i = 1 .. nx - 1, j = 0 .. ny - 1``:

    .. math::

        -\\frac{\\phi_{i-1,j} - 2\\phi_{i,j} + \\phi_{i+1,j}}{\\Delta x^2}
        -\\frac{\\phi_{i,(j-1)\\bmod N_y} - 2\\phi_{i,j} + \\phi_{i,(j+1)\\bmod N_y}}{\\Delta y^2}
        = \\frac{\\rho_{i,j}}{\\varepsilon_0}

    via batched 1D Stockham radix-2 FFT (or exact DFT when ``ny`` is not a power of 2)
    along ``y`` + coalesced batched Thomas tridiagonal solve in ``x`` + inverse FFT.
    Achieves ``< 1e-13`` discrete residual on both CPU and CUDA with zero host transfers.
    """

    def __init__(self, nx: int, ny: int, dx_m: float, dy_m: float, device: str | Any = "auto") -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is required for PeriodicYDirichletXPoisson2D")
        self.nx = _int_min("nx", nx, 2)
        self.ny = _int_min("ny", ny, 2)
        self.dx_m = _positive_real("dx_m", dx_m)
        self.dy_m = _positive_real("dy_m", dy_m)
        self.n_int = self.nx - 1
        self.device = _resolve_device(device)
        self.is_pow2 = _is_power_of_two(self.ny)
        self.log2_ny = self.ny.bit_length() - 1 if self.is_pow2 else 0
        self._tile_engine: Any = None
        if self.device.is_cuda and self.is_pow2 and 32 <= self.ny <= 1024 and tile_smem_2d_available():
            try:
                self._tile_engine = TileSmem2DEngine.get(int(self.device.ordinal))
            except Exception:
                self._tile_engine = None

        self.inv_dx2 = 1.0 / (self.dx_m * self.dx_m)
        self.inv_dy2 = 1.0 / (self.dy_m * self.dy_m)
        self.off_diag = -self.inv_dx2

        # Exact discrete y-Laplacian eigenvalues lambda_k = (4 / dy^2) sin^2(pi k / ny)
        k_idx = np.arange(self.ny, dtype=np.float64)
        lam_y_host = (4.0 * self.inv_dy2) * np.sin(pi * k_idx / float(self.ny)) ** 2
        self.lam_y_dev = wp.array(lam_y_host, dtype=wp.float64, device=self.device)

        # Precompute Thomas forward-sweep coefficients in (n_int, ny) coalesced layout
        cprime = np.zeros((self.n_int, self.ny), dtype=np.float64)
        inv_denom = np.zeros((self.n_int, self.ny), dtype=np.float64)
        b0 = 2.0 * self.inv_dx2 + lam_y_host
        inv_denom[0, :] = 1.0 / b0
        cprime[0, :] = self.off_diag * inv_denom[0, :]
        for i in range(1, self.n_int):
            denom = b0 - self.off_diag * cprime[i - 1, :]
            inv_denom[i, :] = 1.0 / denom
            cprime[i, :] = self.off_diag * inv_denom[i, :]
        self.tri_cprime_dev = wp.array(cprime.ravel(), dtype=wp.float64, device=self.device)
        self.tri_inv_denom_dev = wp.array(inv_denom.ravel(), dtype=wp.float64, device=self.device)

        # FFT ping-pong complex buffers of size n_int * ny
        n_tot = self.n_int * self.ny
        self.re_a = wp.zeros(n_tot, dtype=wp.float64, device=self.device)
        self.im_a = wp.zeros(n_tot, dtype=wp.float64, device=self.device)
        self.re_b = wp.zeros(n_tot, dtype=wp.float64, device=self.device)
        self.im_b = wp.zeros(n_tot, dtype=wp.float64, device=self.device)
        self._rhs_tmp = wp.zeros(n_tot, dtype=wp.float64, device=self.device)

        # Precomputed DFT tables for non-power-of-2 ny
        if not self.is_pow2:
            ang = (2.0 * pi / float(self.ny)) * np.outer(k_idx, k_idx)
            self.cos_tab_dev = wp.array(np.cos(ang).ravel(), dtype=wp.float64, device=self.device)
            self.sin_tab_dev = wp.array(np.sin(ang).ravel(), dtype=wp.float64, device=self.device)
        else:
            self.cos_tab_dev = None
            self.sin_tab_dev = None

        # ECsim PCG workspace (lazily allocated when needed)
        self._ecsim_ready = False
        self._eps_bar_x_dev: Any = None
        self._var_cprime_dev: Any = None
        self._r_int_dev: Any = None
        self._z_int_dev: Any = None
        self._p_int_dev: Any = None
        self._ap_int_dev: Any = None
        self._scalars_dev: Any = None

    def _ensure_ecsim_workspace(self) -> None:
        if self._ecsim_ready:
            return
        assert wp is not None
        n_tot = self.n_int * self.ny
        self._eps_bar_x_dev = wp.zeros(self.nx + 1, dtype=wp.float64, device=self.device)
        self._var_cprime_dev = wp.zeros(n_tot, dtype=wp.float64, device=self.device)
        self._r_int_dev = wp.zeros(n_tot, dtype=wp.float64, device=self.device)
        self._z_int_dev = wp.zeros(n_tot, dtype=wp.float64, device=self.device)
        self._p_int_dev = wp.zeros(n_tot, dtype=wp.float64, device=self.device)
        self._ap_int_dev = wp.zeros(n_tot, dtype=wp.float64, device=self.device)
        self._scalars_dev = wp.zeros(4, dtype=wp.float64, device=self.device)
        self._ecsim_ready = True

    def _launch_fft_forward(self, rhs_int_dev: Any) -> tuple[Any, Any]:
        """Forward 1D transform along y of real ``rhs_int_dev``, returning ``(re_buf, im_buf)``."""
        assert wp is not None
        dev = self.device
        n_tot = self.n_int * self.ny
        if not self.is_pow2:
            wp.launch(
                _dft_forward_real_kernel,
                dim=n_tot,
                inputs=[rhs_int_dev, self.cos_tab_dev, self.sin_tab_dev, self.re_a, self.im_a, self.ny],
                device=dev,
            )
            return self.re_a, self.im_a

        wp.launch(_load_rhs_to_complex_kernel, dim=n_tot, inputs=[rhs_int_dev, self.re_a, self.im_a], device=dev)
        src_re, src_im = self.re_a, self.im_a
        dst_re, dst_im = self.re_b, self.im_b
        bfly_dim = self.n_int * (self.ny // 2)
        for s in range(self.log2_ny):
            half = 1 << s
            n_groups = self.ny >> (s + 1)
            wp.launch(
                _stockham_fft_stage_kernel,
                dim=bfly_dim,
                inputs=[src_re, src_im, dst_re, dst_im, self.ny, half, n_groups, -1.0],
                device=dev,
            )
            src_re, dst_re = dst_re, src_re
            src_im, dst_im = dst_im, src_im
        return src_re, src_im

    def _launch_fft_inverse(self, re_cur: Any, im_cur: Any) -> tuple[Any, Any]:
        """Inverse 1D transform along y (unnormalized by 1/ny for power-of-2; normalized for DFT)."""
        assert wp is not None
        dev = self.device
        if not self.is_pow2:
            # Handled via _dft_inverse_real_kernel directly into real output
            return re_cur, im_cur

        if re_cur is self.re_a:
            src_re, src_im = self.re_a, self.im_a
            dst_re, dst_im = self.re_b, self.im_b
        else:
            src_re, src_im = self.re_b, self.im_b
            dst_re, dst_im = self.re_a, self.im_a
        bfly_dim = self.n_int * (self.ny // 2)
        for s in range(self.log2_ny):
            half = 1 << s
            n_groups = self.ny >> (s + 1)
            wp.launch(
                _stockham_fft_stage_kernel,
                dim=bfly_dim,
                inputs=[src_re, src_im, dst_re, dst_im, self.ny, half, n_groups, 1.0],
                device=dev,
            )
            src_re, dst_re = dst_re, src_re
            src_im, dst_im = dst_im, src_im
        return src_re, src_im

    def launch_solve_from_rhs(
        self,
        rhs_int_dev: Any,
        phi_full_dev: Any,
        u0_v: float,
        phi_l_v: float,
    ) -> None:
        """Solve constant-coefficient Poisson on GPU directly from interior ``rhs_int_dev``."""
        assert wp is not None
        if self._tile_engine is not None:
            self._tile_engine.solve_periodic_y_dirichlet_x_poisson(
                rhs_int_dev,
                self.re_a,
                self.im_a,
                self.tri_cprime_dev,
                self.tri_inv_denom_dev,
                phi_full_dev,
                nx=self.nx,
                ny=self.ny,
                off_diag=self.off_diag,
                u_left=float(u0_v),
                u_right=float(phi_l_v),
                lam_y=self.lam_y_dev,
            )
            return
        dev = self.device
        re_k, im_k = self._launch_fft_forward(rhs_int_dev)
        wp.launch(
            _thomas_const_x_kernel,
            dim=self.ny,
            inputs=[re_k, im_k, self.tri_cprime_dev, self.tri_inv_denom_dev, self.off_diag, self.n_int, self.ny],
            device=dev,
        )
        inv_ny = 1.0 / float(self.ny)
        if not self.is_pow2:
            wp.launch(
                _dft_inverse_real_kernel,
                dim=self.n_int * self.ny,
                inputs=[re_k, im_k, self.cos_tab_dev, self.sin_tab_dev, self._rhs_tmp, self.ny, inv_ny],
                device=dev,
            )
            wp.launch(
                _unpack_phi_full_kernel,
                dim=(self.nx + 1) * self.ny,
                inputs=[self._rhs_tmp, phi_full_dev, self.nx, self.ny, 1.0, float(u0_v), float(phi_l_v)],
                device=dev,
            )
        else:
            re_out, _ = self._launch_fft_inverse(re_k, im_k)
            wp.launch(
                _unpack_phi_full_kernel,
                dim=(self.nx + 1) * self.ny,
                inputs=[re_out, phi_full_dev, self.nx, self.ny, inv_ny, float(u0_v), float(phi_l_v)],
                device=dev,
            )

    def _launch_apply_yavg_precond(self, r_int_dev: Any, z_int_dev: Any) -> None:
        """Apply exact ``y``-averaged ``(1 + <chi>_y(x))`` FFT+Thomas preconditioner ``z = P^{-1} r``."""
        assert wp is not None
        dev = self.device
        re_k, im_k = self._launch_fft_forward(r_int_dev)
        wp.launch(
            _thomas_var_x_kernel,
            dim=self.ny,
            inputs=[
                re_k,
                im_k,
                self._eps_bar_x_dev,
                self.lam_y_dev,
                self._var_cprime_dev,
                self.inv_dx2,
                self.n_int,
                self.ny,
            ],
            device=dev,
        )
        inv_ny = 1.0 / float(self.ny)
        if not self.is_pow2:
            wp.launch(
                _dft_inverse_real_kernel,
                dim=self.n_int * self.ny,
                inputs=[re_k, im_k, self.cos_tab_dev, self.sin_tab_dev, z_int_dev, self.ny, inv_ny],
                device=dev,
            )
        else:
            re_out, _ = self._launch_fft_inverse(re_k, im_k)
            wp.launch(
                _unpack_real_int_kernel,
                dim=self.n_int * self.ny,
                inputs=[re_out, z_int_dev, inv_ny],
                device=dev,
            )

    def launch_solve_ecsim_pcg(
        self,
        ne_pred_fp: Any,
        ni_pred_fp: Any,
        eps_full_dev: Any,
        phi_full_dev: Any,
        coeff: float,
        u0_v: float,
        phi_l_v: float,
        n_iters: int = 10,
    ) -> None:
        """Solve variable-coefficient ECsim SPD system ``-div(eps grad phi) = rho_tilde/eps_0`` on GPU."""
        assert wp is not None
        self._ensure_ecsim_workspace()
        dev = self.device
        n_tot = self.n_int * self.ny
        inv_ny = 1.0 / float(self.ny)

        # Ensure Dirichlet boundaries on warm-started phi_full_dev
        wp.launch(
            _set_dirichlet_boundaries_kernel,
            dim=self.ny,
            inputs=[phi_full_dev, self.nx, self.ny, float(u0_v), float(phi_l_v)],
            device=dev,
        )
        # Compute y-averaged permittivity profile eps_bar(x) for preconditioner
        wp.launch(
            _compute_eps_bar_x_kernel,
            dim=self.nx + 1,
            inputs=[eps_full_dev, self._eps_bar_x_dev, self.ny, inv_ny],
            device=dev,
        )
        # Build RHS + initial residual r0 = b - A_chi phi_0
        wp.launch(
            _ecsim_rhs_and_r0_kernel,
            dim=n_tot,
            inputs=[
                ne_pred_fp,
                ni_pred_fp,
                eps_full_dev,
                phi_full_dev,
                self._rhs_tmp,
                self._r_int_dev,
                self.nx,
                self.ny,
                float(coeff),
                self.inv_dx2,
                self.inv_dy2,
                float(u0_v),
                float(phi_l_v),
            ],
            device=dev,
        )

        # z0 = P^{-1} r0; p0 = z0; rz0 = <r0, z0>
        self._launch_apply_yavg_precond(self._r_int_dev, self._z_int_dev)
        wp.launch(_pcg_init_p_kernel, dim=n_tot, inputs=[self._z_int_dev, self._p_int_dev], device=dev)
        wp.launch(_zero_scalar_f64_kernel, dim=1, inputs=[self._scalars_dev, 0], device=dev)
        wp.launch(_zero_scalar_f64_kernel, dim=1, inputs=[self._scalars_dev, 1], device=dev)
        wp.launch(_zero_scalar_f64_kernel, dim=1, inputs=[self._scalars_dev, 2], device=dev)
        wp.launch(_dot_f64_kernel, dim=n_tot, inputs=[self._r_int_dev, self._z_int_dev, self._scalars_dev, 0], device=dev)

        for it in range(int(n_iters)):
            wp.launch(
                _ecsim_apply_a_int_kernel,
                dim=n_tot,
                inputs=[self._p_int_dev, eps_full_dev, self._ap_int_dev, self.nx, self.ny, self.inv_dx2, self.inv_dy2],
                device=dev,
            )
            wp.launch(_zero_scalar_f64_kernel, dim=1, inputs=[self._scalars_dev, 1], device=dev)
            wp.launch(
                _dot_f64_kernel,
                dim=n_tot,
                inputs=[self._p_int_dev, self._ap_int_dev, self._scalars_dev, 1],
                device=dev,
            )
            wp.launch(
                _pcg_update_x_r_kernel,
                dim=n_tot,
                inputs=[phi_full_dev, self._r_int_dev, self._p_int_dev, self._ap_int_dev, self._scalars_dev, self.ny],
                device=dev,
            )
            if it + 1 < int(n_iters):
                self._launch_apply_yavg_precond(self._r_int_dev, self._z_int_dev)
                wp.launch(_zero_scalar_f64_kernel, dim=1, inputs=[self._scalars_dev, 2], device=dev)
                wp.launch(
                    _dot_f64_kernel,
                    dim=n_tot,
                    inputs=[self._r_int_dev, self._z_int_dev, self._scalars_dev, 2],
                    device=dev,
                )
                wp.launch(_pcg_update_p_kernel, dim=n_tot, inputs=[self._z_int_dev, self._p_int_dev, self._scalars_dev], device=dev)
                wp.launch(_pcg_swap_rz_kernel, dim=1, inputs=[self._scalars_dev], device=dev)

    def solve_numpy(
        self,
        rho_xy: np.ndarray,
        u0_v: float = 200.0,
        phi_l_v: float = 0.0,
        *,
        eps_xy: np.ndarray | None = None,
        pcg_iters: int = 20,
    ) -> np.ndarray:
        """Convenience host-array wrapper returning ``phi`` of shape ``(nx + 1, ny)``."""
        assert wp is not None
        rho = np.asarray(rho_xy, dtype=np.float64)
        if rho.shape != (self.nx + 1, self.ny):
            raise PIC2DValidationError(f"rho_xy must have shape {(self.nx + 1, self.ny)}, got {rho.shape}")

        phi_dev = wp.zeros((self.nx + 1) * self.ny, dtype=wp.float64, device=self.device)
        if eps_xy is None:
            rhs_int = np.ascontiguousarray(rho[1:self.nx, :] / EPSILON_0_F_PER_M, dtype=np.float64)
            rhs_int[0, :] += float(u0_v) * self.inv_dx2
            rhs_int[-1, :] += float(phi_l_v) * self.inv_dx2
            rhs_dev = wp.array(rhs_int.ravel(), dtype=wp.float64, device=self.device)
            self.launch_solve_from_rhs(rhs_dev, phi_dev, float(u0_v), float(phi_l_v))
            wp.synchronize_device(self.device)
            return phi_dev.numpy().reshape(self.nx + 1, self.ny).copy()

        eps = np.asarray(eps_xy, dtype=np.float64)
        if eps.shape != (self.nx + 1, self.ny):
            raise PIC2DValidationError(f"eps_xy must have shape {(self.nx + 1, self.ny)}, got {eps.shape}")
        eps_dev = wp.array(np.ascontiguousarray(eps).ravel(), dtype=wp.float64, device=self.device)
        self._ensure_ecsim_workspace()
        rhs_raw = rho.ravel() / EPSILON_0_F_PER_M
        max_abs_rhs = max(float(np.max(np.abs(rhs_raw))), 1.0)
        scale_int = float(1 << 46) / max_abs_rhs
        ni_fake = wp.array(np.rint(rhs_raw * scale_int).astype(np.int64), dtype=wp.int64, device=self.device)
        ne_fake = wp.zeros((self.nx + 1) * self.ny, dtype=wp.int64, device=self.device)
        # Initialize phi with linear ramp
        x_frac = np.linspace(0.0, 1.0, self.nx + 1, dtype=np.float64)[:, None]
        phi_init = np.broadcast_to(float(u0_v) * (1.0 - x_frac) + float(phi_l_v) * x_frac, (self.nx + 1, self.ny)).copy()
        wp.copy(phi_dev, wp.array(phi_init.ravel(), dtype=wp.float64, device=self.device))
        self.launch_solve_ecsim_pcg(
            ne_fake,
            ni_fake,
            eps_dev,
            phi_dev,
            coeff=1.0 / scale_int,
            u0_v=float(u0_v),
            phi_l_v=float(phi_l_v),
            n_iters=int(pcg_iters),
        )
        wp.synchronize_device(self.device)
        return phi_dev.numpy().reshape(self.nx + 1, self.ny).copy()

    def residual_linf(
        self,
        phi_xy: np.ndarray,
        rho_xy: np.ndarray,
        u0_v: float = 200.0,
        phi_l_v: float = 0.0,
        *,
        eps_xy: np.ndarray | None = None,
    ) -> float:
        """Compute exact discrete infinity-norm relative residual on interior nodes."""
        phi = np.asarray(phi_xy, dtype=np.float64)
        rho = np.asarray(rho_xy, dtype=np.float64)
        rhs = rho[1:self.nx, :] / EPSILON_0_F_PER_M
        if eps_xy is None:
            lap_x = (phi[0:self.nx - 1, :] - 2.0 * phi[1:self.nx, :] + phi[2:self.nx + 1, :]) * self.inv_dx2
            p_int = phi[1:self.nx, :]
            lap_y = (np.roll(p_int, 1, axis=1) - 2.0 * p_int + np.roll(p_int, -1, axis=1)) * self.inv_dy2
            lhs = -(lap_x + lap_y)
            op_scale = max(abs(u0_v), abs(phi_l_v)) * self.inv_dx2
        else:
            eps = np.asarray(eps_xy, dtype=np.float64)
            ec = eps[1:self.nx, :]
            e_xm = 0.5 * (ec + eps[0:self.nx - 1, :])
            e_xp = 0.5 * (ec + eps[2:self.nx + 1, :])
            e_ym = 0.5 * (ec + np.roll(ec, 1, axis=1))
            e_yp = 0.5 * (ec + np.roll(ec, -1, axis=1))
            p_int = phi[1:self.nx, :]
            lhs = (
                (e_xm * (p_int - phi[0:self.nx - 1, :]) + e_xp * (p_int - phi[2:self.nx + 1, :])) * self.inv_dx2
                + (e_ym * (p_int - np.roll(p_int, 1, axis=1)) + e_yp * (p_int - np.roll(p_int, -1, axis=1))) * self.inv_dy2
            )
            op_scale = float(np.max(eps)) * max(abs(u0_v), abs(phi_l_v)) * self.inv_dx2
        bc_err = max(
            float(np.max(np.abs(phi[0, :] - u0_v))),
            float(np.max(np.abs(phi[-1, :] - phi_l_v))),
        )
        res = float(np.max(np.abs(lhs - rhs)))
        denom = max(float(np.max(np.abs(rhs))), float(np.max(np.abs(lhs))), op_scale, 1.0)
        return max(res / denom, bc_err / max(abs(u0_v), abs(phi_l_v), 1.0))


# =============================================================================
# Diagnostics & Run Result Dataclasses
# =============================================================================


@dataclass(slots=True)
class LandmarkSnapshot2D:
    """2D ``(nx + 1, ny)`` field and plasma moment snapshot."""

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
    vix_xy: np.ndarray


@dataclass(slots=True)
class LandmarkProfiles1D:
    """Azimuthally averaged 1D axial profiles (length ``nx + 1``)."""

    x_m: np.ndarray
    ni_x: np.ndarray
    ne_x: np.ndarray
    ex_x: np.ndarray
    ey_rms_x: np.ndarray
    phi_x: np.ndarray
    te_x: np.ndarray
    vix_x: np.ndarray


@dataclass(slots=True)
class LandmarkRunResult:
    """Complete simulation output including history, time-averaged profiles, and performance."""

    config: dict[str, Any]
    device: str
    total_steps: int
    duration_s: float
    elapsed_s: float
    steps_per_sec: float
    mean_total_particles: float
    ns_per_particle_step: float
    projected_20us_hours: float
    speedup_vs_warpx_h100: float
    compactions: int
    graph_captures: int
    history: list[dict[str, float]]
    avg_profiles_1d: LandmarkProfiles1D
    final_snapshot_2d: LandmarkSnapshot2D
    summary: dict[str, float]


# =============================================================================
# Main GPU-Resident Landmark 2D Hall Thruster PIC Solver
# =============================================================================


class LandmarkHall2DSolver:
    """GPU-resident NVIDIA Warp 2D3V axial-azimuthal Hall thruster PIC engine.

    Implements Charoy et al. (2019) PSST 28, 105010 with:
    * Zero per-step host-device synchronization (all counters & injections on GPU).
    * CUDA Graph capture over full steps for near-zero launch overhead.
    * Fused push + exact ``int64`` fixed-point charge deposition (0-ULP total charge conservation).
    * Lazy GPU stream compaction via ``wp.utils.array_scan``.
    * Both ``explicit_cic`` (exact Charoy Table 1) and ``ecsim`` (semi-implicit variable-epsilon PCG).
    """

    def __init__(self, config: LandmarkHall2DConfig | None = None) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is required for LandmarkHall2DSolver")
        self.config = config if config is not None else LandmarkHall2DConfig()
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
        self.n_nodes = (self.nx + 1) * self.ny
        self.n_int_nodes = (self.nx - 1) * self.ny

        # Exact Charoy 2019 constants
        self.a1, self.b1, self.a2, self.b2 = magnetic_field_coeffs(cfg)
        self.inv_2s1_sq = 1.0 / (2.0 * cfg.sigma1_m * cfg.sigma1_m)
        self.inv_2s2_sq = 1.0 / (2.0 * cfg.sigma2_m * cfg.sigma2_m)
        self.x_m = 0.5 * (cfg.x1_m + cfg.x2_m)
        self.x_scale = (cfg.x2_m - cfg.x1_m) / pi
        self.v_th_e = sqrt(cfg.te0_ev * EV_J / ELECTRON_MASS_KG)
        self.v_th_i = sqrt(cfg.ti0_ev * EV_J / cfg.ion_mass_kg)
        self.h_e = (-ELEMENTARY_CHARGE_C * cfg.dt_s) / (2.0 * ELECTRON_MASS_KG)
        self.qm_dt_i = (ELEMENTARY_CHARGE_C * cfg.dt_s) / cfg.ion_mass_kg
        self.macro_weight = cfg.macro_weight
        self.ion_pairs_per_step = cfg.ion_pairs_per_step
        self.rho_fp_to_rhs = (
            ELEMENTARY_CHARGE_C * self.macro_weight / (self.dx * self.dy * EPSILON_0_F_PER_M * FIXED_POINT_SCALE)
        )
        self.fp_to_density = self.macro_weight / (self.dx * self.dy * FIXED_POINT_SCALE)
        self.bc_left = cfg.u0_v / (self.dx * self.dx)
        self.bc_right = cfg.phi_cathode_v / (self.dx * self.dx)
        self.injection_mode_int = 0 if cfg.injection_mode == "charoy_anode" else 1
        self.magnetize_ions_int = 1 if cfg.magnetize_ions else 0

        # ECsim susceptibility scaling constants (chi = c_e_base * ne_fp / (1 + beta^2) + c_i_base * ni_fp)
        ecsim_pref = (
            cfg.ecsim_theta
            * (ELEMENTARY_CHARGE_C * ELEMENTARY_CHARGE_C)
            * (cfg.dt_s * cfg.dt_s)
            / (2.0 * EPSILON_0_F_PER_M)
        )
        self.ecsim_c_e_base = (ecsim_pref / ELECTRON_MASS_KG) * self.fp_to_density
        self.ecsim_c_i_base = (ecsim_pref / cfg.ion_mass_kg) * self.fp_to_density
        self.ecsim_beta_e_coeff = self.h_e

        # Exact 2D Poisson solver
        self.poisson = PeriodicYDirichletXPoisson2D(
            self.nx, self.ny, self.dx, self.dy, device=self.device
        )

        # Grid arrays
        self.ne_fp = wp.zeros(self.n_nodes, dtype=wp.int64, device=self.device)
        self.ni_fp = wp.zeros(self.n_nodes, dtype=wp.int64, device=self.device)
        self.rhs_int = wp.zeros(self.n_int_nodes, dtype=wp.float64, device=self.device)
        self.phi = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.device)
        self.e_x = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.device)
        self.e_y = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.device)

        if cfg.scheme == "ecsim":
            self.eps_full = wp.ones(self.n_nodes, dtype=wp.float64, device=self.device)
            self.ne_pred_fp = wp.zeros(self.n_nodes, dtype=wp.int64, device=self.device)
            self.ni_pred_fp = wp.zeros(self.n_nodes, dtype=wp.int64, device=self.device)
            self.poisson._ensure_ecsim_workspace()
        else:
            self.eps_full = None
            self.ne_pred_fp = None
            self.ni_pred_fp = None

        # Moment diagnostic scratch grids (allocated on demand)
        self._diag_grids: tuple[Any, ...] | None = None

        # Particle arrays
        n0 = cfg.initial_particles_per_species
        self.e_cap = max(int(ceil_int(n0 * cfg.capacity_factor)), n0 + 16384)
        self.i_cap = max(int(ceil_int(n0 * cfg.capacity_factor)), n0 + 16384)
        self._alloc_particles(self.e_cap, self.i_cap)

        # Compact scratch pool (allocated on demand)
        self._scratch_cap = 0
        self._sc_flags: Any = None
        self._sc_scan: Any = None
        self._sc_x: Any = None
        self._sc_y: Any = None
        self._sc_vx: Any = None
        self._sc_vy: Any = None
        self._sc_vz: Any = None

        # GPU state & counters
        self.state_i32 = wp.zeros(8, dtype=wp.int32, device=self.device)
        self.counters_i32 = wp.zeros(4, dtype=wp.int32, device=self.device)
        self.cum_counters_i64 = wp.zeros(6, dtype=wp.int64, device=self.device)
        self.acc_f64 = wp.zeros(2, dtype=wp.float64, device=self.device)

        # Injection kernel thread stride (grid-stride loop handles arbitrarily large spikes)
        self.inj_launch_dim = max(2048, min(65536, 16 * max(1, int(ceil_int(self.ion_pairs_per_step)))))

        # Tracking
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

        # General-purpose 32x32 Tile-SMEM + SMEM E-field + concurrent stream engine
        self._tile_engine: Any = None
        self._wl_e: Any = None
        self._wl_i: Any = None
        self._s_main: Any = None
        self._s_ion: Any = None
        self._s_aux: Any = None
        self._ev_efield: Any = None
        self._ev_ion: Any = None
        self._ev_aux: Any = None
        if self.is_cuda and cfg.scheme == "explicit_cic" and tile_smem_2d_available():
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

        # Initialize uniform plasma + initial field + leapfrog velocity stagger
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
        """Initialize uniform neutral plasma (n0, Te0, Ti0) and leapfrog stagger."""
        assert wp is not None
        cfg = self.config
        n0 = cfg.initial_particles_per_species
        rng = np.random.default_rng(cfg.seed)

        # Stratified cell-uniform initialization for low initial shot noise
        # Each cell gets exactly `ppc` electrons and `ppc` ions at matching initial positions
        # (exact initial charge neutrality rho(t=0) = 0 everywhere!)
        cell_ix = np.repeat(np.arange(self.nx, dtype=np.float64), self.ny * cfg.ppc)
        cell_iy = np.tile(np.repeat(np.arange(self.ny, dtype=np.float64), cfg.ppc), self.nx)
        ux = rng.uniform(1.0e-7, 1.0 - 1.0e-7, size=n0)
        uy = rng.uniform(0.0, 1.0 - 1.0e-7, size=n0)
        x0 = (cell_ix + ux) * self.dx
        y0 = (cell_iy + uy) * self.dy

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
            _deposit_species_only_kernel,
            dim=n0,
            inputs=[self.ex_x, self.ex_y, self.state_i32, 1, self.inv_dx, self.inv_dy, self.nx, self.ny, self.ne_fp],
            device=dev,
        )
        wp.launch(
            _deposit_species_only_kernel,
            dim=n0,
            inputs=[self.ix_x, self.ix_y, self.state_i32, 2, self.inv_dx, self.inv_dy, self.nx, self.ny, self.ni_fp],
            device=dev,
        )
        self._launch_explicit_poisson_and_efield()

        # Half-step backward velocity stagger for explicit leapfrog
        if cfg.scheme == "explicit_cic":
            wp.launch(
                _half_step_back_electrons_kernel,
                dim=n0,
                inputs=[
                    self.ex_x,
                    self.ex_y,
                    self.ex_vx,
                    self.ex_vy,
                    self.ex_vz,
                    n0,
                    self.e_x,
                    self.e_y,
                    self.inv_dx,
                    self.inv_dy,
                    self.nx,
                    self.ny,
                    -0.5 * self.h_e,
                    cfg.x_bmax_m,
                    self.a1,
                    self.b1,
                    self.inv_2s1_sq,
                    self.a2,
                    self.b2,
                    self.inv_2s2_sq,
                ],
                device=dev,
            )
            wp.launch(
                _half_step_back_ions_kernel,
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
                    -0.5 * self.qm_dt_i,
                    self.magnetize_ions_int,
                    cfg.x_bmax_m,
                    self.a1,
                    self.b1,
                    self.inv_2s1_sq,
                    self.a2,
                    self.b2,
                    self.inv_2s2_sq,
                ],
                device=dev,
            )

        wp.synchronize_device(dev)

    # ----------------------------------------------------------------- Step Launchers

    def _launch_explicit_poisson_and_efield(self) -> None:
        assert wp is not None
        dev = self.device
        wp.launch(
            _fp_to_rhs_explicit_kernel,
            dim=self.n_int_nodes,
            inputs=[
                self.ne_fp,
                self.ni_fp,
                self.rhs_int,
                self.nx,
                self.ny,
                self.rho_fp_to_rhs,
                self.bc_left,
                self.bc_right,
            ],
            device=dev,
        )
        self.poisson.launch_solve_from_rhs(
            self.rhs_int,
            self.phi,
            self.config.u0_v,
            self.config.phi_cathode_v,
        )
        wp.launch(
            _compute_efield_kernel,
            dim=self.n_nodes,
            inputs=[
                self.phi,
                self.e_x,
                self.e_y,
                self.nx,
                self.ny,
                self.inv_dx,
                self.inv_2dx,
                self.inv_2dy,
            ],
            device=dev,
        )

    def _launch_one_step_explicit(self, e_dim: int, i_dim: int) -> None:
        assert wp is not None
        dev = self.device
        cfg = self.config

        # 1. Exact 2D Periodic-y / Dirichlet-x Poisson + E-field from current ne_fp, ni_fp
        self._launch_explicit_poisson_and_efield()

        # 2. Zero charge accumulators for next step's fused deposit
        wp.launch(_zero_fp_grids_kernel, dim=self.n_nodes, inputs=[self.ne_fp, self.ni_fp], device=dev)

        # 3 & 4. Fused electron + ion push & exact int64 CIC deposit
        if self._tile_engine is not None:
            self._s_main.record_event(self._ev_efield)
            self._s_ion.wait_event(self._ev_efield)
            if self._use_tile_smem_push:
                self._s_aux.wait_event(self._ev_efield)
                self._tile_engine.push_deposit_cartesian_f64(
                    self._wl_e,
                    self.ex_x, self.ex_y, self.ex_vx, self.ex_vy, None,
                    self.e_x, self.e_y, self.ne_fp,
                    self.counters_i32, self.state_i32, 1,
                    lx=cfg.lx_m, ly=cfg.ly_m, inv_dx=self.inv_dx, inv_dy=self.inv_dy,
                    y_periodic=True, bfield_mode=2, dt=cfg.dt_s, h_qm=self.h_e,
                    x_bmax=cfg.x_bmax_m, a1=self.a1, b1=self.b1, inv_2s1_sq=self.inv_2s1_sq,
                    a2=self.a2, b2=self.b2, inv_2s2_sq=self.inv_2s2_sq,
                    ctr_xmin_slot=0, ctr_xmax_slot=1,
                    stream=self._s_main, tail_stream=self._s_aux,
                )
                self._tile_engine.push_deposit_cartesian_f64(
                    self._wl_i,
                    self.ix_x, self.ix_y, self.ix_vx, self.ix_vy, None,
                    self.e_x, self.e_y, self.ni_fp,
                    self.counters_i32, self.state_i32, 2,
                    lx=cfg.lx_m, ly=cfg.ly_m, inv_dx=self.inv_dx, inv_dy=self.inv_dy,
                    y_periodic=True, bfield_mode=2 if self.magnetize_ions_int else 0,
                    dt=cfg.dt_s, h_qm=0.5 * self.qm_dt_i,
                    x_bmax=cfg.x_bmax_m, a1=self.a1, b1=self.b1, inv_2s1_sq=self.inv_2s1_sq,
                    a2=self.a2, b2=self.b2, inv_2s2_sq=self.inv_2s2_sq,
                    ctr_xmin_slot=2, ctr_xmax_slot=3,
                    stream=self._s_ion, tail_stream=self._s_aux,
                )
                self._s_ion.record_event(self._ev_ion)
                self._s_aux.record_event(self._ev_aux)
                self._s_main.wait_event(self._ev_ion)
                self._s_main.wait_event(self._ev_aux)
            else:
                self._tile_engine.push_deposit_warp_agg_cartesian_f64(
                    self.ex_x, self.ex_y, self.ex_vx, self.ex_vy, None,
                    self.e_x, self.e_y, self.ne_fp,
                    self.counters_i32, self.state_i32, 1,
                    nx=self.nx, ny=self.ny, lx=cfg.lx_m, ly=cfg.ly_m,
                    inv_dx=self.inv_dx, inv_dy=self.inv_dy,
                    y_periodic=True, bfield_mode=2, dt=cfg.dt_s, h_qm=self.h_e,
                    x_bmax=cfg.x_bmax_m, a1=self.a1, b1=self.b1, inv_2s1_sq=self.inv_2s1_sq,
                    a2=self.a2, b2=self.b2, inv_2s2_sq=self.inv_2s2_sq,
                    ctr_xmin_slot=0, ctr_xmax_slot=1,
                    stream=self._s_main,
                )
                self._tile_engine.push_deposit_warp_agg_cartesian_f64(
                    self.ix_x, self.ix_y, self.ix_vx, self.ix_vy, None,
                    self.e_x, self.e_y, self.ni_fp,
                    self.counters_i32, self.state_i32, 2,
                    nx=self.nx, ny=self.ny, lx=cfg.lx_m, ly=cfg.ly_m,
                    inv_dx=self.inv_dx, inv_dy=self.inv_dy,
                    y_periodic=True, bfield_mode=2 if self.magnetize_ions_int else 0,
                    dt=cfg.dt_s, h_qm=0.5 * self.qm_dt_i,
                    x_bmax=cfg.x_bmax_m, a1=self.a1, b1=self.b1, inv_2s1_sq=self.inv_2s1_sq,
                    a2=self.a2, b2=self.b2, inv_2s2_sq=self.inv_2s2_sq,
                    ctr_xmin_slot=2, ctr_xmax_slot=3,
                    stream=self._s_ion,
                )
                self._s_ion.record_event(self._ev_ion)
                self._s_main.wait_event(self._ev_ion)
        else:
            # 3. Fused electron push + boundary absorption + next-step int64 deposit
            wp.launch(
                _push_deposit_electrons_explicit_kernel,
                dim=e_dim,
                inputs=[
                    self.ex_x,
                    self.ex_y,
                    self.ex_vx,
                    self.ex_vy,
                    self.state_i32,
                    self.e_x,
                    self.e_y,
                    self.ne_fp,
                    self.counters_i32,
                    cfg.lx_m,
                    cfg.ly_m,
                    self.inv_dx,
                    self.inv_dy,
                    self.nx,
                    self.ny,
                    cfg.dt_s,
                    self.h_e,
                    cfg.x_bmax_m,
                    self.a1,
                    self.b1,
                    self.inv_2s1_sq,
                    self.a2,
                    self.b2,
                    self.inv_2s2_sq,
                ],
                device=dev,
            )

            # 4. Fused ion push + boundary absorption + next-step int64 deposit
            wp.launch(
                _push_deposit_ions_explicit_kernel,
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
                    cfg.lx_m,
                    cfg.ly_m,
                    self.inv_dx,
                    self.inv_dy,
                    self.nx,
                    self.ny,
                    cfg.dt_s,
                    self.qm_dt_i,
                    self.magnetize_ions_int,
                    cfg.x_bmax_m,
                    self.a1,
                    self.b1,
                    self.inv_2s1_sq,
                    self.a2,
                    self.b2,
                    self.inv_2s2_sq,
                ],
                device=dev,
            )

        # 5. Compute ionization & cathode injection counts on GPU
        wp.launch(
            _prepare_injection_counts_kernel,
            dim=1,
            inputs=[
                self.state_i32,
                self.counters_i32,
                self.acc_f64,
                self.ion_pairs_per_step,
                self.injection_mode_int,
            ],
            device=dev,
        )

        # 6. Spawn & immediately deposit ionization pairs + cathode electrons
        wp.launch(
            _inject_and_deposit_kernel,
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
                self.x_m,
                self.x_scale,
                cfg.x_cathode_inj_m,
                cfg.ly_m,
                self.inv_dx,
                self.inv_dy,
                self.nx,
                self.ny,
                self.v_th_e,
                self.v_th_i,
            ],
            device=dev,
        )

        # 7. Scalar bookkeeping (updates tails, alive counts, cumulative currents, resets step counters)
        wp.launch(
            _finalize_step_bookkeeping_kernel,
            dim=1,
            inputs=[self.state_i32, self.counters_i32, self.cum_counters_i64, self.e_cap, self.i_cap],
            device=dev,
        )

    def _launch_one_step_ecsim(self, e_dim: int, i_dim: int) -> None:
        assert wp is not None
        dev = self.device
        cfg = self.config

        # 1. Compute local ECsim susceptibility eps = 1 + chi(x, y) from current ne_fp, ni_fp
        wp.launch(
            _compute_ecsim_eps_kernel,
            dim=self.n_nodes,
            inputs=[
                self.ne_fp,
                self.ni_fp,
                self.eps_full,
                self.nx,
                self.ny,
                self.dx,
                cfg.x_bmax_m,
                self.a1,
                self.b1,
                self.inv_2s1_sq,
                self.a2,
                self.b2,
                self.inv_2s2_sq,
                self.ecsim_c_e_base,
                self.ecsim_c_i_base,
                self.ecsim_beta_e_coeff,
            ],
            device=dev,
        )

        # 2. Free-streaming predicted charge density at x_hat = x + dt * alpha * v^n
        wp.launch(_zero_fp_grids_kernel, dim=self.n_nodes, inputs=[self.ne_pred_fp, self.ni_pred_fp], device=dev)
        wp.launch(
            _predict_ecsim_electrons_kernel,
            dim=e_dim,
            inputs=[
                self.ex_x,
                self.ex_y,
                self.ex_vx,
                self.ex_vy,
                self.state_i32,
                self.ne_pred_fp,
                cfg.lx_m,
                cfg.ly_m,
                self.inv_dx,
                self.inv_dy,
                self.nx,
                self.ny,
                cfg.dt_s,
                self.h_e,
                cfg.x_bmax_m,
                self.a1,
                self.b1,
                self.inv_2s1_sq,
                self.a2,
                self.b2,
                self.inv_2s2_sq,
            ],
            device=dev,
        )
        wp.launch(
            _predict_ecsim_ions_kernel,
            dim=i_dim,
            inputs=[
                self.ix_x,
                self.ix_y,
                self.ix_vx,
                self.ix_vy,
                self.state_i32,
                self.ni_pred_fp,
                cfg.lx_m,
                cfg.ly_m,
                self.inv_dx,
                self.inv_dy,
                self.nx,
                self.ny,
                cfg.dt_s,
            ],
            device=dev,
        )

        # 3. Variable-coefficient ECsim PCG Poisson solve (preconditioned by exact y-avg FFT+Thomas)
        self.poisson.launch_solve_ecsim_pcg(
            self.ne_pred_fp,
            self.ni_pred_fp,
            self.eps_full,
            self.phi,
            coeff=self.rho_fp_to_rhs,
            u0_v=cfg.u0_v,
            phi_l_v=cfg.phi_cathode_v,
            n_iters=cfg.ecsim_pcg_iters,
        )

        # 4. Electric field
        wp.launch(
            _compute_efield_kernel,
            dim=self.n_nodes,
            inputs=[
                self.phi,
                self.e_x,
                self.e_y,
                self.nx,
                self.ny,
                self.inv_dx,
                self.inv_2dx,
                self.inv_2dy,
            ],
            device=dev,
        )

        # 5. Zero ne_fp, ni_fp and run implicit-midpoint push + next-step deposit
        wp.launch(_zero_fp_grids_kernel, dim=self.n_nodes, inputs=[self.ne_fp, self.ni_fp], device=dev)
        wp.launch(
            _push_deposit_electrons_ecsim_kernel,
            dim=e_dim,
            inputs=[
                self.ex_x,
                self.ex_y,
                self.ex_vx,
                self.ex_vy,
                self.state_i32,
                self.e_x,
                self.e_y,
                self.ne_fp,
                self.counters_i32,
                cfg.lx_m,
                cfg.ly_m,
                self.inv_dx,
                self.inv_dy,
                self.nx,
                self.ny,
                cfg.dt_s,
                self.h_e,
                cfg.x_bmax_m,
                self.a1,
                self.b1,
                self.inv_2s1_sq,
                self.a2,
                self.b2,
                self.inv_2s2_sq,
            ],
            device=dev,
        )
        wp.launch(
            _push_deposit_ions_ecsim_kernel,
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
                cfg.lx_m,
                cfg.ly_m,
                self.inv_dx,
                self.inv_dy,
                self.nx,
                self.ny,
                cfg.dt_s,
                self.qm_dt_i,
            ],
            device=dev,
        )

        # 6. Injection & bookkeeping
        wp.launch(
            _prepare_injection_counts_kernel,
            dim=1,
            inputs=[
                self.state_i32,
                self.counters_i32,
                self.acc_f64,
                self.ion_pairs_per_step,
                self.injection_mode_int,
            ],
            device=dev,
        )
        wp.launch(
            _inject_and_deposit_kernel,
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
                self.x_m,
                self.x_scale,
                cfg.x_cathode_inj_m,
                cfg.ly_m,
                self.inv_dx,
                self.inv_dy,
                self.nx,
                self.ny,
                self.v_th_e,
                self.v_th_i,
            ],
            device=dev,
        )
        wp.launch(
            _finalize_step_bookkeeping_kernel,
            dim=1,
            inputs=[self.state_i32, self.counters_i32, self.cum_counters_i64, self.e_cap, self.i_cap],
            device=dev,
        )

    def _launch_one_step(self, e_dim: int, i_dim: int) -> None:
        if self.config.scheme == "explicit_cic":
            self._launch_one_step_explicit(e_dim, i_dim)
        else:
            self._launch_one_step_ecsim(e_dim, i_dim)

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
        """GPU stream-compact dead slots (uses fused Tile-SMEM GPU sort when enabled)."""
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

        wp.launch(_mark_alive_kernel, dim=n_tail, inputs=[px, n_tail, flags], device=dev)
        wp_utils.array_scan(flags, scan, inclusive=False)
        wp.launch(
            _scatter_compact_kernel,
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

        # Read final alive count (2 int32s: scan[-1] + flags[-1])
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
        need_e = force or (e_dead > max(2048, int(0.08 * self._ne_tail_host))) or (self._ne_tail_host > int(0.82 * self.e_cap))
        need_i = force or (i_dead > max(2048, int(0.08 * self._ni_tail_host))) or (self._ni_tail_host > int(0.82 * self.i_cap))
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

        # Auto-grow if alive population approaches capacity
        if self._ne_tail_host > int(0.75 * self.e_cap):
            self._grow_species("electron", max(int(self.e_cap * 1.6), self._ne_tail_host + 65536))
        if self._ni_tail_host > int(0.75 * self.i_cap):
            self._grow_species("ion", max(int(self.i_cap * 1.6), self._ni_tail_host + 65536))
        return did

    def _compute_launch_dims(self, batch_steps: int) -> tuple[int, int]:
        """Choose safe static push launch dims covering particle growth over ``batch_steps``."""
        # Generous upper bound on per-step appended particles (ionization + cathode spikes)
        per_step_e = max(64, int(ceil_int(self.ion_pairs_per_step * 6.0)))
        per_step_i = max(32, int(ceil_int(self.ion_pairs_per_step * 2.0)))
        need_e = self._ne_tail_host + per_step_e * batch_steps + 4096
        need_i = self._ni_tail_host + per_step_i * batch_steps + 4096

        if need_e > self.e_cap:
            self.compact(force=True)
            need_e = self._ne_tail_host + per_step_e * batch_steps + 4096
            if need_e > self.e_cap:
                self._grow_species("electron", max(int(self.e_cap * 1.6), need_e + 65536))
        if need_i > self.i_cap:
            self.compact(force=True)
            need_i = self._ni_tail_host + per_step_i * batch_steps + 4096
            if need_i > self.i_cap:
                self._grow_species("ion", max(int(self.i_cap * 1.6), need_i + 65536))

        # Quantize upward to reduce CUDA graph recaptures as population grows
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
                    # Warm up kernels before capture on first use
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

    def snapshot_2d(self, *, refresh_fields: bool = True) -> LandmarkSnapshot2D:
        """Extract full 2D ``(nx + 1, ny)`` field and moment arrays."""
        assert wp is not None
        dev = self.device
        self._sync_state_from_device()
        if refresh_fields and self.config.scheme == "explicit_cic":
            self._launch_explicit_poisson_and_efield()

        cnt_g, vx_g, vy_g, vz_g, v2_g, ke_g = self._ensure_diag_grids()

        # Electron moments -> Te_xy
        for arr in (cnt_g, vx_g, vy_g, vz_g, v2_g, ke_g):
            arr.zero_()
        if self._ne_tail_host > 0:
            wp.launch(
                _accumulate_moments_2d_kernel,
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
        e_cnt = cnt_g.numpy().reshape(self.nx + 1, self.ny).copy()
        e_vx = vx_g.numpy().reshape(self.nx + 1, self.ny).copy()
        e_vy = vy_g.numpy().reshape(self.nx + 1, self.ny).copy()
        e_vz = vz_g.numpy().reshape(self.nx + 1, self.ny).copy()
        e_v2 = v2_g.numpy().reshape(self.nx + 1, self.ny).copy()

        safe_ec = np.maximum(e_cnt, 1.0)
        mean_v2_e = e_v2 / safe_ec
        mean_vx_e = e_vx / safe_ec
        mean_vy_e = e_vy / safe_ec
        mean_vz_e = e_vz / safe_ec
        var_v2_e = np.maximum(0.0, mean_v2_e - (mean_vx_e**2 + mean_vy_e**2 + mean_vz_e**2))
        te_xy = np.where(e_cnt > 0.0, (ELECTRON_MASS_KG / (3.0 * EV_J)) * var_v2_e, 0.0)

        # Ion moments -> vix_xy
        for arr in (cnt_g, vx_g, vy_g, vz_g, v2_g, ke_g):
            arr.zero_()
        if self._ni_tail_host > 0:
            wp.launch(
                _accumulate_moments_2d_kernel,
                dim=self._ni_tail_host,
                inputs=[
                    self.ix_x,
                    self.ix_y,
                    self.ix_vx,
                    self.ix_vy,
                    self.ix_vz,
                    self._ni_tail_host,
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
        i_cnt = cnt_g.numpy().reshape(self.nx + 1, self.ny).copy()
        i_vx = vx_g.numpy().reshape(self.nx + 1, self.ny).copy()
        vix_xy = np.where(i_cnt > 0.0, i_vx / np.maximum(i_cnt, 1.0), 0.0)

        # Densities from exact int64 fixed-point arrays (boundary nodes have half cell area)
        ne_raw = self.ne_fp.numpy().reshape(self.nx + 1, self.ny).astype(np.float64) * self.fp_to_density
        ni_raw = self.ni_fp.numpy().reshape(self.nx + 1, self.ny).astype(np.float64) * self.fp_to_density
        ne_raw[0, :] *= 2.0
        ne_raw[-1, :] *= 2.0
        ni_raw[0, :] *= 2.0
        ni_raw[-1, :] *= 2.0

        phi_xy = self.phi.numpy().reshape(self.nx + 1, self.ny).copy()
        ex_xy = self.e_x.numpy().reshape(self.nx + 1, self.ny).copy()
        ey_xy = self.e_y.numpy().reshape(self.nx + 1, self.ny).copy()

        x_m = np.linspace(0.0, self.config.lx_m, self.nx + 1, dtype=np.float64)
        y_m = np.arange(self.ny, dtype=np.float64) * self.dy
        return LandmarkSnapshot2D(
            step=self._step_host,
            time_s=self._step_host * self.config.dt_s,
            x_m=x_m,
            y_m=y_m,
            phi_xy=phi_xy,
            e_x_xy=ex_xy,
            e_y_xy=ey_xy,
            ne_xy=ne_raw,
            ni_xy=ni_raw,
            te_xy=te_xy,
            vix_xy=vix_xy,
        )

    def profiles_1d_from_snapshot(self, snap: LandmarkSnapshot2D) -> LandmarkProfiles1D:
        """Compute azimuthally averaged 1D axial profiles from a 2D snapshot."""
        # Density-weighted azimuthal average for Te and vix avoids empty-cell bias
        ne_sum = np.sum(snap.ne_xy, axis=1)
        ni_sum = np.sum(snap.ni_xy, axis=1)
        te_x = np.where(ne_sum > 0.0, np.sum(snap.te_xy * snap.ne_xy, axis=1) / np.maximum(ne_sum, 1.0e-30), np.mean(snap.te_xy, axis=1))
        vix_x = np.where(ni_sum > 0.0, np.sum(snap.vix_xy * snap.ni_xy, axis=1) / np.maximum(ni_sum, 1.0e-30), np.mean(snap.vix_xy, axis=1))
        return LandmarkProfiles1D(
            x_m=snap.x_m.copy(),
            ni_x=np.mean(snap.ni_xy, axis=1),
            ne_x=np.mean(snap.ne_xy, axis=1),
            ex_x=np.mean(snap.e_x_xy, axis=1),
            ey_rms_x=np.sqrt(np.mean(snap.e_y_xy**2, axis=1)),
            phi_x=np.mean(snap.phi_xy, axis=1),
            te_x=te_x,
            vix_x=vix_x,
        )

    def compute_diagnostics(self, *, reset_current_window: bool = True) -> tuple[dict[str, float], LandmarkProfiles1D, LandmarkSnapshot2D]:
        """Compute scalar diagnostics, 1D axial profiles, and 2D snapshot."""
        assert wp is not None
        snap = self.snapshot_2d(refresh_fields=True)
        prof = self.profiles_1d_from_snapshot(snap)

        cum = self.cum_counters_i64.numpy().astype(np.float64)
        n_win = max(1, self._step_host - self._last_diag_step)
        win_dt = float(n_win) * self.config.dt_s
        curr_scale = (ELEMENTARY_CHARGE_C * self.macro_weight) / (self.config.ly_m * win_dt)

        j_e_anode = float(cum[0]) * curr_scale
        j_e_cath = float(cum[1]) * curr_scale
        j_i_anode = float(cum[2]) * curr_scale
        j_i_cath = float(cum[3]) * curr_scale
        j_cath_inj = float(cum[4]) * curr_scale
        j_ionization = float(cum[5]) * curr_scale
        j_discharge = j_e_anode - j_i_anode

        if reset_current_window:
            self.cum_counters_i64.zero_()
            self._last_diag_step = self._step_host

        # Axial peak metrics: bulk channel/acceleration zone excludes thin anode/cathode sheaths
        bulk_mask = (prof.x_m >= 0.06 * self.config.lx_m) & (prof.x_m <= 0.90 * self.config.lx_m)
        bulk_indices = np.flatnonzero(bulk_mask)
        if bulk_indices.size == 0:
            bulk_indices = np.arange(1, self.nx)
        idx_ni = 1 + int(np.argmax(prof.ni_x[1:-1]))
        idx_ex = int(bulk_indices[int(np.argmax(prof.ex_x[bulk_indices]))])
        idx_te = int(bulk_indices[int(np.argmax(prof.te_x[bulk_indices]))])
        peak_ex_sheath = float(np.max(prof.ex_x[1:-1]))

        # Acceleration zone mask around magnetic peak [0.5 cm, 1.5 cm]
        accel_mask = (prof.x_m >= 0.5e-2) & (prof.x_m <= 1.5e-2)
        if not np.any(accel_mask):
            accel_mask = np.ones_like(prof.x_m, dtype=bool)
        ey_rms_global = float(np.sqrt(np.mean(snap.e_y_xy[1:-1, :] ** 2)))
        ey_rms_accel = float(np.sqrt(np.mean(snap.e_y_xy[accel_mask, :] ** 2)))

        # Electrostatic energy W_es = 0.5 * eps_0 * int (Ex^2 + Ey^2) dx dy
        w_es_j = float(
            0.5 * EPSILON_0_F_PER_M * np.sum(snap.e_x_xy[1:-1, :] ** 2 + snap.e_y_xy[1:-1, :] ** 2) * self.dx * self.dy
        )

        # Exit ion axial velocity (mean over last 2 mm before cathode, x in [2.3 cm, 2.5 cm])
        exit_mask = (prof.x_m >= 0.92 * self.config.lx_m) & (prof.x_m < self.config.lx_m)
        if not np.any(exit_mask):
            exit_vix = float(prof.vix_x[-2])
        else:
            exit_vix = float(np.mean(prof.vix_x[exit_mask]))

        diag = {
            "step": float(self._step_host),
            "time_s": float(self._step_host * self.config.dt_s),
            "time_us": float(self._step_host * self.config.dt_s * 1.0e6),
            "n_e_alive": float(self._ne_alive_host),
            "n_i_alive": float(self._ni_alive_host),
            "total_particles": float(self._ne_alive_host + self._ni_alive_host),
            "total_charge_c": float(ELEMENTARY_CHARGE_C * self.macro_weight * (self._ni_alive_host - self._ne_alive_host)),
            "j_e_anode_a_per_m2": j_e_anode,
            "j_i_anode_a_per_m2": j_i_anode,
            "j_e_cath_a_per_m2": j_e_cath,
            "j_i_cath_a_per_m2": j_i_cath,
            "j_discharge_a_per_m2": j_discharge,
            "j_cath_inj_a_per_m2": j_cath_inj,
            "j_ionization_a_per_m2": j_ionization,
            "peak_ni_m3": float(prof.ni_x[idx_ni]),
            "peak_ni_x_m": float(prof.x_m[idx_ni]),
            "peak_ne_m3": float(np.max(prof.ne_x[1:-1])),
            "peak_ex_v_per_m": float(prof.ex_x[idx_ex]),
            "peak_ex_x_m": float(prof.x_m[idx_ex]),
            "peak_ex_sheath_v_per_m": peak_ex_sheath,
            "peak_te_ev": float(prof.te_x[idx_te]),
            "peak_te_x_m": float(prof.x_m[idx_te]),
            "exit_vix_m_per_s": exit_vix,
            "ey_rms_global_v_per_m": ey_rms_global,
            "ey_rms_accel_v_per_m": ey_rms_accel,
            "phi_min_v": float(np.min(snap.phi_xy)),
            "phi_max_v": float(np.max(snap.phi_xy)),
            "w_es_j": w_es_j,
        }
        return diag, prof, snap

    def run(
        self,
        n_steps: int,
        *,
        diag_interval: int = 1000,
        avg_start_step: int | None = None,
        progress_cb: Any = None,
    ) -> LandmarkRunResult:
        """Run for ``n_steps`` steps, recording history and time-averaged 1D profiles."""
        n_steps = _int_min("n_steps", n_steps, 1)
        diag_interval = _int_min("diag_interval", diag_interval, 1)
        start_step = self._step_host
        target_step = start_step + n_steps
        if avg_start_step is None:
            avg_start_step = start_step + int(0.8 * n_steps)

        history: list[dict[str, float]] = []
        avg_count = 0
        acc_ni = np.zeros(self.nx + 1, dtype=np.float64)
        acc_ne = np.zeros(self.nx + 1, dtype=np.float64)
        acc_ex = np.zeros(self.nx + 1, dtype=np.float64)
        acc_ey2 = np.zeros(self.nx + 1, dtype=np.float64)
        acc_phi = np.zeros(self.nx + 1, dtype=np.float64)
        acc_te = np.zeros(self.nx + 1, dtype=np.float64)
        acc_vix = np.zeros(self.nx + 1, dtype=np.float64)
        particle_sum = 0.0
        particle_samples = 0

        # Record t = 0 state
        d0, _p0, snap = self.compute_diagnostics(reset_current_window=True)
        history.append(d0)

        t0 = time.perf_counter()
        while self._step_host < target_step:
            chunk = min(diag_interval, target_step - self._step_host)
            self.step(chunk)
            d, p, snap = self.compute_diagnostics(reset_current_window=True)
            history.append(d)
            particle_sum += d["total_particles"]
            particle_samples += 1

            if self._step_host >= avg_start_step:
                acc_ni += p.ni_x
                acc_ne += p.ne_x
                acc_ex += p.ex_x
                acc_ey2 += p.ey_rms_x**2
                acc_phi += p.phi_x
                acc_te += p.te_x
                acc_vix += p.vix_x
                avg_count += 1

            if progress_cb is not None:
                progress_cb(d, time.perf_counter() - t0)

        elapsed_s = max(time.perf_counter() - t0, 1.0e-9)
        steps_per_sec = float(n_steps) / elapsed_s
        mean_particles = particle_sum / max(1, particle_samples)
        ns_per_pstep = 1.0e9 / max(mean_particles * steps_per_sec, 1.0e-30)

        steps_20us = 20.0e-6 / self.config.dt_s
        projected_20us_hours = (steps_20us / max(steps_per_sec, 1.0e-30)) / 3600.0
        warpx_h = float(CHAROY_2019_REF["warpx_marks2025"]["h100_wall_time_hours"])
        speedup_vs_warpx = warpx_h / max(projected_20us_hours, 1.0e-12)

        if avg_count == 0:
            avg_prof = p
        else:
            inv_c = 1.0 / float(avg_count)
            avg_prof = LandmarkProfiles1D(
                x_m=p.x_m.copy(),
                ni_x=acc_ni * inv_c,
                ne_x=acc_ne * inv_c,
                ex_x=acc_ex * inv_c,
                ey_rms_x=np.sqrt(acc_ey2 * inv_c),
                phi_x=acc_phi * inv_c,
                te_x=acc_te * inv_c,
                vix_x=acc_vix * inv_c,
            )

        # Average scalar currents over the averaging window
        win_hist = [h for h in history if h["step"] >= float(avg_start_step) and h["step"] > float(start_step)]
        if not win_hist:
            win_hist = [history[-1]]

        bulk_mask = (avg_prof.x_m >= 0.06 * self.config.lx_m) & (avg_prof.x_m <= 0.90 * self.config.lx_m)
        bulk_indices = np.flatnonzero(bulk_mask)
        if bulk_indices.size == 0:
            bulk_indices = np.arange(1, self.nx)
        idx_ni = 1 + int(np.argmax(avg_prof.ni_x[1:-1]))
        idx_ex = int(bulk_indices[int(np.argmax(avg_prof.ex_x[bulk_indices]))])
        idx_te = int(bulk_indices[int(np.argmax(avg_prof.te_x[bulk_indices]))])
        exit_mask = (avg_prof.x_m >= 0.92 * self.config.lx_m) & (avg_prof.x_m < self.config.lx_m)
        exit_vix = float(np.mean(avg_prof.vix_x[exit_mask])) if np.any(exit_mask) else float(avg_prof.vix_x[-2])
        accel_mask = (avg_prof.x_m >= 0.5e-2) & (avg_prof.x_m <= 1.5e-2)
        ey_rms_accel = float(np.sqrt(np.mean(avg_prof.ey_rms_x[accel_mask] ** 2))) if np.any(accel_mask) else float(np.sqrt(np.mean(avg_prof.ey_rms_x**2)))

        summary = {
            "peak_ni_m3": float(avg_prof.ni_x[idx_ni]),
            "peak_ni_x_m": float(avg_prof.x_m[idx_ni]),
            "peak_ex_v_per_m": float(avg_prof.ex_x[idx_ex]),
            "peak_ex_x_m": float(avg_prof.x_m[idx_ex]),
            "peak_ex_sheath_v_per_m": float(np.max(avg_prof.ex_x[1:-1])),
            "peak_te_ev": float(avg_prof.te_x[idx_te]),
            "peak_te_x_m": float(avg_prof.x_m[idx_te]),
            "exit_vix_m_per_s": exit_vix,
            "ey_rms_accel_v_per_m": ey_rms_accel,
            "ey_rms_global_v_per_m": float(np.mean([h["ey_rms_global_v_per_m"] for h in win_hist])),
            "j_e_anode_a_per_m2": float(np.mean([h["j_e_anode_a_per_m2"] for h in win_hist])),
            "j_i_anode_a_per_m2": float(np.mean([h["j_i_anode_a_per_m2"] for h in win_hist])),
            "j_e_cath_a_per_m2": float(np.mean([h["j_e_cath_a_per_m2"] for h in win_hist])),
            "j_i_cath_a_per_m2": float(np.mean([h["j_i_cath_a_per_m2"] for h in win_hist])),
            "j_discharge_a_per_m2": float(np.mean([h["j_discharge_a_per_m2"] for h in win_hist])),
            "j_cath_inj_a_per_m2": float(np.mean([h["j_cath_inj_a_per_m2"] for h in win_hist])),
            "j_ionization_a_per_m2": float(np.mean([h["j_ionization_a_per_m2"] for h in win_hist])),
            "final_n_e_alive": float(self._ne_alive_host),
            "final_n_i_alive": float(self._ni_alive_host),
        }

        return LandmarkRunResult(
            config=self.config.to_dict(),
            device=str(self.device),
            total_steps=n_steps,
            duration_s=n_steps * self.config.dt_s,
            elapsed_s=elapsed_s,
            steps_per_sec=steps_per_sec,
            mean_total_particles=mean_particles,
            ns_per_particle_step=ns_per_pstep,
            projected_20us_hours=projected_20us_hours,
            speedup_vs_warpx_h100=speedup_vs_warpx,
            compactions=self._compactions,
            graph_captures=self._graph_captures,
            history=history,
            avg_profiles_1d=avg_prof,
            final_snapshot_2d=snap,
            summary=summary,
        )


def ceil_int(val: float) -> int:
    i = floor(val)
    return i if float(i) >= val else i + 1
