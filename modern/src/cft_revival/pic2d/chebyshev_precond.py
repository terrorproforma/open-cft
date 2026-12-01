"""Matrix-free W(D^{-1} A)-Chebyshev right preconditioner for non-normal Hall/ECsim operators.

Implements W8: a 100% SpMV-only (zero triangular solves, zero factorizations, fully
GPU-parallel) scaled Chebyshev polynomial preconditioner constructed from a matrix-free
enclosing ellipse :math:`E(d, c) \\supseteq W(D^{-1} A)` in the open right half-plane.

Mathematical Formulation
------------------------
For a non-normal real operator :math:`A` with positive diagonal :math:`D = \\mathrm{diag}(A)`,
define the diagonally scaled operator :math:`M = D^{-1} A` and its Cartesian decomposition:

.. math::

    M = H + i K, \\qquad
    H = \\frac{1}{2}(M + M^T), \\qquad
    K = \\frac{M - M^T}{2i} = -i S, \\qquad
    S = \\frac{1}{2}(M - M^T).

Both :math:`H` and :math:`K` are Hermitian, so the numerical range (field of values)
:math:`W(M) = \\{v^* M v : \\|v\\|_2 = 1\\}` lies in the right half-plane whenever
:math:`\\lambda_{\\min}(H) > 0` and is enclosed by an axis-aligned ellipse :math:`E(d, c)`
with center :math:`d > 0`, semi-axes :math:`(a, b)` (:math:`a < d`), and focal distance
:math:`c = \\sqrt{a^2 - b^2}` (real for horizontal ellipses :math:`a \\ge b`, purely
imaginary :math:`c = i\\sqrt{b^2 - a^2}` for vertical ellipses :math:`b > a`).

By Crouzeix's theorem (Family 325, constant :math:`C = 2.0`), GMRES on :math:`M` satisfies

.. math::

    \\frac{\\|r_k\\|_2}{\\|r_0\\|_2}
    \\le C \\cdot \\max_{z \\in E(d, c)} |R_k(z)|,
    \\qquad
    R_k(z) = \\frac{T_k((d - z) / c)}{T_k(d / c)}.

The degree-:math:`m` Manteuffel (1977) / Beckermann (2005) Chebyshev polynomial
preconditioner :math:`P = p_m(D^{-1} A) D^{-1}` satisfies
:math:`I - M p_m(M) = R_{m+1}(M)`, so both right preconditioning
(:math:`A P = D (I - R_{m+1}(M)) D^{-1}`) and left preconditioning
(:math:`P A = I - R_{m+1}(M)`) cluster the spectrum around :math:`1` using purely real
3-term recurrence arithmetic (depends only on :math:`c^2 = a^2 - b^2 \\in \\mathbb{R}`) and
only :math:`m` matrix-vector products plus diagonal scalings.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Real
from typing import Any

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .models import PIC2DValidationError

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


__all__ = [
    "ChebyshevPrecondConfig",
    "ChebyshevRightPreconditioner",
    "NumericalRangeEllipse",
    "apply_chebyshev_csr_warp",
    "build_hall_ecsim_test_operator",
    "chebyshev_init_kernel",
    "chebyshev_poly_step_kernel",
    "crouzeix_gmres_bound",
    "estimate_numerical_range_ellipse",
]


def _require_int(name: str, value: object, *, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if out < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}, got {out}")
    return out


def _require_finite_float(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar, got {type(value).__name__}")
    out = float(value)
    if not isfinite(out):
        raise PIC2DValidationError(f"{name} must be finite, got {value!r}")
    return out


@dataclass(frozen=True, slots=True)
class ChebyshevPrecondConfig:
    """Validated configuration for the matrix-free W(D^{-1}A)-Chebyshev preconditioner."""

    degree: int = 3
    power_iters: int = 12
    safety_margin: float = 0.05
    min_real_part: float = 1e-3

    def __post_init__(self) -> None:
        deg = _require_int("degree", self.degree, minimum=1)
        iters = _require_int("power_iters", self.power_iters, minimum=2)
        margin = _require_finite_float("safety_margin", self.safety_margin)
        if margin < 0.0:
            raise PIC2DValidationError(f"safety_margin must be >= 0.0, got {margin}")
        min_rp = _require_finite_float("min_real_part", self.min_real_part)
        if min_rp <= 0.0:
            raise PIC2DValidationError(f"min_real_part must be > 0.0, got {min_rp}")
        object.__setattr__(self, "degree", deg)
        object.__setattr__(self, "power_iters", iters)
        object.__setattr__(self, "safety_margin", margin)
        object.__setattr__(self, "min_real_part", min_rp)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return {
            "degree": int(self.degree),
            "power_iters": int(self.power_iters),
            "safety_margin": float(self.safety_margin),
            "min_real_part": float(self.min_real_part),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChebyshevPrecondConfig:
        """Deserialize and validate configuration from a dictionary."""
        if not isinstance(data, Mapping):
            raise PIC2DValidationError(f"Expected mapping for config, got {type(data).__name__}")
        allowed = {"degree", "power_iters", "safety_margin", "min_real_part"}
        unknown = set(data.keys()) - allowed
        if unknown:
            raise PIC2DValidationError(f"Unknown config fields: {sorted(unknown)}")
        return cls(
            degree=data.get("degree", 3),
            power_iters=data.get("power_iters", 12),
            safety_margin=data.get("safety_margin", 0.05),
            min_real_part=data.get("min_real_part", 1e-3),
        )


@dataclass(frozen=True, slots=True)
class NumericalRangeEllipse:
    """Right-half-plane ellipse :math:`E(d, c)` enclosing the numerical range :math:`W(D^{-1}A)`.

    Parameters
    ----------
    center_d:
        Real positive center :math:`d > 0` on the real axis.
    focal_c:
        Focal half-distance :math:`c` satisfying :math:`c^2 = a^2 - b^2`
        (real float when :math:`a \\ge b`, purely imaginary complex when :math:`b > a`).
    semi_axis_a:
        Horizontal (real-axis) semi-axis :math:`a \\in [0, d)`.
    semi_axis_b:
        Vertical (imaginary-axis) semi-axis :math:`b \\ge 0`.
    crouzeix_factor:
        Crouzeix numerical-range spectral-set constant (Family 325: ``2.0``).
    """

    center_d: float
    focal_c: float | complex
    semi_axis_a: float
    semi_axis_b: float
    crouzeix_factor: float = 2.0

    def __post_init__(self) -> None:
        d = _require_finite_float("center_d", self.center_d)
        if d <= 0.0:
            raise PIC2DValidationError(f"center_d must be > 0, got {d}")
        a = _require_finite_float("semi_axis_a", self.semi_axis_a)
        if a < 0.0 or a >= d:
            raise PIC2DValidationError(
                f"semi_axis_a must satisfy 0 <= a < center_d ({d}), got {a}"
            )
        b = _require_finite_float("semi_axis_b", self.semi_axis_b)
        if b < 0.0:
            raise PIC2DValidationError(f"semi_axis_b must be >= 0, got {b}")
        cf = _require_finite_float("crouzeix_factor", self.crouzeix_factor)
        if cf < 1.0:
            raise PIC2DValidationError(f"crouzeix_factor must be >= 1.0, got {cf}")

        if isinstance(self.focal_c, (bool, np.bool_)):
            raise PIC2DValidationError("focal_c must be real or complex, not bool")
        c_complex = complex(self.focal_c)
        if not (isfinite(c_complex.real) and isfinite(c_complex.imag)):
            raise PIC2DValidationError(f"focal_c must be finite, got {self.focal_c!r}")
        c2_expected = a * a - b * b
        c2_given = c_complex * c_complex
        tol = 1e-6 * max(1.0, a * a + b * b)
        if abs(c2_given - c2_expected) > tol:
            raise PIC2DValidationError(
                f"focal_c^2 ({c2_given}) inconsistent with a^2 - b^2 ({c2_expected})"
            )

        focal_norm: float | complex
        if abs(c_complex.imag) <= 1e-15 * max(1.0, abs(c_complex.real)):
            focal_norm = float(abs(c_complex.real))
        else:
            focal_norm = complex(0.0, abs(c_complex.imag))

        object.__setattr__(self, "center_d", d)
        object.__setattr__(self, "focal_c", focal_norm)
        object.__setattr__(self, "semi_axis_a", a)
        object.__setattr__(self, "semi_axis_b", b)
        object.__setattr__(self, "crouzeix_factor", cf)

    @property
    def focal_c_squared(self) -> float:
        """Purely real squared focal distance :math:`c^2 = a^2 - b^2`."""
        return self.semi_axis_a * self.semi_axis_a - self.semi_axis_b * self.semi_axis_b

    @property
    def min_real(self) -> float:
        """Leftmost real point :math:`d - a > 0` of the ellipse."""
        return self.center_d - self.semi_axis_a

    @property
    def max_real(self) -> float:
        """Rightmost real point :math:`d + a` of the ellipse."""
        return self.center_d + self.semi_axis_a

    @property
    def asymptotic_rate(self) -> float:
        """Asymptotic Chebyshev contraction factor :math:`\\rho < 1` on :math:`E(d, c)`."""
        c2 = self.focal_c_squared
        root = sqrt(self.center_d * self.center_d - c2)
        return (self.semi_axis_a + self.semi_axis_b) / (self.center_d + root)

    def contains(
        self,
        z: complex | np.ndarray,
        *,
        strict: bool = False,
        tol: float = 1e-12,
    ) -> bool | np.ndarray:
        """Test whether complex point(s) ``z`` lie inside the ellipse :math:`E(d, c)`."""
        arr = np.asarray(z, dtype=np.complex128)
        scalar = arr.ndim == 0
        dx = arr.real - self.center_d
        dy = arr.imag
        a = self.semi_axis_a
        b = self.semi_axis_b

        if a == 0.0 and b == 0.0:
            inside = np.abs(dx) + np.abs(dy) < tol if strict else np.abs(dx) + np.abs(dy) <= tol
        elif b == 0.0:
            real_ok = np.abs(dx) < a if strict else np.abs(dx) <= a + tol
            imag_ok = np.abs(dy) <= tol
            inside = real_ok & imag_ok
        elif a == 0.0:
            real_ok = np.abs(dx) <= tol
            imag_ok = np.abs(dy) < b if strict else np.abs(dy) <= b + tol
            inside = real_ok & imag_ok
        else:
            q = (dx / a) ** 2 + (dy / b) ** 2
            inside = q < 1.0 if strict else q <= 1.0 + tol

        return bool(inside) if scalar else inside

    def to_dict(self) -> dict[str, Any]:
        """Serialize ellipse parameters to a JSON-compatible dictionary."""
        fc = (
            float(self.focal_c)
            if isinstance(self.focal_c, (int, float))
            else {"real": float(self.focal_c.real), "imag": float(self.focal_c.imag)}
        )
        return {
            "center_d": float(self.center_d),
            "focal_c": fc,
            "semi_axis_a": float(self.semi_axis_a),
            "semi_axis_b": float(self.semi_axis_b),
            "crouzeix_factor": float(self.crouzeix_factor),
            "asymptotic_rate": float(self.asymptotic_rate),
        }


def _lanczos_hermitian_extrema(
    h_mv: Callable[[np.ndarray], np.ndarray],
    n: int,
    steps: int,
    *,
    seed: int,
    is_complex: bool = False,
) -> tuple[float, float, float, float]:
    """Reorthogonalized Hermitian Lanczos returning ``(lmin, lmax, res_min, res_max)``.

    The residual bounds ``res_min = beta_m |s_min[-1]|`` and
    ``res_max = beta_m |s_max[-1]|`` follow Parlett's theorem for extreme Ritz pairs.
    """
    rng = np.random.default_rng(seed)
    if is_complex:
        q = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    else:
        q = rng.standard_normal(n)
    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:  # pragma: no cover - vanishing probability
        q = np.ones(n, dtype=np.complex128 if is_complex else np.float64)
        q_norm = sqrt(float(n))
    q = q / q_norm

    m = min(steps, n)
    alphas = np.zeros(m, dtype=np.float64)
    betas = np.zeros(m, dtype=np.float64)
    q_prev = np.zeros(n, dtype=q.dtype)
    beta_prev = 0.0
    Q = np.empty((m, n), dtype=q.dtype)
    actual = 0

    for j in range(m):
        Q[j] = q
        w = h_mv(q) - beta_prev * q_prev
        alpha = float(np.vdot(q, w).real)
        w = w - alpha * q
        if j > 0:
            # Full reorthogonalization keeps Ritz pairs exact for modest m.
            proj = Q[: j + 1].conj() @ w
            w = w - proj @ Q[: j + 1]
        beta = float(np.linalg.norm(w))
        alphas[j] = alpha
        betas[j] = beta
        actual = j + 1
        if beta <= 1e-14:
            break
        q_prev = q
        q = w / beta
        beta_prev = beta

    if actual == 1:
        val = float(alphas[0])
        res = float(betas[0])
        return val, val, res, res

    eigvals, eigvecs = sla.eigh_tridiagonal(alphas[:actual], betas[: actual - 1])
    beta_last = float(betas[actual - 1]) if actual == m else 0.0
    res_min = abs(beta_last * float(eigvecs[-1, 0]))
    res_max = abs(beta_last * float(eigvecs[-1, -1]))
    return float(eigvals[0]), float(eigvals[-1]), res_min, res_max


def _lanczos_skew_spectral_radius(
    s_mv: Callable[[np.ndarray], np.ndarray],
    n: int,
    steps: int,
    *,
    seed: int,
) -> tuple[float, float]:
    """Reorthogonalized real skew-symmetric Lanczos returning ``(sigma_max, res_max)``.

    For :math:`S = -S^T`, :math:`q_j^T S q_j = 0` identically, so the projected
    tridiagonal matrix is skew-symmetric with imaginary eigenvalues
    :math:`\\pm i \\sigma_k` equal to those of the zero-diagonal symmetric tridiagonal
    matrix formed from the subdiagonal norms :math:`\\beta_j`.
    """
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(n)
    q = q / float(np.linalg.norm(q))

    m = min(steps, n)
    betas = np.zeros(m, dtype=np.float64)
    q_prev = np.zeros(n, dtype=np.float64)
    beta_prev = 0.0
    Q = np.empty((m, n), dtype=np.float64)
    actual = 0

    for j in range(m):
        Q[j] = q
        w = s_mv(q) + beta_prev * q_prev
        proj = Q[: j + 1] @ w
        w = w - proj @ Q[: j + 1]
        beta = float(np.linalg.norm(w))
        betas[j] = beta
        actual = j + 1
        if beta <= 1e-14:
            break
        q_prev = q
        q = w / beta
        beta_prev = beta

    if actual == 1:
        return 0.0, float(betas[0])

    zeros = np.zeros(actual, dtype=np.float64)
    eigvals, eigvecs = sla.eigh_tridiagonal(zeros, betas[: actual - 1])
    beta_last = float(betas[actual - 1]) if actual == m else 0.0
    res_max = abs(beta_last * float(eigvecs[-1, -1]))
    return float(eigvals[-1]), res_max


def estimate_numerical_range_ellipse(
    matvec_fn: Callable[[np.ndarray], np.ndarray],
    rmatvec_fn: Callable[[np.ndarray], np.ndarray],
    n: int,
    *,
    inv_diag: np.ndarray | None = None,
    power_iters: int = 12,
    safety_margin: float = 0.05,
    min_real_part: float = 1e-3,
    crouzeix_factor: float = 2.0,
    seed: int = 0,
) -> NumericalRangeEllipse:
    """Matrix-free estimator of a right-half-plane ellipse enclosing :math:`W(D^{-1}A)`.

    Uses reorthogonalized Lanczos iterations on the Hermitian part
    :math:`H = (M + M^T)/2` and skew-Hermitian part :math:`K = (M - M^T)/(2i)` of
    :math:`M = D^{-1} A` (strictly via ``matvec_fn`` and ``rmatvec_fn``; zero matrix
    assembly or factorization), followed by a single oblique-quadrant support check
    so the resulting ellipse strictly encloses the non-normal field of values.
    """
    n_int = _require_int("n", n, minimum=1)
    iters = _require_int("power_iters", power_iters, minimum=2)
    margin = _require_finite_float("safety_margin", safety_margin)
    if margin < 0.0:
        raise PIC2DValidationError(f"safety_margin must be >= 0.0, got {margin}")
    min_rp = _require_finite_float("min_real_part", min_real_part)
    if min_rp <= 0.0:
        raise PIC2DValidationError(f"min_real_part must be > 0.0, got {min_rp}")
    cf = _require_finite_float("crouzeix_factor", crouzeix_factor)
    if cf < 1.0:
        raise PIC2DValidationError(f"crouzeix_factor must be >= 1.0, got {cf}")

    inv_d: np.ndarray | None = None
    if inv_diag is not None:
        inv_d = np.asarray(inv_diag, dtype=np.float64)
        if inv_d.shape != (n_int,):
            raise PIC2DValidationError(
                f"inv_diag must have shape ({n_int},), got {inv_d.shape}"
            )
        if not np.all(np.isfinite(inv_d)):
            raise PIC2DValidationError("inv_diag must contain only finite values")

    if inv_d is None:
        def m_mv(v: np.ndarray) -> np.ndarray:
            return np.asarray(matvec_fn(v), dtype=np.float64)

        def m_rmv(v: np.ndarray) -> np.ndarray:
            return np.asarray(rmatvec_fn(v), dtype=np.float64)
    else:
        def m_mv(v: np.ndarray) -> np.ndarray:
            return inv_d * np.asarray(matvec_fn(v), dtype=np.float64)

        def m_rmv(v: np.ndarray) -> np.ndarray:
            return np.asarray(rmatvec_fn(inv_d * v), dtype=np.float64)

    def h_mv(v: np.ndarray) -> np.ndarray:
        return 0.5 * (m_mv(v) + m_rmv(v))

    def s_mv(v: np.ndarray) -> np.ndarray:
        return 0.5 * (m_mv(v) - m_rmv(v))

    lmin, lmax, rmin, rmax = _lanczos_hermitian_extrema(h_mv, n_int, iters, seed=seed)
    smax, rsmax = _lanczos_skew_spectral_radius(s_mv, n_int, iters, seed=seed + 1)

    raw_half = max(0.5 * (lmax - lmin), 1e-12)
    x_max = lmax + rmax + margin * raw_half
    x_min = max(min_rp, lmin - rmin - margin * raw_half)

    if x_max <= x_min:
        # Degenerate or scalar-identity spectrum (e.g. M = c * I).
        center_scalar = max(min_rp, lmax)
        half_scalar = max(0.0, min(0.5 * center_scalar, margin * 0.1 * center_scalar))
        x_min = center_scalar - half_scalar
        x_max = center_scalar + half_scalar

    d = 0.5 * (x_min + x_max)
    a = 0.5 * (x_max - x_min)
    b_raw = smax + rsmax
    b = 0.0 if b_raw <= 1e-13 * max(1.0, d) else b_raw * (1.0 + margin)

    # Oblique-quadrant support check: for real M = H + i K, checking
    # G = ((H - d I)/a + K/b) / sqrt(2) simultaneously bounds all four diagonal
    # quadrants (+/- pi/4, +/- 3pi/4) because conj(G) has identical spectrum to G.
    if b > 0.0 and a > 0.0 and n_int >= 2:
        inv_sqrt2 = 1.0 / sqrt(2.0)
        inv_a = 1.0 / a
        inv_b = 1.0 / b

        def oblique_mv(v: np.ndarray) -> np.ndarray:
            u = v.real
            w = v.imag
            hu = (h_mv(u) - d * u) * inv_a
            hw = (h_mv(w) - d * w) * inv_a
            # K (u + i w) = -i S (u + i w) = S w - i S u
            ku = s_mv(w) * inv_b
            kw = -s_mv(u) * inv_b
            return (inv_sqrt2 * (hu + ku)) + 1j * (inv_sqrt2 * (hw + kw))

        ob_steps = max(4, min(iters, 8))
        g_min, g_max, g_rmin, g_rmax = _lanczos_hermitian_extrema(
            oblique_mv, n_int, ob_steps, seed=seed + 2, is_complex=True
        )
        ob_max = max(g_max + g_rmax, -g_min + g_rmin)
        if ob_max * (1.0 + 0.5 * margin) > 1.0:
            target = ob_max * (1.0 + margin)
            scale = sqrt(max(1.0, 2.0 * target * target - 1.0))
            b = b * scale

    c2 = a * a - b * b
    focal_c: float | complex = sqrt(c2) if c2 >= 0.0 else complex(0.0, sqrt(-c2))
    return NumericalRangeEllipse(
        center_d=d,
        focal_c=focal_c,
        semi_axis_a=a,
        semi_axis_b=b,
        crouzeix_factor=cf,
    )


def crouzeix_gmres_bound(ellipse: NumericalRangeEllipse, k: int) -> float:
    """Exact Crouzeix (Family 325) worst-case GMRES residual bound after ``k`` steps on :math:`E(d, c)`.

    Evaluates

    .. math::

        C \\cdot \\max_{z \\in E(d, c)} \\left| \\frac{T_k((d - z)/c)}{T_k(d/c)} \\right|
        = C \\cdot \\frac{\\rho^k + r_1^k}{1 + r_2^k}

    where :math:`\\rho = (a + b) / (d + \\sqrt{d^2 - c^2}) < 1`,
    :math:`r_1 = |a - b| / (d + \\sqrt{d^2 - c^2})`, and
    :math:`r_2 = (d - \\sqrt{d^2 - c^2}) / (d + \\sqrt{d^2 - c^2}) \\in (-1, 1)`.
    Valid identically for horizontal (:math:`a > b`), circular (:math:`a = b`), and
    vertical (:math:`b > a`) right-half-plane ellipses without overflow for large ``k``.
    """
    k_int = _require_int("k", k, minimum=0)
    if k_int == 0:
        return 1.0

    d = ellipse.center_d
    a = ellipse.semi_axis_a
    b = ellipse.semi_axis_b
    c2 = ellipse.focal_c_squared
    root = sqrt(d * d - c2)
    denom = d + root
    rho = (a + b) / denom
    r1 = abs(a - b) / denom
    r2 = (d - root) / denom
    cheb_max = (rho**k_int + r1**k_int) / (1.0 + r2**k_int)
    return float(ellipse.crouzeix_factor * cheb_max)


class ChebyshevRightPreconditioner:
    """Matrix-free degree-``m`` Manteuffel/Beckermann scaled Chebyshev preconditioner.

    Applies :math:`P v = p_m(D^{-1} A) D^{-1} v` via the 3-term Manteuffel recurrence
    using strictly matrix-vector products and diagonal scalings (zero triangular solves,
    zero global reductions, 100% GPU-parallel). Because :math:`M p_m(M) = p_m(M) M =
    I - R_{m+1}(M)`, :math:`P` works both as a true right preconditioner
    (:math:`(A P) y = b,\\; x = P y`) and as a drop-in SciPy ``M=precond.as_linear_operator()``
    preconditioner for ``gmres``, ``lgmres``, and ``bicgstab``.
    """

    def __init__(
        self,
        operator: sp.spmatrix | spla.LinearOperator | Callable[[np.ndarray], np.ndarray],
        *,
        inv_diag: np.ndarray | None = None,
        rmatvec_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        n: int | None = None,
        config: ChebyshevPrecondConfig | None = None,
        degree: int | None = None,
        ellipse: NumericalRangeEllipse | None = None,
        seed: int = 0,
    ) -> None:
        if config is None:
            cfg = ChebyshevPrecondConfig(degree=3 if degree is None else degree)
        elif degree is not None:
            cfg = ChebyshevPrecondConfig(
                degree=degree,
                power_iters=config.power_iters,
                safety_margin=config.safety_margin,
                min_real_part=config.min_real_part,
            )
        else:
            cfg = config

        self._config = cfg
        self._csr_operator: sp.csr_matrix | None = None

        if sp.issparse(operator):
            csr = operator.tocsr()
            if csr.ndim != 2 or csr.shape[0] != csr.shape[1]:
                raise PIC2DValidationError(
                    f"Sparse operator must be square, got shape {csr.shape}"
                )
            n_resolved = int(csr.shape[0])
            self._csr_operator = csr
            matvec_resolved: Callable[[np.ndarray], np.ndarray] = csr.dot
            if rmatvec_fn is None:
                csr_t = csr.T.tocsr()
                rmatvec_resolved: Callable[[np.ndarray], np.ndarray] | None = csr_t.dot
            else:
                rmatvec_resolved = rmatvec_fn
            if inv_diag is None:
                diag = np.asarray(csr.diagonal(), dtype=np.float64)
                if np.any(diag == 0.0) or not np.all(np.isfinite(diag)):
                    raise PIC2DValidationError(
                        "Operator diagonal must be finite and strictly nonzero for Jacobi scaling"
                    )
                inv_d_resolved: np.ndarray | None = 1.0 / diag
            else:
                inv_d_resolved = np.asarray(inv_diag, dtype=np.float64)
        elif isinstance(operator, spla.LinearOperator):
            if operator.shape[0] != operator.shape[1]:
                raise PIC2DValidationError(
                    f"LinearOperator must be square, got shape {operator.shape}"
                )
            n_resolved = int(operator.shape[0])
            matvec_resolved = operator.matvec
            rmatvec_resolved = rmatvec_fn if rmatvec_fn is not None else operator.rmatvec
            inv_d_resolved = (
                None if inv_diag is None else np.asarray(inv_diag, dtype=np.float64)
            )
        elif callable(operator):
            if n is None:
                raise PIC2DValidationError(
                    "Dimension `n` must be provided when `operator` is a callable"
                )
            n_resolved = _require_int("n", n, minimum=1)
            matvec_resolved = operator
            rmatvec_resolved = rmatvec_fn
            inv_d_resolved = (
                None if inv_diag is None else np.asarray(inv_diag, dtype=np.float64)
            )
        else:
            raise PIC2DValidationError(
                f"Unsupported operator type {type(operator).__name__}; expected sparse matrix, "
                "LinearOperator, or callable"
            )

        if inv_d_resolved is not None:
            if inv_d_resolved.shape != (n_resolved,):
                raise PIC2DValidationError(
                    f"inv_diag must have shape ({n_resolved},), got {inv_d_resolved.shape}"
                )
            if not np.all(np.isfinite(inv_d_resolved)):
                raise PIC2DValidationError("inv_diag must be finite")

        self._n = n_resolved
        self._matvec_fn = matvec_resolved
        self._rmatvec_fn = rmatvec_resolved
        self._inv_diag = inv_d_resolved

        if ellipse is None:
            if rmatvec_resolved is None:
                raise PIC2DValidationError(
                    "`rmatvec_fn` is required to estimate the numerical range ellipse when "
                    "`ellipse` is not supplied"
                )
            self._ellipse = estimate_numerical_range_ellipse(
                matvec_resolved,
                rmatvec_resolved,
                n_resolved,
                inv_diag=inv_d_resolved,
                power_iters=cfg.power_iters,
                safety_margin=cfg.safety_margin,
                min_real_part=cfg.min_real_part,
                seed=seed,
            )
        else:
            self._ellipse = ellipse

        # Precompute purely real Manteuffel 3-term recurrence scalars:
        #   gamma_1 = 1 / d
        #   gamma_{k+1} = 1 / (2 d - c^2 gamma_k)
        #   alpha_k = 2 gamma_{k+1},  beta_k = c^2 gamma_k gamma_{k+1}
        d = self._ellipse.center_d
        c2 = self._ellipse.focal_c_squared
        gamma = 1.0 / d
        alphas: list[float] = []
        betas: list[float] = []
        for _ in range(cfg.degree):
            gamma_next = 1.0 / (2.0 * d - c2 * gamma)
            alphas.append(2.0 * gamma_next)
            betas.append(c2 * gamma * gamma_next)
            gamma = gamma_next

        self._inv_center_d = 1.0 / d
        self._alphas = tuple(alphas)
        self._betas = tuple(betas)

        # Reusable float64 work buffers for zero-allocation hot-path evaluation.
        self._buf_b0 = np.empty(n_resolved, dtype=np.float64)
        self._buf_delta = np.empty(n_resolved, dtype=np.float64)
        self._buf_r = np.empty(n_resolved, dtype=np.float64)

    @property
    def n(self) -> int:
        """Operator dimension."""
        return self._n

    @property
    def degree(self) -> int:
        """Chebyshev polynomial degree ``m`` (number of SpMVs per application)."""
        return self._config.degree

    @property
    def config(self) -> ChebyshevPrecondConfig:
        """Preconditioner configuration."""
        return self._config

    @property
    def ellipse(self) -> NumericalRangeEllipse:
        """Enclosing numerical-range ellipse :math:`E(d, c)`."""
        return self._ellipse

    @property
    def inv_diag(self) -> np.ndarray | None:
        """Inverse diagonal vector :math:`D^{-1}`, or ``None`` if unscaled."""
        return self._inv_diag

    @property
    def recurrence_coefficients(self) -> tuple[float, tuple[float, ...], tuple[float, ...]]:
        """Return ``(inv_center_d, alphas, betas)`` for the Manteuffel 3-term recurrence."""
        return self._inv_center_d, self._alphas, self._betas

    def apply(self, v: np.ndarray) -> np.ndarray:
        """Apply :math:`P v = p_m(D^{-1} A) D^{-1} v` via the 3-term Chebyshev recurrence."""
        v_arr = np.asarray(v)
        if v_arr.ndim != 1 or v_arr.shape[0] != self._n:
            raise PIC2DValidationError(
                f"Expected 1D vector of length {self._n}, got shape {v_arr.shape}"
            )

        matvec = self._matvec_fn
        inv_d = self._inv_diag
        inv_dc = self._inv_center_d

        if np.iscomplexobj(v_arr):
            v_c = v_arr.astype(np.complex128, copy=False)
            b0 = v_c * inv_d if inv_d is not None else v_c
            delta = inv_dc * b0
            x = delta.copy()
            for alpha, beta in zip(self._alphas, self._betas):
                ax = matvec(x)
                r = b0 - (inv_d * ax if inv_d is not None else ax)
                delta = alpha * r + beta * delta
                x = x + delta
            return x

        v_f = np.asarray(v_arr, dtype=np.float64)
        buf_b0 = self._buf_b0
        buf_delta = self._buf_delta
        buf_r = self._buf_r

        if inv_d is not None:
            np.multiply(inv_d, v_f, out=buf_b0)
        else:
            np.copyto(buf_b0, v_f)

        np.multiply(buf_b0, inv_dc, out=buf_delta)
        x = buf_delta.copy()

        for alpha, beta in zip(self._alphas, self._betas):
            ax = matvec(x)
            if inv_d is not None:
                np.multiply(inv_d, ax, out=buf_r)
                np.subtract(buf_b0, buf_r, out=buf_r)
            else:
                np.subtract(buf_b0, ax, out=buf_r)
            np.multiply(buf_delta, beta, out=buf_delta)
            np.multiply(buf_r, alpha, out=buf_r)
            np.add(buf_delta, buf_r, out=buf_delta)
            x += buf_delta

        return x

    __call__ = apply

    def as_linear_operator(self) -> spla.LinearOperator:
        """Expose :math:`P` as a :class:`scipy.sparse.linalg.LinearOperator`."""
        return spla.LinearOperator(
            shape=(self._n, self._n),
            matvec=self.apply,
            dtype=np.float64,
        )

    def right_preconditioned_operator(self) -> spla.LinearOperator:
        """Expose :math:`A P` as a :class:`scipy.sparse.linalg.LinearOperator` for right GMRES."""
        matvec = self._matvec_fn
        apply_p = self.apply
        return spla.LinearOperator(
            shape=(self._n, self._n),
            matvec=lambda v: matvec(apply_p(v)),
            dtype=np.float64,
        )

    def solve_gmres(
        self,
        b: np.ndarray,
        *,
        restart: int = 20,
        rtol: float = 1e-12,
        atol: float = 0.0,
        maxiter: int | None = None,
        right_preconditioned: bool = True,
        callback: Callable[[Any], None] | None = None,
        callback_type: str = "pr_norm",
    ) -> tuple[np.ndarray, int]:
        """Solve :math:`A x = b` with Chebyshev-preconditioned restarted GMRES."""
        rhs = np.asarray(b, dtype=np.float64)
        if right_preconditioned:
            ap_op = self.right_preconditioned_operator()
            y, info = spla.gmres(
                ap_op,
                rhs,
                restart=restart,
                rtol=rtol,
                atol=atol,
                maxiter=maxiter,
                callback=callback,
                callback_type=callback_type,
            )
            return self.apply(y), int(info)

        a_op = (
            self._csr_operator
            if self._csr_operator is not None
            else spla.LinearOperator((self._n, self._n), matvec=self._matvec_fn, dtype=np.float64)
        )
        x, info = spla.gmres(
            a_op,
            rhs,
            M=self.as_linear_operator(),
            restart=restart,
            rtol=rtol,
            atol=atol,
            maxiter=maxiter,
            callback=callback,
            callback_type=callback_type,
        )
        return np.asarray(x, dtype=np.float64), int(info)


def build_hall_ecsim_test_operator(nr: int, nz: int, beta_max: float) -> sp.csr_matrix:
    """Build an anisotropic magnetized Hall conductivity operator :math:`-\\nabla\\cdot(\\sigma(B)\\nabla\\phi)`.

    Discretizes the 2D cross-field magnetized conductivity tensor

    .. math::

        \\sigma(B(r, z)) = \\frac{1}{1 + \\beta(r, z)^2}
        \\begin{pmatrix}
            1 & \\beta(r, z) \\\\
            -\\beta(r, z) & 1
        \\end{pmatrix}

    on an ``nr x nz`` interior grid in :math:`(0, 1)^2` with homogeneous Dirichlet boundary
    conditions and a smooth spatially varying Hall-thruster magnetic barrier profile
    :math:`\\beta(r, z) \\in [0.2\\,\\beta_{\\max},\\,\\beta_{\\max}]`.

    The resulting 9-point flux-conservative CSR matrix splits cleanly into a strictly SPD
    Pedersen diffusion part :math:`A_{\\mathrm{sym}}` and an exact skew-symmetric Hall
    cross-derivative part :math:`A_{\\mathrm{skew}} = -A_{\\mathrm{skew}}^T`.
    """
    nr_i = _require_int("nr", nr, minimum=2)
    nz_i = _require_int("nz", nz, minimum=2)
    bmax = _require_finite_float("beta_max", beta_max)
    if bmax < 0.0:
        raise PIC2DValidationError(f"beta_max must be >= 0.0, got {bmax}")

    dr = 1.0 / (nr_i + 1)
    dz = 1.0 / (nz_i + 1)
    r = (np.arange(nr_i, dtype=np.float64) + 1.0) * dr
    z = (np.arange(nz_i, dtype=np.float64) + 1.0) * dz
    R, Z = np.meshgrid(r, z, indexing="ij")

    beta = bmax * (0.2 + 0.8 * np.sin(np.pi * Z) * (0.5 + 0.5 * np.cos(np.pi * R)))
    inv_denom = 1.0 / (1.0 + beta * beta)
    s_diag = inv_denom
    s_hall = beta * inv_denom

    n = nr_i * nz_i
    idx = np.arange(n, dtype=np.int32).reshape(nr_i, nz_i)

    # Face-averaged Pedersen conductances for the SPD 5-point stencil.
    s_e = np.empty_like(s_diag)
    s_e[:-1, :] = 0.5 * (s_diag[:-1, :] + s_diag[1:, :])
    s_e[-1, :] = s_diag[-1, :]

    s_w = np.empty_like(s_diag)
    s_w[1:, :] = 0.5 * (s_diag[1:, :] + s_diag[:-1, :])
    s_w[0, :] = s_diag[0, :]

    s_n = np.empty_like(s_diag)
    s_n[:, :-1] = 0.5 * (s_diag[:, :-1] + s_diag[:, 1:])
    s_n[:, -1] = s_diag[:, -1]

    s_s = np.empty_like(s_diag)
    s_s[:, 1:] = 0.5 * (s_diag[:, 1:] + s_diag[:, :-1])
    s_s[:, 0] = s_diag[:, 0]

    inv_dr2 = 1.0 / (dr * dr)
    inv_dz2 = 1.0 / (dz * dz)
    c_e = s_e * inv_dr2
    c_w = s_w * inv_dr2
    c_n = s_n * inv_dz2
    c_s = s_s * inv_dz2

    rows: list[np.ndarray] = [
        idx.ravel(),
        idx[:-1, :].ravel(),
        idx[1:, :].ravel(),
        idx[:, :-1].ravel(),
        idx[:, 1:].ravel(),
    ]
    cols: list[np.ndarray] = [
        idx.ravel(),
        idx[1:, :].ravel(),
        idx[:-1, :].ravel(),
        idx[:, 1:].ravel(),
        idx[:, :-1].ravel(),
    ]
    vals: list[np.ndarray] = [
        (c_e + c_w + c_n + c_s).ravel(),
        (-c_e[:-1, :]).ravel(),
        (-c_w[1:, :]).ravel(),
        (-c_n[:, :-1]).ravel(),
        (-c_s[:, 1:]).ravel(),
    ]

    if bmax > 0.0:
        # Exact flux-conservative skew-symmetric cross-derivative:
        # -d_r(s_hall d_z phi) + d_z(s_hall d_r phi)
        inv_4drdz = 1.0 / (4.0 * dr * dz)
        w_ne = (-s_hall[1:, :-1] + s_hall[:-1, 1:]) * inv_4drdz
        w_se = (s_hall[1:, 1:] - s_hall[:-1, :-1]) * inv_4drdz

        rows.extend(
            [
                idx[:-1, :-1].ravel(),
                idx[1:, 1:].ravel(),
                idx[:-1, 1:].ravel(),
                idx[1:, :-1].ravel(),
            ]
        )
        cols.extend(
            [
                idx[1:, 1:].ravel(),
                idx[:-1, :-1].ravel(),
                idx[1:, :-1].ravel(),
                idx[:-1, 1:].ravel(),
            ]
        )
        vals.extend(
            [
                w_ne.ravel(),
                (-w_ne).ravel(),
                w_se.ravel(),
                (-w_se).ravel(),
            ]
        )

    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
        dtype=np.float64,
    )


if wp is not None:

    @wp.kernel
    def chebyshev_init_kernel(
        v: wp.array(dtype=wp.float64),
        inv_diag: wp.array(dtype=wp.float64),
        inv_center_d: wp.float64,
        b0: wp.array(dtype=wp.float64),
        x_out: wp.array(dtype=wp.float64),
        delta_out: wp.array(dtype=wp.float64),
    ) -> None:
        """Initialize ``b0 = D^{-1} v`` and ``x_1 = delta_0 = (1/d) b0`` in parallel."""
        i = wp.tid()
        b0_i = inv_diag[i] * v[i]
        d0_i = inv_center_d * b0_i
        b0[i] = b0_i
        x_out[i] = d0_i
        delta_out[i] = d0_i

    @wp.kernel
    def chebyshev_poly_step_kernel(
        row_ptr: wp.array(dtype=wp.int32),
        col_idx: wp.array(dtype=wp.int32),
        values: wp.array(dtype=wp.float64),
        inv_diag: wp.array(dtype=wp.float64),
        b0: wp.array(dtype=wp.float64),
        x_in: wp.array(dtype=wp.float64),
        delta_in: wp.array(dtype=wp.float64),
        alpha: wp.float64,
        beta: wp.float64,
        x_out: wp.array(dtype=wp.float64),
        delta_out: wp.array(dtype=wp.float64),
    ) -> None:
        """Fused GPU-parallel CSR SpMV + diagonal scaling + 3-term Chebyshev recurrence step.

        One thread per row computes:
        ``r_i = b0_i - inv_diag_i * (A x_in)_i``,
        ``delta_out_i = alpha * r_i + beta * delta_in_i``,
        ``x_out_i = x_in_i + delta_out_i``.
        Ping-ponging ``(x_in, x_out)`` and ``(delta_in, delta_out)`` avoids all write
        hazards and captures cleanly inside ``wp.ScopedCapture`` CUDA graphs.
        """
        i = wp.tid()
        start = row_ptr[i]
        end = row_ptr[i + 1]
        ax = wp.float64(0.0)
        for p in range(start, end):
            ax = ax + values[p] * x_in[col_idx[p]]
        r_i = b0[i] - inv_diag[i] * ax
        d_new = alpha * r_i + beta * delta_in[i]
        delta_out[i] = d_new
        x_out[i] = x_in[i] + d_new

else:  # pragma: no cover - exercised only when NVIDIA Warp is absent
    chebyshev_init_kernel = None  # type: ignore[assignment]
    chebyshev_poly_step_kernel = None  # type: ignore[assignment]


def apply_chebyshev_csr_warp(
    operator: sp.csr_matrix,
    v: np.ndarray,
    *,
    ellipse: NumericalRangeEllipse,
    degree: int = 3,
    inv_diag: np.ndarray | None = None,
    device: str = "cpu",
) -> np.ndarray:
    """Apply the degree-``m`` Chebyshev preconditioner via the Warp CSR kernels.

    Intended as a self-contained GPU/CPU Warp execution helper for ``chebyshev_poly_step_kernel``.
    """
    if wp is None:  # pragma: no cover - optional dependency
        raise RuntimeError("NVIDIA Warp is not installed")
    deg = _require_int("degree", degree, minimum=1)
    csr = operator.tocsr()
    n = int(csr.shape[0])
    v_f = np.asarray(v, dtype=np.float64)
    if v_f.shape != (n,):
        raise PIC2DValidationError(f"Expected 1D vector of length {n}, got shape {v_f.shape}")

    if inv_diag is None:
        diag = np.asarray(csr.diagonal(), dtype=np.float64)
        if np.any(diag == 0.0) or not np.all(np.isfinite(diag)):
            raise PIC2DValidationError("Operator diagonal must be finite and strictly nonzero")
        inv_d = 1.0 / diag
    else:
        inv_d = np.asarray(inv_diag, dtype=np.float64)

    d = ellipse.center_d
    c2 = ellipse.focal_c_squared
    gamma = 1.0 / d
    alphas: list[float] = []
    betas: list[float] = []
    for _ in range(deg):
        gamma_next = 1.0 / (2.0 * d - c2 * gamma)
        alphas.append(2.0 * gamma_next)
        betas.append(c2 * gamma * gamma_next)
        gamma = gamma_next

    wp.init()
    dev = wp.get_device(device)
    d_row_ptr = wp.array(csr.indptr.astype(np.int32, copy=False), dtype=wp.int32, device=dev)
    d_col_idx = wp.array(csr.indices.astype(np.int32, copy=False), dtype=wp.int32, device=dev)
    d_values = wp.array(csr.data.astype(np.float64, copy=False), dtype=wp.float64, device=dev)
    d_inv_diag = wp.array(inv_d, dtype=wp.float64, device=dev)
    d_v = wp.array(v_f, dtype=wp.float64, device=dev)
    d_b0 = wp.zeros(n, dtype=wp.float64, device=dev)
    d_x_a = wp.zeros(n, dtype=wp.float64, device=dev)
    d_x_b = wp.zeros(n, dtype=wp.float64, device=dev)
    d_delta_a = wp.zeros(n, dtype=wp.float64, device=dev)
    d_delta_b = wp.zeros(n, dtype=wp.float64, device=dev)

    wp.launch(
        chebyshev_init_kernel,
        dim=n,
        inputs=[d_v, d_inv_diag, float(1.0 / d), d_b0, d_x_a, d_delta_a],
        device=dev,
    )
    x_in, x_out = d_x_a, d_x_b
    delta_in, delta_out = d_delta_a, d_delta_b
    for alpha, beta in zip(alphas, betas):
        wp.launch(
            chebyshev_poly_step_kernel,
            dim=n,
            inputs=[
                d_row_ptr,
                d_col_idx,
                d_values,
                d_inv_diag,
                d_b0,
                x_in,
                delta_in,
                float(alpha),
                float(beta),
                x_out,
                delta_out,
            ],
            device=dev,
        )
        x_in, x_out = x_out, x_in
        delta_in, delta_out = delta_out, delta_in

    wp.synchronize_device(dev)
    return np.asarray(x_in.numpy(), dtype=np.float64)
