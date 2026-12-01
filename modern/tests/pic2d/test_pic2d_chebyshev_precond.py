"""Tests for W8: Matrix-Free W(D^{-1} A)-Chebyshev Right Preconditioner."""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from cft_revival.pic2d.chebyshev_precond import (
    ChebyshevPrecondConfig,
    ChebyshevRightPreconditioner,
    NumericalRangeEllipse,
    apply_chebyshev_csr_warp,
    build_hall_ecsim_test_operator,
    chebyshev_poly_step_kernel,
    crouzeix_gmres_bound,
    estimate_numerical_range_ellipse,
    wp,
)
from cft_revival.pic2d.models import PIC2DValidationError


def _exact_fov_boundary(mat: np.ndarray, n_angles: int = 72) -> np.ndarray:
    """Compute exact boundary points of the field of values W(mat) via Hermitian rotations."""
    h_part = 0.5 * (mat + mat.T)
    k_part = (mat - mat.T) / (2.0j)
    pts = np.empty(n_angles, dtype=np.complex128)
    for idx, theta in enumerate(np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)):
        h_theta = math.cos(theta) * h_part + math.sin(theta) * k_part
        _, eigvecs = sla.eigh(h_theta)
        v_max = eigvecs[:, -1]
        pts[idx] = np.vdot(v_max, mat @ v_max)
    return pts


def _chebyshev_eval_direct(z: np.ndarray, d: float, c: complex, k: int) -> np.ndarray:
    """Evaluate R_k(z) = T_k((d - z)/c) / T_k(d/c) directly via 3-term recurrence."""
    if k == 0:
        return np.ones_like(z, dtype=np.complex128)
    c2 = c * c
    t_prev = np.ones_like(z, dtype=np.complex128)
    t_curr = (d - z).astype(np.complex128)
    s_prev = complex(1.0)
    s_curr = complex(d)
    for _ in range(1, k):
        t_next = 2.0 * (d - z) * t_curr - c2 * t_prev
        s_next = 2.0 * d * s_curr - c2 * s_prev
        t_prev, t_curr = t_curr, t_next
        s_prev, s_curr = s_curr, s_next
    return t_curr / s_curr


class TestChebyshevPrecondConfig:
    """Validation and JSON serialization round-trip tests."""

    def test_defaults_and_json_roundtrip(self) -> None:
        cfg = ChebyshevPrecondConfig()
        assert cfg.degree == 3
        assert cfg.power_iters == 12
        assert cfg.safety_margin == pytest.approx(0.05)
        assert cfg.min_real_part == pytest.approx(1e-3)

        custom = ChebyshevPrecondConfig(
            degree=5,
            power_iters=16,
            safety_margin=0.08,
            min_real_part=5e-4,
        )
        payload = json.dumps(custom.to_dict())
        restored = ChebyshevPrecondConfig.from_dict(json.loads(payload))
        assert restored == custom

        with pytest.raises(AttributeError):
            custom.degree = 7  # type: ignore[misc]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"degree": 0},
            {"degree": -2},
            {"degree": True},
            {"degree": 2.5},
            {"power_iters": 1},
            {"power_iters": False},
            {"safety_margin": -0.01},
            {"safety_margin": float("nan")},
            {"safety_margin": float("inf")},
            {"min_real_part": 0.0},
            {"min_real_part": -1e-4},
            {"min_real_part": float("nan")},
        ],
    )
    def test_invalid_config_rejected(self, kwargs: dict[str, object]) -> None:
        with pytest.raises((PIC2DValidationError, ValueError)):
            ChebyshevPrecondConfig(**kwargs)  # type: ignore[arg-type]

    def test_from_dict_rejects_unknown_keys(self) -> None:
        with pytest.raises((PIC2DValidationError, ValueError)):
            ChebyshevPrecondConfig.from_dict({"degree": 3, "unexpected": 1})


class TestNumericalRangeEllipseAndCrouzeix:
    """Numerical-range enclosure, Crouzeix bound accuracy, and geometry edge cases."""

    @pytest.mark.parametrize("beta_max", [0.0, 3.0, 10.0, 20.0])
    def test_ellipse_strictly_contains_eigenvalues_and_fov_boundary(
        self, beta_max: float
    ) -> None:
        A = build_hall_ecsim_test_operator(16, 8, beta_max)
        n = A.shape[0]
        inv_diag = 1.0 / A.diagonal()
        A_T = A.T.tocsr()

        ellipse = estimate_numerical_range_ellipse(
            A.dot,
            A_T.dot,
            n,
            inv_diag=inv_diag,
            power_iters=12,
            safety_margin=0.05,
            min_real_part=1e-3,
            seed=0,
        )

        assert ellipse.center_d > 0.0
        assert ellipse.min_real > 0.0
        assert 0.0 <= ellipse.asymptotic_rate < 1.0
        assert ellipse.crouzeix_factor == pytest.approx(2.0)

        M_dense = (sp.diags(inv_diag) @ A).toarray()
        eigs = sla.eigvals(M_dense)
        fov_pts = _exact_fov_boundary(M_dense, n_angles=72)

        assert np.all(ellipse.contains(eigs, strict=True)), (
            f"Eigenvalues escaped ellipse for beta_max={beta_max}: {ellipse}"
        )
        assert np.all(ellipse.contains(fov_pts, strict=True)), (
            f"Field-of-values boundary escaped ellipse for beta_max={beta_max}: {ellipse}"
        )

        if beta_max == 0.0:
            assert ellipse.semi_axis_b == 0.0
            assert np.allclose(A.toarray(), A.toarray().T, atol=1e-14)
        else:
            assert ellipse.semi_axis_b > 0.0
            # Confirm operator is genuinely non-normal.
            A_d = A.toarray()
            comm_norm = np.linalg.norm(A_d @ A_d.T - A_d.T @ A_d)
            assert comm_norm > 0.0

    def test_vertical_ellipse_purely_imaginary_focal_distance(self) -> None:
        """Strongly skew-dominated operator yields b > a with purely imaginary focal_c."""
        n = 32
        rng = np.random.default_rng(17)
        B = rng.standard_normal((n, n))
        S = 0.5 * (B - B.T)
        S /= np.linalg.norm(S, 2)
        # M = I + 3.0 * S has H = I (a ~ 0) and ||S|| = 3.0 (b > a).
        M = np.eye(n) + 3.0 * S
        ellipse = estimate_numerical_range_ellipse(
            lambda v: M @ v,
            lambda v: M.T @ v,
            n,
            power_iters=14,
            safety_margin=0.05,
            seed=0,
        )

        assert ellipse.semi_axis_b > ellipse.semi_axis_a
        assert isinstance(ellipse.focal_c, complex)
        assert ellipse.focal_c.real == 0.0
        assert ellipse.focal_c.imag > 0.0
        assert ellipse.focal_c_squared < 0.0
        assert ellipse.asymptotic_rate < 1.0

        fov_pts = _exact_fov_boundary(M, n_angles=72)
        assert np.all(ellipse.contains(fov_pts, strict=True))

        # Verify Chebyshev preconditioner solves the strongly skew system accurately.
        rhs = rng.standard_normal(n)
        x_exact = np.linalg.solve(M, rhs)
        precond = ChebyshevRightPreconditioner(
            lambda v: M @ v,
            rmatvec_fn=lambda v: M.T @ v,
            n=n,
            ellipse=ellipse,
            degree=3,
        )
        x_sol, info = precond.solve_gmres(rhs, restart=20, rtol=1e-13)
        assert info == 0
        assert np.linalg.norm(x_sol - x_exact) / np.linalg.norm(x_exact) < 1e-11

    @pytest.mark.parametrize(
        "d, a, b",
        [
            (1.0, 0.8, 0.2),   # Horizontal ellipse (a > b)
            (1.0, 0.5, 0.5),   # Circular (a == b, c == 0)
            (1.0, 0.3, 1.4),   # Vertical ellipse (b > a, imaginary c)
        ],
    )
    def test_crouzeix_bound_matches_direct_ellipse_max_norm(
        self, d: float, a: float, b: float
    ) -> None:
        c2 = a * a - b * b
        focal_c: float | complex = math.sqrt(c2) if c2 >= 0.0 else complex(0.0, math.sqrt(-c2))
        ellipse = NumericalRangeEllipse(
            center_d=d,
            focal_c=focal_c,
            semi_axis_a=a,
            semi_axis_b=b,
            crouzeix_factor=2.0,
        )
        theta = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
        z_boundary = d + a * np.cos(theta) + 1j * b * np.sin(theta)

        assert crouzeix_gmres_bound(ellipse, 0) == pytest.approx(1.0)
        for k in (1, 2, 3, 5, 10, 20):
            direct_max = float(np.max(np.abs(_chebyshev_eval_direct(z_boundary, d, complex(focal_c), k))))
            expected = 2.0 * direct_max
            got = crouzeix_gmres_bound(ellipse, k)
            assert got == pytest.approx(expected, rel=1e-5, abs=1e-12)

    @pytest.mark.parametrize("beta_max", [0.0, 3.0, 10.0, 20.0])
    def test_crouzeix_bound_holds_empirically_for_gmres_and_chebyshev(
        self, beta_max: float
    ) -> None:
        A = build_hall_ecsim_test_operator(16, 8, beta_max)
        n = A.shape[0]
        inv_diag = 1.0 / A.diagonal()
        M = sp.diags(inv_diag) @ A
        ellipse = estimate_numerical_range_ellipse(
            A.dot,
            A.T.tocsr().dot,
            n,
            inv_diag=inv_diag,
            power_iters=12,
            safety_margin=0.05,
            min_real_part=1e-3,
            seed=0,
        )

        rng = np.random.default_rng(101 + int(beta_max))
        r0 = rng.standard_normal(n)
        r0 /= np.linalg.norm(r0)

        # Unrestarted GMRES on M = D^{-1} A (first 30 Arnoldi steps).
        gmres_res: list[float] = []
        spla.gmres(
            M,
            r0,
            restart=30,
            maxiter=1,
            rtol=1e-15,
            atol=0.0,
            callback=lambda pr: gmres_res.append(float(pr)),
            callback_type="pr_norm",
        )
        assert len(gmres_res) > 0
        for step_idx, rel_res in enumerate(gmres_res, start=1):
            bound = crouzeix_gmres_bound(ellipse, step_idx)
            assert rel_res <= bound + 1e-12, (
                f"Empirical GMRES residual {rel_res:.4e} exceeded Crouzeix bound "
                f"{bound:.4e} at k={step_idx}, beta_max={beta_max}"
            )

        # Direct Chebyshev polynomial residual ||R_{m+1}(M) r0|| / ||r0|| <= Crouzeix bound.
        for deg in (1, 3, 6):
            precond = ChebyshevRightPreconditioner(A, ellipse=ellipse, degree=deg)
            x_m = precond.apply(A.diagonal() * r0)  # D^{-1} v == r0
            cheb_rel_res = float(np.linalg.norm(r0 - M @ x_m))
            bound = crouzeix_gmres_bound(ellipse, deg + 1)
            assert cheb_rel_res <= bound + 1e-12


class TestChebyshevPreconditionerParityAndSolvers:
    """Solution parity against spsolve, matrix-free interface, and Krylov drop-in tests."""

    @pytest.mark.parametrize("beta_max", [0.0, 3.0, 10.0, 20.0])
    def test_exact_gmres_solution_parity_against_spsolve(self, beta_max: float) -> None:
        A = build_hall_ecsim_test_operator(24, 12, beta_max)
        n = A.shape[0]
        rng = np.random.default_rng(7 + int(beta_max))
        rhs = rng.standard_normal(n)
        x_direct = spla.spsolve(A, rhs)

        precond = ChebyshevRightPreconditioner(A, degree=3, seed=0)

        # 1. Right-preconditioned GMRES: (A P) y = b, x = P y.
        x_right, info_right = precond.solve_gmres(
            rhs, restart=20, rtol=1e-13, atol=0.0, right_preconditioned=True
        )
        assert info_right == 0
        rel_err_right = np.linalg.norm(x_right - x_direct) / np.linalg.norm(x_direct)
        assert rel_err_right < 1e-11, f"Right-GMRES error {rel_err_right:.3e} for beta_max={beta_max}"

        # 2. Drop-in M=precond.as_linear_operator() into scipy.sparse.linalg.gmres.
        M_op = precond.as_linear_operator()
        x_left, info_left = spla.gmres(A, rhs, M=M_op, restart=20, rtol=1e-13, atol=0.0)
        assert info_left == 0
        rel_err_left = np.linalg.norm(x_left - x_direct) / np.linalg.norm(x_direct)
        assert rel_err_left < 1e-11, f"M=P GMRES error {rel_err_left:.3e} for beta_max={beta_max}"

    def test_matrix_free_callable_and_lgmres_bicgstab_compat(self) -> None:
        A = build_hall_ecsim_test_operator(16, 12, beta_max=3.0)
        A_T = A.T.tocsr()
        n = A.shape[0]
        inv_diag = 1.0 / A.diagonal()
        rng = np.random.default_rng(99)
        rhs = rng.standard_normal(n)
        x_direct = spla.spsolve(A, rhs)

        precond_csr = ChebyshevRightPreconditioner(A, degree=3, seed=0)
        precond_mf = ChebyshevRightPreconditioner(
            lambda v: A.dot(v),
            rmatvec_fn=lambda v: A_T.dot(v),
            inv_diag=inv_diag,
            n=n,
            degree=3,
            seed=0,
        )
        assert np.allclose(precond_csr.apply(rhs), precond_mf.apply(rhs), rtol=1e-13, atol=1e-13)

        M_op = precond_mf.as_linear_operator()
        x_lg, info_lg = spla.lgmres(A, rhs, M=M_op, rtol=1e-12, atol=0.0)
        assert info_lg == 0
        assert np.linalg.norm(x_lg - x_direct) / np.linalg.norm(x_direct) < 1e-11

        x_bi, info_bi = spla.bicgstab(A, rhs, M=M_op, rtol=1e-12, atol=0.0)
        assert info_bi == 0
        assert np.linalg.norm(x_bi - x_direct) / np.linalg.norm(x_direct) < 1e-11

    def test_manteuffel_polynomial_residual_identity(self) -> None:
        """Verify D^{-1} v - (D^{-1} A) P v == R_{m+1}(D^{-1} A) D^{-1} v to machine precision."""
        A = build_hall_ecsim_test_operator(10, 8, beta_max=5.0)
        n = A.shape[0]
        inv_d = 1.0 / A.diagonal()
        M = (sp.diags(inv_d) @ A).toarray()
        precond = ChebyshevRightPreconditioner(A, degree=4, seed=0)

        rng = np.random.default_rng(12)
        v = rng.standard_normal(n)
        b0 = inv_d * v
        x = precond.apply(v)
        r_actual = b0 - M @ x

        # Compute R_{m+1}(M) b0 directly via matrix Chebyshev recurrence.
        d = precond.ellipse.center_d
        c2 = precond.ellipse.focal_c_squared
        I_mat = np.eye(n)
        T_prev = I_mat.copy()
        T_curr = d * I_mat - M
        s_prev, s_curr = 1.0, d
        for _ in range(1, precond.degree + 1):
            T_next = 2.0 * (d * I_mat - M) @ T_curr - c2 * T_prev
            s_next = 2.0 * d * s_curr - c2 * s_prev
            T_prev, T_curr = T_curr, T_next
            s_prev, s_curr = s_curr, s_next
        r_expected = (T_curr / s_curr) @ b0

        assert np.linalg.norm(r_actual - r_expected) / np.linalg.norm(b0) < 1e-12


class TestChebyshevBenchmarkAndWarp:
    """Performance benchmark (>= 2.0x speedup) and optional Warp kernel smoke check."""

    def test_benchmark_degree3_vs_jacobi_gmres20_64x32_beta3(self) -> None:
        A = build_hall_ecsim_test_operator(64, 32, beta_max=3.0)
        n = A.shape[0]
        inv_diag = 1.0 / A.diagonal()
        rng = np.random.default_rng(2026)
        rhs = rng.standard_normal(n)
        x_direct = spla.spsolve(A, rhs)

        M_jac = spla.LinearOperator((n, n), matvec=lambda v: inv_diag * v, dtype=np.float64)
        precond = ChebyshevRightPreconditioner(A, degree=3, seed=0)
        ap_op = precond.right_preconditioned_operator()

        # Warmup both paths so BLAS/SciPy caches are hot.
        _ = spla.gmres(A, rhs, M=M_jac, restart=20, rtol=1e-10, atol=0.0, maxiter=5000)
        _ = spla.gmres(ap_op, rhs, restart=20, rtol=1e-10, atol=0.0, maxiter=5000)

        t_jac_runs: list[float] = []
        t_cheb_runs: list[float] = []
        jac_iters = 0
        cheb_iters = 0
        x_cheb = np.empty(n, dtype=np.float64)

        for _ in range(5):
            it_j = [0]
            t0 = time.perf_counter()
            _x_j, info_j = spla.gmres(
                A,
                rhs,
                M=M_jac,
                restart=20,
                rtol=1e-10,
                atol=0.0,
                maxiter=5000,
                callback=lambda _r, c=it_j: c.__setitem__(0, c[0] + 1),
                callback_type="pr_norm",
            )
            t_jac_runs.append(time.perf_counter() - t0)
            assert info_j == 0
            jac_iters = it_j[0]

            it_c = [0]
            t0 = time.perf_counter()
            y_c, info_c = spla.gmres(
                ap_op,
                rhs,
                restart=20,
                rtol=1e-10,
                atol=0.0,
                maxiter=5000,
                callback=lambda _r, c=it_c: c.__setitem__(0, c[0] + 1),
                callback_type="pr_norm",
            )
            x_cheb = precond.apply(y_c)
            t_cheb_runs.append(time.perf_counter() - t0)
            assert info_c == 0
            cheb_iters = it_c[0]

        assert np.linalg.norm(x_cheb - x_direct) / np.linalg.norm(x_direct) < 1e-8

        t_jac = float(np.median(t_jac_runs))
        t_cheb = float(np.median(t_cheb_runs))
        wall_speedup = t_jac / t_cheb
        iter_speedup = jac_iters / cheb_iters

        print(
            f"\n[W8 Benchmark 64x32 beta_max=3.0] "
            f"Jacobi+GMRES(20): {jac_iters} iters ({t_jac * 1e3:.2f} ms) | "
            f"Cheb(deg=3)+GMRES(20): {cheb_iters} iters ({t_cheb * 1e3:.2f} ms) | "
            f"wall_speedup={wall_speedup:.2f}x, iter_speedup={iter_speedup:.2f}x"
        )

        assert iter_speedup >= 2.0, f"Expected >= 2.0x iter speedup, got {iter_speedup:.2f}x"
        assert wall_speedup >= 2.0, f"Expected >= 2.0x wall speedup, got {wall_speedup:.2f}x"

    @pytest.mark.skipif(wp is None or chebyshev_poly_step_kernel is None, reason="Warp unavailable")
    def test_warp_chebyshev_poly_step_kernel_parity(self) -> None:
        A = build_hall_ecsim_test_operator(16, 8, beta_max=3.0)
        precond = ChebyshevRightPreconditioner(A, degree=3, seed=0)
        rng = np.random.default_rng(55)
        v = rng.standard_normal(A.shape[0])

        expected = precond.apply(v)
        got = apply_chebyshev_csr_warp(
            A,
            v,
            ellipse=precond.ellipse,
            degree=3,
            inv_diag=precond.inv_diag,
            device="cpu",
        )
        rel_err = np.linalg.norm(got - expected) / np.linalg.norm(expected)
        assert rel_err < 1e-12, f"Warp kernel parity error {rel_err:.3e}"
