"""Automated verification suite for GraPHIC surrogate-models (ufno-2d, transolver, common)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

try:
    import pytest
except ImportError:  # pragma: no cover - allow running directly without pytest installed
    pytest = None  # type: ignore[assignment]

SURROGATE_ROOT = Path(__file__).resolve().parent.parent
if str(SURROGATE_ROOT) not in sys.path:
    sys.path.insert(0, str(SURROGATE_ROOT))

from common.benchmark import format_shootout_markdown, train_and_evaluate_method  # noqa: E402
from common.contracts import SurrogateBatch  # noqa: E402
from common.dataset import (  # noqa: E402
    GraphicSurrogateDataset,
    SyntheticPlasmaBenchmarkDataset,
    apply_normalization,
    collate_surrogate_batch,
    fit_normalization,
)
from common.dynamics import (  # noqa: E402
    SyntheticPlasmaDynamicsDataset,
    apply_dynamic_normalization,
    build_dynamic_method,
    fit_dynamic_normalization,
    format_dynamic_shootout_markdown,
    train_and_evaluate_dynamic_method,
)
from common.losses import PlasmaLossConfig, PlasmaSurrogateLoss  # noqa: E402
from common.multifidelity import FidelitySpec, MultiFidelitySurrogate  # noqa: E402
from common.registry import available_methods, build_method  # noqa: E402


def _make_grid_batch(b: int = 2, h: int = 16, w: int = 24) -> SurrogateBatch:
    ds = SyntheticPlasmaBenchmarkDataset(num_samples=b, nr=h, nz=w, seed=7)
    stats = fit_normalization(ds.raw_samples)
    normed = [apply_normalization(s, stats) for s in ds.raw_samples]
    return collate_surrogate_batch(normed)


def test_registry_discovers_ufno2d_and_transolver() -> None:
    methods = available_methods()
    assert "ufno-2d" in methods
    assert "transolver" in methods


def _check_forward_backward_both_modes(method: str) -> None:
    batch = _make_grid_batch(b=2, h=16, w=24)
    model = build_method(
        method,
        input_channels=11,
        output_channels=6,
        global_param_dim=6,
        num_objectives=6,
    )
    criterion = PlasmaSurrogateLoss(PlasmaLossConfig())

    out = model(batch, mode="full_field")
    assert out.field_mean is not None and out.field_mean.shape == (2, 6, 16, 24)
    assert out.field_logvar is not None and out.field_logvar.shape == (2, 6, 16, 24)
    assert out.objective_mean is not None and out.objective_mean.shape == (2, 6)
    assert out.objective_logvar is not None and out.objective_logvar.shape == (2, 6)

    loss, metrics = criterion(out, batch)
    assert torch.isfinite(loss)
    assert "field_mse" in metrics and "pino_quasineutral" in metrics and "objective_loss" in metrics
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() for g in grads)

    # Objective-only mode skips spatial field output cleanly
    with torch.no_grad():
        obj_out = model(batch, mode="objective_only")
    assert obj_out.field_mean is None
    assert obj_out.objective_mean is not None and obj_out.objective_mean.shape == (2, 6)


def test_forward_backward_ufno2d() -> None:
    _check_forward_backward_both_modes("ufno-2d")


def test_forward_backward_transolver() -> None:
    _check_forward_backward_both_modes("transolver")


def test_cuda_bf16_mixed_precision() -> None:
    """Verify both ufno-2d (FP32-safe FFT) and transolver run cleanly under CUDA bf16 autocast."""
    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda")
    batch = _make_grid_batch(b=2, h=16, w=24).to(dev)
    criterion = PlasmaSurrogateLoss()
    use_bf16 = torch.cuda.is_bf16_supported()
    for method in ("ufno-2d", "transolver"):
        model = build_method(method).to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(batch, mode="full_field")
            loss, _ = criterion(out, batch)
        assert torch.isfinite(loss)
        loss.backward()


def test_transolver_native_3d_point_cloud() -> None:
    """Verify Transolver runs natively on arbitrary 3D (x, y, z) unstructured point clouds."""
    b, n, c_in, c_out = 2, 128, 12, 6
    torch.manual_seed(123)
    pts = torch.randn(b, n, c_in)
    coords_3d = torch.rand(b, n, 3)
    mask = (torch.rand(b, n, 1) > 0.2).float()
    target_pts = torch.randn(b, n, c_out)
    gparams = torch.randn(b, 6)
    targets_obj = torch.randn(b, 6)

    batch_3d = SurrogateBatch(
        global_params=gparams,
        point_inputs=pts,
        point_coords=coords_3d,
        point_mask=mask,
        target_points=target_pts,
        target_objectives=targets_obj,
        fidelity_id="tier1_3d3v",
    )

    model_3d = build_method(
        "transolver",
        input_channels=c_in,
        output_channels=c_out,
        global_param_dim=6,
        num_objectives=6,
        coord_dim=3,
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        num_slices=16,
    )
    out = model_3d(batch_3d, mode="full_field")
    assert out.field_mean is not None and out.field_mean.shape == (b, n, c_out)
    assert out.field_logvar is not None and out.field_logvar.shape == (b, n, c_out)
    assert out.objective_mean is not None and out.objective_mean.shape == (b, 6)

    loss, _ = PlasmaSurrogateLoss()(out, batch_3d)
    assert torch.isfinite(loss)
    loss.backward()


def test_multifidelity_dag_composition() -> None:
    """Verify tier0_2d -> tier1_3d3v -> tier2_exp additive residual + logaddexp variance."""
    batch = _make_grid_batch(b=2, h=16, w=24)
    base = build_method("ufno-2d", base_channels=16, depth=2, spectral_blocks=1, modes_h=6, modes_w=6)
    res_3d = build_method("transolver", hidden_dim=32, num_layers=1, num_heads=4, num_slices=8)
    res_exp = build_method("ufno-2d", base_channels=16, depth=2, spectral_blocks=1, modes_h=6, modes_w=6)

    mf = MultiFidelitySurrogate(
        base,
        base_fidelity="tier0_2d",
        residual_models={"tier1_3d3v": res_3d, "tier2_exp": res_exp},
        specs={
            "tier1_3d3v": FidelitySpec("tier1_3d3v", parent_id="tier0_2d"),
            "tier2_exp": FidelitySpec("tier2_exp", parent_id="tier1_3d3v"),
        },
    )
    assert mf.chain("tier0_2d") == ()
    assert mf.chain("tier1_3d3v") == ("tier1_3d3v",)
    assert mf.chain("tier2_exp") == ("tier1_3d3v", "tier2_exp")

    with torch.no_grad():
        out_base = mf(batch, fidelity_id="tier0_2d")
        out_exp = mf(batch, fidelity_id="tier2_exp")

    assert out_base.field_mean is not None and out_exp.field_mean is not None
    assert out_exp.field_mean.shape == out_base.field_mean.shape
    # Combined variance via logaddexp must always be >= base variance
    assert out_base.field_logvar is not None and out_exp.field_logvar is not None
    assert bool((out_exp.field_logvar >= out_base.field_logvar - 1e-6).all())


def test_exporter_and_graphic_dataset_roundtrip(tmp_path: Path) -> None:
    from scripts.export_graphic_dataset import convert_graphic_snapshot, write_dataset_bundle

    # Create a mock raw GraPHIC .npz + .json snapshot
    raw_dir = tmp_path / "raw_runs"
    raw_dir.mkdir()
    nr, nz = 16, 24
    np.savez(
        raw_dir / "run0.npz",
        phi=np.linspace(300.0, 0.0, nr * nz, dtype=np.float32).reshape(nr, nz),
        ne=np.full((nr, nz), 1.5e17, dtype=np.float32),
        ni=np.full((nr, nz), 1.5e17, dtype=np.float32),
        te_ev=np.full((nr, nz), 15.0, dtype=np.float32),
        v_iz=np.full((nr, nz), 18000.0, dtype=np.float32),  # m/s -> auto-scaled to km/s
    )
    ep = convert_graphic_snapshot(
        raw_dir / "run0.npz",
        meta={"v_discharge_v": 300.0, "mass_flow_mg_s": 3.0, "thrust_mn": 80.0},
    )
    assert ep["grid_inputs"].shape == (11, nr, nz)
    assert ep["target_fields"].shape == (6, nr, nz)
    assert abs(float(ep["target_fields"][5].max()) - 18.0) < 1e-3

    out_ds = tmp_path / "exported"
    write_dataset_bundle([ep, ep], out_ds, fidelity_id="tier0_2d")
    ds = GraphicSurrogateDataset(out_ds)
    assert len(ds) == 2
    assert ds[0]["grid_inputs"].shape == (11, nr, nz)


def test_end_to_end_shootout_smoke() -> None:
    ds = SyntheticPlasmaBenchmarkDataset(num_samples=10, nr=16, nz=24, seed=99)
    stats = fit_normalization(ds.raw_samples[:8])

    class _View(torch.utils.data.Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            return apply_normalization(self.items[idx], stats)

    train_v = _View(ds.raw_samples[:8])
    val_v = _View(ds.raw_samples[8:])

    results = []
    for method, kwargs in [
        ("ufno-2d", {"base_channels": 16, "depth": 2, "spectral_blocks": 1, "modes_h": 6, "modes_w": 6}),
        ("transolver", {"hidden_dim": 32, "num_layers": 2, "num_heads": 4, "num_slices": 8}),
    ]:
        _, res = train_and_evaluate_method(
            method,
            train_v,
            val_v,
            stats,
            device="cpu",
            epochs=2,
            batch_size=4,
            model_kwargs=kwargs,
            verbose=False,
        )
        assert np.isfinite(res.val_field_rmse)
        assert np.isfinite(res.val_objective_mae)
        results.append(res)

    md = format_shootout_markdown(results)
    assert "ufno-2d" in md and "transolver" in md


def test_dynamic_macro_step_rollout_and_cuda_bf16() -> None:
    """Verify MacroStepRolloutWrapper autoregressive rollout for both ufno-2d and transolver."""
    ds = SyntheticPlasmaDynamicsDataset(num_trajectories=4, num_steps=8, nr=16, nz=24, seed=11)
    stats = fit_dynamic_normalization(ds.raw_samples)
    s0 = apply_dynamic_normalization(ds.raw_samples[0], stats)
    s1 = apply_dynamic_normalization(ds.raw_samples[1], stats)

    static_g = torch.stack([s0["static_grid"], s1["static_grid"]], dim=0)
    mask = torch.stack([s0["plasma_mask"], s1["plasma_mask"]], dim=0)
    seq = torch.stack([s0["state_seq"], s1["state_seq"]], dim=0)
    ctrl = torch.stack([s0["control_seq"], s1["control_seq"]], dim=0)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    static_g, mask, seq, ctrl = static_g.to(dev), mask.to(dev), seq.to(dev), ctrl.to(dev)

    for method, kwargs in [
        ("ufno-2d", {"base_channels": 16, "depth": 2, "spectral_blocks": 1, "modes_h": 6, "modes_w": 6}),
        ("transolver", {"hidden_dim": 32, "num_layers": 2, "num_heads": 4, "num_slices": 8}),
    ]:
        dyn = build_dynamic_method(method, model_kwargs=kwargs).to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pred_traj, pred_obs = dyn.rollout(static_g, seq[:, 0], seq[:, 1], ctrl[:, 2:], mask, horizon=6)
            loss = ((pred_traj - seq[:, 2:]) ** 2).mean()
        assert pred_traj.shape == (2, 6, 6, 16, 24)
        assert pred_obs is not None and pred_obs.shape == (2, 6, 4)
        assert torch.isfinite(loss)
        loss.backward()


def test_dynamic_shootout_smoke() -> None:
    ds = SyntheticPlasmaDynamicsDataset(num_trajectories=8, num_steps=8, nr=16, nz=24, seed=21)
    stats = fit_dynamic_normalization(ds.raw_samples[:6])

    class _DynView(torch.utils.data.Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            return apply_dynamic_normalization(self.items[idx], stats)

    results = []
    for method, kwargs in [
        ("ufno-2d", {"base_channels": 16, "depth": 2, "spectral_blocks": 1, "modes_h": 6, "modes_w": 6}),
        ("transolver", {"hidden_dim": 32, "num_layers": 2, "num_heads": 4, "num_slices": 8}),
    ]:
        _, res = train_and_evaluate_dynamic_method(
            method,
            _DynView(ds.raw_samples[:6]),
            _DynView(ds.raw_samples[6:]),
            stats,
            device="cpu",
            epochs=2,
            batch_size=3,
            unroll_steps=2,
            model_kwargs=kwargs,
            verbose=False,
        )
        assert np.isfinite(res.rollout_rmse)
        assert len(res.per_step_rmse) == 6
        results.append(res)

    md = format_dynamic_shootout_markdown(results)
    assert "ufno-2d" in md and "transolver" in md


if __name__ == "__main__":
    tests = [
        ("test_registry_discovers_ufno2d_and_transolver", test_registry_discovers_ufno2d_and_transolver),
        ("test_forward_backward_ufno2d", test_forward_backward_ufno2d),
        ("test_forward_backward_transolver", test_forward_backward_transolver),
        ("test_cuda_bf16_mixed_precision", test_cuda_bf16_mixed_precision),
        ("test_transolver_native_3d_point_cloud", test_transolver_native_3d_point_cloud),
        ("test_multifidelity_dag_composition", test_multifidelity_dag_composition),
        ("test_end_to_end_shootout_smoke", test_end_to_end_shootout_smoke),
        ("test_dynamic_macro_step_rollout_and_cuda_bf16", test_dynamic_macro_step_rollout_and_cuda_bf16),
        ("test_dynamic_shootout_smoke", test_dynamic_shootout_smoke),
    ]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    with tempfile.TemporaryDirectory() as td:
        test_exporter_and_graphic_dataset_roundtrip(Path(td))
        print("PASS  test_exporter_and_graphic_dataset_roundtrip")
    print(f"\nAll {len(tests) + 1} surrogate-models tests PASSED.")
