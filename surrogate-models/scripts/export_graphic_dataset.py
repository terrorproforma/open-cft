#!/usr/bin/env python3
"""Export GraPHIC PIC-MCC simulation runs into canonical surrogate episode shards.

Converts directories of GraPHIC field snapshots (``.npz`` + optional ``.json``
metadata) into ``episode_XXXX.npz`` + ``manifest.json`` bundles directly
consumable by ``common.dataset.GraphicSurrogateDataset`` and ``run_shootout.py``.

Also supports ``--export-synthetic-demo`` to write a small canonical dataset on
disk so downstream training/export pipelines can be verified without GPU runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SURROGATE_ROOT = Path(__file__).resolve().parent.parent
if str(SURROGATE_ROOT) not in sys.path:
    sys.path.insert(0, str(SURROGATE_ROOT))

from common.contracts import (  # noqa: E402
    DEFAULT_GLOBAL_PARAMS,
    DEFAULT_INPUT_CHANNELS,
    DEFAULT_OBJECTIVE_NAMES,
    DEFAULT_TARGET_CHANNELS,
)


def _safe_log10_density(arr: np.ndarray, floor: float = 1.0e10) -> np.ndarray:
    return np.log10(np.maximum(arr.astype(np.float64), floor)).astype(np.float32)


def _pick_first(z: Any, keys: tuple[str, ...], default: np.ndarray | None = None) -> np.ndarray:
    for k in keys:
        if k in z:
            return np.asarray(z[k], dtype=np.float32)
    if default is not None:
        return default
    raise KeyError(f"None of expected keys {keys} found in archive keys {list(z.keys())}")


def convert_graphic_snapshot(
    npz_path: Path,
    meta: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Convert one GraPHIC `.npz` snapshot (+ optional `.json` dict) into canonical tensors."""
    z = np.load(npz_path)
    meta = meta or {}

    # If the snapshot is already in canonical format, validate shapes and pass through
    if {"grid_inputs", "plasma_mask", "target_fields", "global_params", "target_objectives"}.issubset(
        set(z.files)
    ):
        return {k: np.asarray(z[k], dtype=np.float32) for k in (
            "grid_inputs",
            "plasma_mask",
            "target_fields",
            "global_params",
            "target_objectives",
        )}

    phi = _pick_first(z, ("phi", "phi_v", "potential"))
    nr, nz = phi.shape[-2], phi.shape[-1]
    phi = phi.reshape(nr, nz)

    ne = _pick_first(z, ("ne", "n_e", "electron_density"), default=np.full((nr, nz), 1e16, np.float32)).reshape(nr, nz)
    ni = _pick_first(z, ("ni", "n_i", "ion_density"), default=ne).reshape(nr, nz)
    te = _pick_first(z, ("te", "te_ev", "electron_temp_ev"), default=np.full((nr, nz), 10.0, np.float32)).reshape(nr, nz)
    v_ir = _pick_first(z, ("v_ir", "v_ir_kms", "ion_vr"), default=np.zeros((nr, nz), np.float32)).reshape(nr, nz)
    v_iz = _pick_first(z, ("v_iz", "v_iz_kms", "ion_vz"), default=np.zeros((nr, nz), np.float32)).reshape(nr, nz)

    # Convert m/s -> km/s if velocity magnitude looks like m/s
    if np.max(np.abs(v_iz)) > 500.0:
        v_ir = v_ir * 1.0e-3
        v_iz = v_iz * 1.0e-3

    # Coordinates & spacing
    if "r" in z and "z" in z:
        r_1d = np.asarray(z["r"], dtype=np.float32).reshape(-1)
        z_1d = np.asarray(z["z"], dtype=np.float32).reshape(-1)
    else:
        r_1d = np.linspace(0.0, 1.0, nr, dtype=np.float32)
        z_1d = np.linspace(0.0, 1.0, nz, dtype=np.float32)
    r_norm = (r_1d - r_1d.min()) / max(float(r_1d.max() - r_1d.min()), 1.0e-9)
    z_norm = (z_1d - z_1d.min()) / max(float(z_1d.max() - z_1d.min()), 1.0e-9)
    dr_1d = np.gradient(r_norm).astype(np.float32)
    dz_1d = np.gradient(z_norm).astype(np.float32)
    R, Z = np.meshgrid(r_norm, z_norm, indexing="ij")
    DR, DZ = np.meshgrid(dr_1d, dz_1d, indexing="ij")

    plasma_mask = _pick_first(
        z,
        ("plasma_mask", "domain_mask", "mask"),
        default=np.ones((nr, nz), dtype=np.float32),
    ).reshape(nr, nz)
    plasma_mask = (plasma_mask > 0.5).astype(np.float32)

    sdf = _pick_first(
        z,
        ("sdf", "wall_sdf"),
        default=np.minimum(R, 1.0 - R).astype(np.float32),
    ).reshape(nr, nz)
    eps_r = _pick_first(
        z,
        ("eps_r", "permittivity"),
        default=np.where(plasma_mask > 0.5, 1.0, float(meta.get("wall_eps_r", 4.5))).astype(np.float32),
    ).reshape(nr, nz)

    br = _pick_first(z, ("br", "br_t", "Br"), default=np.zeros((nr, nz), np.float32)).reshape(nr, nz)
    bz = _pick_first(z, ("bz", "bz_t", "Bz"), default=np.zeros((nr, nz), np.float32)).reshape(nr, nz)
    b_mag = np.hypot(br, bz).astype(np.float32)
    psi = _pick_first(z, ("psi", "psi_norm"), default=np.zeros((nr, nz), np.float32)).reshape(nr, nz)
    psi_scale = float(np.max(np.abs(psi)))
    psi_norm = (psi / psi_scale).astype(np.float32) if psi_scale > 1.0e-12 else psi

    grid_inputs = np.stack(
        [R, Z, DR, DZ, sdf, plasma_mask, eps_r, br, bz, b_mag, psi_norm],
        axis=0,
    ).astype(np.float32)

    log_ne = _safe_log10_density(ne) if float(np.max(ne)) > 50.0 else ne
    log_ni = _safe_log10_density(ni) if float(np.max(ni)) > 50.0 else ni
    target_fields = np.stack([phi, log_ne, log_ni, te, v_ir, v_iz], axis=0).astype(np.float32)

    global_params = np.array(
        [float(meta.get(k, 0.0)) for k in DEFAULT_GLOBAL_PARAMS],
        dtype=np.float32,
    )
    target_objectives = np.array(
        [float(meta.get(k, 0.0)) for k in DEFAULT_OBJECTIVE_NAMES],
        dtype=np.float32,
    )

    return {
        "grid_inputs": grid_inputs,
        "plasma_mask": plasma_mask[None, ...],
        "target_fields": target_fields,
        "global_params": global_params,
        "target_objectives": target_objectives,
    }


def write_dataset_bundle(
    episodes: list[dict[str, np.ndarray]],
    output_dir: Path,
    *,
    fidelity_id: str = "tier0_2d",
    source_desc: str = "graphic",
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_eps: list[dict[str, Any]] = []
    for idx, ep in enumerate(episodes):
        fname = f"episode_{idx:04d}.npz"
        np.savez_compressed(output_dir / fname, **ep)
        manifest_eps.append(
            {
                "id": idx,
                "file": fname,
                "fidelity_id": fidelity_id,
                "shape": list(ep["grid_inputs"].shape),
            }
        )
    manifest = {
        "schema_version": 1,
        "source": source_desc,
        "fidelity_id": fidelity_id,
        "input_channels": list(DEFAULT_INPUT_CHANNELS),
        "target_channels": list(DEFAULT_TARGET_CHANNELS),
        "global_params": list(DEFAULT_GLOBAL_PARAMS),
        "objectives": list(DEFAULT_OBJECTIVE_NAMES),
        "episodes": manifest_eps,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export GraPHIC runs to canonical surrogate shards.")
    parser.add_argument("--input-dir", type=str, default=None, help="Directory of GraPHIC .npz (+ .json) runs.")
    parser.add_argument("--output-dir", type=str, required=True, help="Destination surrogate dataset directory.")
    parser.add_argument("--fidelity-id", type=str, default="tier0_2d")
    parser.add_argument(
        "--export-synthetic-demo",
        type=int,
        default=0,
        help="Write N synthetic plasma demo episodes instead of reading --input-dir.",
    )
    parser.add_argument("--nr", type=int, default=32)
    parser.add_argument("--nz", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)

    if args.export_synthetic_demo > 0:
        from common.dataset import SyntheticPlasmaBenchmarkDataset

        ds = SyntheticPlasmaBenchmarkDataset(
            num_samples=args.export_synthetic_demo,
            nr=args.nr,
            nz=args.nz,
            seed=args.seed,
        )
        episodes = [
            {k: v.cpu().numpy() for k, v in sample.items()}
            for sample in ds.raw_samples
        ]
        manifest_path = write_dataset_bundle(
            episodes,
            out_dir,
            fidelity_id=args.fidelity_id,
            source_desc="synthetic_plasma_demo",
        )
        print(f"Exported {len(episodes)} demo episodes -> {manifest_path}")
        return 0

    if not args.input_dir:
        raise SystemExit("Provide either --input-dir <dir> or --export-synthetic-demo <N>.")

    in_dir = Path(args.input_dir)
    npz_files = sorted(in_dir.rglob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No .npz files found under {in_dir}")

    episodes = []
    for npz_p in npz_files:
        json_p = npz_p.with_suffix(".json")
        meta = json.loads(json_p.read_text(encoding="utf-8")) if json_p.is_file() else {}
        episodes.append(convert_graphic_snapshot(npz_p, meta))

    manifest_path = write_dataset_bundle(
        episodes,
        out_dir,
        fidelity_id=args.fidelity_id,
        source_desc=str(in_dir),
    )
    print(f"Exported {len(episodes)} GraPHIC episodes -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
