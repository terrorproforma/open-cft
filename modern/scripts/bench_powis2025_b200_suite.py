"""Full B200 (1x and 8x) Powis et al. (2025) Benchmark Suite for a4-highgpu-8g.

Runs three stages back-to-back into --out-dir (so periodic GCS sync preserves
every stage immediately on completion):
  1. Steady-state 18.4M-particle strong-scaling micro-benchmark (1x, 2x, 4x, 8x GPUs)
  2. Full 500 us (12,500,000 steps) exact Table 1 run on 8x B200 (Tile-SMEM + Fusions A-C)
  3. Full 500 us (12,500,000 steps) exact Table 1 run on 1x B200 (Tile-SMEM + SMEM E-field)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_MODERN = Path(__file__).resolve().parents[1]
if str(_MODERN / "src") not in sys.path:
    sys.path.insert(0, str(_MODERN / "src"))

import numpy as np
import warp as wp

from cft_revival.pic2d.powis2025_penning import (
    POWIS2025_REFERENCE,
    Powis2025Config,
    _load_mgpu_fused_c_driver,
)
from cft_revival.pic2d.powis2025_tile import (
    Powis2025TileMultiGPUSolver,
    Powis2025TileSolver,
)


def _save_result(res: Any, out_dir: Path, stem: str) -> None:
    payload = {
        "benchmark": "Powis2025_LANDMARK_Penning_2D",
        "reference": POWIS2025_REFERENCE,
        "config": res.config,
        "device": res.device,
        "total_steps": res.total_steps,
        "duration_us": res.duration_us,
        "summary": res.summary,
        "spoke": res.spoke,
        "half_profiles": {
            "x_m": res.x_half_m.tolist(),
            "ni_m3": res.ni_half_m3.tolist(),
            "phi_v": res.phi_half_v.tolist(),
            "te_type1_ev": res.te_type1_half_ev.tolist(),
            "te_type1_valid_ev": res.te_type1_valid_half_ev.tolist(),
            "te_type2_ev": res.te_type2_half_ev.tolist(),
        },
    }
    json_path = out_dir / f"{stem}.json"
    snap_path = out_dir / f"{stem}_snap.npz"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    np.savez_compressed(
        snap_path,
        x_half_m=res.x_half_m,
        ni_half_m3=res.ni_half_m3,
        phi_half_v=res.phi_half_v,
        te_type1_half_ev=res.te_type1_half_ev,
        te_type1_valid_half_ev=res.te_type1_valid_half_ev,
        te_type2_half_ev=res.te_type2_half_ev,
        probe_time_us=res.probe_time_us,
        probe_ni_m3=res.probe_ni_m3,
        total_ions_real=res.total_ions_real,
        total_electrons_real=res.total_electrons_real,
        final_ni_2d_m3=res.final_ni_2d_m3,
        final_phi_2d_v=res.final_phi_2d_v,
    )
    print(f"[suite] Saved {json_path.name} + {snap_path.name}", flush=True)


def _bench_steady_18p4m(n_gpus: int, *, n_steps_timed: int = 2500) -> dict[str, Any]:
    """Measure exact steady-state 18.4M-particle (9.2M e- + 9.2M He+) throughput."""
    rng = np.random.default_rng(7)
    n_sp_total = 9_200_000
    n_sp_per_gpu = n_sp_total // n_gpus

    def _make_p4(n: int, vth: float) -> np.ndarray:
        r = np.sqrt(rng.random(n)) * 115.0
        th = rng.random(n) * (2.0 * np.pi)
        p4 = np.empty((n, 4), dtype=np.float32)
        p4[:, 0] = np.clip(128.0 + r * np.cos(th), 2.0, 254.0)
        p4[:, 1] = np.clip(128.0 + r * np.sin(th), 2.0, 254.0)
        p4[:, 2] = rng.standard_normal(n) * vth
        p4[:, 3] = rng.standard_normal(n) * vth
        return p4.ravel()

    cfg = Powis2025Config(
        device="cuda:0",
        initial_capacity=n_sp_total + 1_000_000,
        max_capacity=n_sp_total + 2_000_000,
    )
    if n_gpus == 1:
        s = Powis2025TileSolver(cfg, e_sort_every=125, i_sort_every=1250)
        ep4 = _make_p4(n_sp_per_gpu, s.v_th_e)
        ip4 = _make_p4(n_sp_per_gpu, s.v_th_i)
        wp.copy(s.e_p4[0], wp.array(ep4, dtype=wp.float32, device=s.device), count=n_sp_per_gpu * 4)
        wp.copy(s.i_p4[0], wp.array(ip4, dtype=wp.float32, device=s.device), count=n_sp_per_gpu * 4)
        st = np.array([0, n_sp_per_gpu, n_sp_per_gpu, 0, 0, 0, 0, 0], dtype=np.int32)
        wp.copy(s.state_i32, wp.array(st, dtype=wp.int32, device=s.device))
        s._launch_sort_species("e", 0, 1)
        s._launch_sort_species("e", 1, 0)
        s._launch_sort_species("i", 0, 1)
        s._launch_sort_species("i", 1, 0)
        wp.synchronize_device(s.device)
        # Warmup 1250 steps (captures CUDA graph)
        s._run_n_print_chunk()
        wp.synchronize_device(s.device)
        t0 = time.perf_counter()
        n_chunks = max(1, n_steps_timed // 1250)
        for _ in range(n_chunks):
            s._run_n_print_chunk()
        wp.synchronize_device(s.device)
        dt_s = time.perf_counter() - t0
        actual_steps = n_chunks * 1250
        del s
    else:
        ms = Powis2025TileMultiGPUSolver(cfg, n_gpus=n_gpus, e_sort_every=125, i_sort_every=1250)
        ep4 = _make_p4(n_sp_per_gpu, ms.w0.v_th_e)
        ip4 = _make_p4(n_sp_per_gpu, ms.w0.v_th_i)
        st = np.array([0, n_sp_per_gpu, n_sp_per_gpu, 0, 0, 0, 0, 0], dtype=np.int32)
        for w in ms.workers:
            with wp.ScopedDevice(w.device):
                wp.copy(w.e_p4[0], wp.array(ep4, dtype=wp.float32, device=w.device), count=n_sp_per_gpu * 4)
                wp.copy(w.i_p4[0], wp.array(ip4, dtype=wp.float32, device=w.device), count=n_sp_per_gpu * 4)
                wp.copy(w.state_i32, wp.array(st, dtype=wp.int32, device=w.device))
                w._launch_sort_species("e", 0, 1)
                w._launch_sort_species("e", 1, 0)
                w._launch_sort_species("i", 0, 1)
                w._launch_sort_species("i", 1, 0)
        for w in ms.workers:
            wp.synchronize_device(w.device)

        def _run_1250() -> None:
            for _ in range(10):
                ms._run_steps_batch(125)
                ms._sort_all("e")
            ms._sort_all("i")

        _run_1250()
        for w in ms.workers:
            wp.synchronize_device(w.device)
        t0 = time.perf_counter()
        n_chunks = max(1, n_steps_timed // 1250)
        for _ in range(n_chunks):
            _run_1250()
        for w in ms.workers:
            wp.synchronize_device(w.device)
        dt_s = time.perf_counter() - t0
        actual_steps = n_chunks * 1250
        del ms

    ns_step = (dt_s / actual_steps) * 1.0e9
    st_s = actual_steps / dt_s
    ns_pst = (dt_s * 1.0e9) / (actual_steps * 2.0 * n_sp_per_gpu * n_gpus)
    proj_min = (12_500_000.0 / st_s) / 60.0
    row = {
        "n_gpus": n_gpus,
        "total_particles": 2 * n_sp_per_gpu * n_gpus,
        "steps_timed": actual_steps,
        "ns_per_step": ns_step,
        "steps_per_sec": st_s,
        "ns_per_particle_step": ns_pst,
        "proj_500us_min": proj_min,
    }
    print(
        f"[scaling 18.4M] {n_gpus}x GPU: {ns_step:8.0f} ns/step | {st_s:8.1f} st/s | "
        f"{ns_pst:.5f} ns/p-st | steady proj 500us = {proj_min:5.2f} min",
        flush=True,
    )
    return row


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Multi-GPU (1x + 8x) Powis et al. (2025) Full Suite")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--gpu-label", type=str, default="b200", help="Output filename label (e.g. b200, h200)")
    p.add_argument("--steps", type=int, default=12_500_000)
    p.add_argument("--avg-start-us", type=float, default=200.0)
    p.add_argument("--skip-1x", action="store_true")
    p.add_argument("--skip-8x", action="store_true")
    p.add_argument(
        "--also-thrusters",
        action="store_true",
        help="During Stage 3 (1x GPU 0), run full Charoy/Penning/Nozzle/SPT-100 benchmarks in parallel on GPUs 1-4",
    )
    p.add_argument("--quick", action="store_true", help="Short smoke test")
    args = p.parse_args(argv)
    lbl = args.gpu_label.strip().lower()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wp.init()
    cuda_devs = [d for d in wp.get_devices() if str(d).startswith("cuda:")]
    n_avail = len(cuda_devs)
    print(f"[suite] Visible CUDA GPUs: {n_avail} -> {[f'{d} ({d.name}, sm_{d.arch})' for d in cuda_devs]}", flush=True)
    print(f"[suite] C99 fused multi-GPU driver loaded: {_load_mgpu_fused_c_driver() is not None}", flush=True)
    try:
        smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15)
        if smi.returncode == 0:
            print(smi.stdout.strip(), flush=True)
    except Exception:
        pass

    # Stage 1: Steady-state 18.4M strong-scaling sweep
    scaling_counts = [k for k in (1, 2, 4, 8) if k <= n_avail]
    scaling_rows: list[dict[str, Any]] = []
    for k in scaling_counts:
        scaling_rows.append(_bench_steady_18p4m(k, n_steps_timed=1250 if args.quick else 2500))
    (out_dir / f"{lbl}_scaling_18p4m.json").write_text(json.dumps(scaling_rows, indent=2), encoding="utf-8")
    print(f"[suite] Wrote {lbl}_scaling_18p4m.json", flush=True)

    total_steps = 25_000 if args.quick else int(args.steps)
    avg_start_us = 0.5 if args.quick else float(args.avg_start_us)
    prog_every = 12_500 if args.quick else 250_000

    # Stage 2: Full 500 us on 8x GPU (fastest hero run first!)
    if not args.skip_8x and n_avail >= 8:
        print(f"\n=== STAGE 2: Full {total_steps:,}-step run on 8x {lbl.upper()} ===", flush=True)
        cfg8 = Powis2025Config(device="cuda:0", avg_start_us=avg_start_us, seed=2025)
        s8 = Powis2025TileMultiGPUSolver(cfg8, n_gpus=8, e_sort_every=125, i_sort_every=1250)
        res8 = s8.run(total_steps=total_steps, progress_every_steps=prog_every, verbose=True)
        _save_result(res8, out_dir, f"powis2025_8x_{lbl}_500us")
        print(f"[suite] 8x {lbl.upper()} summary:", json.dumps(res8.summary, indent=2), flush=True)
        del s8

    # Optionally fan out full general-engine thruster benchmarks on GPUs 1-4 in parallel with Stage 3 (GPU 0)!
    aux_procs: list[tuple[str, subprocess.Popen[Any], Any]] = []
    if args.also_thrusters and n_avail >= 5:
        scripts_dir = _MODERN / "scripts"
        quick_flag = ["--quick"] if args.quick else []
        thruster_jobs = [
            (
                "charoy2019",
                "1",
                [sys.executable, str(scripts_dir / "bench_paper_charoy2019.py"), "--device", "cuda",
                 "--output-json", str(out_dir / f"thruster_charoy2019_{lbl}.json")] + quick_flag,
            ),
            (
                "penning_spoke",
                "2",
                [sys.executable, str(scripts_dir / "bench_paper_penning_spoke.py"), "--device", "cuda",
                 "--output-json", str(out_dir / f"thruster_penning_{lbl}.json")] + quick_flag,
            ),
            (
                "magnetic_nozzle",
                "3",
                [sys.executable, str(scripts_dir / "bench_paper_magnetic_nozzle.py"), "--device", "cuda",
                 "--output-json", str(out_dir / f"thruster_nozzle_{lbl}.json")] + quick_flag,
            ),
            (
                "spt100",
                "4",
                [sys.executable, str(scripts_dir / "bench_paper_spt100.py"), "--device", "cuda",
                 "--output-json", str(out_dir / f"thruster_spt100_{lbl}.json")] + quick_flag,
            ),
        ]
        for name, gpu_id, cmd in thruster_jobs:
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            log_f = open(out_dir / f"thruster_{name}_{lbl}.log", "w", encoding="utf-8")
            print(f"[suite] Launching parallel general-engine benchmark {name} on GPU {gpu_id}...", flush=True)
            aux_procs.append((name, subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT), log_f))

    # Stage 3: Full 500 us on 1x GPU (GPU 0)
    if not args.skip_1x:
        print(f"\n=== STAGE 3: Full {total_steps:,}-step run on 1x {lbl.upper()} ===", flush=True)
        cfg1 = Powis2025Config(device="cuda:0", avg_start_us=avg_start_us, seed=2025)
        s1 = Powis2025TileSolver(cfg1, e_sort_every=125, i_sort_every=1250)
        res1 = s1.run(total_steps=total_steps, progress_every_steps=prog_every, verbose=True)
        _save_result(res1, out_dir, f"powis2025_1x_{lbl}_500us")
        print(f"[suite] 1x {lbl.upper()} summary:", json.dumps(res1.summary, indent=2), flush=True)
        del s1

    for name, proc, log_f in aux_procs:
        rc = proc.wait()
        log_f.close()
        print(f"[suite] Parallel thruster benchmark {name} exited with rc={rc}", flush=True)

    print("\n[suite] ALL STAGES COMPLETE!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
