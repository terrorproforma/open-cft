"""Analyze fetched 10 us SOTA GCP H100/A100 sweep results for open-cft.

Reads any fetched results directory (e.g. ``scratch/gcp_sota_10us_results``) containing
per-case subdirectories with ``telemetry.jsonl`` (and optional ``status.json`` /
``latest_snapshot.json``), handling 3, 4, or any number of completed or in-progress
cases gracefully.

Computes for each case:
  1. Late steady-state (default ``5.0–10.0 us``) propulsion, plasma, ECDI, RLC, and
     ceramic sputtering metrics:
       - Thrust (mN and uN), Isp (s), I_anode (mA), I_beam (mA), div90 (deg),
         peak_Te (eV), ecdi_alpha_max, v_anode (V)
       - Peak sputtering erosion rate (mm/khr) & axial location (z_mm)
       - 1 mm wall breakthrough lifetime (hr)
  2. Breathing-mode FFT dominant frequency (kHz) and peak-to-peak modulation depth (%)
     on ``i_anode_ma(t)`` and ``thrust_mn(t)`` over ``2.0–10.0 us``.

Outputs clean GitHub-flavored Markdown tables to stdout (and optionally ``--out-md``)
plus structured summary JSON via ``--out-json``.

Usage:
  python modern/scripts/analyze_10us_sweep.py \\
      --results-dir scratch/gcp_sota_10us_results \\
      --out-json scratch/gcp_sota_10us_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_RESULTS_DIR = Path("scratch/gcp_sota_10us_results")
WALL_THICKNESS_MM_DEFAULT = 1.0


def load_telemetry_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSON objects from a ``telemetry.jsonl`` file."""

    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "time_ns" in obj:
                rows.append(obj)
    rows.sort(key=lambda r: float(r.get("time_ns", 0.0)))
    return rows


def _extract_finite(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    vals: list[float] = []
    for r in rows:
        v = r.get(key)
        if v is None or isinstance(v, bool):
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            vals.append(fv)
    return np.asarray(vals, dtype=np.float64)


def _mean_or_none(rows: list[dict[str, Any]], key: str) -> float | None:
    arr = _extract_finite(rows, key)
    if arr.size == 0:
        return None
    return float(np.mean(arr))


def _std_or_none(rows: list[dict[str, Any]], key: str) -> float | None:
    arr = _extract_finite(rows, key)
    if arr.size < 2:
        return None
    return float(np.std(arr))


def _last_finite(rows: list[dict[str, Any]], key: str) -> float | None:
    for r in reversed(rows):
        v = r.get(key)
        if v is None or isinstance(v, bool):
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            return fv
    return None


def compute_breathing_mode_fft(
    time_ns: np.ndarray,
    signal: np.ndarray,
    *,
    t_start_us: float = 2.0,
    t_end_us: float = 10.0,
) -> dict[str, Any]:
    """Compute dominant oscillation frequency (kHz) and peak-to-peak modulation depth (%).

    Resamples the selected ``[t_start_us, t_end_us]`` window onto a uniform time grid,
    applies a weighted-mean-detrended Hann window, and locates the dominant positive-
    frequency spectral peak via zero-padded ``rfft`` with 3-point parabolic refinement.
    """

    t_arr = np.asarray(time_ns, dtype=np.float64)
    y_arr = np.asarray(signal, dtype=np.float64)
    if t_arr.shape != y_arr.shape or t_arr.ndim != 1:
        raise ValueError("time_ns and signal must be 1D arrays of equal length")

    t_start_ns = float(t_start_us) * 1.0e3
    t_end_ns = float(t_end_us) * 1.0e3
    mask = (
        np.isfinite(t_arr)
        & np.isfinite(y_arr)
        & (t_arr >= t_start_ns - 1.0e-9)
        & (t_arr <= t_end_ns + 1.0e-9)
    )
    t_sel = t_arr[mask]
    y_sel = y_arr[mask]

    if t_sel.size < 4:
        return {
            "n_samples": int(t_sel.size),
            "window_us": [float(t_sel[0] * 1e-3), float(t_sel[-1] * 1e-3)] if t_sel.size else None,
            "mean": float(np.mean(y_sel)) if t_sel.size else None,
            "min": float(np.min(y_sel)) if t_sel.size else None,
            "max": float(np.max(y_sel)) if t_sel.size else None,
            "dominant_freq_khz": None,
            "pp_mod_pct": None,
            "rms_mod_pct": None,
        }

    # Sort and deduplicate timestamps (keeping latest entry per unique timestamp).
    order = np.argsort(t_sel, kind="mergesort")
    t_sel = t_sel[order]
    y_sel = y_sel[order]
    _, rev_idx = np.unique(t_sel[::-1], return_index=True)
    keep_idx = np.sort((t_sel.size - 1) - rev_idx)
    t_sel = t_sel[keep_idx]
    y_sel = y_sel[keep_idx]

    if t_sel.size < 4 or float(t_sel[-1] - t_sel[0]) <= 0.0:
        return {
            "n_samples": int(t_sel.size),
            "window_us": [float(t_sel[0] * 1e-3), float(t_sel[-1] * 1e-3)],
            "mean": float(np.mean(y_sel)),
            "min": float(np.min(y_sel)),
            "max": float(np.max(y_sel)),
            "dominant_freq_khz": None,
            "pp_mod_pct": None,
            "rms_mod_pct": None,
        }

    t_s = t_sel * 1.0e-9
    n = int(t_s.size)
    t_uniform = np.linspace(t_s[0], t_s[-1], n, dtype=np.float64)
    y_uniform = np.interp(t_uniform, t_s, y_sel)
    dt_s = float((t_s[-1] - t_s[0]) / (n - 1))

    y_mean = float(np.mean(y_uniform))
    y_min = float(np.min(y_uniform))
    y_max = float(np.max(y_uniform))
    ptp = y_max - y_min

    if ptp <= 1.0e-15 * max(abs(y_mean), 1.0):
        return {
            "n_samples": n,
            "window_us": [round(float(t_sel[0] * 1e-3), 4), round(float(t_sel[-1] * 1e-3), 4)],
            "mean": y_mean,
            "min": y_min,
            "max": y_max,
            "dominant_freq_khz": 0.0,
            "pp_mod_pct": 0.0,
            "rms_mod_pct": 0.0,
        }

    pp_mod_pct = (100.0 * ptp / abs(y_mean)) if abs(y_mean) > 1.0e-15 else None
    rms_mod_pct = (100.0 * float(np.std(y_uniform)) / abs(y_mean)) if abs(y_mean) > 1.0e-15 else None

    win = np.hanning(n) if n >= 8 else np.ones(n, dtype=np.float64)
    w_sum = float(np.sum(win))
    weighted_mean = float(np.sum(y_uniform * win) / w_sum)
    y_win = (y_uniform - weighted_mean) * win

    n_fft = max(16384, 1 << (n * 16 - 1).bit_length())
    spec = np.abs(np.fft.rfft(y_win, n=n_fft))
    df_hz = 1.0 / (n_fft * dt_s)

    if spec.size <= 1:
        f_dom_khz = 0.0
    else:
        k_peak = 1 + int(np.argmax(spec[1:]))
        delta = 0.0
        if 1 <= k_peak < spec.size - 1:
            a = float(spec[k_peak - 1])
            b = float(spec[k_peak])
            c = float(spec[k_peak + 1])
            denom = a - 2.0 * b + c
            if abs(denom) > 1.0e-30:
                delta = float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))
        f_dom_khz = float((k_peak + delta) * df_hz * 1.0e-3)

    return {
        "n_samples": n,
        "window_us": [round(float(t_sel[0] * 1e-3), 4), round(float(t_sel[-1] * 1e-3), 4)],
        "mean": y_mean,
        "min": y_min,
        "max": y_max,
        "dominant_freq_khz": round(f_dom_khz, 3),
        "pp_mod_pct": round(pp_mod_pct, 3) if pp_mod_pct is not None else None,
        "rms_mod_pct": round(rms_mod_pct, 3) if rms_mod_pct is not None else None,
    }


def analyze_case_dir(
    case_dir: Path,
    *,
    steady_start_us: float = 5.0,
    steady_end_us: float = 10.0,
    fft_start_us: float = 2.0,
    fft_end_us: float = 10.0,
    wall_thickness_mm: float = WALL_THICKNESS_MM_DEFAULT,
) -> dict[str, Any]:
    """Analyze a single fetched case directory containing ``telemetry.jsonl``."""

    case_id = case_dir.name
    rows = load_telemetry_jsonl(case_dir / "telemetry.jsonl")
    status: dict[str, Any] = {}
    status_path = case_dir / "status.json"
    if status_path.is_file():
        try:
            loaded = json.loads(status_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                status = loaded
        except json.JSONDecodeError:
            status = {}

    snapshot: dict[str, Any] = {}
    snap_path = case_dir / "latest_snapshot.json"
    if snap_path.is_file():
        try:
            loaded_snap = json.loads(snap_path.read_text(encoding="utf-8"))
            if isinstance(loaded_snap, dict):
                snapshot = loaded_snap
        except json.JSONDecodeError:
            snapshot = {}

    if not rows:
        return {
            "case_id": case_id,
            "state": str(status.get("state", "missing")),
            "completed": False,
            "n_rows": 0,
            "max_time_us": 0.0,
            "steady_window_us": None,
            "window_fallback": True,
            "steady_state": {},
            "breathing_mode": {},
        }

    times_ns = np.asarray([float(r["time_ns"]) for r in rows], dtype=np.float64)
    max_time_us = float(times_ns[-1] * 1.0e-3)
    target_ns = float(status.get("target_ns", steady_end_us * 1.0e3))
    state_str = str(status.get("state", "completed" if max_time_us >= steady_end_us - 0.05 else "partial"))
    completed = state_str.lower() == "completed" or max_time_us >= (target_ns * 1.0e-3 - 0.05)

    # Select steady-state window [steady_start_us, steady_end_us]; fall back to final 25% if partial.
    steady_rows = [
        r
        for r in rows
        if steady_start_us * 1.0e3 - 1.0e-9 <= float(r["time_ns"]) <= steady_end_us * 1.0e3 + 1.0e-9
    ]
    window_fallback = False
    if not steady_rows:
        window_fallback = True
        k0 = max(0, int(len(rows) * 0.75))
        steady_rows = rows[k0:]

    actual_steady_win = [
        round(float(steady_rows[0]["time_ns"]) * 1.0e-3, 4),
        round(float(steady_rows[-1]["time_ns"]) * 1.0e-3, 4),
    ]

    thrust_mn = _mean_or_none(steady_rows, "thrust_mn")
    isp_s = _mean_or_none(steady_rows, "isp_s")
    i_anode_ma = _mean_or_none(steady_rows, "i_anode_ma")
    i_beam_ma = _mean_or_none(steady_rows, "i_beam_ma")
    div90_deg = _mean_or_none(steady_rows, "div90_deg")
    peak_te_ev = _mean_or_none(steady_rows, "peak_te_ev")
    ecdi_alpha_max_mean = _mean_or_none(steady_rows, "ecdi_alpha_max")
    ecdi_arr = _extract_finite(steady_rows, "ecdi_alpha_max")
    ecdi_alpha_max_peak = float(np.max(ecdi_arr)) if ecdi_arr.size else None
    v_anode_v = _mean_or_none(steady_rows, "v_anode_v")

    # Cumulative sputtering metrics: prefer final finite row in steady window, fallback to snapshot.
    sput_snap = snapshot.get("sputtering") if isinstance(snapshot.get("sputtering"), dict) else {}
    peak_erosion_mm_khr = _last_finite(steady_rows, "peak_erosion_mm_khr")
    if peak_erosion_mm_khr is None and isinstance(sput_snap.get("peak_erosion_mm_khr"), (int, float)):
        val = float(sput_snap["peak_erosion_mm_khr"])
        peak_erosion_mm_khr = val if math.isfinite(val) else None

    peak_erosion_z_mm = _last_finite(steady_rows, "peak_erosion_z_mm")
    if peak_erosion_z_mm is None and isinstance(sput_snap.get("peak_erosion_z_mm"), (int, float)):
        val = float(sput_snap["peak_erosion_z_mm"])
        peak_erosion_z_mm = val if math.isfinite(val) else None

    lifetime_hr = _last_finite(steady_rows, "lifetime_hr")
    if lifetime_hr is None and isinstance(sput_snap.get("lifetime_hr"), (int, float)):
        val = float(sput_snap["lifetime_hr"])
        lifetime_hr = val if math.isfinite(val) else None
    if lifetime_hr is None and peak_erosion_mm_khr is not None and peak_erosion_mm_khr > 0.0:
        lifetime_hr = float(wall_thickness_mm * 1000.0 / peak_erosion_mm_khr)

    sputter_material = None
    for r in reversed(steady_rows):
        if r.get("sputter_material"):
            sputter_material = str(r["sputter_material"])
            break
    if sputter_material is None and sput_snap.get("material"):
        sputter_material = str(sput_snap["material"])

    # Breathing-mode FFT over [fft_start_us, fft_end_us] on i_anode_ma(t) and thrust_mn(t).
    i_anode_pairs = [
        (float(r["time_ns"]), float(r["i_anode_ma"]))
        for r in rows
        if r.get("i_anode_ma") is not None and not isinstance(r.get("i_anode_ma"), bool)
    ]
    thrust_pairs = [
        (float(r["time_ns"]), float(r["thrust_mn"]))
        for r in rows
        if r.get("thrust_mn") is not None and not isinstance(r.get("thrust_mn"), bool)
    ]

    fft_i_anode = compute_breathing_mode_fft(
        np.asarray([p[0] for p in i_anode_pairs], dtype=np.float64),
        np.asarray([p[1] for p in i_anode_pairs], dtype=np.float64),
        t_start_us=fft_start_us,
        t_end_us=fft_end_us,
    )
    fft_thrust = compute_breathing_mode_fft(
        np.asarray([p[0] for p in thrust_pairs], dtype=np.float64),
        np.asarray([p[1] for p in thrust_pairs], dtype=np.float64),
        t_start_us=fft_start_us,
        t_end_us=fft_end_us,
    )

    steady_state: dict[str, Any] = {
        "n_rows": len(steady_rows),
        "thrust_mn": round(thrust_mn, 6) if thrust_mn is not None else None,
        "thrust_un": round(thrust_mn * 1000.0, 3) if thrust_mn is not None else None,
        "thrust_mn_std": round(s, 6) if (s := _std_or_none(steady_rows, "thrust_mn")) is not None else None,
        "isp_s": round(isp_s, 2) if isp_s is not None else None,
        "i_anode_ma": round(i_anode_ma, 4) if i_anode_ma is not None else None,
        "i_beam_ma": round(i_beam_ma, 4) if i_beam_ma is not None else None,
        "div90_deg": round(div90_deg, 2) if div90_deg is not None else None,
        "peak_te_ev": round(peak_te_ev, 2) if peak_te_ev is not None else None,
        "ecdi_alpha_max": round(ecdi_alpha_max_mean, 5) if ecdi_alpha_max_mean is not None else None,
        "ecdi_alpha_max_peak": round(ecdi_alpha_max_peak, 5) if ecdi_alpha_max_peak is not None else None,
        "v_anode_v": round(v_anode_v, 3) if v_anode_v is not None else None,
        "sputter_material": sputter_material,
        "peak_erosion_mm_khr": round(peak_erosion_mm_khr, 4) if peak_erosion_mm_khr is not None else None,
        "peak_erosion_z_mm": round(peak_erosion_z_mm, 3) if peak_erosion_z_mm is not None else None,
        "lifetime_hr": round(lifetime_hr, 1) if lifetime_hr is not None else None,
    }

    return {
        "case_id": case_id,
        "state": state_str,
        "completed": completed,
        "n_rows": len(rows),
        "step": int(rows[-1].get("step", status.get("step", 0))),
        "steps_per_s": round(float(status.get("steps_per_s", rows[-1].get("steps_per_s", 0.0))), 2),
        "max_time_us": round(max_time_us, 4),
        "steady_window_us": actual_steady_win,
        "window_fallback": window_fallback,
        "steady_state": steady_state,
        "breathing_mode": {
            "i_anode_ma": fft_i_anode,
            "thrust_mn": fft_thrust,
        },
    }


def analyze_sweep_directory(
    results_dir: Path,
    *,
    steady_start_us: float = 5.0,
    steady_end_us: float = 10.0,
    fft_start_us: float = 2.0,
    fft_end_us: float = 10.0,
    wall_thickness_mm: float = WALL_THICKNESS_MM_DEFAULT,
) -> dict[str, Any]:
    """Analyze all case subdirectories under ``results_dir``."""

    root = Path(results_dir)
    if not root.exists():
        raise FileNotFoundError(f"Results directory not found: {root}")

    case_dirs = sorted(
        p for p in root.iterdir()
        if p.is_dir() and ((p / "telemetry.jsonl").is_file() or (p / "status.json").is_file())
    )
    cases = [
        analyze_case_dir(
            cdir,
            steady_start_us=steady_start_us,
            steady_end_us=steady_end_us,
            fft_start_us=fft_start_us,
            fft_end_us=fft_end_us,
            wall_thickness_mm=wall_thickness_mm,
        )
        for cdir in case_dirs
    ]
    n_completed = sum(1 for c in cases if c.get("completed"))
    return {
        "results_dir": root.as_posix(),
        "steady_window_us": [float(steady_start_us), float(steady_end_us)],
        "fft_window_us": [float(fft_start_us), float(fft_end_us)],
        "wall_thickness_mm": float(wall_thickness_mm),
        "cases_total": len(cases),
        "cases_completed": n_completed,
        "cases": cases,
    }


def _fmt(val: float | None, spec: str, suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:{spec}}{suffix}"


def format_markdown_report(summary: dict[str, Any]) -> str:
    """Render a clean GitHub-flavored Markdown report with steady-state and FFT tables."""

    sw0, sw1 = summary["steady_window_us"]
    fw0, fw1 = summary["fft_window_us"]
    cases: list[dict[str, Any]] = summary.get("cases", [])

    lines: list[str] = [
        f"## 10 µs SOTA Sweep Analysis (`{summary['cases_completed']}/{summary['cases_total']}` completed)",
        "",
        f"### Late Steady-State Propulsion, Plasma & Sputtering (`{sw0:g}–{sw1:g} µs`)",
        "",
        "| Case | Status (`t_max`) | Thrust (µN) | Isp (s) | I_anode (mA) | I_beam (mA) | div90 (°) | peak T_e (eV) | α_ECDI,max | V_anode (V) | Peak Erosion (`mm/khr` @ `z_mm`) | 1 mm Lifetime (hr) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in cases:
        ss = c.get("steady_state", {})
        status_tag = f"{c.get('state', '?')} ({c.get('max_time_us', 0.0):.2f} µs)"
        if c.get("window_fallback"):
            status_tag += " *"
        er_rate = ss.get("peak_erosion_mm_khr")
        er_z = ss.get("peak_erosion_z_mm")
        if er_rate is not None and er_z is not None:
            er_str = f"{er_rate:.3f} @ {er_z:.2f} mm"
        elif er_rate is not None:
            er_str = f"{er_rate:.3f}"
        else:
            er_str = "-"
        life_val = ss.get("lifetime_hr")
        life_str = f"{life_val:,.0f}" if isinstance(life_val, (int, float)) and math.isfinite(life_val) else "-"
        lines.append(
            f"| `{c['case_id']}` | {status_tag} "
            f"| {_fmt(ss.get('thrust_un'), '.2f')} "
            f"| {_fmt(ss.get('isp_s'), '.1f')} "
            f"| {_fmt(ss.get('i_anode_ma'), '.2f')} "
            f"| {_fmt(ss.get('i_beam_ma'), '.2f')} "
            f"| {_fmt(ss.get('div90_deg'), '.1f')} "
            f"| {_fmt(ss.get('peak_te_ev'), '.1f')} "
            f"| {_fmt(ss.get('ecdi_alpha_max'), '.4f')} "
            f"| {_fmt(ss.get('v_anode_v'), '.2f')} "
            f"| {er_str} "
            f"| {life_str} |"
        )

    lines.extend([
        "",
        f"### Breathing-Mode FFT & Modulation Depth (`{fw0:g}–{fw1:g} µs`)",
        "",
        "| Case | I_anode f_dom (kHz) | I_anode p-p Mod (%) | Thrust f_dom (kHz) | Thrust p-p Mod (%) | FFT Samples |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for c in cases:
        bm = c.get("breathing_mode", {})
        ia = bm.get("i_anode_ma", {})
        th = bm.get("thrust_mn", {})
        n_samp = ia.get("n_samples", 0)
        lines.append(
            f"| `{c['case_id']}` "
            f"| {_fmt(ia.get('dominant_freq_khz'), '.1f')} "
            f"| {_fmt(ia.get('pp_mod_pct'), '.1f')} "
            f"| {_fmt(th.get('dominant_freq_khz'), '.1f')} "
            f"| {_fmt(th.get('pp_mod_pct'), '.1f')} "
            f"| {n_samp} |"
        )

    if any(c.get("window_fallback") for c in cases):
        lines.extend([
            "",
            "*`*` Case has not yet reached steady-state window start; metrics computed over final 25% of available telemetry.*",
        ])
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze fetched 10 us SOTA GCP sweep telemetry")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Directory containing per-case fetched subdirectories (default: {DEFAULT_RESULTS_DIR})",
    )
    parser.add_argument("--steady-start-us", type=float, default=5.0, help="Steady-state window start in us (default: 5.0)")
    parser.add_argument("--steady-end-us", type=float, default=10.0, help="Steady-state window end in us (default: 10.0)")
    parser.add_argument("--fft-start-us", type=float, default=2.0, help="Breathing-mode FFT window start in us (default: 2.0)")
    parser.add_argument("--fft-end-us", type=float, default=10.0, help="Breathing-mode FFT window end in us (default: 10.0)")
    parser.add_argument("--wall-thickness-mm", type=float, default=WALL_THICKNESS_MM_DEFAULT, help="Wall thickness in mm for breakthrough lifetime fallback")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to write structured summary JSON")
    parser.add_argument("--out-md", type=Path, default=None, help="Optional path to write Markdown report")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = analyze_sweep_directory(
        args.results_dir,
        steady_start_us=args.steady_start_us,
        steady_end_us=args.steady_end_us,
        fft_start_us=args.fft_start_us,
        fft_end_us=args.fft_end_us,
        wall_thickness_mm=args.wall_thickness_mm,
    )
    md = format_markdown_report(summary)
    print(md, end="")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
