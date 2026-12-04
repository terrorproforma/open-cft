#!/usr/bin/env python3
"""Live GCP + Local MDO Campaign Viewer HTTP Server (stdlib-only).

Serves the zero-CDN ``MDO/viewer/mdo_dashboard.html`` mission-control UI and
live JSON endpoints over ``http.server.ThreadingHTTPServer``:
  * ``GET  /``                            — Self-contained MDO dashboard UI
  * ``GET  /api/campaigns``               — Discovered GCS + local campaigns
  * ``GET  /api/snapshot?campaign=<id>``  — Live campaign snapshot JSON
  * ``GET  /api/preview/<design_id>?campaign=<id>`` — 2D plasma field preview JSON
  * ``POST /api/refresh?campaign=<id>``   — Trigger immediate GCS rsync refresh

In Live GCS mode, a background daemon thread runs lightweight
``gcloud storage rsync`` every ``--poll-s`` seconds, excluding ``episodes/`` and
``*.npz`` so live UI polling stays fast (< 2s per sync).

Usage:
  python MDO/scripts/serve_viewer.py ^
      [--local-dir <dir>] ^
      [--gcs-bucket opencft-runs-853160588996] ^
      [--campaign <id>] ^
      [--port 8765] ^
      [--poll-s 15] ^
      [--no-browser]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
MDO_ROOT = SCRIPTS_DIR.parent
REPO_ROOT = MDO_ROOT.parent
DASHBOARD_HTML = MDO_ROOT / "viewer" / "mdo_dashboard.html"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(MDO_ROOT) not in sys.path:
    sys.path.insert(0, str(MDO_ROOT))

from build_viewer_snapshot import (  # noqa: E402
    _iso_utc,
    _safe_read_json,
    build_campaign_snapshot,
    is_safe_design_id,
    load_design_preview,
)

# Aligned with modern/scripts/gcp_fanout.py
GCLOUD_CMD_WINDOWS = Path(r"F:/weldsim-gu/tools/gcloud/google-cloud-sdk/bin/gcloud.cmd")
GCP_PROJECT = "airy-semiotics-515102-i1"
GCS_BUCKET = "opencft-runs-853160588996"


def _resolve_gcloud_cmd() -> str | None:
    if os.name == "nt":
        if GCLOUD_CMD_WINDOWS.is_file():
            return str(GCLOUD_CMD_WINDOWS)
        found = shutil.which("gcloud.cmd") or shutil.which("gcloud")
        return found
    return shutil.which("gcloud")


def _gcloud_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    env["CLOUDSDK_STORAGE_PROCESS_COUNT"] = "1"
    env["CLOUDSDK_STORAGE_THREAD_COUNT"] = "2"
    return env


def _run_gcloud(gcloud_cmd: str, args: list[str], *, timeout_s: int = 45) -> str:
    cmd = [gcloud_cmd, *args]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_gcloud_env(),
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True,
                check=False,
            )
        else:
            proc.kill()
        raise RuntimeError(f"gcloud timed out after {timeout_s}s: {' '.join(args)}") from None
    if proc.returncode != 0:
        raise RuntimeError(f"gcloud failed (rc={proc.returncode}): {stderr.strip() or stdout.strip()}")
    return stdout.strip()


def _looks_like_campaign_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any(
        (
            (path / "plan.json").is_file(),
            (path / "results").is_dir(),
            (path / "status").is_dir(),
            (path / "previews").is_dir(),
            (path / "episodes").is_dir(),
        )
    )


def _discover_local_campaigns(local_dir: Path | None) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    if local_dir is None or not local_dir.exists():
        return found

    candidates: list[Path] = []
    if _looks_like_campaign_dir(local_dir):
        candidates.append(local_dir)
    if local_dir.is_dir():
        try:
            for child in sorted(local_dir.iterdir()):
                if child.is_dir() and not child.name.startswith(".") and _looks_like_campaign_dir(child):
                    candidates.append(child)
        except OSError:
            pass

    for cdir in candidates:
        plan = _safe_read_json(cdir / "plan.json")
        cid = str(plan.get("campaign_id")) if isinstance(plan, dict) and plan.get("campaign_id") else cdir.name
        key = cid
        if key in found:
            key = f"{cid}__local"
        found[key] = {
            "key": key,
            "campaign_id": cid,
            "source": "local",
            "gcs_uri": str(plan.get("gcs_uri") or "") if isinstance(plan, dict) else "",
            "local_path": cdir.resolve(),
        }
    return found


class CampaignRegistry:
    """Thread-safe campaign discovery, lightweight GCS rsync cache, and snapshot builder."""

    def __init__(
        self,
        *,
        local_dir: Path | None,
        gcs_bucket: str | None,
        gcs_prefix: str = "mdo",
        default_campaign: str | None = None,
        cache_dir: Path | None = None,
        poll_s: float = 15.0,
    ) -> None:
        self.local_dir = local_dir.resolve() if local_dir is not None else None
        self.gcs_bucket = (gcs_bucket or "").strip()
        self.gcs_prefix = gcs_prefix.strip("/")
        self.requested_campaign = (default_campaign or "").strip() or None
        self.poll_s = max(2.0, float(poll_s))

        self.gcloud_cmd = _resolve_gcloud_cmd() if self.gcs_bucket else None
        self.gcs_enabled = bool(self.gcs_bucket and self.gcloud_cmd)

        if cache_dir is not None:
            self.cache_dir = cache_dir.resolve()
        else:
            bucket_slug = self.gcs_bucket or "local"
            self.cache_dir = Path(tempfile.gettempdir()) / "graphic_mdo_viewer_cache" / bucket_slug
        if self.gcs_enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._gcs_campaigns: dict[str, dict[str, Any]] = {}
        self._active_campaign: str | None = self.requested_campaign
        self._last_discovery_at: str | None = None
        self._last_sync_at: dict[str, str] = {}
        self._sync_errors: dict[str, str] = {}
        self._discovery_error: str | None = None
        self._sync_in_progress: bool = False

        if self.gcs_enabled and self.requested_campaign:
            self._register_gcs_campaign_locked(self.requested_campaign)

    def _gcs_uri_for(self, campaign_id: str) -> str:
        if self.gcs_prefix:
            return f"gs://{self.gcs_bucket}/{self.gcs_prefix}/{campaign_id}"
        return f"gs://{self.gcs_bucket}/{campaign_id}"

    def _gcs_root_uri(self) -> str:
        if self.gcs_prefix:
            return f"gs://{self.gcs_bucket}/{self.gcs_prefix}/"
        return f"gs://{self.gcs_bucket}/"

    def _register_gcs_campaign_locked(self, campaign_id: str) -> dict[str, Any]:
        cid = campaign_id.strip("/")
        if cid not in self._gcs_campaigns:
            cdir = self.cache_dir / cid
            self._gcs_campaigns[cid] = {
                "key": cid,
                "campaign_id": cid,
                "source": "gcs",
                "gcs_uri": self._gcs_uri_for(cid),
                "local_path": cdir,
            }
        return self._gcs_campaigns[cid]

    def start(self) -> None:
        if not self.gcs_enabled:
            return
        self._thread = threading.Thread(target=self._poll_loop, name="mdo-gcs-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def trigger_refresh(self, campaign_key: str | None = None) -> None:
        with self._lock:
            if campaign_key:
                self._active_campaign = campaign_key
        self._wake_event.set()

    def _poll_loop(self) -> None:
        last_discovery_ts = 0.0
        while not self._stop_event.is_set():
            now = time.time()
            # Re-list GCS bucket campaigns every 2 poll cycles (or on explicit wake)
            if now - last_discovery_ts >= max(self.poll_s * 2.0, 20.0) or last_discovery_ts == 0.0:
                self._discover_gcs_campaigns()
                last_discovery_ts = time.time()

            # Sync active GCS campaign (or requested / first discovered)
            target_id = self._pick_gcs_sync_target()
            if target_id:
                self._sync_gcs_campaign(target_id)

            woke = self._wake_event.wait(timeout=self.poll_s)
            if woke:
                self._wake_event.clear()
                last_discovery_ts = 0.0  # force discovery on explicit manual refresh

    def _pick_gcs_sync_target(self) -> str | None:
        with self._lock:
            if self._active_campaign and self._active_campaign in self._gcs_campaigns:
                return self._active_campaign
            if self.requested_campaign and self.requested_campaign in self._gcs_campaigns:
                return self.requested_campaign
            if self._gcs_campaigns:
                # Prefer newest-looking campaign ID lexicographically (timestamps sort descending)
                return sorted(self._gcs_campaigns.keys(), reverse=True)[0]
            return None

    def _discover_gcs_campaigns(self) -> None:
        if not self.gcs_enabled or not self.gcloud_cmd:
            return
        root_uri = self._gcs_root_uri()
        try:
            out = _run_gcloud(self.gcloud_cmd, ["storage", "ls", root_uri], timeout_s=30)
            discovered: list[str] = []
            for line in out.splitlines():
                line = line.strip()
                if not line or not line.startswith("gs://"):
                    continue
                if not line.endswith("/"):
                    continue
                rel = line[len(root_uri) :].strip("/")
                if rel and "/" not in rel:
                    discovered.append(rel)
            with self._lock:
                for cid in discovered:
                    self._register_gcs_campaign_locked(cid)
                if self.requested_campaign:
                    self._register_gcs_campaign_locked(self.requested_campaign)
                self._last_discovery_at = _iso_utc()
                self._discovery_error = None
        except Exception as exc:
            with self._lock:
                self._discovery_error = str(exc)
                self._last_discovery_at = _iso_utc()

    def _sync_gcs_campaign(self, campaign_id: str) -> bool:
        if not self.gcs_enabled or not self.gcloud_cmd:
            return False
        with self._lock:
            entry = self._register_gcs_campaign_locked(campaign_id)
            gcs_uri = str(entry["gcs_uri"])
            local_dir = Path(entry["local_path"])
            self._sync_in_progress = True

        local_dir.mkdir(parents=True, exist_ok=True)
        try:
            # Exclude episodes/ and *.npz so live UI polling stays < 2s.
            # Comma-separated regexes avoid '|' and '^' cmd.exe metacharacters on Windows.
            _run_gcloud(
                self.gcloud_cmd,
                [
                    "storage",
                    "rsync",
                    "-r",
                    "--exclude=episodes/.*,.*\\.npz$",
                    gcs_uri,
                    str(local_dir),
                ],
                timeout_s=45,
            )
            with self._lock:
                self._last_sync_at[campaign_id] = _iso_utc()
                self._sync_errors.pop(campaign_id, None)
                self._sync_in_progress = False
            return True
        except Exception as exc:
            with self._lock:
                self._sync_errors[campaign_id] = str(exc)
                self._sync_in_progress = False
            return False

    def _combined_campaigns(self) -> dict[str, dict[str, Any]]:
        local_map = _discover_local_campaigns(self.local_dir)
        combined: dict[str, dict[str, Any]] = {}
        with self._lock:
            for k, v in self._gcs_campaigns.items():
                combined[k] = dict(v)
        for k, v in local_map.items():
            if k in combined:
                alt = f"local:{v['campaign_id']}"
                v_copy = dict(v)
                v_copy["key"] = alt
                combined[alt] = v_copy
            else:
                combined[k] = dict(v)
        return combined

    def resolve_campaign(self, requested: str | None) -> dict[str, Any] | None:
        combined = self._combined_campaigns()
        if requested:
            if requested in combined:
                return combined[requested]
            for entry in combined.values():
                if entry["campaign_id"] == requested:
                    return entry
            # If user explicitly asked for an unseen GCS campaign id, register it on the fly
            if self.gcs_enabled and is_safe_design_id(requested):
                with self._lock:
                    entry = dict(self._register_gcs_campaign_locked(requested))
                return entry
            return None

        if self.requested_campaign:
            if self.requested_campaign in combined:
                return combined[self.requested_campaign]
            for entry in combined.values():
                if entry["campaign_id"] == self.requested_campaign:
                    return entry

        if not combined:
            return None
        # Prefer active campaign if valid, else newest GCS, else first local
        with self._lock:
            if self._active_campaign and self._active_campaign in combined:
                return combined[self._active_campaign]
        gcs_keys = sorted((k for k, v in combined.items() if v["source"] == "gcs"), reverse=True)
        if gcs_keys:
            return combined[gcs_keys[0]]
        return combined[sorted(combined.keys())[0]]

    def list_campaigns_payload(self) -> dict[str, Any]:
        combined = self._combined_campaigns()
        default_entry = self.resolve_campaign(None)
        items: list[dict[str, Any]] = []

        for key in sorted(combined.keys(), key=lambda k: (0 if combined[k]["source"] == "gcs" else 1, k), reverse=False):
            entry = combined[key]
            cdir = Path(entry["local_path"])
            plan = _safe_read_json(cdir / "plan.json") if cdir.exists() else None
            problem = str(plan.get("problem")) if isinstance(plan, dict) and plan.get("problem") else "unknown"
            fidelity = str(plan.get("fidelity")) if isinstance(plan, dict) and plan.get("fidelity") else "tier0"
            n_planned = len(plan.get("designs") or []) if isinstance(plan, dict) else 0
            n_results = (
                sum(1 for p in (cdir / "results").glob("*.json") if not p.name.endswith(".tmp.json"))
                if (cdir / "results").is_dir()
                else 0
            )
            with self._lock:
                last_sync = self._last_sync_at.get(entry["campaign_id"])
                sync_err = self._sync_errors.get(entry["campaign_id"])
            items.append(
                {
                    "key": entry["key"],
                    "campaign_id": entry["campaign_id"],
                    "source": entry["source"],
                    "gcs_uri": entry["gcs_uri"],
                    "local_path": str(cdir),
                    "problem": problem,
                    "fidelity": fidelity,
                    "total_planned": max(n_planned, n_results),
                    "completed_count": n_results,
                    "last_sync_at": last_sync,
                    "sync_error": sync_err,
                }
            )

        with self._lock:
            return {
                "default_campaign": default_entry["key"] if default_entry else None,
                "gcs_bucket": self.gcs_bucket,
                "gcs_prefix": self.gcs_prefix,
                "gcs_enabled": self.gcs_enabled,
                "poll_s": self.poll_s,
                "last_discovery_at": self._last_discovery_at,
                "discovery_error": self._discovery_error,
                "sync_in_progress": self._sync_in_progress,
                "campaigns": items,
            }

    def get_snapshot(self, campaign_key: str | None, *, force_sync: bool = False) -> dict[str, Any]:
        entry = self.resolve_campaign(campaign_key)
        if entry is None:
            return {
                "schema_version": 1,
                "campaign_id": campaign_key or "none",
                "source": "gcs" if self.gcs_enabled else "local",
                "gcs_uri": self._gcs_root_uri() if self.gcs_enabled else "",
                "updated_at": _iso_utc(),
                "problem": "none",
                "fidelity": "tier0",
                "space": {"name": "none", "variables": [], "objectives": [], "constraints": [], "metadata": {}},
                "counts": {
                    "total_planned": 0,
                    "completed_ok": 0,
                    "completed_error": 0,
                    "in_progress": 0,
                    "queued": 0,
                    "feasible": 0,
                    "pareto_count": 0,
                    "surrogate_episodes": 0,
                },
                "hypervolume": 0.0,
                "mean_wall_s": 0.0,
                "est_spot_usd": 0.0,
                "shards": [],
                "designs": [],
                "sync_meta": {
                    "gcs_enabled": self.gcs_enabled,
                    "sync_in_progress": self._sync_in_progress,
                    "discovery_error": self._discovery_error,
                    "message": "No campaigns found yet. Pass --local-dir or launch a GCS MDO campaign.",
                },
            }

        cid = str(entry["campaign_id"])
        with self._lock:
            self._active_campaign = entry["key"]
            already_synced = cid in self._last_sync_at

        if entry["source"] == "gcs" and self.gcs_enabled:
            if force_sync or not already_synced:
                # Kick background sync immediately; wait briefly only on very first cold sync
                if not already_synced and not Path(entry["local_path"]).exists():
                    self._sync_gcs_campaign(cid)
                else:
                    self._wake_event.set()

        cdir = Path(entry["local_path"])
        cdir.mkdir(parents=True, exist_ok=True)
        snap = build_campaign_snapshot(
            cdir,
            campaign_id=cid,
            source=str(entry["source"]),
            gcs_uri=str(entry["gcs_uri"]),
        )
        with self._lock:
            snap["sync_meta"] = {
                "campaign_key": entry["key"],
                "local_path": str(cdir),
                "gcs_enabled": self.gcs_enabled,
                "sync_in_progress": self._sync_in_progress,
                "last_sync_at": self._last_sync_at.get(cid),
                "sync_error": self._sync_errors.get(cid),
                "discovery_error": self._discovery_error,
                "poll_s": self.poll_s,
            }
        return snap

    def get_preview(self, campaign_key: str | None, design_id: str) -> dict[str, Any] | None:
        if not is_safe_design_id(design_id):
            return None
        entry = self.resolve_campaign(campaign_key)
        if entry is None:
            return None
        cdir = Path(entry["local_path"])
        preview = load_design_preview(cdir, design_id)
        if preview is not None:
            return preview

        # On-demand single-file GCS fetch if preview hasn't arrived in latest rsync yet
        if entry["source"] == "gcs" and self.gcs_enabled and self.gcloud_cmd:
            remote_prev = f"{entry['gcs_uri']}/previews/{design_id}.json"
            local_prev = cdir / "previews" / f"{design_id}.json"
            local_prev.parent.mkdir(parents=True, exist_ok=True)
            try:
                _run_gcloud(self.gcloud_cmd, ["storage", "cp", remote_prev, str(local_prev)], timeout_s=20)
                return load_design_preview(cdir, design_id)
            except Exception:
                return None
        return None


def _make_handler(registry: CampaignRegistry) -> type[BaseHTTPRequestHandler]:
    class MDOViewerHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output concise; suppress noisy per-poll 200 logs unless error
            status = str(args[1]) if len(args) > 1 else ""
            if status.startswith(("4", "5")):
                sys.stderr.write(f"[mdo-viewer] {self.address_string()} - {format % args}\n")

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: Any) -> None:
            data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", data)

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            campaign = (qs.get("campaign") or [None])[0]
            if parsed.path == "/api/refresh":
                registry.trigger_refresh(campaign)
                self._send_json(HTTPStatus.OK, {"triggered": True, "campaign": campaign, "at": _iso_utc()})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {parsed.path}"})

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            campaign = (qs.get("campaign") or [None])[0]

            if path in ("/", "/index.html", "/mdo_dashboard.html"):
                if not DASHBOARD_HTML.is_file():
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Missing UI file: {DASHBOARD_HTML}"})
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    DASHBOARD_HTML.read_bytes(),
                )
                return

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "at": _iso_utc(), "gcs_enabled": registry.gcs_enabled})
                return

            if path == "/api/campaigns":
                self._send_json(HTTPStatus.OK, registry.list_campaigns_payload())
                return

            if path == "/api/refresh":
                registry.trigger_refresh(campaign)
                self._send_json(HTTPStatus.OK, {"triggered": True, "campaign": campaign, "at": _iso_utc()})
                return

            if path == "/api/snapshot":
                force = (qs.get("force") or ["0"])[0] in ("1", "true", "yes")
                snap = registry.get_snapshot(campaign, force_sync=force)
                self._send_json(HTTPStatus.OK, snap)
                return

            if path.startswith("/api/preview/"):
                raw_did = urllib.parse.unquote(path[len("/api/preview/") :]).strip("/")
                if not is_safe_design_id(raw_did):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid design_id"})
                    return
                preview = registry.get_preview(campaign, raw_did)
                if preview is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Preview not available for {raw_did}"})
                    return
                self._send_json(HTTPStatus.OK, preview)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

    return MDOViewerHandler


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve the live GraPHIC GCP & Local MDO Campaign Viewer over localhost."
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Optional local MDO campaign directory (or parent folder containing multiple campaigns).",
    )
    parser.add_argument(
        "--gcs-bucket",
        type=str,
        default=GCS_BUCKET,
        help=f"GCS bucket containing mdo/<campaign_id>/ runs (default: {GCS_BUCKET}; pass '' with --no-gcs for local-only).",
    )
    parser.add_argument(
        "--gcs-prefix",
        type=str,
        default="mdo",
        help="Object prefix inside the GCS bucket (default: mdo).",
    )
    parser.add_argument(
        "--no-gcs",
        action="store_true",
        help="Disable GCS discovery/rsync and serve strictly from --local-dir.",
    )
    parser.add_argument(
        "--campaign",
        type=str,
        default=None,
        help="Default campaign_id to select and prioritize for live syncing.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional local cache directory for lightweight GCS rsync metadata.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="HTTP port to bind (default: 8765).",
    )
    parser.add_argument(
        "--poll-s",
        type=float,
        default=15.0,
        help="Background GCS rsync interval in seconds (default: 15).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the dashboard in the default web browser.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    gcs_bucket = "" if args.no_gcs else (args.gcs_bucket or "").strip()

    registry = CampaignRegistry(
        local_dir=args.local_dir,
        gcs_bucket=gcs_bucket,
        gcs_prefix=args.gcs_prefix,
        default_campaign=args.campaign,
        cache_dir=args.cache_dir,
        poll_s=args.poll_s,
    )

    if args.local_dir is None and not registry.gcs_enabled:
        print(
            "[mdo-viewer] Warning: GCS polling disabled or gcloud not found, and no --local-dir specified.",
            file=sys.stderr,
        )

    handler_cls = _make_handler(registry)
    server = ThreadingHTTPServer((args.host, int(args.port)), handler_cls)
    registry.start()

    url = f"http://{args.host}:{args.port}/"
    mode_bits: list[str] = []
    if registry.gcs_enabled:
        mode_bits.append(f"GCS=gs://{registry.gcs_bucket}/{registry.gcs_prefix}/ (poll {registry.poll_s:.0f}s)")
    if registry.local_dir is not None:
        mode_bits.append(f"LOCAL={registry.local_dir}")
    mode_desc = " + ".join(mode_bits) if mode_bits else "idle"

    print(f"[mdo-viewer] Serving GraPHIC MDO Mission Control at {url}")
    print(f"[mdo-viewer] Sources: {mode_desc}")
    if registry.gcs_enabled:
        print(f"[mdo-viewer] GCS sync cache: {registry.cache_dir}")
    print("[mdo-viewer] Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[mdo-viewer] Shutting down...")
    finally:
        registry.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
