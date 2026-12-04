#!/usr/bin/env python3
"""CLI entrypoint for launching, monitoring, and fetching GCP Spot GPU MDO campaigns.

Examples:
  python MDO/scripts/launch_gcp_mdo.py submit --plan out/plan.json --gpu a100 --shards 8 --region us-central1 --timeout-s 7200 --dry-run
  python MDO/scripts/launch_gcp_mdo.py status --manifest out/campaign_gcp_manifest.json
  python MDO/scripts/launch_gcp_mdo.py fetch  --manifest out/campaign_gcp_manifest.json --out-dir out/campaign_data
"""

from __future__ import annotations

import sys
from pathlib import Path

MDO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MDO_ROOT.parent
for _p in (MDO_ROOT, REPO_ROOT / "modern" / "src", REPO_ROOT / "modern"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from gcp.campaign_launcher import build_arg_parser, main

__all__ = ["build_arg_parser", "main"]

if __name__ == "__main__":
    main()
