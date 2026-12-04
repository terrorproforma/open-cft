"""GCP Vertex AI Spot GPU fan-out engine for GraPHIC MDO campaigns."""

from .campaign_launcher import (
    GCLOUD_CMD,
    GCP_PROJECT,
    GCS_BUCKET,
    GPU_SPECS,
    IMAGE_DIGEST,
    VERTEX_LABELS,
    VERTEX_LABELS_DICT,
    build_code_tarball,
    cancel_campaign,
    check_status,
    fetch_campaign,
    package_and_upload_code,
    submit_campaign,
)
from .worker import (
    PREVIEW_CHANNELS,
    PREVIEW_MAX_R,
    PREVIEW_MAX_Z,
    build_preview_payload,
    downsample_2d,
    run_shard,
)

__all__ = [
    "GCLOUD_CMD",
    "GCP_PROJECT",
    "GCS_BUCKET",
    "GPU_SPECS",
    "IMAGE_DIGEST",
    "PREVIEW_CHANNELS",
    "PREVIEW_MAX_R",
    "PREVIEW_MAX_Z",
    "VERTEX_LABELS",
    "VERTEX_LABELS_DICT",
    "build_code_tarball",
    "build_preview_payload",
    "cancel_campaign",
    "check_status",
    "downsample_2d",
    "fetch_campaign",
    "package_and_upload_code",
    "run_shard",
    "submit_campaign",
]
