"""Pipeline stages. Importing this package registers them with core.pipeline (order: core.pipeline.ORDER)."""

from . import ingest, intrinsics, segment, matte, smooth, track, priors, cameras, export, report  # noqa: F401
