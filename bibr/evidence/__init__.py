"""Post-extraction evidence tools over finished bibr exports.

This package reads saved v13 exports (JSON, ``.bibr`` archives, Parquet tables,
or in-memory :class:`~bibr.api.Result` / ``dict`` objects) and produces
auditable addresses, visual PDF crops, and compact verification views without
changing the export schema or importing ``bibr.pipeline`` or ``bibr.document``.
"""
