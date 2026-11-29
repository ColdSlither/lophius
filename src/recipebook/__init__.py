"""recipebook: per-model recipe records for the fleet.

A dependency-free data layer (standard library + PyYAML only): identity, provenance,
how a model was made, what it measured, what we learned. The Lophius workbench imports
this for its registry UI, while the CLI runs without loading the workbench's heavy
dependencies (panel, torch, transformers).

Records are YAML files at ``<repo>/recipes/<id>.yaml`` validated against
``<repo>/schema/registry.schema.json``.
"""

from .registry import (  # noqa: F401
    DEFAULT_RECIPES_DIR,
    REPO_ROOT,
    SCHEMA_PATH,
    Record,
    get,
    iter_records,
    load_all,
    load_record,
    validate,
)

__all__ = [
    "DEFAULT_RECIPES_DIR",
    "REPO_ROOT",
    "SCHEMA_PATH",
    "Record",
    "get",
    "iter_records",
    "load_all",
    "load_record",
    "validate",
]
