"""Model registry: per-model recipe records.

One record = one model artifact: identity, provenance, how it was made, what it
measured, what we learned, and the exact commands to reproduce it.

Records are YAML files at ``<repo>/recipes/<id>.yaml`` and are validated against
``<repo>/schema/registry.schema.json``.

Depends on nothing but the standard library and PyYAML, so it imports without
torch/panel. The Lophius workbench uses these same :class:`Record` objects for its
registry GUI.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

# src/recipebook/registry.py -> src/recipebook -> src -> repo root
REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schema" / "registry.schema.json"
DEFAULT_RECIPES_DIR = REPO_ROOT / "recipes"

ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class Record:
    """One parsed registry record."""

    id: str
    path: Path
    data: dict

    @property
    def title(self) -> str:
        return self.data.get("title") or self.id

    @property
    def family(self) -> str:
        return self.data.get("family", "")

    @property
    def params_b(self):
        return self.data.get("params_b")

    @property
    def tags(self) -> list:
        return list(self.data.get("tags") or [])

    @property
    def techniques(self) -> list:
        return list(self.data.get("techniques") or [])

    @property
    def metrics(self) -> list:
        return list(self.data.get("metrics") or [])

    @property
    def lessons(self) -> list:
        return list(self.data.get("lessons") or [])

    @property
    def parents(self) -> list:
        return list(self.data.get("parents") or [])

    def headline_metric(self) -> str:
        """Prefer a before/after pair; otherwise report the first single value."""
        for m in self.metrics:
            if m.get("before") is not None and m.get("after") is not None:
                unit = m.get("unit", "")
                suffix = "" if unit in ("", "count") else f" {unit}"
                return f"{m['name']}: {m['before']} -> {m['after']}{suffix}"
        for m in self.metrics:
            unit = m.get("unit", "")
            suffix = "" if unit in ("", "count") else f" {unit}"
            if m.get("after") is not None:
                return f"{m['name']}: {m['after']}{suffix}"
            if m.get("before") is not None:
                return f"{m['name']}: {m['before']}{suffix}"
        return "-"

    def one_line(self) -> str:
        pb = f"{self.params_b:g}B" if isinstance(self.params_b, (int, float)) else "-"
        return f"{self.id}  {pb}  {self.family}  {self.headline_metric()}"


def _structural_errors(rid: str, data: dict) -> list:
    errs = []
    if not ID_RE.match(rid):
        errs.append(f"id '{rid}' does not match {ID_RE.pattern}")
    for key in ("id", "family", "artifacts"):
        if key not in data:
            errs.append(f"missing required key '{key}'")
    if data.get("id") and data["id"] != rid:
        errs.append(f"id '{data['id']}' does not match filename '{rid}'")
    files = (data.get("artifacts") or {}).get("files")
    if not isinstance(files, list) or not files:
        errs.append("artifacts.files must be a non-empty list")
    else:
        for f in files:
            if not isinstance(f, dict) or "path" not in f or "sha256" not in f:
                errs.append("each artifact file needs 'path' and 'sha256'")
                continue
            if not SHA_RE.match(str(f["sha256"])):
                errs.append(f"bad sha256 for {f.get('path')}")
    return errs


def validate(record: Record, schema_path: Path | str = SCHEMA_PATH) -> list:
    """Structural checks always; full JSON Schema too when jsonschema is available."""
    errs = _structural_errors(record.id, record.data)
    try:
        import jsonschema
    except ImportError:
        return errs
    schema = json.loads(Path(schema_path).read_text())
    validator = jsonschema.Draft202012Validator(schema)
    for err in sorted(validator.iter_errors(record.data), key=lambda e: list(e.path)):
        loc = "/".join(str(p) for p in err.path) or "<root>"
        errs.append(f"{loc}: {err.message}")
    return errs


def load_record(path) -> Record:
    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return Record(id=path.stem, path=path, data=data)


def iter_records(recipes_dir: Path | str = DEFAULT_RECIPES_DIR):
    d = Path(recipes_dir)
    paths = sorted(d.glob("*.yaml")) + sorted(d.glob("*.yml"))
    for p in paths:
        yield load_record(p)


def load_all(recipes_dir: Path | str = DEFAULT_RECIPES_DIR) -> list:
    return list(iter_records(recipes_dir))


def get(rid: str, recipes_dir: Path | str = DEFAULT_RECIPES_DIR) -> Record:
    for r in iter_records(recipes_dir):
        if r.id == rid:
            return r
    raise KeyError(rid)
