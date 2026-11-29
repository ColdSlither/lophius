# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""The interactive viewer for the model registry.

This module defines [`RegistryViewer`][lophius.registry_ui.RegistryViewer], the
viewer for the fleet's per-model recipe records. Records are read from the
``recipes/`` directory by the dependency-free
[`recipebook`](https://github.com/ColdSlither/lophius) data layer, so the viewer
stays thin: it lists every record, and selecting one shows that model's
techniques, metrics, lessons and recipes.

Displaying a [`RegistryViewer`][lophius.registry_ui.RegistryViewer] in a notebook
cell brings the registry up as a table with a detail pane.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import panel as pn
from panel.viewable import Viewer

from recipebook import registry

__all__ = ["RegistryViewer", "show"]


def _record_markdown(record: registry.Record) -> str:
    """A compact markdown summary of one record for the viewer's detail pane.

    This is deliberately shorter than the generated Obsidian note: the pane is a
    quick read, not the archive copy.
    """
    d = record.data
    out = [f"## {record.title}", ""]
    if record.params_b:
        out.append(f"**Params**: {record.params_b:g}B  ")
    if d.get("format"):
        out.append(f"**Format**: {d['format']}  ")
    if record.parents:
        out.append(f"**Derived from**: {', '.join(record.parents)}  ")
    prov = d.get("provenance") or {}
    if prov.get("source"):
        out.append(f"**Source**: {prov['source']}  ")
    local = (d.get("artifacts") or {}).get("local_dir")
    if local:
        out.append(f"**Local**: `{local}`")
    out.append("")

    if record.techniques:
        out += ["### Techniques", ""]
        for t in record.techniques:
            head = f"- **{t.get('kind', '?')}**"
            if t.get("tool"):
                head += f" via {t['tool']} {t.get('tool_version', '')}".rstrip()
            out.append(head)
            if t.get("kl_divergence") is not None:
                out.append(f"  - KL divergence: {t['kl_divergence']}")
            if t.get("params"):
                out.append("  - " + ", ".join(f"{k}={v}" for k, v in t["params"].items()))
        out.append("")

    if record.metrics:
        out += ["### Metrics", ""]
        for m in record.metrics:
            if m.get("before") is not None and m.get("after") is not None:
                val = f"{m['before']} -> {m['after']}"
            else:
                val = str(m.get("after", m.get("before", "?")))
            unit = f" {m['unit']}" if m.get("unit") else ""
            n = f" (n={m['n']})" if m.get("n") else ""
            out.append(f"- **{m['name']}**: {val}{unit}{n}")
            if m.get("method"):
                out.append(f"  - {m['method']}")
        out.append("")

    if record.lessons:
        out += ["### Lessons learned", ""]
        out += [f"- {x}" for x in record.lessons]
        out.append("")
    return "\n".join(out)


class RegistryViewer(Viewer):
    """A Panel viewer over the model registry.

    Attributes:
        recipes_dir: Directory holding the ``<id>.yaml`` records.
    """

    recipes_dir: str

    def __init__(self, recipes_dir: Any = None, **params: Any) -> None:
        """Initialize the viewer.

        Args:
            recipes_dir: Directory of records. Defaults to the repository's
                ``recipes/`` directory.
            **params: Additional parameters forwarded to the Panel base class.
        """
        super().__init__(**params)
        self.recipes_dir = str(recipes_dir) if recipes_dir else str(registry.DEFAULT_RECIPES_DIR)
        self._records: list[registry.Record] = []
        self._table = pn.widgets.Tabulator(
            pd.DataFrame(),
            selectable=1,
            show_index=False,
            sizing_mode="stretch_width",
            height=340,
        )
        self._table.param.watch(self._on_select, "selection")
        self._detail = pn.pane.Markdown("_Select a record to see its details._")
        self._refresh = pn.widgets.Button(name="Reload records", button_type="primary")
        self._refresh.on_click(self._on_refresh)
        self._status = pn.pane.Markdown("")
        self.refresh()

    def refresh(self) -> None:
        """Re-read every record from disk."""
        self._records = registry.load_all(self.recipes_dir)
        rows = [
            {
                "id": r.id,
                "family": r.family,
                "format": str(r.data.get("format", "")),
                "headline": r.headline_metric(),
                "tags": ", ".join(r.tags),
            }
            for r in self._records
        ]
        self._table.value = pd.DataFrame(rows)
        invalid = [r.id for r in self._records if registry.validate(r)]
        msg = f"**{len(self._records)} record(s)** from `{self.recipes_dir}`"
        if invalid:
            msg += f"  \n**{len(invalid)} fail validation**: {', '.join(invalid)}"
        self._status.object = msg

    def _on_refresh(self, _event: Any) -> None:
        self.refresh()

    def _on_select(self, event: Any) -> None:
        selection = event.new or []
        if not selection:
            return
        index = selection[0] if isinstance(selection, (list, tuple)) else selection
        try:
            record = self._records[int(index)]
        except (IndexError, ValueError, TypeError):
            return
        self._detail.object = _record_markdown(record)

    def __panel__(self) -> pn.viewable.Viewable:
        return pn.Column(
            pn.pane.Markdown("## Model registry"),
            self._status,
            pn.Row(self._refresh),
            self._table,
            self._detail,
            sizing_mode="stretch_width",
        )


def show(recipes_dir: Any = None) -> RegistryViewer:
    """Return a [`RegistryViewer`][lophius.registry_ui.RegistryViewer] for display."""
    return RegistryViewer(recipes_dir=recipes_dir)
