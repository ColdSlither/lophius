# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""The interactive viewer for a collection of prompts.

This module defines [`PromptsViewer`][lophius.prompts_ui.PromptsViewer], the
viewer displayed when a [`Prompts`][lophius.prompts.Prompts] is shown in a
notebook. It renders the prompts as an editable table in which each prompt's text
and active flag can be changed, writing every edit back onto the underlying
collection.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import panel as pn
from panel.viewable import Viewer

from .prompts import Prompts
from .shared import LoadingGate as _LoadingGate


class PromptsViewer(Viewer):
    """A Panel viewer that renders an editable table of prompts.

    The viewer shows a heading with the prompts' source (linking to the Hugging
    Face Hub when the prompts were loaded from a dataset), above a table listing
    every prompt alongside a checkbox that toggles the prompt's active flag. Both
    the prompt text and the flag are editable, and every edit is written back onto
    the underlying [`Prompts`][lophius.prompts.Prompts].

    Attributes:
        prompts: The prompts being displayed.
    """

    prompts: Prompts

    def __init__(self, prompts: Prompts, **params: Any) -> None:
        """Initialize the viewer.

        Args:
            prompts: The prompts to display.
            **params: Additional parameters forwarded to the Panel
                [`Viewer`][panel.viewable.Viewer].
        """
        self.prompts = prompts
        super().__init__(**params)

        # Build the complete UI before it is serialized, so saved notebook
        # output contains the table and its data. A frontend readiness gate
        # blocks interaction while Panel and Tabulator mount it in the browser.
        self._container = pn.Column(
            *self._build_content(),
            margin=(10, 0, 0, 0),
            sizing_mode="stretch_width",
        )
        self._gate = _LoadingGate(child=self._container)

    def __repr__(self) -> str:
        """Return a concise representation showing the wrapped prompts."""
        return f"{type(self).__name__}({self.prompts!r})"

    def _build_content(self) -> list[pn.viewable.Viewable]:
        """Build the prompts table and its optional heading.

        Returns:
            The table, preceded by the source heading when the prompts have a
                source.
        """
        # Omitted entirely when there is no source, rather than left as an empty
        # placeholder.
        heading = self._build_heading()
        objects = (
            [heading, self._build_table()]
            if heading is not None
            else [self._build_table()]
        )
        return objects

    def _build_heading(self) -> pn.viewable.Viewable | None:
        """Build the source heading shown above the table.

        The prompts' source is shown as a title, linking to the Hugging Face Hub
        when the prompts were loaded from a dataset. Prompts constructed from an
        explicit list have no source, in which case no heading is shown at all.

        Returns:
            A Panel object rendering the heading, or `None` if the prompts have no
                source to display.
        """
        prompts = self.prompts

        # An explicit list has no source to show.
        if prompts.source is None:
            return None

        source_url = prompts.source_url
        if source_url is not None:
            # An inline HTML anchor (rather than a Markdown link) can set
            # `target`, opening the Hub in a new tab instead of navigating away
            # from the notebook.
            source_md = (
                f'# <a href="{source_url}" target="_blank" rel="noopener">'
                f"{prompts.source}</a>"
            )
        else:
            # A local file has nothing to link to.
            source_md = f"# {prompts.source}"

        # `pn.pane.Markdown` renders to HTML in Python, unlike a
        # client-side-rendered markdown component, so the heading arrives
        # pre-rendered instead of building up asynchronously in the browser.
        return pn.pane.Markdown(source_md, margin=(0, 10))

    def _build_table(self) -> pn.viewable.Viewable:
        """Build the editable table of prompts and their active flags.

        The table renders one row per prompt. Both the prompt text and its active
        flag are editable, and each edit is written back onto the underlying
        [`Prompts`][lophius.prompts.Prompts]. Each column carries a header filter
        for quick lookup.

        Returns:
            A Panel layout containing the prompts table.
        """
        prompts = self.prompts

        # Rows are kept in prompt order, so a row index doubles as the prompt's
        # index in the underlying `Prompts` when writing edits back.
        flagged = prompts.flagged_prompts
        dataframe = pd.DataFrame(
            {
                "prompt": [prompt for prompt, _active in flagged],
                "active": [active for _prompt, active in flagged],
            }
        )

        # Kept separate from the (stable) column keys used everywhere else, so
        # the labels can change independently.
        titles: dict[str, str] = {"prompt": "Prompt", "active": "Active"}

        # The `textarea` formatter wraps a long prompt across multiple lines
        # (growing the row to fit) instead of cutting it off, and the matching
        # editor allows editing over multiple lines.
        formatters: dict[str, Any] = {
            "prompt": {"type": "textarea"},
            "active": {"type": "tickCross"},
        }
        editors: dict[str, Any] = {
            "prompt": {"type": "textarea"},
            "active": {"type": "tickCross"},
        }

        # Header filters for quick lookup. The flag's filter is tristate so it
        # can be cleared back to matching everything (checked, unchecked,
        # indeterminate, ...); a plain two-state checkbox could not.
        header_filters: dict[str, Any] = {
            "prompt": {"type": "input", "func": "like"},
            "active": {
                "type": "tickCross",
                "tristate": True,
                "indeterminateValue": None,
            },
        }

        # `prompt` is left unsized so that, under the `fit_columns` layout, it
        # expands to fill the remaining width.
        widths: dict[str, int] = {"active": 140}

        table = pn.widgets.Tabulator(
            dataframe,
            titles=titles,
            formatters=formatters,
            editors=editors,
            widths=widths,
            layout="fit_columns",
            # Pagination is unnecessary: Tabulator's default virtual-DOM row
            # renderer keeps even very large prompt sets responsive by rendering
            # only the rows in view, and the whole set scrolls within the fixed
            # height below. This also sidesteps a Panel rendering bug where,
            # under local pagination, applying a header filter that leaves the
            # page number unchanged fails to redraw the filtered rows until the
            # page is switched.
            pagination=None,
            header_filters=header_filters,
            show_index=False,
            selectable=False,
            sortable=False,
            margin=(5, 0),
            sizing_mode="stretch_width",
            height=700,
        )

        def _on_edit(event: Any) -> None:
            # Written back onto the underlying `Prompts` so the edit survives a
            # re-render.
            if event.column == "active":
                self.prompts.set_active(event.row, bool(event.value))
            elif event.column == "prompt":
                self.prompts.set_prompt(event.row, str(event.value))

        table.on_edit(_on_edit)

        return table

    def __panel__(self) -> pn.viewable.Viewable:
        """Return the Panel object used to render this viewer.

        Returns:
            The renderable Panel layout: the editable prompts table, preceded by
                the source heading when the prompts have a source.
        """
        return self._gate
