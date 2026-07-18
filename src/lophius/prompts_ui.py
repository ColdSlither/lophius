# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

from typing import Any

import pandas as pd
import panel as pn
from panel.viewable import Viewer

from .prompts import Prompts
from .shared import _VIEWER_HEIGHT, _defer


class PromptsViewer(Viewer):
    """A Panel viewer that renders an editable table of a :class:`Prompts`.

    The viewer shows a heading with the prompts' source (linking to the Hugging
    Face Hub when the prompts were loaded from a dataset), above a
    :class:`~panel.widgets.Tabulator` listing every prompt alongside an
    ``active`` column whose checkbox toggles the prompt's active flag. Toggling
    a checkbox writes the new flag back onto the underlying :class:`Prompts`.

    Attributes:
        prompts: The prompts being displayed.
    """

    prompts: Prompts

    def __init__(self, prompts: Prompts, **params: Any) -> None:
        """Initialize the viewer.

        Args:
            prompts: The prompts to display.
            **params: Additional parameters forwarded to the Panel ``Viewer``.
        """
        self.prompts = prompts
        super().__init__(**params)

        # Stable top-level container returned by ``__panel__``. Its ``loading``
        # flag blocks interaction (with a spinner overlay) while the UI is
        # built, since rendering a large prompt table can take long enough to
        # otherwise let the user interact with a half-rendered state. Its
        # height is pinned so it doesn't collapse and re-expand, and its top
        # padding matches the ``ModelViewer`` tabs' so the contents don't
        # squash against the top edge.
        #
        # It starts out empty and loading; ``_build_content`` fills it in once
        # built. The build is deferred (see ``_defer``) so this empty, blocked
        # spinner renders first and the finished table appears only once built.
        self._container = pn.Column(
            margin=(10, 0, 0, 0),
            height=_VIEWER_HEIGHT,
            scroll=True,
            sizing_mode="stretch_width",
            loading=True,
        )

        _defer(self._build_content)

    def __repr__(self) -> str:
        """Return a concise representation showing the wrapped prompts."""
        return f"{type(self).__name__}({self.prompts!r})"

    def _build_content(self) -> None:
        """Build the prompts table (and optional heading) and mount it.

        Deferred past the initial render by ``__init__`` so the empty, loading
        container is shown first; clears the loading state once mounted.
        """
        # Omit the heading entirely when there is no source, rather than
        # leaving an empty placeholder.
        heading = self._build_heading()
        objects = (
            [heading, self._build_table()]
            if heading is not None
            else [self._build_table()]
        )
        self._container.objects = objects
        self._container.loading = False

    def _build_heading(self) -> pn.viewable.Viewable | None:
        """Build the source heading shown above the table.

        Mirrors the *Model* tab's heading: the prompts' source is shown as a
        title, linking to the Hugging Face Hub when the prompts were loaded from
        a dataset. Prompts constructed from an explicit list have no source, in
        which case no heading is shown at all.

        Returns:
            A Panel object rendering the heading, or ``None`` if the prompts
            have no source to display.
        """
        prompts = self.prompts

        # Explicit list of prompts: there is no source, so show no heading.
        if prompts.source is None:
            return None

        source_url = prompts.source_url
        if source_url is not None:
            # Inline HTML anchor so the Hub link opens in a new tab rather than
            # navigating away from the notebook.
            source_md = (
                f'# <a href="{source_url}" target="_blank" rel="noopener">'
                f"{prompts.source}</a>"
            )
        else:
            # Local file: show the path, but there is nothing to link to.
            source_md = f"# {prompts.source}"

        # Use ``pn.pane.Markdown`` (which renders to HTML in Python) rather than
        # a client-side-rendered markdown component, so the heading arrives
        # pre-rendered instead of building up asynchronously in the browser.
        return pn.pane.Markdown(source_md, margin=(0, 10))

    def _build_table(self) -> pn.viewable.Viewable:
        """Build the editable table of prompts and their active flags.

        The table renders one row per prompt, with a read-only ``prompt`` column
        and an editable ``active`` column shown as a tick/cross checkbox.
        Toggling a checkbox writes the new flag back onto the underlying
        :class:`Prompts` via :meth:`Prompts.set_active`.

        Returns:
            A Panel layout containing the prompts table.
        """
        prompts = self.prompts

        # One row per prompt, in order, so the row index matches the prompt's
        # index in the underlying ``Prompts`` (used when writing edits back).
        flagged = prompts.flagged_prompts
        dataframe = pd.DataFrame(
            {
                "prompt": [prompt for prompt, _active in flagged],
                "active": [active for _prompt, active in flagged],
            }
        )

        # Display labels for the columns, kept separate from the (stable) column
        # keys used everywhere else so the labels can change independently.
        titles: dict[str, str] = {"prompt": "Prompt", "active": "Active"}

        # Render the ``active`` flag as a tick/cross mark. The ``prompt`` column
        # uses the ``textarea`` formatter so long prompts wrap across multiple
        # lines (with the row growing to fit) instead of being cut off, and a
        # matching ``textarea`` editor so it can be edited over multiple lines.
        formatters: dict[str, Any] = {
            "prompt": {"type": "textarea"},
            "active": {"type": "tickCross"},
        }
        editors: dict[str, Any] = {
            "prompt": {"type": "textarea"},
            "active": {"type": "tickCross"},
        }

        # Header filters for quick lookup: a text filter on the prompt, and a
        # tristate tick/cross on the flag so it can be cleared back to matching
        # everything (checked → unchecked → indeterminate → ...).
        header_filters: dict[str, Any] = {
            "prompt": {"type": "input", "func": "like"},
            "active": {
                "type": "tickCross",
                "tristate": True,
                "indeterminateValue": None,
            },
        }

        # Fixed width for the ``active`` flag column; the ``prompt`` column is
        # left unsized so that, under the ``fit_columns`` layout, it expands to
        # fill the remaining width.
        widths: dict[str, int] = {"active": 140}

        table = pn.widgets.Tabulator(
            dataframe,
            titles=titles,
            formatters=formatters,
            editors=editors,
            widths=widths,
            # Stretch columns to fill the table width; columns without an
            # explicit width (here just ``prompt``) absorb the remaining space.
            layout="fit_columns",
            # No pagination: Tabulator's default virtual-DOM row renderer keeps
            # even very large prompt sets responsive by rendering only the rows
            # in view, and the whole set scrolls within the fixed height below.
            # This also sidesteps a Panel rendering bug where, under local
            # pagination, applying a header filter that leaves the page number
            # unchanged fails to redraw the filtered rows until the page is
            # switched.
            pagination=None,
            header_filters=header_filters,
            # The row position already identifies each prompt, so the index
            # column would only add clutter.
            show_index=False,
            sizing_mode="stretch_width",
            height=700,
        )

        def _on_edit(event: Any) -> None:
            # Write the edited value back onto the underlying ``Prompts`` so it
            # survives a re-render. ``event.row`` is the (integer) row index,
            # which matches the prompt's index.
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
        # The stable container populated in ``__init__``.
        return self._container
