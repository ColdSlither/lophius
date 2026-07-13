# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import asyncio
from typing import Any, Callable

import markdown
import pandas as pd
import panel as pn
import panel_material_ui as pmui
from panel.viewable import Viewer

from .outputs import Output
from .shared import _VIEWER_HEIGHT, _defer

# The four tabs, in display order. Each entry is the tab's label, its Material
# Icons name, and -- for the three tabs backed by an optional captured signal --
# the ``Output`` signal name it displays (``None`` for the always-present
# Responses tab). The signal name drives both the "is it present?" check and
# the re-run that captures it (see :meth:`Output._capture_signal`).
_TABS: tuple[tuple[str, str, str | None], ...] = (
    ("Responses", "chat", None),
    ("Logits", "insights", "logits"),
    ("Attentions", "hub", "attentions"),
    ("Hidden States", "layers", "hidden_states"),
)

# Human-readable names for the capturable signals, used in the placeholder
# shown on a tab whose signal was not captured.
_SIGNAL_NAMES: dict[str, str] = {
    "logits": "logits",
    "attentions": "attentions",
    "hidden_states": "hidden states",
}


class OutputViewer(Viewer):
    """A Panel viewer that renders a tabbed view of an :class:`Output`.

    The viewer exposes four tabs:

    * **Responses** -- the prompts and the text the model generated for them.
    * **Logits** -- the per-token output distributions.
    * **Attentions** -- the prompt's self-attention weights.
    * **Hidden States** -- the first-token hidden representations.

    Every tab is always shown, even when its underlying signal was not captured
    at generation time. In that case the tab displays a button that re-runs
    generation to capture just that signal, splices it into the output, and
    rebuilds the view (see :meth:`Output._capture_signal`). This keeps the full
    set of available analyses discoverable without the user having to know in
    advance which capture flags to pass.

    Attributes:
        output: The output being displayed.
    """

    output: Output

    def __init__(self, output: Output, **params: Any) -> None:
        """Initialize the viewer.

        Args:
            output: The output to display.
            **params: Additional parameters forwarded to the Panel ``Viewer``.
        """
        self.output = output
        super().__init__(**params)

        # The menu and tabs are created by ``_ensure_built``; ``_built`` guards
        # it so the (idempotent) build runs at most once.
        self._menu: pmui.TabMenu | None = None
        self._tabs: list[pn.Column] = []
        self._built = False

        # Stable top-level container returned by ``__panel__``. Its ``loading``
        # flag is toggled to block interaction (with a spinner overlay) while
        # the UI is being built or a signal is being captured, either of which
        # can take long enough to otherwise let the user act on a half-rendered
        # or stale state. Its height is pinned (see ``_VIEWER_HEIGHT``) so it
        # doesn't collapse and re-expand while switching tabs.
        self._container = pn.Column(
            height=_VIEWER_HEIGHT,
            scroll=True,
            sizing_mode="stretch_width",
        )

        # Show a spinner immediately and build after the initial render (see
        # ``_defer``), so the empty, blocked spinner renders first and the
        # finished UI appears only once built. Building eagerly here would hand
        # the browser a fully built tree with no spinner, during which controls
        # such as the tab menu would not work while it mounts.
        self._container.loading = True
        _defer(self._build_and_reveal)

    def _build_and_reveal(self) -> None:
        """Build the UI and clear the loading spinner."""
        self._ensure_built()
        self._container.loading = False

    def _ensure_built(self) -> None:
        """Build the tab menu and tab contents and mount them in the container.

        Idempotent: the build runs at most once, guarded by ``_built``. Does not
        touch the loading state -- the caller owns the spinner.
        """
        if self._built:
            return
        self._built = True

        # Each tab is a stable wrapper column whose single child is the built
        # tab content. Keeping the wrappers stable lets a tab be rebuilt after a
        # signal is captured by swapping the wrapper's child (see
        # ``_rebuild_tabs``) without re-rendering the whole viewer.
        self._tabs = [
            pn.Column(self._build_tab(signal), sizing_mode="stretch_width")
            for _label, _icon, signal in _TABS
        ]

        self._menu = pmui.TabMenu(
            items=[{"label": label, "icon": icon} for label, icon, _signal in _TABS],
            active=0,
            color="primary",
            sizing_mode="stretch_width",
        )

        # Every tab's content is mounted at once; only the active tab is left
        # visible. Toggling visibility keeps switching instant, as ``pn.Tabs``
        # does, rather than re-rendering on each switch.
        active = self._menu.active or 0
        for index, tab in enumerate(self._tabs):
            tab.visible = index == active

        self._menu.param.watch(self._on_tab_change, "active")

        self._container.objects = [self._menu, *self._tabs]

    def _on_tab_change(self, event: Any) -> None:
        """Show the newly selected tab by toggling tab visibility.

        Args:
            event: The parameter-change event carrying the new active index.
        """
        active = event.new or 0
        for index, tab in enumerate(self._tabs):
            tab.visible = index == active

    def _rebuild_tabs(self) -> None:
        """Rebuild every tab's content from the current output.

        Called after a signal is captured (which mutates the output in place):
        rebuilding all tabs keeps the display consistent, in particular swapping
        the just-captured tab's placeholder for its real content. The loading
        overlay is managed by the (async) caller so it stays up across both the
        capture and this rebuild.
        """
        for tab, (_label, _icon, signal) in zip(self._tabs, _TABS):
            tab.objects = [self._build_tab(signal)]

    def _build_tab(self, signal: str | None) -> pn.viewable.Viewable:
        """Build one tab's content.

        The always-present Responses tab (``signal is None``) shows its content
        directly. A signal-backed tab shows its content when the signal was
        captured, and otherwise a placeholder offering to capture it.

        Args:
            signal: The tab's backing signal name, or ``None`` for the
                Responses tab.

        Returns:
            The tab's content.
        """
        if signal is None:
            return self._build_responses_tab()

        captured = getattr(self.output, f"has_{signal}")
        if not captured:
            return self._build_capture_placeholder(signal)

        # Real per-signal content is added in later steps; for now a stub marks
        # the captured tab.
        return self._tab_container(
            pn.pane.Markdown(
                f"### {_SIGNAL_NAMES[signal].capitalize()} captured",
                margin=(0, 10),
            )
        )

    def _build_responses_tab(self) -> pn.viewable.Viewable:
        """Build the *Responses* tab: a table of prompts and their completions.

        The tab renders one row per generation in a
        :class:`~panel.widgets.Tabulator`, with a ``Prompt`` column (the
        original prompt text) and a ``Response`` column (the generated text).
        Both columns wrap long text across multiple lines rather than truncate
        it, and each has a text header filter for quick lookup. The table is
        read-only; it is presented purely for inspection.

        Returns:
            A Panel layout containing the responses table.
        """
        # One row per generation, in order. Both the prompt and the response are
        # rendered from Markdown to HTML so formatting (headings, lists, code,
        # emphasis) displays as intended. The ``fenced_code`` extension renders
        # ```-delimited code blocks, which the base Markdown syntax does not.
        dataframe = pd.DataFrame(
            {
                "prompt": [
                    markdown.markdown(
                        generation.prompt_text, extensions=["fenced_code"]
                    )
                    for generation in self.output.generations
                ],
                "response": [
                    markdown.markdown(
                        generation.generated_text, extensions=["fenced_code"]
                    )
                    for generation in self.output.generations
                ],
            }
        )

        # Display labels for the columns, kept separate from the (stable) column
        # keys used everywhere else so the labels can change independently.
        titles: dict[str, str] = {"prompt": "Prompt", "response": "Response"}

        # The ``html`` formatter renders each column's pre-rendered
        # Markdown-to-HTML as formatted content.
        formatters: dict[str, Any] = {
            "prompt": {"type": "html"},
            "response": {"type": "html"},
        }

        # A text filter on each column for quick lookup. The filters match
        # against the underlying HTML (not just the rendered text), so a search
        # can incidentally match markup; word searches still work.
        header_filters: dict[str, Any] = {
            "prompt": {"type": "input", "func": "like"},
            "response": {"type": "input", "func": "like"},
        }

        table = pn.widgets.Tabulator(
            dataframe,
            titles=titles,
            formatters=formatters,
            # Stretch the two columns to share the table width evenly.
            layout="fit_columns",
            # The responses are presented for inspection only.
            disabled=True,
            # No pagination: Tabulator's virtual-DOM row renderer keeps even a
            # large response set responsive by rendering only the rows in view,
            # and the whole set scrolls within the fixed height below.
            pagination=None,
            header_filters=header_filters,
            # The row position already identifies each response, so the index
            # column would only add clutter.
            show_index=False,
            sizing_mode="stretch_width",
            height=700,
        )

        return self._tab_container(table)

    def _build_capture_placeholder(self, signal: str) -> pn.viewable.Viewable:
        """Build the placeholder for a tab whose signal was not captured.

        The placeholder explains that the signal is unavailable and offers a
        button that re-runs generation to capture just that signal (splicing it
        into the output) and then rebuilds the view.

        Args:
            signal: The signal the tab displays.

        Returns:
            A centered placeholder with an explanatory message and a capture
            button.
        """
        name = _SIGNAL_NAMES[signal]

        message = pmui.Alert(
            object=(
                f"No {name} were captured for this output. Capture them to "
                "inspect them here; this re-runs generation for the same "
                "prompts, requesting only this signal."
            ),
            severity="info",
            margin=(5, 10),
            sizing_mode="stretch_width",
        )

        button = pmui.Button(
            label=f"Capture {name}",
            icon="download",
            button_type="primary",
            margin=(5, 10),
            sizing_mode="fixed",
        )
        button.on_click(self._make_capture_handler(signal, button))

        return self._tab_container(message, button)

    def _make_capture_handler(
        self, signal: str, button: pmui.Button
    ) -> Callable[[Any], Any]:
        """Build the click handler that captures a signal and rebuilds the view.

        Args:
            signal: The signal to capture.
            button: The capture button, put in its loading state during the run.

        Returns:
            An async click handler.
        """

        async def _capture(event: Any) -> None:
            # A coroutine so the loading states set below are flushed to the
            # browser (at the ``await`` yield) before the blocking re-run runs;
            # a synchronous handler would only push the final, cleared state.
            button.loading = True
            # Block the whole viewer: capturing rebuilds every tab, so the user
            # must not interact with the stale UI while that happens.
            self._container.loading = True
            # Yield so both loading overlays are shown before the re-run begins.
            await asyncio.sleep(0)
            try:
                self.output._capture_signal(signal)
                self._rebuild_tabs()
            finally:
                button.loading = False
                self._container.loading = False

        return _capture

    @staticmethod
    def _tab_container(*objects: Any) -> pn.viewable.Viewable:
        """Wrap a tab's contents in a consistently padded column.

        Args:
            *objects: The Panel objects making up the tab's contents.

        Returns:
            A column laying out the contents with uniform padding.
        """
        return pn.Column(
            *objects,
            margin=(10, 0, 0, 0),
            sizing_mode="stretch_width",
        )

    def __panel__(self) -> pn.viewable.Viewable:
        """Return the Panel object used to render this viewer.

        Returns:
            The stable container built in ``__init__``, which shows a loading
            spinner until its deferred content (the tab menu and tabs) is built.
        """
        return self._container
