# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import asyncio
import html
import textwrap
from collections import Counter
from typing import Any, Callable, cast

import markdown
import pandas as pd
import panel as pn
import panel_material_ui as pmui
import param
import plotly.graph_objects as go
import torch
import torchdr
from bokeh.models.widgets.tables import NumberFormatter
from panel.reactive import ReactiveHTML
from panel.viewable import Viewer

from .outputs import Generation, Output, Outputs
from .shared import (
    _MATERIAL_COLORS,
    _SEED,
    _TOKEN_COLUMN_STYLESHEET,
    _VIEWER_HEIGHT,
    _defer,
    _in_colab,
    _link_switch_visibility,
    _token_text,
)

# The four tabs, in display order. Each entry is the tab's label, its Material
# Icons name, and -- for the three tabs backed by an optional captured signal --
# the ``Output`` signal name it displays (``None`` for the always-present
# Responses tab). The signal name drives both the "is it present?" check and
# the re-run that captures it (see :meth:`Output._capture_signal`).
_TABS: tuple[tuple[str, str, str | None], ...] = (
    ("Responses", "chat", None),
    ("Logits", "equalizer", "logits"),
    ("Attentions", "pivot_table_chart", "attentions"),
    ("Hidden States", "scatter_plot", "hidden_states"),
)

# Human-readable names for the capturable signals, used in the placeholder
# shown on a tab whose signal was not captured.
_SIGNAL_NAMES: dict[str, str] = {
    "logits": "logits",
    "attentions": "attentions",
    "hidden_states": "hidden states",
}

# The Material palette keys cycled through to color the prompt groups in the
# hidden-state scatter plot, mirroring how the chat viewer colors its models.
# When there are more groups than colors the sequence simply repeats.
_GROUP_COLOR_KEYS: tuple[str, ...] = (
    "blue",
    "deep_purple",
    "teal",
    "orange",
    "pink",
    "green",
    "indigo",
    "red",
    "cyan",
    "amber",
)

# The character width at which the Hidden States plot's hover text (the full
# prompt) is wrapped onto multiple lines. Plotly has no dedicated "wrap at
# this pixel width" hover option, so wrapping is done manually by inserting
# line breaks; a long, unwrapped prompt would otherwise render as a single
# very wide tooltip line.
_HOVER_TEXT_WRAP_WIDTH = 60


def _wrap_hover_text(text: str) -> str:
    """Wrap a prompt for display as Plotly hover text.

    Plotly's hover text is not plain text: it recognizes a small whitelist of
    pseudo-HTML tags (``<br>``, ``<b>``, ``<a href="...">``, ...), which is why
    line breaks must be inserted as literal ``<br>`` markup rather than plain
    ``\n`` (which has no effect on Plotly's underlying SVG/canvas text).

    The text is escaped before any markup is inserted, so a ``<``, ``>``, or
    ``&`` occurring naturally in the prompt -- which could otherwise
    coincidentally match one of those recognized tags and be misrendered --
    becomes a harmless entity, while the ``<br>`` breaks inserted below stay
    real markup. Quotes are deliberately left unescaped (``quote=False``):
    they only need escaping when embedding text inside an HTML *attribute*
    value, which this is not, and escaping them anyway would show a literal
    prompt quote as ``&quot;``/``&#x27;`` rather than the character itself.

    The prompt's own line breaks are kept visually distinct from the breaks
    this function inserts purely to keep lines from growing too wide: each
    original line is wrapped independently to :data:`_HOVER_TEXT_WRAP_WIDTH`
    characters, with the wrapped pieces of *one* original line joined by a
    single ``<br>`` (a tight, continuing line) while separate original lines
    are joined by a blank line (``<br><br>``, a paragraph break) -- so a
    reader can tell an intentional break in the prompt apart from one that is
    merely an artifact of the fixed wrap width.

    Args:
        text: The prompt text to wrap, exactly as generated for (i.e. before
            any templating).

    Returns:
        The prompt as escaped, wrapped pseudo-HTML suitable for Plotly hover
        text.
    """
    paragraphs = [
        "<br>".join(
            textwrap.fill(
                html.escape(line, quote=False), width=_HOVER_TEXT_WRAP_WIDTH
            ).split("\n")
        )
        for line in text.splitlines()
    ]
    return "<br><br>".join(paragraphs)


def _pca_params(num_prompts: int) -> dict[str, Any] | None:
    """Fit-time parameters for PCA, which needs no neighbor parameter.

    Args:
        num_prompts: The number of prompts (samples) to reduce.

    Returns:
        An empty parameter dict when there are enough points to plot, else
        ``None``. PCA only needs enough points for a meaningful spread.
    """
    return {} if num_prompts >= _MIN_PROMPTS else None


def _tsne_params(num_prompts: int) -> dict[str, Any] | None:
    """Fit-time ``perplexity`` for t-SNE, or ``None`` if it cannot run.

    t-SNE (with its default sparsity) computes ``k = 3 * perplexity`` nearest
    neighbors and requires, via ``check_neighbor_param``, that ``1 < k <
    num_prompts - 1``. So the perplexity must satisfy ``3 * perplexity <
    num_prompts - 1`` (and be at least 2). The largest valid integer perplexity
    is used, capped at the usual default of 30.

    Args:
        num_prompts: The number of prompts (samples) to reduce.

    Returns:
        ``{"perplexity": ...}`` when runnable, else ``None``.
    """
    # ``3 * perplexity <= num_prompts - 2`` (the largest integer strictly below
    # ``num_prompts - 1``), so ``perplexity <= (num_prompts - 2) // 3``.
    perplexity = min(30, (num_prompts - 2) // 3)
    return {"perplexity": perplexity} if perplexity >= 2 else None


def _umap_params(num_prompts: int) -> dict[str, Any] | None:
    """Fit-time ``n_neighbors`` for UMAP, or ``None`` if it cannot run.

    UMAP passes ``n_neighbors`` straight to ``check_neighbor_param``, which
    requires ``1 < n_neighbors < num_prompts - 1``. The largest valid value is
    used, capped at the usual default of 30.

    Args:
        num_prompts: The number of prompts (samples) to reduce.

    Returns:
        ``{"n_neighbors": ...}`` when runnable, else ``None``.
    """
    # Largest integer strictly below ``num_prompts - 1`` is ``num_prompts - 2``.
    n_neighbors = min(30, num_prompts - 2)
    return {"n_neighbors": n_neighbors} if n_neighbors >= 2 else None


def _pacmap_params(num_prompts: int) -> dict[str, Any] | None:
    """Fit-time ``n_neighbors`` for PaCMAP, or ``None`` if it cannot run.

    PaCMAP inflates its neighbor count internally to ``k = min(n_neighbors +
    50, num_prompts)`` before validating ``1 < k < num_prompts - 1``. Since
    ``n_neighbors + 50`` far exceeds any small prompt count, ``k`` collapses to
    ``num_prompts``, which can never satisfy ``k < num_prompts - 1``. PaCMAP is
    therefore only runnable once ``n_neighbors + 50 < num_prompts - 1`` -- i.e.
    the prompt set is large enough that the inflated count stays in range.

    Args:
        num_prompts: The number of prompts (samples) to reduce.

    Returns:
        ``{"n_neighbors": ...}`` when runnable, else ``None``.
    """
    n_neighbors = 10
    # The inflated ``n_neighbors + 50`` must stay strictly below
    # ``num_prompts - 1``.
    if n_neighbors + 50 < num_prompts - 1:
        return {"n_neighbors": n_neighbors}
    return None


# The dimensionality-reduction methods offered in the Hidden States tab. Each
# entry maps the button label to the ``torchdr`` estimator class and a function
# giving the method's fit-time parameters for a prompt count (or ``None`` when
# the method cannot run for that count). The functions encode each method's
# exact neighbor-count constraints (see ``check_neighbor_param`` in TorchDR).
_DR_METHODS: dict[
    str, tuple[type[torchdr.DRModule], Callable[[int], dict[str, Any] | None]]
] = {
    "PCA": (torchdr.PCA, _pca_params),
    "t-SNE": (torchdr.TSNE, _tsne_params),
    "UMAP": (torchdr.UMAP, _umap_params),
    "PaCMAP": (torchdr.PACMAP, _pacmap_params),
}

# The fewest prompts for which anything can be plotted at all: with fewer than
# this even PCA cannot show a meaningful 2-D spread.
_MIN_PROMPTS = 3

# The entropy (in nats) mapped to the most saturated token background. Entropy
# ranges over ``0 .. ln(vocab)`` but real values cluster low, so it is
# normalized against this fixed cap rather than per-response: a given shade then
# means the same uncertainty everywhere, comparable across prompts. ``ln(100)``
# ~= 4.6 covers the range typical distributions occupy.
_ENTROPY_COLOR_CAP = 4.6

# The outline drawn around the currently selected token in the token strip.
_TOKEN_STRIP_SELECTED_OUTLINE_LIGHT = "3px solid rgba(0, 0, 0, 0.7)"
_TOKEN_STRIP_SELECTED_OUTLINE_DARK = "3px solid rgba(255, 255, 255, 0.7)"

# Colors distinguishing the attention matrix's two axes: keys (columns) and
# queries (rows). Dark Material shades (red 900, green 900), chosen to stand
# well apart from each other and from the blue cell-background gradient.
_ATTENTION_KEY_COLOR = "#b71c1c"
_ATTENTION_QUERY_COLOR = "#1b5e20"

# The base color of the attention-cell background gradient, as an RGB triple
# parsed from the shared Material blue. Each cell is filled with this color at
# an opacity that scales with its weight (see ``_refresh_attn_matrix``).
_ATTENTION_GRADIENT_RGB: tuple[int, int, int] = (
    int(_MATERIAL_COLORS["blue"][1:3], 16),
    int(_MATERIAL_COLORS["blue"][3:5], 16),
    int(_MATERIAL_COLORS["blue"][5:7], 16),
)

# The opacity of the attention-cell fill at the top of the weight scale.
_ATTENTION_GRADIENT_MAX_ALPHA = 0.85

# The background of a masked (causal upper-triangle) attention cell -- where a
# query cannot attend, so there is no score.
_ATTENTION_MASK_STYLE = "background-color: rgba(128, 128, 128, 0.25);"

# The highlight drawn around a hovered attention-matrix cell and its
# corresponding row/column headers, as an inset box-shadow (painted inside
# the element's own box) rather than an outline (painted outside it, and so
# liable to be overlapped by adjacent, edge-to-edge Tabulator cells).
_ATTENTION_CELL_HOVER_SHADOW_LIGHT = "inset 0 0 0 2px rgba(0, 0, 0, 0.7)"
_ATTENTION_CELL_HOVER_SHADOW_DARK = "inset 0 0 0 2px rgba(255, 255, 255, 0.7)"
_ATTENTION_ROW_HEADER_HOVER_SHADOW = (
    f"inset 0 2px 0 0 {_ATTENTION_QUERY_COLOR}, "
    f"inset 0 -2px 0 0 {_ATTENTION_QUERY_COLOR}"
)
_ATTENTION_COL_HEADER_HOVER_SHADOW = (
    f"inset 2px 0 0 0 {_ATTENTION_KEY_COLOR}, inset -2px 0 0 0 {_ATTENTION_KEY_COLOR}"
)


def _attention_cell_mouse_enter(cell_shadow: str) -> str:
    """Build the attention matrix's ``cellMouseEnter`` callback.

    Highlights the hovered cell together with its row header (the query token,
    in the frozen ``index`` column) and column header (the key token), so the
    pair of tokens a weight relates is easy to read off. The paired
    ``cellMouseLeave`` clears the highlights again.

    Args:
        cell_shadow: The (theme-dependent) box-shadow for the hovered cell.

    Returns:
        The callback as a JavaScript function source string.
    """
    #
    # Each callback is a fully self-contained function: Panel compiles every
    # ``JSCode`` placeholder in isolation (``new Function`` with a bare
    # ``return (<expr>)``), so it can call no shared helper and must inline its
    # own element-access guard. That guard is essential: during a table rebuild
    # a ``cellMouse`` callback can fire on a *stale* component from the
    # torn-down table, whose ``getElement()`` returns undefined; touching
    # ``.style`` on it throws, and -- because the throw escapes Tabulator's
    # event dispatch -- wedges the whole matrix's hover handling until the next
    # rebuild (no enter/leave fire at all, unaffected by moving the pointer).
    # A local ``setShadow`` no-ops on any component without a live element, so
    # such a stale event is harmless instead of fatal.
    return f"""
function(e, cell) {{
    function setShadow(component, shadow) {{
        if (!component || typeof component.getElement !== "function") {{ return; }}
        var el = component.getElement();
        if (el && el.style) {{ el.style.boxShadow = shadow; }}
    }}
    var value = cell.getValue();
    // Only real weight cells highlight. Skip the row-header (query) column and
    // the blank causal upper triangle (no attention score, a null/NaN value),
    // so hovering either highlights nothing.
    if (cell.getColumn().getField() === "index" || value == null || isNaN(value)) {{
        return;
    }}
    setShadow(cell, "{cell_shadow}");
    var rowCells = cell.getRow().getCells();
    for (var i = 0; i < rowCells.length; i++) {{
        if (rowCells[i].getColumn().getField() === "index") {{
            setShadow(rowCells[i], "{_ATTENTION_ROW_HEADER_HOVER_SHADOW}");
        }}
    }}
    setShadow(cell.getColumn(), "{_ATTENTION_COL_HEADER_HOVER_SHADOW}");
}}
"""


_ATTENTION_CELL_MOUSE_LEAVE = """
function(e, cell) {
    function setShadow(component, shadow) {
        if (!component || typeof component.getElement !== "function") { return; }
        var el = component.getElement();
        if (el && el.style) { el.style.boxShadow = shadow; }
    }
    setShadow(cell, "");
    var rowCells = cell.getRow().getCells();
    for (var i = 0; i < rowCells.length; i++) {
        if (rowCells[i].getColumn().getField() === "index") {
            setShadow(rowCells[i], "");
        }
    }
    setShadow(cell.getColumn(), "");
}
"""

# Styles the attention matrix: a small monospace font, with character-level
# wrapping of the (possibly long) token labels, so the fixed-width cells stay a
# compact, readable grid.
_ATTENTION_MATRIX_STYLESHEET = """
.tabulator-cell, .tabulator-col-title {
    font-family: monospace;
    font-size: 0.7rem;
    word-break: break-all;
}

.tabulator-col-title {
    white-space: normal !important;
    text-overflow: clip !important;
}

.tabulator-col-title {
    color: %(key)s;
    font-weight: bold;
}

.tabulator-cell[tabulator-field="index"] {
    color: %(query)s;
    font-weight: bold;
}

.tabulator-col,
.tabulator-cell[tabulator-field="index"] {
    background-color: var(--panel-background-color) !important;
}

.tabulator .tabulator-header {
    border-bottom: 1px solid var(--panel-border-color) !important;
}

.tabulator-cell[tabulator-field="index"],
.tabulator-col.tabulator-frozen {
    border-right: 1px solid var(--panel-border-color) !important;
}

.tabulator-row {
    border-bottom: none !important;
}

/* Disable Tabulator's built-in hover feedback (a row background tint),
   so the only hover feedback shown is the custom cell/header box-shadow
   highlight applied by ``_attention_cell_mouse_enter``. */
@media (hover: hover) and (pointer: fine) {
    .pnx-tabulator.tabulator
        .tabulator-tableholder
        .tabulator-table
        .tabulator-row.tabulator-selectable:hover {
        background-color: inherit !important;
    }
}
""" % {"key": _ATTENTION_KEY_COLOR, "query": _ATTENTION_QUERY_COLOR}


class _TokenStrip(ReactiveHTML):
    """A row of clickable tokens, each tinted, with one selectable at a time.

    Renders a sequence of tokens as inline chips in alternating background
    tints (so token boundaries are visible) with the selected one outlined.
    Clicking a token updates :attr:`selected` to its index, which a watcher on
    the surrounding viewer reacts to. Used by the Logits tab to pick the
    generated position whose distribution is shown.

    The tokens are supplied as pre-rendered ``<span>`` HTML, one per token, each
    carrying its index in a ``data-index`` attribute. The spans are inserted via
    the Jinja literal ``{{ html }}``, which is rendered into the template
    server-side from the *raw* ``html`` value -- unlike a ``${html}`` data
    binding, which would pass through Panel's HTML sanitizer and strip the
    per-span ``style`` and ``data-index``. Because a Jinja literal is baked in
    at construction and not re-rendered when ``html`` changes, the strip is
    *recreated* (not mutated) when its tokens change; only the selection outline
    moves without recreation, handled client-side by the ``selected`` script.

    The spans are baked in *empty*; each token's text is set as the span's
    ``textContent`` by the ``render`` script from the separate :attr:`tokens`
    list. This is deliberate: the baked ``html`` is parsed as markup by the
    frontend (htm), which neither renders a raw tag-like token such as
    ``<think>`` (it is swallowed as an unknown element) nor decodes an escaped
    one (``&lt;think&gt;`` would show verbatim). Assigning ``textContent``
    instead treats every token purely as text, so tag-like tokens display
    exactly as written; passing the tokens as a list (not a string) also keeps
    them clear of Panel's string HTML sanitizer.

    Attributes:
        html: The pre-rendered (empty) token spans (raw HTML).
        tokens: The token strings, one per span, assigned as ``textContent``.
        selected: The index of the currently selected token.
        outline: The CSS ``outline`` value drawn around the selected token
            (theme-dependent, so passed in rather than baked into the script).
    """

    html = param.String(default="")

    tokens = param.List(default=[])

    selected = param.Integer(default=0)

    outline = param.String(default="")

    _template = (
        '<div id="strip" style="line-height: 2; overflow-wrap: break-word; '
        'padding: 0 10px;" '
        "onclick=\"${script('click')}\">{{ html }}</div>"
    )

    _scripts = {
        # A click anywhere in a span selects it: walk up from the event target
        # to the nearest element carrying a ``data-index`` and store that index.
        "click": """
        let node = view._state.event.target
        while (node && node.dataset.index === undefined) { node = node.parentElement }
        if (node) { data.selected = parseInt(node.dataset.index) }
        """,
        # Move the selection outline to the selected span, client-side, so a
        # selection change needs no re-render. Runs on every ``selected`` change
        # and once after render (see ``render``). The outline value is a param
        # (``data.outline``) rather than baked in, so it can be theme-dependent.
        "selected": """
        for (const el of strip.children) {
          el.style.outline = (parseInt(el.dataset.index) === data.selected)
            ? data.outline : ""
        }
        """,
        # Once the (empty) spans are in the DOM, fill each with its token's text
        # via ``textContent`` -- so tag-like tokens (e.g. ``<think>``) show as
        # literal text -- then apply the initial selection outline.
        "render": """
        for (const el of strip.children) {
          const index = parseInt(el.dataset.index)
          if (!isNaN(index)) { el.textContent = data.tokens[index] }
        }
        self.selected()
        """,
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

    def __init__(self, output: Output, defer_build: bool = True, **params: Any) -> None:
        """Initialize the viewer.

        Args:
            output: The output to display.
            defer_build: Whether to build the UI itself, deferred past the
                initial render behind a loading spinner. This is the default
                for standalone use. A parent that drives the build (and the
                loading state) itself -- notably :class:`OutputsViewer` --
                passes ``False`` and calls :meth:`_ensure_built` directly, so
                the inner viewer does not show a second, redundant spinner of
                its own.
            **params: Additional parameters forwarded to the Panel ``Viewer``.
        """
        self.output = output
        super().__init__(**params)

        # The tab menu and the per-tab wrapper columns are created by
        # ``_ensure_built``; ``_built`` guards it so the (idempotent) build
        # runs at most once.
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

        if defer_build:
            # Standalone use: show a spinner immediately and build after the
            # initial render (see ``_defer``), so the empty, blocked spinner
            # renders first and the finished UI appears only once built.
            # Building eagerly here would hand the browser a fully built tree
            # with no spinner, leaving the user watching it mount piecemeal
            # with no indication that loading is still in progress.
            self._container.loading = True
            _defer(self._build_and_reveal)

    def __repr__(self) -> str:
        """Return a concise representation showing the wrapped output."""
        return f"{type(self).__name__}({self.output!r})"

    def _build_and_reveal(self) -> None:
        """Build the UI (if needed) and clear the loading spinner.

        Used for standalone rendering, where this viewer owns its own spinner.
        """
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
        # ``_rebuild_tabs``) without re-rendering the whole viewer. ``TabMenu``
        # is a navigation widget that only reports the active index, so the
        # matching wrapper is shown separately (below).
        self._tabs = [
            pn.Column(self._build_tab(signal), sizing_mode="stretch_width")
            for _label, _icon, signal in _TABS
        ]

        # A ``TabMenu`` (a pure navigation widget) above the wrapper columns,
        # rather than a ``Tabs`` layout holding them: ``Tabs`` renders *only*
        # the active child into the DOM (its React component mounts
        # ``objects[active]`` alone), so every switch re-attaches the incoming
        # tab's whole widget tree from scratch -- taking seconds for heavy
        # tabs like Attentions, on every visit. With the menu, all tab
        # contents stay mounted side by side and switching only flips their
        # ``visible`` flags.
        self._menu = pmui.TabMenu(
            items=[{"label": label, "icon": icon} for label, icon, _signal in _TABS],
            active=0,
            color="primary",
            sizing_mode="stretch_width",
        )

        # Every tab's content is mounted at once; only the active tab is left
        # visible.
        active = self._menu.active or 0
        for index, tab in enumerate(self._tabs):
            tab.visible = index == active

        # The switch happens *client-side*: a JS callback on the menu's
        # active index flips the wrappers' visibility directly in the
        # browser, so the view changes in the same frame as the click --
        # regardless of whether (or when) the click reaches the kernel over
        # the notebook's unreliable comm channel. The browser is the *sole*
        # writer of this state: any kernel-side write would race the browser
        # and echo stale state (see ``_link_switch_visibility``). In
        # particular, there is deliberately *no* Python watcher mirroring the
        # switch.
        _link_switch_visibility(
            self._menu,
            "active",
            {index: tab for index, tab in enumerate(self._tabs)},
        )

        self._container.objects = [self._menu, *self._tabs]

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

        if signal == "hidden_states":
            return self._build_hidden_states_tab()

        if signal == "logits":
            return self._build_logits_tab()

        return self._build_attentions_tab()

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

        # The ``prompt`` column takes a third of the table width; ``response``
        # is left unsized so that, under the ``fit_columns`` layout below, it
        # absorbs the remaining two thirds.
        widths: dict[str, Any] = {"prompt": "33%"}

        table = pn.widgets.Tabulator(
            dataframe,
            titles=titles,
            formatters=formatters,
            widths=widths,
            # Stretch the two columns to fill the table width, honoring the
            # explicit ``prompt`` width above.
            layout="fit_columns",
            # The responses are presented for inspection only.
            disabled=True,
            selectable=False,
            sortable=False,
            # No pagination: Tabulator's virtual-DOM row renderer keeps even a
            # large response set responsive by rendering only the rows in view,
            # and the whole set scrolls within the fixed height below.
            pagination=None,
            header_filters=header_filters,
            # The row position already identifies each response, so the index
            # column would only add clutter.
            show_index=False,
            # No left/right margin, so the table spans the full tab width
            # rather than leaving Panel's default side gaps.
            margin=(5, 0),
            sizing_mode="stretch_width",
            height=700,
        )

        return self._tab_container(table)

    def _build_logits_tab(self) -> pn.viewable.Viewable:
        """Build the *Logits* tab: per-token output distributions for a prompt.

        A searchable prompt selector sits at the top. Below it, on the left, the
        selected prompt's completion is shown as a strip of clickable tokens
        (alternating tints, the selected one outlined); on the right, a table
        ranks the top tokens at the selected position by logit, showing each
        token's id, string, logit, probability, and a probability bar. Above the
        table, a line of metrics summarizes the selected position (chosen token,
        its probability and rank, and the distribution's entropy).

        Returns:
            A Panel layout for inspecting the logits.
        """
        # ----- Prompt selector (top) ------------------------------------------
        # Label each prompt by its (one-line) text; duplicate labels are
        # disambiguated with a positional suffix so the selector's options -- and
        # thus its selection -- stay unambiguous. The value is the generation's
        # index.
        labels = self._prompt_labels()
        prompt_select = pmui.Select(
            label="Prompt",
            options={label: index for index, label in enumerate(labels)},
            value=0,
            searchable=True,
            margin=(5, 10),
            sizing_mode="stretch_width",
        )

        # ----- Token strip (left) and table + metrics (right) -----------------
        # The token strip is recreated (not mutated) whenever the prompt
        # changes -- see ``_TokenStrip`` -- so it lives in a stable container
        # that its rebuilds swap into.
        # The strip scrolls within a fixed height so a long completion doesn't
        # push the layout past the container; the "Response" label above stays
        # fixed.
        strip_container = pn.Column(
            height=590, scroll=True, sizing_mode="stretch_width"
        )
        metrics = pn.pane.Markdown(
            margin=(0, 10),
            styles={"font-size": "1rem"},
            sizing_mode="stretch_width",
        )
        table = pn.widgets.Tabulator(
            titles={
                "rank": "Rank",
                "id": "ID",
                "token": "Token",
                "logit": "Logit",
                "probability": "Probability",
                "bar": "",
            },
            formatters={
                "logit": {"type": "money", "precision": 3, "symbol": ""},
                # Display the probability truncated to three decimals; the
                # underlying value stays exact, so tiny probabilities show as
                # ``0.000`` rather than an empty cell.
                "probability": {"type": "money", "precision": 3, "symbol": ""},
                # A separate, label-free column visualizes the probability
                # (0..1) as a horizontal bar.
                "bar": {
                    "type": "progress",
                    "min": 0,
                    "max": 1,
                    "color": _MATERIAL_COLORS["blue"],
                },
            },
            # Rank and IDs are identifiers, not quantities: left-aligned. The
            # numeric columns are right-aligned.
            text_align={
                "rank": "left",
                "id": "left",
                "logit": "right",
                "probability": "right",
            },
            # Match each numeric column's header alignment to its cells'.
            header_align={
                "logit": "right",
                "probability": "right",
            },
            # Fixed widths for the rank, id, and the two numeric columns keep
            # them compact; the token and bar columns absorb the remaining
            # width.
            widths={"rank": 70, "id": 110, "logit": 90, "probability": 110},
            layout="fit_columns",
            disabled=True,
            selectable=False,
            pagination=None,
            show_index=False,
            # The rows are already ordered by logit; sorting columns would only
            # scramble that meaningful ranking.
            sortable=False,
            stylesheets=[
                _TOKEN_COLUMN_STYLESHEET,
                # Bold the token strings.
                '[tabulator-field="token"] { font-weight: bold; }',
            ],
            sizing_mode="stretch_width",
            height=620,
        )

        left = pn.Column(
            pn.pane.Markdown(
                "**Response** \u00b7 token background shows entropy "
                "(uncertainty), from light to deep red",
                margin=(0, 10),
                styles={"font-size": "1rem"},
            ),
            strip_container,
            width=520,
        )
        right = pn.Column(metrics, table, sizing_mode="stretch_width")

        # Stash for the update handlers, which receive only the change event.
        # The token strip itself is created per prompt by ``_rebuild_logits_strip``.
        self._logits_prompt_select = prompt_select
        self._logits_strip_container = strip_container
        self._logits_token_strip: _TokenStrip | None = None
        self._logits_metrics = metrics
        self._logits_table = table

        # Selecting a prompt rebuilds the token strip (resetting to its first
        # token); clicking a token refreshes the table and metrics.
        prompt_select.param.watch(self._on_logits_prompt_change, "value")

        # Initial render for the first prompt and its first token.
        self._rebuild_logits_strip()
        self._refresh_logits_position()

        return self._tab_container(
            prompt_select,
            pn.Row(left, right, sizing_mode="stretch_width"),
        )

    def _prompt_labels(self) -> list[str]:
        """Build a unique, one-line label for each generation's prompt.

        Returns:
            One label per generation, in order, disambiguated with a positional
            suffix when several prompts share the same text.
        """
        counts: dict[str, int] = {}
        for generation in self.output.generations:
            counts[generation.prompt_text] = counts.get(generation.prompt_text, 0) + 1
        seen: dict[str, int] = {}
        labels: list[str] = []
        for generation in self.output.generations:
            text = generation.prompt_text.replace("\n", " ")
            if counts[generation.prompt_text] > 1:
                seen[generation.prompt_text] = seen.get(generation.prompt_text, 0) + 1
                text = f"{text} ({seen[generation.prompt_text]})"
            labels.append(text)
        return labels

    def _on_logits_prompt_change(self, _event: Any) -> None:
        """Rebuild the token strip and refresh for the newly selected prompt.

        Args:
            _event: The prompt-selector change event (unused).
        """
        self._rebuild_logits_strip()
        self._refresh_logits_position()

    def _on_logits_token_change(self, _event: Any) -> None:
        """Refresh the table and metrics for the newly selected token.

        Args:
            _event: The token-strip selection event (unused).
        """
        self._refresh_logits_position()

    def _rebuild_logits_strip(self) -> None:
        """Create a fresh token strip for the selected prompt and mount it.

        A new :class:`_TokenStrip` is built (rather than the existing one
        mutated) because its token spans are baked in at construction (see
        :class:`_TokenStrip`). Selection starts at the first token, and a
        watcher refreshes the table/metrics on each click.
        """
        generation = self.output.generations[self._logits_prompt_select.value]
        tokenizer = self.output.model.tokenizer
        entropies = cast(torch.Tensor, generation.entropy)
        spans = []
        # Decode each token to its real text, with whitespace made visible. The
        # text is *not* baked into the span markup: the spans are emitted empty
        # and their text is set as ``textContent`` on the frontend from the
        # ``tokens`` list below, so a tag-like token (e.g. ``<think>``) shows
        # as literal text rather than being parsed as HTML (see ``_TokenStrip``).
        tokens = [
            _token_text(tokenizer, token_id)
            for token_id in generation.generated_token_ids
        ]
        for index in range(len(tokens)):
            # Background shades each token by its entropy (uncertainty): low is
            # near-transparent, high approaches saturated red, normalized
            # against a fixed cap. A small right margin keeps adjacent tokens
            # visually separated now that the background encodes entropy.
            alpha = min(float(entropies[index]) / _ENTROPY_COLOR_CAP, 1.0)
            spans.append(
                f'<span data-index="{index}" '
                f'style="background: rgba(244, 67, 54, {alpha:.3f}); '
                "padding: 1px 0; margin-right: 2px; cursor: pointer; "
                'font-family: monospace; font-size: 1rem;"></span>'
            )
        # Join with a zero-width space between tokens: it is an allowed line-
        # break point, so lines wrap *between* tokens (a token itself breaks
        # only via the container's ``overflow-wrap: break-word`` when it alone
        # exceeds the width), while the spans stay plain inline -- keeping their
        # backgrounds and the selection outline sized to the text.
        strip = _TokenStrip(
            html="\u200b".join(spans),
            tokens=tokens,
            outline=(
                _TOKEN_STRIP_SELECTED_OUTLINE_DARK
                if pn.config.theme == "dark"
                else _TOKEN_STRIP_SELECTED_OUTLINE_LIGHT
            ),
            sizing_mode="stretch_width",
        )
        strip.param.watch(self._on_logits_token_change, "selected")
        self._logits_token_strip = strip
        self._logits_strip_container.objects = [strip]

    def _refresh_logits_position(self) -> None:
        """Refresh the table and metrics for the selected prompt and token.

        The selected token's outline is moved client-side by the strip itself
        (see :class:`_TokenStrip`), so only the table and metrics are updated
        here.
        """
        generation = self.output.generations[self._logits_prompt_select.value]
        assert self._logits_token_strip is not None
        position = self._logits_token_strip.selected

        token_ids = cast(torch.Tensor, generation.top_token_ids)[position]
        logits = cast(torch.Tensor, generation.top_logits)[position]
        probs = cast(torch.Tensor, generation.top_probs)[position]
        entropy = float(cast(torch.Tensor, generation.entropy)[position])

        tokenizer = self.output.model.tokenizer
        ids = token_ids.tolist()
        self._logits_table.value = pd.DataFrame(
            {
                # The rows are logit-ordered, so rank is the 1-based position.
                "rank": range(1, len(ids) + 1),
                "id": ids,
                "token": [_token_text(tokenizer, token_id) for token_id in ids],
                "logit": logits.float().tolist(),
                "probability": probs.float().tolist(),
                # A copy of the probability, rendered as a bar (see the ``bar``
                # formatter). The exact value is kept; the formatter truncates
                # the display.
                "bar": probs.float().tolist(),
            }
        )

        # Metrics for the chosen token at this position. Its rank and
        # probability come from matching its id within the stored top-k; when it
        # fell outside the top-k (rare, and only under sampling) they are simply
        # omitted rather than shown as unavailable.
        chosen_id = generation.generated_token_ids[position]
        chosen_string = _token_text(tokenizer, chosen_id)
        matches = (token_ids == chosen_id).nonzero()
        if matches.numel():
            rank = int(matches[0].item()) + 1
            details = f" (rank {rank}, probability {float(probs[rank - 1]):.3f})"
        else:
            details = ""
        self._logits_metrics.object = (
            f"**Chosen token:** `{chosen_string}`{details} "
            f"\u00b7 **Entropy:** {entropy:.3f} nats"
        )

    def _build_hidden_states_tab(self) -> pn.viewable.Viewable:
        """Build the *Hidden States* tab: a dimensionality-reduced scatter plot.

        Each prompt's first-token hidden state (at a chosen layer) is projected
        to 2-D or 3-D with a chosen dimensionality-reduction method and plotted
        as one point, colored by its prompt group. A layer menu sits on the
        left; method and dimensionality selectors sit above the plot, and a
        color legend below it (shown only when there are real prompt groups).

        With fewer than :data:`_MIN_PROMPTS` prompts nothing meaningful can be
        projected, so a message is shown instead. Methods that need more prompts
        than are available are disabled.

        Returns:
            A Panel layout containing the plot and its controls.
        """
        num_prompts = len(self.output.generations)
        if num_prompts < _MIN_PROMPTS:
            return self._tab_container(
                pmui.Alert(
                    object=(
                        f"Hidden states can only be visualized for at least "
                        f"{_MIN_PROMPTS} prompts (there are {num_prompts}). "
                        "Dimensionality reduction needs several points to place "
                        "relative to one another."
                    ),
                    severity="info",
                    margin=(5, 10),
                    sizing_mode="stretch_width",
                )
            )

        # ----- Layer menu (left) ----------------------------------------------
        # Row 0 of the hidden-state tensor is the embedding output; rows 1..N
        # are the decoder layers. The embedding is excluded: for the first-token
        # position it is the embedding of the last prompt token, which is
        # (almost) always the same chat-template token across prompts, so it
        # collapses to a single uninformative point. List the decoder layers
        # with the last on top, so the menu reads deepest-first, defaulting to
        # the last layer.
        # The hidden-states tab is only built when hidden states were captured,
        # so ``first_token_hidden_states`` is present on every generation.
        num_rows = cast(
            torch.Tensor, self.output.generations[0].first_token_hidden_states
        ).shape[0]
        # Map each menu position to the tensor row it selects (row 0, the
        # embedding, is omitted).
        self._hs_layer_rows = list(range(num_rows - 1, 0, -1))
        layer_menu = pmui.MenuList(
            items=[
                {"label": self._layer_label(row), "icon": None}
                for row in self._hs_layer_rows
            ],
            active=0,
            color="primary",
            width=180,
            height=700,
            styles={"overflow-y": "auto"},
        )

        # ----- Controls (above the plot) --------------------------------------
        # Offer only the methods that can run for this prompt count; a method
        # whose parameter constraints can't be met is omitted entirely
        # (``RadioButtonGroup`` has no per-option disabling). PCA is always
        # available, since the tab is only built at all when there are at least
        # ``_MIN_PROMPTS`` prompts.
        method_options = [
            name
            for name, (_cls, params) in _DR_METHODS.items()
            if params(num_prompts) is not None
        ]
        # Keep each group's buttons on a single line: the button labels (e.g.
        # "t-SNE") must never wrap.
        no_wrap = [
            ".MuiToggleButtonGroup-root { flex-wrap: nowrap; white-space: nowrap; }"
        ]
        method_group = pmui.RadioButtonGroup(
            options=method_options,
            value="PCA",
            margin=(0, 10),
            sizing_mode="fixed",
            stylesheets=no_wrap,
        )
        dims_group = pmui.RadioButtonGroup(
            options=["2D", "3D"],
            value="2D",
            margin=(0, 10),
            sizing_mode="fixed",
            stylesheets=no_wrap,
        )
        controls = pn.FlexBox(
            method_group,
            dims_group,
            flex_wrap="wrap",
            justify_content="space-between",
            sizing_mode="stretch_width",
        )

        # ----- Plot and legend (right) ----------------------------------------
        plot_pane = pn.pane.Plotly(
            sizing_mode="stretch_width",
            height=600,
            # Hide the mode bar entirely (its zoom/pan/select tools don't apply
            # to a fixed dimensionality-reduction scatter) and disable
            # scroll-wheel zoom, leaving only hover and -- in 3-D -- rotation.
            config={
                "displayModeBar": False,
                "scrollZoom": False,
                "displaylogo": False,
            },
        )
        legend = pn.pane.HTML(sizing_mode="stretch_width", margin=(0, 10))
        plot_column = pn.Column(
            controls,
            plot_pane,
            legend,
            sizing_mode="stretch_width",
        )

        # Stash the widgets and plot panes so the (async) update handler -- which
        # receives only the change event -- can read the current selection and
        # target the right panes.
        self._hs_plot_pane = plot_pane
        self._hs_legend = legend
        self._hs_layer_menu = layer_menu
        self._hs_method_group = method_group
        self._hs_dims_group = dims_group

        # A monotonic counter identifying the latest requested update. Each
        # interactive run captures its value and, after its (slow) reduction,
        # redraws only if it is still the latest -- so a superseded run silently
        # discards its stale result instead of overwriting a newer plot.
        self._hs_generation = 0

        # Interactive updates: elsewhere an async watcher runs the reduction
        # off the event loop behind a loading overlay; in Colab a *synchronous*
        # watcher is required instead. A coroutine watcher is scheduled by param
        # as a detached task off the widget's change dispatch, and Colab does
        # not push the model changes such a task produces -- so the plot would
        # never update (see ``_on_hidden_states_change_colab``). The synchronous
        # handler runs inline within the frontend-triggered change dispatch,
        # whose resulting changes Colab does deliver.
        handler = (
            self._on_hidden_states_change_colab
            if _in_colab()
            else self._on_hidden_states_change
        )
        layer_menu.param.watch(handler, "active")
        method_group.param.watch(handler, "value")
        dims_group.param.watch(handler, "value")

        # A box-selection in the plot records the selected prompts (and the
        # displayed layer) on the output, exposing them via
        # ``Output.selected_hidden_states``.
        plot_pane.param.watch(self._on_hidden_states_select, "selected_data")

        # Render the initial plot synchronously, here in the build. The build
        # already runs behind the container's loading spinner, and doing it
        # inline keeps the update in the same (document) context as the build --
        # unlike scheduling it as a separate async job, whose context depends on
        # how the build itself was reached (e.g. a deferred initial render has
        # no document context, so its plot update would not sync to the
        # browser).
        figure, legend_html = self._compute_hidden_states_figure()
        plot_pane.object = figure
        legend.object = legend_html

        return self._tab_container(
            pn.Row(layer_menu, plot_column, sizing_mode="stretch_width"),
        )

    def _on_hidden_states_select(self, event: Any) -> None:
        """Record the plot's box-selection as the output's hidden-state selection.

        The selection event carries the selected points, each indexing into the
        single scatter trace (which is in prompt order), so their point numbers
        are the generation indices. These -- together with the currently
        displayed layer -- are recorded on the output for
        :attr:`Output.selected_hidden_states`. An empty or absent selection
        (e.g. after clearing) clears it.

        Args:
            event: The ``selected_data`` parameter-change event from the plot.
        """
        data = event.new
        points = data.get("points") if data else None
        indices = [point["pointNumber"] for point in points] if points else None
        self.output._set_hidden_state_selection(indices, self._hs_layer_row)

    async def _on_hidden_states_change(self, _event: Any) -> None:
        """Recompute and redraw the plot after a control change.

        Runs as a param async watcher (which Panel executes within the document
        context, so the plot update reaches the browser). The reduction runs off
        the event loop to keep the UI responsive, behind a loading overlay; if a
        newer selection supersedes this one mid-reduction, the stale result is
        discarded (see the generation counter).

        Args:
            _event: The parameter-change event (unused; the selection is read
                from the stored widgets).
        """
        self._hs_generation += 1
        generation = self._hs_generation

        # The old selection refers to the previously displayed data, which is
        # about to be replaced, so clear it. (Redrawing the plot also drops the
        # visual box-selection.)
        self.output._set_hidden_state_selection(None, self._hs_layer_row)

        self._hs_plot_pane.loading = True
        figure, legend_html = await asyncio.to_thread(
            self._compute_hidden_states_figure
        )
        # Discard if a newer selection has since been requested: its own run
        # owns the plot and loading state.
        if generation != self._hs_generation:
            return
        self._hs_plot_pane.object = figure
        self._hs_plot_pane.loading = False
        self._hs_legend.object = legend_html

    def _on_hidden_states_change_colab(self, _event: Any) -> None:
        """Recompute and redraw the plot after a control change, in Colab.

        The *synchronous* counterpart of :meth:`_on_hidden_states_change`, wired
        as the watcher only in Colab. A coroutine watcher is scheduled by param
        as a detached task whose resulting model changes Colab does not push to
        the browser, so the plot never updates; running synchronously keeps the
        reduction and redraw inline within the frontend-triggered change
        dispatch, whose changes Colab does deliver. The reduction runs on the
        event-loop thread (blocking the UI briefly) and there is no loading
        overlay -- showing one relies on the same missing mid-handler push --
        and the generation guard is unnecessary since a synchronous run cannot
        be interleaved with another.

        Args:
            _event: The parameter-change event (unused; the selection is read
                from the stored widgets).
        """
        self._hs_generation += 1

        # Clear the stale selection (see ``_on_hidden_states_change``).
        self.output._set_hidden_state_selection(None, self._hs_layer_row)

        figure, legend_html = self._compute_hidden_states_figure()
        self._hs_plot_pane.object = figure
        self._hs_legend.object = legend_html

    @staticmethod
    def _layer_label(row: int) -> str:
        """Return the display label for a decoder-layer hidden-state tensor row.

        Args:
            row: The row index into the ``(num_layers + 1, hidden)`` tensor
                (``1..N``; the embedding at row 0 is not shown).

        Returns:
            ``"Layer <n>"`` for decoder layer ``n``.
        """
        return f"Layer {row}"

    def _compute_hidden_states_figure(self) -> tuple[go.Figure, str]:
        """Reduce and build the scatter figure for the current selection.

        Reads the current layer/method/dimensionality from the stored widgets,
        runs the dimensionality reduction, and builds the figure and legend.
        Pure and synchronous (no pane or loading-state side effects), so it is
        safe to call both inline (initial render) and from a worker thread (via
        :func:`asyncio.to_thread` on an interactive update).

        Returns:
            A ``(figure, legend_html)`` tuple.
        """
        # ``MenuList.active`` is ``int | tuple`` -- for this flat list it is a
        # single-element tuple like ``(2,)``; normalize to the leading index
        # (0 when nothing is selected).
        active = self._hs_layer_menu.active
        if isinstance(active, tuple):
            active = active[0] if active else 0
        row = self._hs_layer_rows[active or 0]
        method = self._hs_method_group.value
        n_components = 3 if self._hs_dims_group.value == "3D" else 2

        # Remember which layer is displayed, so a subsequent box-selection
        # records the right layer's vectors.
        self._hs_layer_row = row

        # Stack the chosen layer's vector across all prompts into
        # ``(num_prompts, hidden)``, upcast from the stored fp16 to float32.
        vectors = torch.stack(
            [
                cast(torch.Tensor, gen.first_token_hidden_states)[row]
                for gen in self.output.generations
            ]
        ).float()

        coordinates = self._reduce(vectors, method, n_components)
        return self._hidden_states_figure(coordinates, n_components)

    @staticmethod
    def _reduce(vectors: torch.Tensor, method: str, n_components: int) -> torch.Tensor:
        """Reduce hidden-state vectors to ``n_components`` dimensions.

        Moves the vectors to the GPU when one is available (TorchDR is markedly
        faster there), runs the chosen method with a fixed seed for reproducible
        embeddings, and returns the coordinates on the CPU. Each method's
        neighbor-count parameter is supplied by its entry in
        :data:`_DR_METHODS`, which encodes the method's exact constraints.

        Args:
            vectors: The ``(num_prompts, hidden)`` hidden states.
            method: The method label (a key of :data:`_DR_METHODS`).
            n_components: The target dimensionality (2 or 3).

        Returns:
            A ``(num_prompts, n_components)`` float tensor on the CPU.
        """
        estimator_class, params = _DR_METHODS[method]
        num_prompts = vectors.shape[0]

        kwargs: dict[str, Any] = {
            "n_components": n_components,
            "random_state": _SEED,
            "verbose": False,
            # Use the pure-PyTorch distance backend. The neighbor-based methods
            # default to ``backend="faiss"``, but FAISS is an optional (and here
            # uninstalled) dependency; ``None`` routes to torch operations,
            # which need no extra package.
            "backend": None,
        }
        # The method-specific neighbor parameter (e.g. ``perplexity`` or
        # ``n_neighbors``), computed for this prompt count. Only runnable
        # methods are offered, so this is never ``None`` here.
        method_params = params(num_prompts)
        assert method_params is not None
        kwargs.update(method_params)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        estimator = estimator_class(**kwargs)
        # ``fit_transform`` returns a tensor on the compute device; bring the
        # coordinates back to the CPU for plotting.
        gpu_vectors = vectors.to(device)
        coordinates = estimator.fit_transform(gpu_vectors).detach().to("cpu").float()
        # Free the GPU copies promptly (both the moved-in vectors and, via the
        # estimator, its intermediate state) so repeated selections don't let
        # cached device memory accumulate.
        del gpu_vectors, estimator
        if device == "cuda":
            torch.cuda.empty_cache()

        # Degenerate inputs (e.g. embedding vectors that are identical across
        # prompts, so the data has rank < n_components) can make a method return
        # fewer columns than requested. Pad with zeros to exactly n_components
        # so the plot always has the axes it expects.
        if coordinates.shape[1] < n_components:
            padding = torch.zeros(
                coordinates.shape[0],
                n_components - coordinates.shape[1],
            )
            coordinates = torch.cat([coordinates, padding], dim=1)
        return coordinates

    def _hidden_states_figure(
        self, coordinates: torch.Tensor, n_components: int
    ) -> tuple[go.Figure, str]:
        """Build the scatter figure and legend HTML from reduced coordinates.

        Points are colored by prompt group. When there are no real groups (the
        single implicit empty group) every point uses the first palette color
        and the legend is empty.

        Args:
            coordinates: The ``(num_prompts, n_components)`` reduced coordinates.
            n_components: The plotted dimensionality (2 or 3).

        Returns:
            A ``(figure, legend_html)`` tuple.
        """
        groups = self.output.groups
        has_groups = groups != [""]
        group_color = {
            group: _MATERIAL_COLORS[_GROUP_COLOR_KEYS[index % len(_GROUP_COLOR_KEYS)]]
            for index, group in enumerate(groups)
        }
        point_colors = [
            group_color[generation.group] for generation in self.output.generations
        ]
        # Hover text: the full prompt, so points can be identified. Wrapped to
        # a fixed character width so a long prompt doesn't render as one very
        # wide tooltip line. See ``_wrap_hover_text`` for how a prompt's own
        # (intentional) line breaks are kept visually distinct from the breaks
        # inserted by this wrapping.
        hover_text = [
            _wrap_hover_text(generation.prompt_text)
            for generation in self.output.generations
        ]

        points = coordinates.numpy()
        if n_components == 3:
            trace = go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode="markers",
                marker={"size": 3, "color": point_colors, "opacity": 0.85},
                text=hover_text,
                hoverinfo="text",
            )
        else:
            trace = go.Scatter(
                x=points[:, 0],
                y=points[:, 1],
                mode="markers",
                marker={"size": 12, "color": point_colors, "opacity": 0.85},
                text=hover_text,
                hoverinfo="text",
            )

        figure = go.Figure(data=[trace])
        # A figure carries its own Plotly template, independent of Panel's
        # ``theme`` (which styles only the Material components).
        template = "plotly_dark" if pn.config.theme == "dark" else "plotly"
        # Points share one trace and are colored per-marker, so Plotly's own
        # (trace-keyed) legend is disabled; the group legend is rendered
        # separately below the plot.
        figure.update_layout(
            template=template,
            showlegend=False,
            # ``autoexpand=False`` keeps Plotly from reserving margin space for
            # axis components (e.g. where the tick labels used to be).
            margin={"l": 0, "r": 0, "t": 0, "b": 0, "autoexpand": False},
        )
        # Hide the tick labels and axis titles: the reduced coordinates have no
        # meaningful scale, so the numbers would only be noise. The box and
        # background are left to the (theme-dependent) template selected above.
        bare = {"showticklabels": False, "title": {"text": ""}}
        if n_components == 3:
            figure.update_layout(scene={"xaxis": bare, "yaxis": bare, "zaxis": bare})
        else:
            # Drag a rectangle to select the points inside it, rather than zoom
            # (which would be meaningless on a fixed, scaleless scatter).
            figure.update_layout(dragmode="select")
            # Also drop the 2-D grid lines and the zero lines (the axis-like
            # lines Plotly draws at x=0 and y=0), keeping the background: they
            # only convey the meaningless coordinate scale.
            figure.update_xaxes(showgrid=False, zeroline=False, **bare)
            figure.update_yaxes(showgrid=False, zeroline=False, **bare)

        # The legend maps each group's color swatch to its label, shown only
        # when there are real groups.
        if has_groups:
            entries = "".join(
                f'<span style="display:inline-flex;align-items:center;'
                f'margin-right:16px;">'
                f'<span style="width:12px;height:12px;border-radius:50%;'
                f'background:{group_color[group]};margin-right:6px;"></span>'
                f"{group}</span>"
                for group in groups
            )
            legend_html = f'<div style="padding:6px 0;">{entries}</div>'
        else:
            legend_html = ""

        return figure, legend_html

    def _build_attentions_tab(self) -> pn.viewable.Viewable:
        """Build the *Attentions* tab: the prompt's self-attention as a heatmap.

        A searchable prompt selector sits at the top and a layer menu on the
        left, mirroring the Logits and Hidden States tabs. A head selector
        (defaulting to the mean over heads) sits above a table showing the
        chosen layer/head's ``(query, key)`` attention matrix: rows are query
        tokens, columns are key tokens, and each cell's background shades its
        weight (per-matrix min-max). The causal upper triangle is left blank.

        The head selector is repopulated whenever the layer changes, since a
        hybrid model's layers may differ in head count or lack attention
        entirely.

        Returns:
            A Panel layout for inspecting the attention weights.
        """
        # ----- Prompt selector (top) ------------------------------------------
        labels = self._prompt_labels()
        prompt_select = pmui.Select(
            label="Prompt",
            options={label: index for index, label in enumerate(labels)},
            value=0,
            searchable=True,
            margin=(5, 10),
            sizing_mode="stretch_width",
        )

        # ----- Layer menu (left) ----------------------------------------------
        # One entry per captured attention layer, deepest-first, defaulting to
        # the last. ``prompt_attentions`` is compact (attention layers only), so
        # a menu position indexes it directly, while the label shows the layer's
        # *true* (1-based) position from ``attention_layer_indices`` -- which for
        # a hybrid model is not consecutive.
        first = self.output.generations[0]
        true_indices = cast(list, first.attention_layer_indices)
        num_attn_layers = len(cast(list, first.prompt_attentions))
        # Menu positions map to compact ``prompt_attentions`` indices, listed
        # deepest-first.
        self._attn_positions = list(range(num_attn_layers - 1, -1, -1))
        layer_menu = pmui.MenuList(
            items=[
                {"label": f"Layer {true_indices[position] + 1}", "icon": None}
                for position in self._attn_positions
            ],
            active=0,
            color="primary",
            width=180,
            height=700,
            styles={"overflow-y": "auto"},
        )

        # ----- Head selector (above the matrix) -------------------------------
        head_select = pmui.Select(
            label="Head",
            options={"Mean": -1},
            value=-1,
            margin=(5, 10),
            sizing_mode="stretch_width",
        )

        # ----- Matrix ---------------------------------------------------------
        # The matrix Tabulator is recreated (not mutated) on each change: a
        # fresh table renders wholesale, whereas updating an existing table's
        # ``value`` diffs and re-patches every cell (slow for a large matrix,
        # causing a multi-second delay), and construction is also the clean path
        # for applying the per-matrix ``Styler``. It lives in a stable container
        # the rebuilds swap into.
        matrix_container = pn.Column(sizing_mode="stretch_width")

        right = pn.Column(head_select, matrix_container, sizing_mode="stretch_width")

        self._attn_prompt_select = prompt_select
        self._attn_layer_menu = layer_menu
        self._attn_head_select = head_select
        self._attn_matrix_container = matrix_container

        prompt_select.param.watch(self._on_attn_layer_change, "value")
        layer_menu.param.watch(self._on_attn_layer_change, "active")
        head_select.param.watch(self._on_attn_head_change, "value")

        # Populate the head selector for the initial layer and render.
        self._refresh_attn_heads()
        self._refresh_attn_matrix()

        return self._tab_container(
            prompt_select,
            pn.Row(layer_menu, right, sizing_mode="stretch_width"),
        )

    def _attn_selection(self) -> tuple[Generation, int]:
        """Return the selected generation and layer index for the Attentions tab.

        Returns:
            The selected :class:`Generation` and the position (into its compact
            ``prompt_attentions`` list) currently chosen in the layer menu.
        """
        generation = self.output.generations[self._attn_prompt_select.value]
        active = self._attn_layer_menu.active
        if isinstance(active, tuple):
            active = active[0] if active else 0
        return generation, self._attn_positions[active or 0]

    def _on_attn_layer_change(self, _event: Any) -> None:
        """Repopulate the head selector for the new layer, then redraw.

        Args:
            _event: The prompt- or layer-selector change event (unused).
        """
        self._refresh_attn_heads()
        self._refresh_attn_matrix()

    def _on_attn_head_change(self, _event: Any) -> None:
        """Redraw the matrix for the newly selected head.

        Args:
            _event: The head-selector change event (unused).
        """
        self._refresh_attn_matrix()

    def _refresh_attn_heads(self) -> None:
        """Repopulate the head selector for the current prompt and layer.

        Offers ``Mean`` (the default) plus one entry per head of the selected
        layer's attention. The number of heads can differ between layers in a
        hybrid model, so this runs on every layer change.
        """
        generation, position = self._attn_selection()
        attention = cast(list, generation.prompt_attentions)[position]
        options: dict[str, int] = {"Mean": -1}
        for head in range(attention.shape[0]):
            # Displayed 1-based, matching the layer menu's labels, while the
            # option's value stays the 0-based index used to slice the
            # attention tensor.
            options[f"Head {head + 1}"] = head
        # Reset to ``Mean`` whenever the options change, so a stale head index
        # from a previous layer can't select out of range.
        self._attn_head_select.options = options
        self._attn_head_select.value = -1

    def _refresh_attn_matrix(self) -> None:
        """Redraw the attention matrix for the current prompt, layer, and head.

        Builds a ``(query, key)`` table -- query tokens as the row index, key
        tokens as the columns -- of the selected head's weights (or their mean
        over heads), colored per-matrix by weight with the causal upper triangle
        left blank.
        """
        generation, position = self._attn_selection()
        attention = cast(list, generation.prompt_attentions)[position]

        head = self._attn_head_select.value
        # ``(num_heads, q, k)`` -> ``(q, k)``: mean over heads, or one head.
        weights = attention.float()
        weights = weights.mean(0) if head == -1 else weights[head]

        # Blank the causal upper triangle (a query never attends to later keys)
        # by setting it to NaN.
        weights = weights.masked_fill(
            torch.triu(torch.ones_like(weights, dtype=torch.bool), diagonal=1),
            float("nan"),
        )

        # Color from 0 up to a high percentile of the real weights rather than
        # the maximum: a query attending almost entirely to one key (e.g. the
        # first token, which can only attend to itself, giving 1.0) would
        # otherwise saturate the scale and wash out every subtler weight.
        # Cells above ``vmax`` simply clip to the deepest color. The percentile
        # is taken over the finite (lower-triangular) weights only; the NaN
        # upper triangle is excluded, and a degenerate all-equal matrix falls
        # back to a positive ``vmax`` so a gradient is still produced.
        finite = weights[~torch.isnan(weights)]
        vmin = 0.0
        vmax = float(torch.quantile(finite, 0.99))
        if vmax <= vmin:
            vmax = float(finite.max()) or 1.0

        tokenizer = self.output.model.tokenizer
        tokens = [
            _token_text(tokenizer, token_id) for token_id in generation.prompt_token_ids
        ]
        # Columns need unique keys (repeated tokens would collide), so key them
        # by position; the displayed column title is the plain token (see
        # ``titles`` below). The row index shows the plain token directly
        # (duplicate index labels are fine).
        columns = [str(column) for column in range(len(tokens))]
        # The row index shows the token directly, but a Styler requires unique
        # index labels (repeated tokens are common), so disambiguate duplicates
        # with trailing zero-width spaces -- invisible, so each row still reads
        # as its token.
        index = [token + "\u200b" * position for position, token in enumerate(tokens)]

        # ``index``/``columns`` are typed as ``Axes``, which does not admit a
        # plain ``list[str]``; cast to satisfy the checker.
        frame = pd.DataFrame(
            weights.numpy(),
            index=cast(Any, index),
            columns=cast(Any, columns),
        )
        # Only the background gradient is taken from the ``Styler``; Panel
        # ignores a styler's ``.format``, so the fixed three-decimal display is
        # done with a Tabulator number formatter (below) instead.
        red, green, blue = _ATTENTION_GRADIENT_RGB
        span = vmax - vmin

        def _cell_style(value: float) -> str:
            # Masked causal cells (no score).
            if pd.isna(value):
                return _ATTENTION_MASK_STYLE
            # Normalize the weight to ``0..1`` against the (clipped) scale, then
            # map to an opacity. The top of the range clips to ``_MAX_ALPHA``.
            fraction = (float(value) - vmin) / span if span > 0 else 0.0
            alpha = max(0.0, min(fraction, 1.0)) * _ATTENTION_GRADIENT_MAX_ALPHA
            return f"background-color: rgba({red}, {green}, {blue}, {alpha:.3f});"

        styler = frame.style.map(_cell_style)

        # Column titles show the plain token (the field is the position); the
        # index (corner) header names the two axes with direction arrows --
        # ``Key \u2192`` (columns go right) above ``\u2193 Query`` (rows go
        # down) -- each arrow bound to its word so the meaning survives
        # wrapping. Titles render as HTML, so the ``<br>`` forces the two lines,
        # and the token titles are escaped (a tag-like token such as
        # ``<think>`` would otherwise vanish); the row index renders as text and
        # needs no escaping. A fresh Tabulator is built from the ``Styler`` and
        # swapped in (see ``_build_attentions_tab``).
        # ``Key`` inherits the column-title color; ``Query`` is colored inline
        # to match the row headers.
        titles = {
            "index": (
                "Key \u2192<br><br>"
                f'<span style="color: {_ATTENTION_QUERY_COLOR}">'
                "\u2193 Query</span>"
            )
        }
        titles.update((col, html.escape(token)) for col, token in zip(columns, tokens))
        # Fixed three decimals so trailing zeros keep the numbers aligned; the
        # blank causal upper triangle (NaN) renders empty. A bokeh
        # ``NumberFormatter`` (passed as an object, not a Tabulator ``{"type":
        # ...}`` dict) is used because it honors ``nan_format`` -- the Tabulator
        # ``money`` formatter ignores it and shows ``NaN``. Centered to match
        # the cell centering applied by ``_ATTENTION_MATRIX_STYLESHEET``.
        formatters = {
            col: NumberFormatter(format="0.000", nan_format="", text_align="center")
            for col in columns
        }
        # Center every data column's content on both axes.
        configuration = {
            "columns": [
                # The row-header (index) column: vertical centering only.
                {"field": "index", "vertAlign": "middle"},
                *(
                    {
                        "field": col,
                        "hozAlign": "center",
                        "vertAlign": "middle",
                        "headerHozAlign": "center",
                    }
                    for col in columns
                ),
            ],
            # Outline the hovered cell and its row/column headers.
            "columnDefaults": {
                "cellMouseEnter": pn.io.JSCode(
                    _attention_cell_mouse_enter(
                        _ATTENTION_CELL_HOVER_SHADOW_DARK
                        if pn.config.theme == "dark"
                        else _ATTENTION_CELL_HOVER_SHADOW_LIGHT
                    )
                ),
                "cellMouseLeave": pn.io.JSCode(_ATTENTION_CELL_MOUSE_LEAVE),
            },
        }
        matrix = pn.widgets.Tabulator(
            styler,
            titles=titles,
            formatters=formatters,
            configuration=configuration,
            # A uniform fixed column width reads as a clean grid; ``fit_data``
            # sizing looked ragged.
            widths=76,
            disabled=True,
            selectable=False,
            pagination=None,
            show_index=True,
            # Freeze the query-token index column so it stays visible when
            # scrolling right; column headers are sticky by default.
            frozen_columns=["index"],
            sortable=False,
            stylesheets=[_ATTENTION_MATRIX_STYLESHEET],
            sizing_mode="stretch_width",
            height=620,
        )
        self._attn_matrix_container.objects = [matrix]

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

        def _capture_colab(event: Any) -> None:
            # A *synchronous* handler, used only in Colab. A coroutine handler
            # (as used elsewhere) is scheduled by param as a detached task off
            # the button's ``clicks`` watcher dispatch, and Colab does not push
            # the model changes such a task produces -- so the capture would
            # happen but the rebuilt tabs would never reach the browser. Run
            # synchronously instead: the capture and tab rebuild then execute
            # inline within the frontend-triggered ``clicks`` dispatch, whose
            # resulting changes Colab does deliver. The loading overlays are
            # skipped because showing them relies on a mid-handler push Colab
            # cannot perform anyway; the UI simply blocks until the rebuilt
            # tabs appear.
            self.output._capture_signal(signal)
            self._rebuild_tabs()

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

        return _capture_colab if _in_colab() else _capture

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


class OutputsViewer(Viewer):
    """A Panel viewer that renders an :class:`Outputs` collection.

    The viewer shows a :class:`panel_material_ui.Select` above an
    :class:`OutputViewer`. The select switches between the wrapped outputs (by
    their producing model's source), and the ``OutputViewer`` below it displays
    whichever output is currently selected. This mirrors
    :class:`~lophius.models_ui.ModelsViewer`.

    Attributes:
        outputs: The output collection being displayed.
    """

    outputs: Outputs

    def __init__(self, outputs: Outputs, **params: Any) -> None:
        """Initialize the viewer.

        Args:
            outputs: The output collection to display.
            **params: Additional parameters forwarded to the Panel ``Viewer``.
        """
        self.outputs = outputs
        super().__init__(**params)

        # Build a distinct display label for each output, keyed on its
        # producing model's ``source``, mapping it to a persistent
        # ``OutputViewer``. Several outputs can share the same source (e.g. the
        # same checkpoint loaded twice with different kwargs), so duplicate
        # labels are disambiguated with a positional suffix to keep the
        # select's options -- and thus its selection -- unambiguous. The
        # viewers are created once and reused, so per-output UI state (active
        # tab and any captured signals) persists across switching.
        self._viewers: dict[str, OutputViewer] = {}
        label_counts: Counter[str] = Counter(
            output.model.source for output in outputs.outputs
        )
        seen: Counter[str] = Counter()
        for output in outputs.outputs:
            label = output.model.source
            if label_counts[label] > 1:
                seen[label] += 1
                label = f"{label} ({seen[label]})"
            # ``defer_build=False``: this viewer, not the inner
            # ``OutputViewer``, drives the build (in ``_build_all``) and owns
            # the single loading spinner, so the inner viewer never shows a
            # spinner of its own.
            self._viewers[label] = OutputViewer(output, defer_build=False)

        # A stable wrapper column that mounts every ``OutputViewer`` at once
        # (see ``_build_all``); only the selected one is left visible.
        # Switching the select just toggles which is visible (client-side, see
        # ``_build_all``). ``min_height`` matches the inner ``OutputViewer``
        # container's pinned height so the wrapper reserves the viewer's space
        # while it is still empty during the initial build, rather than
        # collapsing to nothing and making the loading spinner cover only the
        # select.
        self._viewer_container = pn.Column(
            min_height=_VIEWER_HEIGHT,
            sizing_mode="stretch_width",
        )

        self._select = pmui.Select(
            options=list(self._viewers),
            value=next(iter(self._viewers)),
            label="Model",
            margin=(5, 10),
            sizing_mode="stretch_width",
        )
        # The switch happens client-side: a JS callback on the select
        # (attached in ``_build_all``) toggles the pre-built viewers'
        # visibility directly in the browser, so the displayed output changes
        # in the same frame as the selection -- regardless of whether (or
        # when) the change event reaches the kernel over the notebook's
        # unreliable comm channel. The browser is the *sole* writer of these
        # visibilities; there is deliberately no Python watcher mirroring the
        # switch (see ``_link_switch_visibility``).

        # The overall container (select + viewer) returned by ``__panel__``. Its
        # ``loading`` flag shows a spinner over the whole viewer (the select
        # included) during the one-time initial build in ``_build_all``. Once
        # built, switching outputs is an instant, client-side visibility toggle
        # that needs no spinner.
        self._container = pn.Column(
            self._select,
            self._viewer_container,
            sizing_mode="stretch_width",
        )

        # Build and mount every inner viewer up front, deferred behind the
        # spinner. Pre-building is what makes the client-side switching
        # possible at all: visibility can only be toggled on views that are
        # already mounted in the browser. It also keeps every later switch
        # free of heavy work.
        self._container.loading = True
        _defer(self._build_all)

    def __repr__(self) -> str:
        """Return a concise representation showing the wrapped outputs."""
        return f"{type(self).__name__}({self.outputs!r})"

    def _build_all(self) -> None:
        """Build and mount every inner viewer; show the initially selected one.

        Deferred behind the loading spinner by ``__init__``. Every viewer is
        built *and mounted* here at once; only the selected one is left
        visible. Switching then merely toggles visibility -- client-side via
        the select's JS callback -- doing no build or mount/unmount work.
        """
        try:
            selected = self._select.value
            for label, viewer in self._viewers.items():
                viewer._ensure_built()
                viewer._container.visible = label == selected
            # The client-side switch (see ``__init__``). Registered here, just
            # before the mount below, and not earlier: Panel resolves the
            # callback's container references to their front-end models when
            # it processes the (re-)rendered tree, and skips a callback it has
            # already attached -- so registering before the containers exist
            # in that tree would permanently bake in unresolved references.
            # The mount right after this triggers the processing pass that
            # attaches the callback with every container resolvable.
            _link_switch_visibility(
                self._select,
                "value",
                {label: viewer._container for label, viewer in self._viewers.items()},
            )
            # Mount all viewers at once; only the selected one is shown.
            self._viewer_container.objects = list(self._viewers.values())
        finally:
            self._container.loading = False

    def __panel__(self) -> pn.viewable.Viewable:
        """Return the Panel object used to render this viewer.

        Returns:
            The renderable Panel layout: a model selector above the
            :class:`OutputViewer` for the currently selected output.
        """
        # The stable container built in ``__init__`` (select + viewer), whose
        # loading spinner covers both during the one-time initial build.
        return self._container
