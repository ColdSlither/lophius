# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import gc
import json
import sys
from typing import TYPE_CHECKING, Any

import torch
from panel.custom import Child, JSComponent
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

if TYPE_CHECKING:
    # Imported for annotations only; the UI modules that call these helpers
    # import Panel themselves.
    import panel as pn
    from panel.reactive import Reactive

# A selection of Material design primary (500) colors, used throughout the UI to
# give distinct elements their own recognizable hue (e.g. each headline
# statistic in a model view, and each model in a multi-model chat).
_MATERIAL_COLORS: dict[str, str] = {
    "red": "#f44336",
    "pink": "#e91e63",
    "purple": "#9c27b0",
    "deep_purple": "#673ab7",
    "indigo": "#3f51b5",
    "blue": "#2196f3",
    "light_blue": "#03a9f4",
    "cyan": "#00bcd4",
    "teal": "#009688",
    "green": "#4caf50",
    "light_green": "#8bc34a",
    "lime": "#afb42b",
    "amber": "#ffc107",
    "orange": "#ff9800",
    "deep_orange": "#ff5722",
    "brown": "#795548",
    "blue_grey": "#607d8b",
}

# The fixed random seed used throughout Lophius wherever reproducibility
# matters (e.g. seeding generation so runs can be reproduced, and the
# stochastic dimensionality-reduction methods so a selection always yields the
# same embedding). A single shared constant keeps every such use in lockstep. A
# non-zero value: harmless for the robust PRNGs involved, and it avoids a bare
# ``0`` reading like an oversight.
_SEED = 12345

# Whitespace characters shown as visible glyphs (middle dot, tab arrow, return
# arrow) so whitespace in a token is apparent rather than invisible.
_WHITESPACE_GLYPHS = {" ": "\u00b7", "\t": "\u21e5", "\n": "\u21b5", "\r": "\u21b5"}

# Renders a Tabulator's ``token`` column in a monospace font. Tabulator names
# the column via a ``tabulator-field`` HTML attribute (not a class).
_TOKEN_COLUMN_STYLESHEET = '[tabulator-field="token"] { font-family: monospace; }'


def _token_text(tokenizer: PreTrainedTokenizerBase, token_id: int) -> str:
    """Return a token id's readable text, with whitespace shown as glyphs.

    Decoding the id (rather than ``convert_ids_to_tokens``) recovers the real
    text, reversing byte-level BPE and SentencePiece encodings.

    Args:
        tokenizer: The tokenizer that produced the id.
        token_id: The token id to decode.

    Returns:
        The token's decoded text, with whitespace characters replaced by
        visible glyphs.
    """
    text = tokenizer.decode([token_id])
    return "".join(_WHITESPACE_GLYPHS.get(char, char) for char in text)


# The overall pinned height (in pixels) of a top-level Lophius viewer. Shared by
# every viewer (model, models, prompts, and chat) so they render at a
# consistent height. It is pinned so a viewer doesn't collapse and re-expand as
# its content changes; the value accommodates the tallest content (the 700px
# editors/tables plus surrounding chrome), with shorter content leaving
# whitespace below and vertical scrolling handling any overflow.
_VIEWER_HEIGHT = 830


def _in_colab() -> bool:
    """Return whether the code is running inside a Google Colab notebook.

    Returns:
        ``True`` when running under Google Colab.
    """
    return "google.colab" in sys.modules


# This class deliberately has no leading underscore. ``JSComponent`` derives
# the name of its dynamic Bokeh DataModel from the Python class name, and Bokeh
# excludes underscore-prefixed model classes from its resolver. UI modules
# import it under the private alias ``_LoadingGate`` instead.
class LoadingGate(JSComponent):
    """Block a complete viewer until its frontend view tree is ready.

    The wrapped UI is built fully in Python and serialized with this component,
    so saved notebook output contains all of its data. In the browser the child
    is made ``inert`` immediately and covered by a spinner. After Panel has
    rendered the complete descendant tree, the ``after_layout`` lifecycle hook
    observes the root view's accumulated ``ready`` promise; when it resolves,
    the overlay is removed and interaction is restored.

    This uses Panel's frontend readiness lifecycle directly. It requires no
    kernel-side update after display, so it works the same way in live Jupyter,
    Colab, and saved notebook output opened without executing the cell.
    """

    child = Child()

    sizing_mode = "stretch_width"
    min_height = _VIEWER_HEIGHT

    _esm = """
    export function render({model, view}) {
      const content = model.get_child("child")
      content.inert = true
      content.setAttribute("aria-busy", "true")
      content.style.width = "100%"

      const spinner = document.createElement("div")
      spinner.setAttribute("role", "status")
      spinner.setAttribute("aria-label", "Loading")
      spinner.style.cssText = `
        width: 42px; height: 42px; box-sizing: border-box;
        border: 4px solid rgba(128, 128, 128, 0.35);
        border-top-color: var(--mui-palette-primary-main, #1976d2);
        border-radius: 50%; animation: lophius-spin 0.8s linear infinite;
      `

      const style = document.createElement("style")
      style.textContent = "@keyframes lophius-spin { to { transform: rotate(360deg); } }"

      const blocker = document.createElement("div")
      blocker.append(style, spinner)
      blocker.style.cssText = `
        position: absolute; inset: 0; z-index: 1000;
        display: grid; place-items: center;
        background: rgba(128, 128, 128, 0.18);
        cursor: wait;
      `

      const gate = document.createElement("div")
      gate.style.cssText = "position: relative; width: 100%;"
      if (model.min_height != null) {
        gate.style.minHeight = `${model.min_height}px`
      }
      gate.append(content, blocker)

      let observing = false
      model.on("after_layout", () => {
        if (observing) { return }
        observing = true
        view.root.ready.then(() => {
          content.inert = false
          content.removeAttribute("aria-busy")
          blocker.remove()
        })
      })
      return gate
    }
    """


def _link_switch_visibility(
    widget: Reactive,
    parameter: str,
    containers: dict[Any, pn.Column],
) -> None:
    """Make a widget show one of several containers, entirely in the browser.

    Attaches a JS callback to the widget that, whenever the named parameter
    changes, sets each container's ``visible`` flag to whether its key is the
    new value -- so the displayed container switches *client-side*, in the
    same browser frame as the interaction. Used for the model/output selects
    (``value`` holding an option label) and the viewer tab menus (``active``
    holding a tab index).

    The browser must be the *only* writer of these visibilities:

    * It cannot be the kernel (via a Python watcher on the driving
      parameter): in a notebook, widget events reach the kernel over a
      Jupyter comm that gates its sends behind an acknowledgment handshake
      and offers no delivery guarantee, so an event can be delayed
      indefinitely (buffered while the kernel is busy and the acknowledgment
      outstanding) or lost outright (sent while the comm is still being
      established). A switch that round-trips through the kernel therefore
      sometimes lands late or never, leaving the widget showing one choice
      and the view another, with no error anywhere.
    * Nor may the kernel write the visibilities *in addition* to this
      callback: a Python watcher mirroring the switch necessarily processes
      events from that same delayed queue, so under lag its (Python-
      originated, hence pushed) writes echo stale state back to the browser,
      briefly yanking the view to a previously selected choice.

    No mirror is needed anyway: the callback's writes are ordinary syncable
    property changes, which BokehJS reports back to the kernel like any
    widget value, where they are applied to the kernel-side models as
    frontend-originated changes (and, by Panel's design, never pushed back).
    The kernel-side state thus tracks the browser on its own.

    All containers must be pre-built and pre-mounted: visibility can only be
    toggled on something that is already in the browser's tree, which is why
    the viewers using this build and mount every switchable view up front.
    (Keeping every view in the tree and toggling visibility is also what makes
    switching *cheap*: layouts that instead mount only the active view --
    e.g. ``panel_material_ui.Tabs``, whose React component renders only
    ``objects[active]`` -- re-attach the view's whole widget tree on every
    switch, which for heavy views takes seconds each time.)

    Args:
        widget: The widget whose parameter drives the switch.
        parameter: The name of the driving parameter (e.g. ``"value"`` or
            ``"active"``). Its possible values must be the keys of
            ``containers``, and it must be a JSON-representable type (string,
            int, ...) so the comparison below is faithful.
        containers: A mapping from each parameter value to the container it
            shows. On every change each container's visibility is set: the one
            whose key matches the new value becomes visible, all others
            invisible.
    """
    args = {
        f"container{index}": container
        for index, container in enumerate(containers.values())
    }
    # The keys are baked into the code as JSON (strings or ints, so this is
    # faithful), and the containers are passed as args, which Panel resolves
    # to the corresponding front-end models.
    code = f"""
    const keys = {json.dumps(list(containers))};
    const containers = [{", ".join(args)}];
    for (let i = 0; i < keys.length; i++) {{
        containers[i].visible = (source[{json.dumps(parameter)}] === keys[i]);
    }}
    """
    widget.jscallback(args=args, **{parameter: code})


def _is_oom_error(error: BaseException) -> bool:
    """Determine whether an exception signals an out-of-memory condition.

    A CUDA OOM raises the typed :class:`torch.cuda.OutOfMemoryError`, but other
    backends (and some code paths) raise a plain :class:`RuntimeError` whose
    message mentions running out of memory. Both are recognized so callers can
    back off (e.g. retry with a smaller batch) rather than fail outright.

    Args:
        error: The exception to classify.

    Returns:
        ``True`` if the error indicates an out-of-memory condition.
    """
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


def _free_memory() -> None:
    """Release cached memory back to the system.

    Collects garbage so any unreferenced tensors are dropped, empties the CUDA
    caching allocator so the freed blocks stop being reserved and become
    available again, then collects once more. The garbage collection is
    deliberately run both *before and after* ``empty_cache``: ``gc.collect`` is
    not idempotent, and in practice a second pass after the cache is emptied is
    needed to reliably reclaim the memory.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
