# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import asyncio
import gc
import json
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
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


def _defer(callback: Callable[[], None]) -> None:
    """Run a callback on the next event-loop iteration, after the current render.

    A viewer's UI is built by a callback deferred through this helper rather
    than eagerly in ``__init__``. That lets the viewer's empty ``loading``
    container render *first* -- so the browser shows a blocking spinner -- and
    the (slower) UI be built and mounted only afterwards. Without it the
    browser receives a fully built tree straight away and mounts it
    incrementally with no spinner, leaving the user watching a half-assembled
    view with no indication that anything is still loading.

    The callback is scheduled on the running :mod:`asyncio` event loop (in a
    notebook, the kernel's loop) via :meth:`loop.call_soon`. It is scheduled as
    a plain synchronous callback, not a coroutine wrapped in a task, so nothing
    can be garbage-collected while pending (scheduling this work as a coroutine
    previously produced a "Task was destroyed but it is pending!" warning).
    Outside a running loop (e.g. a plain script) there is no separate render
    step to defer past, so the callback is simply run inline.

    **Google Colab is a deliberate exception and runs the callback inline.**
    Deferring depends on the mutations the callback performs (mounting the
    built UI and clearing the ``loading`` flag) being *pushed* from the kernel
    to the browser over Bokeh's comm channel, *after* the initial
    ``_repr_mimebundle_`` output has rendered. Classic Jupyter and JupyterLab
    deliver such server-initiated updates reliably, but Colab does not: it
    renders the initial MIME bundle (the empty, blocked spinner) yet never
    applies the later model updates for an embedded Panel document, so a
    deferred build's ``loading = False`` and its mounted content never arrive
    and the spinner spins forever. Running inline instead bakes the finished
    UI -- content mounted, spinner already cleared -- straight into the initial
    bundle that Colab *does* render. The spinner-first effect is forgone there
    (there is no reliable push to reveal the result with), but the viewer
    actually completes, which matters far more.

    Args:
        callback: A zero-argument, non-coroutine function to run.
    """
    # Colab cannot receive the post-render push a deferred build relies on, so
    # build inline and let the finished UI go out with the initial render.
    if _in_colab():
        callback()
        return

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        callback()
        return

    loop.call_soon(callback)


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
