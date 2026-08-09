# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Constants and helpers shared across Lophius.

This module holds the values and utilities that several other modules depend
on: the Material color palette, the fixed random seed used wherever
reproducibility matters, token-rendering helpers, the custom frontend
components used by every viewer, and small memory-management helpers.
"""

from __future__ import annotations

import gc
import json
import sys
from typing import TYPE_CHECKING, Any

import param
import torch
from panel.custom import Child, Children, JSComponent
from transformers import PreTrainedTokenizerBase

if TYPE_CHECKING:
    # Imported for annotations only; the UI modules that call these helpers
    # import Panel themselves.
    from panel.reactive import Reactive


def _has_role(cls: type, hints: tuple[str, ...]) -> bool:
    """Determine whether a module class's name marks it as having a given role.

    Args:
        cls: The module class to classify.
        hints: The lowercased name endings that mark the role.

    Returns:
        `True` if the class name ends with any of `hints`.
    """
    return cls.__name__.lower().endswith(hints)


# Material design primary (500) colors.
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
    "lime": "#cddc39",
    "yellow": "#ffeb3b",
    "amber": "#ffc107",
    "orange": "#ff9800",
    "deep_orange": "#ff5722",
    "brown": "#795548",
    "grey": "#9e9e9e",
    "blue_grey": "#607d8b",
}

# The fixed random seed used throughout Lophius wherever reproducibility
# matters (e.g. seeding generation so runs can be reproduced, and the
# stochastic dimensionality-reduction methods so a selection always yields the
# same embedding). A single shared constant keeps every such use in lockstep. A
# non-zero value: harmless for the robust PRNGs involved, and it avoids a bare
# `0` reading like an oversight.
_SEED = 12345

# Whitespace characters shown as visible glyphs (middle dot, tab arrow, return
# arrow) so whitespace in a token is apparent rather than invisible.
_WHITESPACE_GLYPHS = {" ": "\u00b7", "\t": "\u21e5", "\n": "\u21b5", "\r": "\u21b5"}

# Renders a Tabulator's `token` column in a monospace font. Tabulator names the
# column via a `tabulator-field` HTML attribute, not a class.
_TOKEN_COLUMN_STYLESHEET = '[tabulator-field="token"] { font-family: monospace; }'

# Renders code-font elements in the surrounding text color.
_CODE_COLOR_STYLESHEET = "code { color: inherit !important; }"


def _token_text(tokenizer: PreTrainedTokenizerBase, token_id: int) -> str:
    """Return a token id's readable text, with whitespace shown as glyphs.

    Args:
        tokenizer: The tokenizer that produced the id.
        token_id: The token id to decode.

    Returns:
        The token's decoded text, with whitespace characters replaced by
            visible glyphs.
    """
    text = tokenizer.decode([token_id])
    return "".join(_WHITESPACE_GLYPHS.get(char, char) for char in text)


# Chat is deliberately a bounded, internally scrolling workspace.
_CHAT_HEIGHT = 830


def _in_colab() -> bool:
    """Return whether the code is running inside a Google Colab notebook.

    Returns:
        `True` when running under Google Colab.
    """
    return "google.colab" in sys.modules


# This class deliberately has no leading underscore. `JSComponent` derives the
# name of its dynamic Bokeh DataModel from the Python class name, and Bokeh
# excludes underscore-prefixed model classes from its resolver. UI modules
# import it under the private alias `_LoadingGate` instead.
class LoadingGate(JSComponent):
    """Block a complete viewer until its frontend view tree is ready.

    The wrapped child is covered by a spinner and made non-interactive until it
    has finished rendering in the browser, at which point the overlay is removed
    and interaction is restored. This works the same way in live Jupyter, Colab,
    and saved notebook output opened without executing the cell.

    Attributes:
        child: The UI to gate.
    """

    child = Child()

    sizing_mode = "stretch_width"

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


# As with `LoadingGate`, the public-style class name is required for Panel's
# dynamic Bokeh DataModel registration. Callers import it under a private alias.
class StableStack(JSComponent):
    """Overlap children while sizing to the tallest one.

    All children occupy the same space, so the component's height is that of the
    tallest child and does not change as the active child changes. Only the
    active child is visible and interactive.

    Attributes:
        children: The overlapping children.
        active: The index of the child that is visible and interactive.
    """

    children = Children()
    active = param.Integer(default=0)

    sizing_mode = "stretch_width"

    _esm = """
    export function render({model}) {
      const children = model.get_child("children")
      const stack = document.createElement("div")
      // An implicit `auto` grid track uses the largest child's min-content
      // width. Wide content such as an attention matrix would therefore widen
      // the whole notebook output even while inactive. A zero-minimum track
      // keeps the stack constrained to the available cell width; components
      // that need horizontal scrolling retain it internally.
      stack.style.cssText = `
        display: grid; grid-template-columns: minmax(0, 1fr);
        width: 100%; min-width: 0;
      `

      // Control visibility on wrappers owned by this component, not directly
      // on the child roots: child views may rewrite their own inline styles as
      // they finish rendering or recompute layout.
      const wrappers = children.map((child) => {
        const wrapper = document.createElement("div")
        wrapper.style.cssText = `
          grid-area: 1 / 1; width: 100%; min-width: 0; max-width: 100%;
        `
        wrapper.append(child)
        stack.append(wrapper)
        return wrapper
      })

      const update = () => {
        wrappers.forEach((wrapper, index) => {
          const active = index === model.active
          wrapper.style.opacity = active ? "1" : "0"
          wrapper.style.pointerEvents = active ? "auto" : "none"
          wrapper.inert = !active
        })
      }
      model.on("active", update)
      update()
      return stack
    }
    """


def _link_switch_stack(
    widget: Reactive,
    parameter: str,
    keys: list[Any],
    stack: StableStack,
) -> None:
    """Make a widget select a child of a stable frontend stack.

    The selection happens entirely in the browser, so the displayed child
    changes in the same frame as the widget's value.

    Args:
        widget: The widget whose value selects the active child.
        parameter: The name of the widget parameter to watch.
        keys: The widget values, in the same order as the stack's children, so
            that a value's position gives the index of the child it selects.
        stack: The stack whose active child is to be selected.
    """
    # `StableStack.active` is a JSComponent parameter, so Panel stores it on the
    # component's linked `data` model rather than on the outer `ReactiveESM`
    # model passed to a Bokeh `CustomJS` callback.
    code = (
        f"stack.data.active = "
        f"{json.dumps(keys)}.indexOf(source[{json.dumps(parameter)}])"
    )
    widget.jscallback(args={"stack": stack}, **{parameter: code})


def _is_oom_error(error: BaseException) -> bool:
    """Determine whether an exception signals an out-of-memory condition.

    Recognizes both the typed
    [`OutOfMemoryError`][torch.cuda.OutOfMemoryError] and the plain
    [`RuntimeError`][RuntimeError] that some backends raise instead, so callers
    can back off (e.g. retry with a smaller batch) rather than fail outright.

    Args:
        error: The exception to classify.

    Returns:
        `True` if the error indicates an out-of-memory condition.
    """
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


def _free_memory() -> None:
    """Release cached memory back to the system.

    Drops unreferenced tensors and returns the memory they occupied, including
    the blocks the CUDA caching allocator holds in reserve, so it becomes
    available again.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
