# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""A workbench for language model research.

Lophius turns a notebook into an interactive workbench for inspecting language
models. It loads models and prompts, generates completions while capturing the
model's internal signals, and displays all of it in rich, interactive viewers.

The entry points are [`init`][lophius.init], which prepares a notebook for
displaying viewers, [`load`][lophius.load], which loads one or several models,
and [`load_prompts`][lophius.load_prompts], which loads a collection of prompts.

Example:
    ```python
    # Run in the first cell.
    import lophius
    lophius.init()

    # Run in the second cell.
    model = lophius.load("Qwen/Qwen3.5-4B")
    model

    # Run in the third cell.
    prompts = lophius.load_prompts(["Why is the sky blue?"])
    prompts

    # Run in the fourth cell.
    output = model(prompts)
    output

    # Run in the fifth cell.
    model.chat
    ```
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, cast, overload

import jupyter_dark_detect
import panel as pn

from .models import Model as Model
from .models import Models as Models
from .models import ModelSpec as ModelSpec
from .models_ui import _module_color_css
from .outputs import Generation as Generation
from .outputs import Output as Output
from .outputs import Outputs as Outputs
from .prompts import _DEFAULT_COLUMN, _DEFAULT_SPLIT
from .prompts import Prompts as Prompts
from .shared import _in_colab

_CSS_PATH = Path(__file__).parent / "styles.css"
_DARK_CSS_PATH = Path(__file__).parent / "styles_dark.css"
_JSONEDITOR_DARK_CSS_PATH = Path(__file__).parent / "jsoneditor_dark.css"


def is_dark() -> bool:
    """Return whether the notebook frontend uses a dark theme.

    Returns:
        `True` when the frontend is in dark mode.
    """
    if _in_colab():
        # Special handling for Colab, which is not supported
        # by jupyter_dark_detect.
        import google.colab.output  # ty:ignore[unresolved-import]

        return google.colab.output.eval_js(
            "document.documentElement.getAttribute('theme') === 'dark'"
        )
    return jupyter_dark_detect.is_dark()


def init() -> None:
    """Initialize Lophius for notebook use.

    Call this once, before displaying any Lophius viewer (e.g. a
    [`Model`][lophius.models.Model] or [`Prompts`][lophius.prompts.Prompts]) in a
    notebook.
    """
    if _in_colab():
        from IPython.display import HTML, display

        display(
            HTML(
                '<font color="yellow">'
                "<b>Lophius supports Colab on a best-effort basis.</b> "
                "Most things work, but interactivity can be flaky because of "
                "fundamental limitations of Colab's frontend-backend "
                "communication channel."
                "</font>"
            )
        )

        # From the Colab docs:
        # "Support for third party widgets (widgets outside of the ipywidgets
        # package) needs to be enabled separately. Support for these widgets
        # will be loaded from a CDN external from Colab."
        import google.colab.output  # ty:ignore[unresolved-import]

        google.colab.output.enable_custom_widget_manager()

        # Suppress Bokeh's "reference already known" warning, which is an
        # expected artifact of the ipywidgets comm path Panel uses in Colab:
        # Document patches round-trip through the same document, so the
        # deserializer sees definitions for models it already holds. Panel
        # itself silences this exact warning for VSCode (which uses the same
        # comm path) via ``_ignore_bokeh_warnings``, but omits it for the
        # Colab branch; this applies the identical filter there.
        import warnings

        from bokeh.util.warnings import BokehUserWarning

        warnings.filterwarnings(
            "ignore",
            category=BokehUserWarning,
            message="reference already known",
        )

        # Suppress the family of benign comm-race log messages emitted when a
        # model is updated on one side of the channel while being removed on
        # the other.
        import logging

        class _DropCommRaceWarnings(logging.Filter):
            def filter(self, record: logging.LogRecord) -> bool:
                message = record.getMessage()
                return (
                    "previously known reference" not in message
                    and "could not be deserialized" not in message
                )

        comm_race_filter = _DropCommRaceWarnings()
        for logger_name in ("", "param"):
            logging.getLogger(logger_name).addFilter(comm_race_filter)

    dark = is_dark()

    pn.extension(
        "ace",
        "codeeditor",
        "jsoneditor",
        "plotly",
        "tabulator",
        design="material",
        theme="dark" if dark else "default",
        sizing_mode="stretch_width",
    )

    pn.config.raw_css.append(_CSS_PATH.read_text())
    # Append the module color-coding rules, which are generated from the role
    # table and the shared Material palette so they stay in sync with them.
    pn.config.raw_css.append(_module_color_css())
    if dark:
        # Append the dark-theme overrides.
        pn.config.raw_css.append(_DARK_CSS_PATH.read_text())
        pn.config.raw_css.append(_JSONEDITOR_DARK_CSS_PATH.read_text())


@overload
def load(
    models: str | os.PathLike[str],
    /,
    model_kwargs: dict[str, Any] | None = None,
    tokenizer_kwargs: dict[str, Any] | None = None,
) -> Model: ...


@overload
def load(
    models: list[ModelSpec],
    /,
    model_kwargs: dict[str, Any] | None = None,
    tokenizer_kwargs: dict[str, Any] | None = None,
) -> Models: ...


def load(
    models: str | os.PathLike[str] | list[ModelSpec],
    /,
    model_kwargs: dict[str, Any] | None = None,
    tokenizer_kwargs: dict[str, Any] | None = None,
) -> Model | Models:
    """Load one or several models.

    This is the main entry point for loading models. It dispatches on its first
    argument, mirroring the two constructors it forwards to:

    * Given a single `pretrained_model_name_or_path` (a string or path), it loads
      and returns a single [`Model`][lophius.models.Model].
    * Given a list of model specifications, it loads and returns a
      [`Models`][lophius.models.Models] collection.

    In both cases the optional `model_kwargs` and `tokenizer_kwargs` are
    forwarded unchanged to the corresponding constructor.

    Args:
        models: A single `pretrained_model_name_or_path`, or a list of model
            specifications to load as a collection.
        model_kwargs: Optional keyword arguments forwarded to the model loader.
        tokenizer_kwargs: Optional keyword arguments forwarded to the tokenizer
            loader.

    Returns:
        A [`Model`][lophius.models.Model] when given a single path, or a
            [`Models`][lophius.models.Models] when given a list of
            specifications.
    """
    if isinstance(models, list):
        # ``isinstance`` leaves a ``PathLike & list`` intersection in the
        # narrowed type (``os.PathLike`` is not provably disjoint from
        # ``list``), so cast back to the validated list type.
        return Models(cast(list[ModelSpec], models), model_kwargs, tokenizer_kwargs)
    return Model(models, model_kwargs, tokenizer_kwargs)


def load_prompts(
    source: str | os.PathLike[str] | list[str] | list[tuple[str, bool]],
    /,
    split: str = _DEFAULT_SPLIT,
    column: str = _DEFAULT_COLUMN,
) -> Prompts:
    """Load prompts from a file, a Hugging Face dataset, or a list.

    This is the main entry point for loading prompts and forwards directly to
    [`Prompts`][lophius.prompts.Prompts]. A string or path naming an existing
    local file is loaded one nonempty line at a time; any other string or path is
    treated as a Hugging Face dataset identifier. A list is used directly and may
    contain either prompt strings or `(prompt, active)` tuples.

    Args:
        source: An explicit list of prompts, a path to a local text file, or a
            Hugging Face dataset identifier.
        split: The dataset split to load. Ignored for files and lists.
        column: The dataset column containing the prompts. Ignored for files
            and lists.

    Returns:
        The loaded [`Prompts`][lophius.prompts.Prompts] collection.
    """
    return Prompts(source, split, column)
