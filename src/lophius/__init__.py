# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, cast, overload

import panel as pn

from .models import Model as Model
from .models import Models as Models
from .models import ModelSpec as ModelSpec
from .models_ui import _module_color_css
from .outputs import Generation as Generation
from .outputs import Output as Output
from .outputs import Outputs as Outputs
from .prompts import Prompts as Prompts

_CSS_PATH = Path(__file__).parent / "styles.css"


def init():
    """Initialize Lophius for notebook use.

    Call this once, before displaying any Lophius viewer (e.g. a
    :class:`~lophius.Model` or :class:`~lophius.Prompts`) in a notebook.
    """
    pn.extension(
        "ace",
        "codeeditor",
        "jsoneditor",
        "plotly",
        "tabulator",
        design="material",
        sizing_mode="stretch_width",
    )

    pn.config.raw_css.append(_CSS_PATH.read_text())
    # Append the module color-coding rules, which are generated from the role
    # table and the shared Material palette so they stay in sync with them.
    pn.config.raw_css.append(_module_color_css())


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

    * Given a single ``pretrained_model_name_or_path`` (a string or path), it
      loads and returns a single :class:`Model` (see :meth:`Model.__init__`).
    * Given a list of model specifications, it loads and returns a
      :class:`Models` collection (see :meth:`Models.__init__`).

    In both cases the optional ``model_kwargs`` and ``tokenizer_kwargs`` are
    forwarded unchanged to the corresponding constructor.

    Args:
        models: A single ``pretrained_model_name_or_path``, or a list of model
            specifications to load as a collection.
        model_kwargs: Optional keyword arguments forwarded to the model loader.
        tokenizer_kwargs: Optional keyword arguments forwarded to the tokenizer
            loader.

    Returns:
        A :class:`Model` when given a single path, or a :class:`Models` when
        given a list of specifications.
    """
    if isinstance(models, list):
        # ``isinstance`` leaves a ``PathLike & list`` intersection in the
        # narrowed type (``os.PathLike`` is not provably disjoint from
        # ``list``), so cast back to the validated list type.
        return Models(cast(list[ModelSpec], models), model_kwargs, tokenizer_kwargs)
    return Model(models, model_kwargs, tokenizer_kwargs)
