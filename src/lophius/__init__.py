# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

from pathlib import Path

import panel as pn

from .models import Model as Model
from .models_ui import _module_color_css
from .prompts import Prompts as Prompts

_CSS_PATH = Path(__file__).parent / "styles.css"


def init():
    pn.extension(
        "ace",
        "codeeditor",
        "jsoneditor",
        "tabulator",
        design="material",
        sizing_mode="stretch_width",
    )

    pn.config.raw_css.append(_CSS_PATH.read_text())
    # Append the module color-coding rules, which are generated from the role
    # table and the shared Material palette so they stay in sync with them.
    pn.config.raw_css.append(_module_color_css())
