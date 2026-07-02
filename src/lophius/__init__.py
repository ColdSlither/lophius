# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from pathlib import Path

import panel as pn

from .models import Model as Model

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
