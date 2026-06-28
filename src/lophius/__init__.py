# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import panel as pn

from .models import Model as Model

# Load the Panel extension when the package is imported.
pn.extension(
    inline=True,  # Makes the system fully local (no CDN) and avoids issues with missing cell context.
    design="material",
    sizing_mode="stretch_width",
)
