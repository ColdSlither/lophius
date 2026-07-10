# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import asyncio
from collections.abc import Callable

# The overall pinned height (in pixels) of a top-level Lophius viewer. Shared by
# every viewer (model, models, prompts, and chat) so they render at a
# consistent height. It is pinned so a viewer doesn't collapse and re-expand as
# its content changes; the value accommodates the tallest content (the 700px
# editors/tables plus surrounding chrome), with shorter content leaving
# whitespace below and vertical scrolling handling any overflow.
_VIEWER_HEIGHT = 830


def _defer(callback: Callable[[], None]) -> None:
    """Run a callback on the next event-loop iteration, after the current render.

    A viewer's UI is built by a callback deferred through this helper rather
    than eagerly in ``__init__``. That lets the viewer's empty ``loading``
    container render *first* -- so the browser shows a blocking spinner -- and
    the (slower) UI be built and mounted only afterwards. This is required, not
    cosmetic: without it the browser receives a fully built tree straight away
    and mounts it incrementally with no spinner, during which the frontend is
    not yet wired up and controls such as the tab menu do not work.

    The callback is scheduled on the running :mod:`asyncio` event loop (in a
    notebook, the kernel's loop) via :meth:`loop.call_soon`. It is scheduled as
    a plain synchronous callback, not a coroutine wrapped in a task, so nothing
    can be garbage-collected while pending (scheduling this work as a coroutine
    previously produced a "Task was destroyed but it is pending!" warning).
    Outside a running loop (e.g. a plain script) there is no separate render
    step to defer past, so the callback is simply run inline.

    Args:
        callback: A zero-argument, non-coroutine function to run.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        callback()
        return

    loop.call_soon(callback)
