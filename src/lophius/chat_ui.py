# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import panel as pn
import panel_material_ui as pmui
from panel.viewable import Viewer

from .models import Model

# The name shown for the assistant's messages. It is also the name the chat log
# is serialized under, so it must round-trip through
# :meth:`~panel.chat.ChatFeed.serialize` back to the ``"assistant"`` role that
# the tokenizer's chat template expects.
_ASSISTANT_USER = "Assistant"

# The name shown for (and role serialized from) the human's messages.
_HUMAN_USER = "User"


class ChatViewer(Viewer):
    """A Panel viewer that renders a chat interface for a :class:`Model`.

    The viewer wraps a single :class:`Model` in a
    :class:`panel_material_ui.ChatInterface`. Each message the user sends is
    answered by the wrapped model: the whole conversation so far is formatted
    with the model's chat template and streamed back token by token as the
    model generates its reply.

    Attributes:
        model: The model being chatted with.
    """

    model: Model

    def __init__(self, model: Model, **params: Any) -> None:
        """Initialize the viewer.

        Args:
            model: The model to chat with.
            **params: Additional parameters forwarded to the Panel ``Viewer``.
        """
        self.model = model
        super().__init__(**params)

        self._chat_interface = pmui.ChatInterface(
            callback=self._respond,
            # The reply comes from the wrapped model, so label it (and thus
            # serialize it) as the assistant; ``_HUMAN_USER`` names the user
            # side. Both names round-trip through ``serialize`` back to the
            # ``"user"``/``"assistant"`` roles the chat template expects.
            callback_user=_ASSISTANT_USER,
            user=_HUMAN_USER,
            # The reply is produced by a generator, so show the stop button to
            # let the user interrupt a long generation.
            show_stop=True,
            # This viewer chats with one fixed model, so there is nothing to
            # rerun a previous prompt against differently; drop the button.
            show_rerun=False,
            # We don't support attachments, so hide the file-upload action
            # button next to the input.
            input_params={"enable_upload": False},
            # Forwarded to every ``ChatMessage``: strip the presentational
            # chrome so the log shows just the conversation itself. The
            # timestamp and copy icon are hidden via their flags; the avatar
            # ignores ``show_avatar`` (the Material UI ``ChatMessage`` always
            # renders it), so it is hidden with a stylesheet injected into the
            # message's shadow root instead -- a document-level rule can't reach
            # it across the shadow boundary.
            message_params={
                "show_timestamp": False,
                "show_copy_icon": False,
                "stylesheets": [".MuiAvatar-root { display: none !important; }"],
            },
            sizing_mode="stretch_width",
            height=700,
        )

    def _respond(
        self,
        contents: str,
        user: str,
        instance: pmui.ChatInterface,
    ) -> Iterator[str]:
        """Stream the model's reply to the latest user message.

        This is the :class:`~panel_material_ui.ChatInterface` callback. It reads
        the whole conversation so far from the interface, formats it with the
        model's chat template, and yields the model's reply as it streams.

        Args:
            contents: The latest user message (unused; the full conversation is
                read from ``instance`` instead so earlier turns are included).
            user: The name of the user who sent the message (unused).
            instance: The chat interface the message was sent to.

        Yields:
            The reply generated so far, re-yielded in full on every new chunk.
            The interface replaces the streamed message with each yield, so the
            accumulated text (rather than the latest chunk) is yielded to keep
            the growing reply visible.
        """
        # Serialize the whole conversation into the ``[{"role", "content"}]``
        # form the chat template consumes, so every earlier turn is included as
        # context rather than only the latest message.
        #
        # ``_click_send`` wraps the typed text in a ``Markdown`` pane, so the
        # message object is a ``Viewable`` rather than a bare string. By
        # default the serializer prefixes such objects with their label (e.g.
        # ``"Hi"`` becomes ``Markdown='Hi'``), which would corrupt the prompt
        # fed to the chat template; disable both label prefixes so only the raw
        # message text is serialized.
        messages = instance.serialize(
            format="transformers",
            prefix_with_viewable_label=False,
            prefix_with_container_label=False,
        )

        # The interface's ``_upsert_message`` *replaces* the streamed message on
        # each yield rather than appending, so accumulate the chunks and yield
        # the full reply each time.
        reply = ""
        for chunk in self.model.stream_chat(messages):
            reply += chunk
            yield reply

    def __panel__(self) -> pn.viewable.Viewable:
        """Return the Panel object used to render this viewer.

        Returns:
            The chat interface for the wrapped model.
        """
        return self._chat_interface
