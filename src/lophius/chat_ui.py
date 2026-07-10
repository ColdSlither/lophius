# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import panel as pn
import panel_material_ui as pmui
from panel.viewable import Viewer

from .models import Model
from .models_ui import _VIEWER_HEIGHT

# The name shown for the assistant's messages. It is also the name the chat log
# is serialized under, so it must round-trip through
# :meth:`~panel.chat.ChatFeed.serialize` back to the ``"assistant"`` role that
# the tokenizer's chat template expects.
_ASSISTANT_USER = "Assistant"

# The name shown for (and role serialized from) the human's messages.
_HUMAN_USER = "User"

# The width (in pixels) of the configuration column on the right.
_CONFIG_WIDTH = 320

# The system prompt the configuration drawer starts with.
_DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."

# The default cap on the context size, in tokens. Modern models can declare
# very large context windows (128k tokens and beyond), but using the full
# window is often infeasible on limited VRAM, so the control defaults to this
# more modest value (while still allowing the model's full window as an upper
# bound).
_DEFAULT_MAX_CONTEXT_TOKENS = 8192


class ChatViewer(Viewer):
    """A Panel viewer that renders a chat interface for a :class:`Model`.

    The viewer wraps a single :class:`Model` in a
    :class:`panel_material_ui.ChatInterface`. Each message the user sends is
    answered by the wrapped model: the whole conversation so far is formatted
    with the model's chat template and streamed back token by token as the
    model generates its reply.

    A configuration column on the right exposes the system prompt, the
    output-length and context-size limits, and the standard sampling parameters
    (temperature, top-p, top-k, and repetition penalty), which are read fresh on
    every message so changes take effect immediately.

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

        self._build_config_widgets()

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
            # Disable the built-in "revert" behavior, whereby clicking clear (or
            # undo) a second time restores the just-removed messages. Supplying
            # any ``button_properties`` flips the interface's ``_allow_revert``
            # off; an empty entry for ``clear`` keeps its default icon and
            # callback while making the clear permanent.
            button_properties={"clear": {}},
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
            height=_VIEWER_HEIGHT,
        )

    def _build_config_widgets(self) -> None:
        """Create the configuration widgets and their containing panel.

        The widgets are stored on the instance so their live values can be read
        when responding (see :meth:`_generation_config`). They are laid out in a
        single column that forms the drawer's contents.
        """
        # ----- System prompt --------------------------------------------------
        self._system_prompt_input = pmui.TextAreaInput(
            label="System prompt",
            value=_DEFAULT_SYSTEM_PROMPT,
            placeholder="Optional instructions for the model...",
            auto_grow=True,
            rows=3,
            max_rows=12,
            sizing_mode="stretch_width",
        )

        # ----- Length limits --------------------------------------------------
        # The largest context the model was trained for, used as the upper bound
        # for the context-size control when the model declares it.
        model_context = self.model.max_position_embeddings

        # Default the context size to a modest value to keep VRAM usage in
        # check, but never above the model's own limit when it declares a
        # smaller one.
        default_context = _DEFAULT_MAX_CONTEXT_TOKENS
        if model_context is not None:
            default_context = min(default_context, model_context)

        self._max_new_tokens_input = pmui.IntInput(
            label="Max output tokens",
            value=512,
            start=1,
            step=64,
            sizing_mode="stretch_width",
        )
        self._max_context_tokens_input = pmui.IntInput(
            label="Max context tokens",
            value=default_context,
            start=1,
            end=model_context,
            step=256,
            sizing_mode="stretch_width",
        )

        # ----- Sampling parameters --------------------------------------------
        self._temperature_input = pmui.FloatInput(
            label="Temperature",
            value=1.0,
            start=0.0,
            step=0.05,
            sizing_mode="stretch_width",
        )
        self._top_p_input = pmui.FloatInput(
            label="Top-p",
            value=1.0,
            start=0.0,
            end=1.0,
            step=0.05,
            sizing_mode="stretch_width",
        )
        self._top_k_input = pmui.IntInput(
            label="Top-k",
            value=0,
            start=0,
            step=1,
            sizing_mode="stretch_width",
        )
        self._repetition_penalty_input = pmui.FloatInput(
            label="Repetition penalty",
            value=1.0,
            start=1.0,
            step=0.05,
            sizing_mode="stretch_width",
        )

        # A fixed-width column that sits permanently to the right of the chat
        # (see ``__panel__``). Its height is pinned to match the chat interface
        # and it scrolls internally, so an overflowing set of controls scrolls
        # within the column rather than stretching the whole viewer taller.
        self._config_panel = pmui.Column(
            self._system_prompt_input,
            pn.Spacer(height=20),
            self._max_new_tokens_input,
            self._max_context_tokens_input,
            pn.Spacer(height=20),
            self._temperature_input,
            self._top_p_input,
            self._top_k_input,
            self._repetition_penalty_input,
            margin=(10, 15),
            width=_CONFIG_WIDTH,
            height=_VIEWER_HEIGHT,
            scroll=True,
        )

    def _generation_config(self) -> dict[str, Any]:
        """Read the current sampling parameters into ``generate`` keyword args.

        Sampling is enabled whenever a non-neutral temperature is chosen; a
        temperature of zero (or below) selects greedy decoding instead. Each
        sampling control is only forwarded when it constrains generation, so a
        neutral value leaves the corresponding default untouched.

        Returns:
            The keyword arguments to forward to
            :meth:`Model.stream_chat`'s ``generation_kwargs``.
        """
        config: dict[str, Any] = {
            "max_new_tokens": self._max_new_tokens_input.value,
        }

        temperature = self._temperature_input.value or 0.0
        if temperature > 0.0:
            # Enable sampling and apply the temperature and any active nucleus /
            # top-k constraints.
            config["do_sample"] = True
            config["temperature"] = temperature
            top_p = self._top_p_input.value
            if top_p is not None and top_p < 1.0:
                config["top_p"] = top_p
            top_k = self._top_k_input.value
            if top_k:
                config["top_k"] = top_k
        else:
            # A zero temperature means deterministic, greedy decoding.
            config["do_sample"] = False

        repetition_penalty = self._repetition_penalty_input.value or 1.0
        if repetition_penalty > 1.0:
            config["repetition_penalty"] = repetition_penalty

        return config

    def _respond(
        self,
        contents: str,
        user: str,
        instance: pmui.ChatInterface,
    ) -> Iterator[str]:
        """Stream the model's reply to the latest user message.

        This is the :class:`~panel_material_ui.ChatInterface` callback. It reads
        the whole conversation so far from the interface, applies the current
        configuration from the drawer, formats the conversation with the model's
        chat template, and yields the model's reply as it streams.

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
        for chunk in self.model.stream_chat(
            messages,
            system_prompt=self._system_prompt_input.value or None,
            max_context_tokens=self._max_context_tokens_input.value,
            generation_kwargs=self._generation_config(),
        ):
            reply += chunk
            yield reply

    def __panel__(self) -> pn.viewable.Viewable:
        """Return the Panel object used to render this viewer.

        Returns:
            The chat interface next to a permanent, fixed-width configuration
            column on the right.
        """
        # The chat fills the remaining width while the configuration column
        # keeps its fixed width on the right.
        return pn.Row(
            self._chat_interface,
            self._config_panel,
            sizing_mode="stretch_width",
        )
