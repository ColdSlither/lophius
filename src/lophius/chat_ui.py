# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Iterator
from typing import Any, cast

import panel as pn
import panel_material_ui as pmui
from panel.viewable import Viewer

from .models import Model, Models
from .shared import _MATERIAL_COLORS, _VIEWER_HEIGHT, _in_colab

# The name shown for (and role serialized from) the human's messages.
_HUMAN_USER = "User"

# The prefix applied to a model's label to mark the reply the user selected to
# continue the conversation from. A selected reply's user is
# ``"Selected: <model-id>"``, which distinguishes it from an unselected reply
# (whose user is the bare ``"<model-id>"``) so that selected replies survive
# serialization while unselected ones are excluded (see
# :meth:`ModelsChatViewer._serialize_history`).
_SELECTED_PREFIX = "Selected: "

# The width (in pixels) of the configuration column on the right.
_CONFIG_WIDTH = 320

# The system prompt the configuration column starts with.
_DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."

# The default cap on the context size, in tokens. Modern models can declare
# very large context windows (128k tokens and beyond), but using the full
# window is often infeasible on limited VRAM, so the control defaults to this
# more modest value (while still allowing the model's full window as an upper
# bound).
_DEFAULT_MAX_CONTEXT_TOKENS = 8192

# The Material palette keys cycled through to color each model's replies. Chosen
# to be visually distinct from one another; when there are more models than
# colors the sequence simply repeats.
_MODEL_COLOR_KEYS: tuple[str, ...] = (
    "blue",
    "deep_purple",
    "teal",
    "orange",
    "pink",
    "green",
    "indigo",
    "red",
    "cyan",
    "amber",
)


def _model_labels(models: list[Model]) -> list[str]:
    """Build a unique display label for each model, based on its source.

    Several models can share the same :attr:`Model.source` (e.g. the same
    checkpoint loaded twice with different settings), so duplicate sources are
    disambiguated with a positional suffix, mirroring
    :class:`~lophius.models_ui.ModelsViewer`. The labels double as the chat
    ``user`` names, so they must be unique for serialization to attribute each
    reply to the right model.

    Args:
        models: The models to label, in order.

    Returns:
        A list of unique labels, one per model, in the same order.
    """
    source_counts: Counter[str] = Counter(model.source for model in models)
    seen: Counter[str] = Counter()
    labels: list[str] = []
    for model in models:
        label = model.source
        if source_counts[label] > 1:
            seen[label] += 1
            label = f"{label} ({seen[label]})"
        labels.append(label)
    return labels


def _model_color(index: int) -> str:
    """Return the hex color for the model at ``index``.

    Args:
        index: The model's position (0 for the sole model in a single-model
            chat).

    Returns:
        A hex color string, cycling through the palette when there are more
        models than colors.
    """
    key = _MODEL_COLOR_KEYS[index % len(_MODEL_COLOR_KEYS)]
    return _MATERIAL_COLORS[key]


def _model_color_css(count: int) -> str:
    """Generate CSS coloring each model's reply name label by its model.

    Each reply message is tagged with a per-model ``model-<index>`` CSS class
    (see where the reply messages are created); this emits one rule per model
    coloring the name label of messages carrying that class. The rule is
    injected into every message's shadow root via the shared ``message_params``
    stylesheets, and only takes effect on the messages actually tagged. Used by
    both the single- and multi-model viewers so a model's label is colored
    identically in each.

    Args:
        count: The number of models (and hence per-model color rules) to emit.

    Returns:
        A CSS string injected into every message's shadow root.
    """
    # The message's user name is rendered as a Material caption
    # (``.MuiTypography-caption``); there is no name-specific class. Scoping each
    # rule to the per-model ``model-<index>`` message class keeps it from
    # touching any other caption, and with the timestamp and avatar hidden the
    # name is the only caption left in a reply message.
    rules: list[str] = []
    for index in range(count):
        color = _model_color(index)
        # Emit both the ``:host`` form (class on the shadow host) and the
        # descendant form (class on an element inside the tree), so the rule
        # applies whichever way the ``model-<index>`` class lands.
        rules.append(
            f":host(.model-{index}) .MuiTypography-caption, "
            f".model-{index} .MuiTypography-caption "
            f"{{ color: {color}; font-weight: 600; }}"
        )
    return "\n".join(rules)


class _BaseChatViewer(Viewer):
    """Shared scaffolding for the single- and multi-model chat viewers.

    This base class builds the configuration column (system prompt, length
    limits, and sampling parameters), reads those controls into generation
    keyword arguments, and lays out a :class:`panel_material_ui.ChatInterface`
    next to the configuration column. Subclasses supply the response
    :meth:`callback <_respond>` and any additional interface options.
    """

    def __init__(self, first_model: Model, **params: Any) -> None:
        """Initialize the shared viewer scaffolding.

        Args:
            first_model: A model whose declared context length seeds the
                context-size control's default and upper bound. For a
                single-model viewer this is the model itself; for a multi-model
                viewer it is the first model in the collection.
            **params: Additional parameters forwarded to the Panel ``Viewer``.
        """
        super().__init__(**params)

        self._build_config_widgets(first_model)

        self._chat_interface = pmui.ChatInterface(
            callback=self._respond,
            user=_HUMAN_USER,
            # This viewer chats with fixed models, so there is nothing to rerun a
            # previous prompt against differently; drop the button.
            show_rerun=False,
            # Disable the built-in "revert" behavior, whereby clicking clear (or
            # undo) a second time restores the just-removed messages. Supplying
            # any ``button_properties`` flips the interface's ``_allow_revert``
            # off; an empty entry for ``clear`` keeps its default icon and
            # callback while making the clear permanent.
            button_properties=self._button_properties(),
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

        # Right-align the user's own messages to set them apart from the
        # models' replies. The Material ``ChatMessage`` only auto-places
        # ``"user"`` messages on the right when its ``placement`` is left unset,
        # but its class default is ``"left"`` (not ``None``), so that never
        # triggers; set it explicitly on each user message as it appears.
        self._chat_interface.param.watch(self._align_user_messages, "objects")

    def _align_user_messages(self, *events: Any) -> None:
        """Right-align every user message in the chat log.

        Runs whenever the log changes (the ``objects`` watcher), setting
        ``placement="right"`` on messages sent by the user so they render on the
        opposite side from the models' replies. Setting an already-right message
        again is a harmless no-op.

        Args:
            *events: The parameter-change event(s) from the ``objects`` watcher
                (unused; the log is read directly).
        """
        for message in self._chat_interface.objects:
            if message.user == _HUMAN_USER:
                message.placement = "right"

    def _button_properties(self) -> dict[str, Any]:
        """Return the ``button_properties`` for the chat interface.

        The base configuration only disables the clear button's revert behavior
        (see the note where this is used). Subclasses override to add their own
        buttons or callbacks.

        Returns:
            A mapping suitable for ``ChatInterface.button_properties``.
        """
        return {"clear": {}}

    def _respond(
        self,
        contents: str,
        user: str,
        instance: pmui.ChatInterface,
    ) -> Any:
        """Respond to a user message. Implemented by subclasses.

        Args:
            contents: The latest user message.
            user: The name of the user who sent the message.
            instance: The chat interface the message was sent to.
        """
        raise NotImplementedError

    def _build_config_widgets(self, first_model: Model) -> None:
        """Create the configuration widgets and their containing column.

        The widgets are stored on the instance so their live values can be read
        when responding (see :meth:`_generation_config`). They are laid out in a
        single fixed-width column that sits permanently to the right of the chat.

        Args:
            first_model: The model whose declared context length seeds the
                context-size control's default and upper bound.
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
        model_context = first_model.max_position_embeddings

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

        # Its height is pinned to match the chat interface and it scrolls
        # internally, so an overflowing set of controls scrolls within the
        # column rather than stretching the whole viewer taller. Subclasses may
        # prepend extra controls (e.g. a model selector) via ``_config_prefix``.
        self._config_panel = pmui.Column(
            *self._config_prefix(),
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

    def _config_prefix(self) -> list[Any]:
        """Return extra controls to place at the top of the config column.

        The base viewer adds none; subclasses override to prepend their own
        (e.g. the multi-model viewer's model selector). Called while building
        the config panel, so any widgets returned must already be constructed.

        Returns:
            A list of Panel objects to place above the shared controls.
        """
        return []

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

    def _chat_kwargs(self) -> dict[str, Any]:
        """Bundle the current configuration into :meth:`Model.stream_chat` args.

        Returns:
            The keyword arguments (system prompt, context cap, and generation
            settings) shared by every reply, read fresh from the controls.
        """
        return {
            "system_prompt": self._system_prompt_input.value or None,
            "max_context_tokens": self._max_context_tokens_input.value,
            "generation_kwargs": self._generation_config(),
        }

    def __panel__(self) -> pn.viewable.Viewable:
        """Return the Panel object used to render this viewer.

        Returns:
            The chat interface next to a permanent, fixed-width configuration
            column on the right. In Colab, a dismissable notice about that
            environment's limitations sits above them.
        """
        # The chat fills the remaining width while the configuration column
        # keeps its fixed width on the right.
        chat_row = pn.Row(
            self._chat_interface,
            self._config_panel,
            sizing_mode="stretch_width",
        )

        if _in_colab():
            notice = pmui.Alert(
                object=(
                    "**Running in Colab.** Streaming is not supported. Replies "
                    "appear only once generation finishes. The chat may stop "
                    "responding after a while; re-run the cell to restore it."
                ),
                severity="info",
                closeable=True,
                margin=(5, 0),
                sizing_mode="stretch_width",
            )
            return pn.Column(notice, chat_row, sizing_mode="stretch_width")

        return chat_row


class ModelChatViewer(_BaseChatViewer):
    """A Panel viewer that renders a chat interface for a single :class:`Model`.

    Each message the user sends is answered by the wrapped model: the whole
    conversation so far is formatted with the model's chat template and streamed
    back token by token as the model generates its reply. Replies are labeled
    with the model's identifier.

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
        # The reply's user name is the model's label, so each reply is clearly
        # attributed to the model it came from (rather than a generic
        # "Assistant"). A single model needs no disambiguation.
        self._label = _model_labels([model])[0]
        super().__init__(model, **params)

        # In Colab, swap the streaming (generator) callback for the
        # non-streaming coroutine one, which is the only form that displays
        # correctly there (see ``_respond_colab``). The callback's type
        # (generator vs. coroutine) is fixed at definition time and inspected
        # by Panel, so the choice is made here by wiring the right method
        # rather than by branching inside a single callback.
        if _in_colab():
            self._chat_interface.callback = self._respond_colab

        # Label the callback's replies with the model's identifier. The default
        # ``role_names`` maps ``callback_user`` to the ``assistant`` role, so
        # the reply still serializes as an assistant turn for the next prompt.
        self._chat_interface.callback_user = self._label

        # Color the model's label with the first palette color, matching how a
        # multi-model chat colors its models, for visual consistency. The rule
        # targets messages tagged ``model-0``; the reply messages are created
        # internally by the callback machinery, so they are tagged via an
        # ``objects`` watcher (see ``_tag_reply_messages``).
        self._chat_interface.message_params = {
            **self._chat_interface.message_params,
            "stylesheets": [
                *self._chat_interface.message_params["stylesheets"],
                _model_color_css(1),
            ],
        }
        self._chat_interface.param.watch(self._tag_reply_messages, "objects")

    def __repr__(self) -> str:
        """Return a concise representation showing the wrapped model."""
        return f"{type(self).__name__}({self.model!r})"

    def _tag_reply_messages(self, *events: Any) -> None:
        """Tag the model's reply messages so their label is colored.

        Runs whenever the log changes (the ``objects`` watcher), adding the
        ``model-0`` CSS class to every reply message (those whose user is the
        model's label) so the color rule injected in ``__init__`` applies.
        Re-tagging an already-tagged message is a harmless no-op.

        Args:
            *events: The parameter-change event(s) from the ``objects`` watcher
                (unused; the log is read directly).
        """
        for message in self._chat_interface.objects:
            if message.user == self._label and "model-0" not in message.css_classes:
                message.css_classes = [*message.css_classes, "model-0"]

    def _respond(
        self,
        contents: str,
        user: str,
        instance: pmui.ChatInterface,
    ) -> Iterator[str]:
        """Stream the model's reply to the latest user message.

        This is the :class:`~panel_material_ui.ChatInterface` callback. It reads
        the whole conversation so far from the interface, applies the current
        configuration, formats the conversation with the model's chat template,
        and yields the model's reply as it streams.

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
        messages = _serialize(instance)

        # The interface's ``_upsert_message`` *replaces* the streamed message on
        # each yield rather than appending, so accumulate the chunks and yield
        # the full reply each time.
        reply = ""
        for chunk in self.model.stream_chat(messages, **self._chat_kwargs()):
            reply += chunk
            yield reply

    async def _respond_colab(
        self,
        contents: str,
        user: str,
        instance: pmui.ChatInterface,
    ) -> str:
        """Non-streaming reply callback used in Colab.

        Colab's transport does not deliver the per-token content updates a
        streaming (generator) callback produces: Panel iterates a generator
        callback with ``async for``, upserting the reply message on every
        yield, and those repeated mutations of the already-shown message never
        reach the browser (only the first lands). A plain coroutine that
        *returns* the whole reply is dispatched differently -- Panel upserts it
        exactly once -- which does display correctly in Colab. This method is
        that coroutine; it is wired as the callback only in Colab (see
        :meth:`ModelChatViewer.__init__`). The reply is not streamed, but it is
        shown in full once generation finishes.

        The signature and behavior otherwise mirror :meth:`_respond`; the whole
        reply is collected before returning.

        Args:
            contents: The latest user message (unused; the full conversation is
                read from ``instance`` instead so earlier turns are included).
            user: The name of the user who sent the message (unused).
            instance: The chat interface the message was sent to.

        Returns:
            The model's complete reply.
        """
        messages = _serialize(instance)
        # Run the generation synchronously, without awaiting: any suspend/resume
        # boundary (e.g. ``await asyncio.to_thread(...)``) detaches the rest of
        # the callback into a continuation whose result Colab does not push to
        # the browser, so the reply never appears. A coroutine that blocks
        # start-to-finish and returns its value in one step is the form that
        # displays correctly there. This does freeze the UI for the duration of
        # generation, but that is acceptable in Colab (streaming is forgone
        # anyway) and is how a working Colab chat callback behaves.
        return "".join(self.model.stream_chat(messages, **self._chat_kwargs()))


class ModelsChatViewer(_BaseChatViewer):
    """A Panel viewer that renders a multi-model chat for a :class:`Models`.

    Each message the user sends is answered by *every* model in the collection,
    one after another, each reply labeled and colored per model. The user then
    picks the reply to continue the conversation from by clicking its "Continue
    from this" button; only the selected reply becomes part of the history the
    models see on the next round, while the unselected replies remain visible
    (but excluded from the conversation).

    A configuration column on the right exposes the shared system prompt, length
    limits, and sampling parameters applied to every model.

    Attributes:
        models: The model collection being chatted with.
    """

    models: Models

    def __init__(self, models: Models, **params: Any) -> None:
        """Initialize the viewer.

        Args:
            models: The model collection to chat with.
            **params: Additional parameters forwarded to the Panel ``Viewer``.
        """
        self.models = models
        # A unique, per-model label used both as the reply's ``user`` name (so
        # replies are attributed and colored per model) and as the key for
        # excluding unselected replies from serialization.
        self._labels = _model_labels(list(models))
        # Each round's selection buttons, paired with the reply messages they
        # belong to, in chronological order. Used to show only the latest
        # round's buttons (see ``_update_button_visibility``).
        self._rounds: list[tuple[list[pmui.ChatMessage], list[pmui.Button]]] = []
        # The context-size control is seeded from the first model. ``super()``
        # builds the config panel, which calls ``_config_prefix`` to create and
        # place the model selector.
        super().__init__(models[0], **params)

        # Inject a per-model color for each reply's user name. The rules target
        # the message whose header shows the model's label; a selected reply
        # keeps the same color (its user just gains the ``Selected: `` prefix),
        # so both variants are colored.
        self._chat_interface.message_params = {
            **self._chat_interface.message_params,
            "stylesheets": [
                *self._chat_interface.message_params["stylesheets"],
                _model_color_css(len(self._labels)),
            ],
        }

        # Show only the most recent round's selection buttons. The chat log is
        # bidirectionally linked to ``objects``, so this fires whenever messages
        # are added (a new round hides the previous round's buttons) or removed
        # (undoing a round restores the previous round's buttons).
        self._chat_interface.param.watch(self._update_button_visibility, "objects")

    def __repr__(self) -> str:
        """Return a concise representation showing the wrapped models."""
        return f"{type(self).__name__}({self.models!r})"

    def _config_prefix(self) -> list[Any]:
        """Create the model selector and place it atop the config column.

        The selector chooses which models respond to each message; only the
        selected ones generate a reply. All models are selected by default, and
        at least one must remain selected -- clearing the last selection is
        rejected and reverted (see :meth:`_on_model_selection_change`).

        Returns:
            The model selector followed by a spacer, to sit above the shared
            controls.
        """
        self._model_select = pmui.MultiChoice(
            label="Models",
            options=list(self._labels),
            value=list(self._labels),
            sizing_mode="stretch_width",
        )
        self._model_select.param.watch(self._on_model_selection_change, "value")
        return [self._model_select, pn.Spacer(height=20)]

    def _on_model_selection_change(self, event: Any) -> None:
        """Enforce that at least one model stays selected.

        Args:
            event: The parameter-change event carrying the old and new
                selections. If the new selection is empty, it is reverted to the
                previous non-empty selection.
        """
        if not event.new:
            # Reject an empty selection by restoring the previous value. Guard
            # against re-entrancy: setting ``value`` here re-fires this watcher,
            # but with a non-empty ``new`` it simply does nothing.
            self._model_select.value = event.old

    def _selected_models(self) -> list[tuple[int, Model]]:
        """Return the models the user has chosen to chat with.

        Returns:
            The selected models paired with their index in the full collection
            (used for per-model labels and colors), in collection order. Falls
            back to every model if the selection is somehow empty.
        """
        # ``value`` is typed as ``list | None``; treat ``None`` as empty, which
        # the non-empty fallback below then handles.
        chosen = set(self._model_select.value or [])
        selected = [
            (index, model)
            for index, model in enumerate(self.models)
            if self._labels[index] in chosen
        ]
        # The selector enforces a non-empty selection, but fall back to all
        # models if that is somehow bypassed, so a round always has responders.
        return selected or list(enumerate(self.models))

    async def _respond(
        self,
        contents: str,
        user: str,
        instance: pmui.ChatInterface,
    ) -> None:
        """Answer the latest user message with every selected model.

        Serializes the conversation once (so every model sees the same history,
        none seeing another's fresh reply), then streams each selected model's
        reply in turn into its own labeled, colored message. Only the models
        chosen in the model selector respond. Each reply carries a "Continue
        from this" checkbox in its footer forming a single selection group; the
        first reply is selected by default, so the conversation continues from
        it unless the user picks another. Because a choice always exists, this
        returns as soon as all replies are in -- the user is never required to
        select before proceeding.

        Args:
            contents: The latest user message (unused; the full conversation is
                read from ``instance`` instead).
            user: The name of the user who sent the message (unused).
            instance: The chat interface the message was sent to.
        """
        # Snapshot the history before any reply is added, so every model is
        # prompted with the same conversation and no model sees another model's
        # just-generated reply.
        messages = self._serialize_history(instance)

        chat_kwargs = self._chat_kwargs()

        # Stream each model's reply in turn into its own message. Pressing stop
        # cancels this coroutine, raising ``CancelledError`` at the ``await``
        # below. The round is finalized in a ``finally`` -- attaching the
        # selection controls to whatever replies exist -- so a stopped round is
        # still selectable rather than left half-built, while the cancellation
        # is *not* suppressed: it must propagate so the chat feed runs its own
        # stop cleanup. (Swallowing it corrupts the callback state, which
        # breaks the next response -- e.g. the following user message fails to
        # right-align.)
        # Each streamed reply paired with its model's label, so the selection
        # controls can relabel by the model that produced each message rather
        # than by position (which differs from the model index when only a
        # subset of models is selected).
        # Snapshot the selected models once, at the start of the round, so a
        # mid-stream change to the model selector (which stays interactive
        # during generation, being outside the disabled chat input) cannot alter
        # which models this round iterates; it takes effect from the next round.
        selected_models = self._selected_models()

        # In Colab, a streaming (per-chunk) update to an already-sent message
        # is a detached-task mutation that Colab does not push to the browser,
        # so the replies would never appear (the same limitation that makes the
        # single-model chat non-streaming there; see ``ModelChatViewer``).
        # Instead, generate each reply in full *synchronously* and send it as a
        # single, fully-formed message -- a structural append, which Colab does
        # deliver. The whole handler runs without an ``await`` suspend point, so
        # every send (and the selection-control setup below) lands in one
        # dispatch that Colab pushes as a batch.
        if _in_colab():
            replies: list[tuple[str, pmui.ChatMessage]] = []
            for index, model in selected_models:
                label = self._labels[index]
                reply = "".join(model.stream_chat(messages, **chat_kwargs))
                # Send the message fully-formed (content, user, and per-model
                # color class all at creation), rather than sending an empty
                # message and mutating it, since post-send content/attribute
                # mutations do not push in Colab.
                message = cast(
                    pmui.ChatMessage,
                    instance.send(
                        reply,
                        user=label,
                        respond=False,
                        css_classes=[f"model-{index}"],
                    ),
                )
                replies.append((label, message))
            if replies:
                self._attach_selection_controls(replies)
            return

        replies = []
        try:
            for index, model in selected_models:
                label = self._labels[index]
                # ``send`` is typed as returning the base Panel ``ChatMessage``
                # (or ``None`` when a message is filtered out, which doesn't
                # happen here); cast to the concrete pmui type actually created.
                message = cast(
                    pmui.ChatMessage,
                    instance.send("", user=label, respond=False),
                )
                message.css_classes = [*message.css_classes, f"model-{index}"]
                replies.append((label, message))

                reply = ""
                # ``stream_chat`` is a sync generator; consume it off the event
                # loop so streaming doesn't block the UI, updating per chunk.
                async for chunk in _aiter(model.stream_chat(messages, **chat_kwargs)):
                    reply += chunk
                    message.object = reply
        finally:
            # Runs on normal completion and on stop alike. Attach the selection
            # controls and select the first reply by default, so the round has a
            # committed reply to continue from even if generation was stopped
            # mid-way. Skipped only if stopped before the first reply message
            # was even created, leaving nothing to select.
            if replies:
                self._attach_selection_controls(replies)

    def _attach_selection_controls(
        self,
        replies: list[tuple[str, pmui.ChatMessage]],
    ) -> None:
        """Attach a per-reply selection button, defaulting to the first reply.

        Each reply gets a "Continue from this" button in its footer, carrying a
        radio icon (filled for the selected reply, empty for the rest) so the
        set reads as a mutually exclusive "pick one". Clicking a reply's button
        selects it: its message's user is relabeled with the ``Selected: ``
        prefix (so it -- and only it -- serializes as the committed reply) while
        the others keep their bare label (and stay excluded). The first reply is
        selected initially.

        Buttons with discrete click events are used rather than a group of
        toggle widgets: cross-syncing toggle ``value``s relies on watcher
        ordering that Panel does not guarantee (a programmatic reset can race a
        queued user event), which made selection unreliable. A click handler
        instead recomputes the whole group's state from a single selected index,
        so exactly one reply is always marked.

        Args:
            replies: The candidate replies, each a ``(label, message)`` pair
                where ``label`` is the producing model's label. Passing the
                label explicitly (rather than indexing by position) keeps
                relabeling correct when only a subset of models responded.
        """
        buttons: list[pmui.Button] = []
        reply_messages = [message for _label, message in replies]

        def _select(index: int) -> None:
            # Relabel so only the chosen reply serializes as the committed
            # reply; the others keep their bare label and stay excluded.
            for position, (label, message) in enumerate(replies):
                message.user = (
                    f"{_SELECTED_PREFIX}{label}" if position == index else label
                )
            # Recompute every button's icon from the single selected index, so
            # exactly one shows as filled regardless of event ordering.
            for position, button in enumerate(buttons):
                button.icon = (
                    "radio_button_checked"
                    if position == index
                    else "radio_button_unchecked"
                )

        def _make_handler(index: int) -> Any:
            def _on_click(event: Any) -> None:
                _select(index)

            return _on_click

        # The first reply is selected by default. The initial state is baked
        # into construction (the first message relabeled and its button created
        # already checked) rather than applied afterward via ``_select(0)``: a
        # post-construction icon update can race the button's mounting, which
        # intermittently left the default selection unmarked.
        for index, (label, message) in enumerate(replies):
            is_selected = index == 0
            message.user = f"{_SELECTED_PREFIX}{label}" if is_selected else label
            button = pmui.Button(
                label="Continue from this",
                icon="radio_button_checked"
                if is_selected
                else "radio_button_unchecked",
                variant="text",
                on_click=_make_handler(index),
                # No margin so the button lines up with the reply text above it.
                margin=0,
                sizing_mode="fixed",
            )
            buttons.append(button)
            message.footer_objects = [button]

        # Record the round so its buttons can be hidden once a later round is
        # sent (and shown again if that later round is undone), then apply the
        # initial visibility.
        self._rounds.append((reply_messages, buttons))
        self._update_button_visibility()

    def _update_button_visibility(self, *events: Any) -> None:
        """Show only the selection buttons of the round at the end of the log.

        A round's buttons are meaningful only while it is the most recent
        exchange: once the user sends another message, the previous round's
        choice is settled, so its buttons are hidden; undoing the newer round
        brings the previous round's buttons back. Rather than track this
        imperatively, visibility is derived from the chat log (to which
        ``objects`` is linked): a round's buttons are shown only when its last
        reply is the very last message in the log.

        Keying on log position (rather than "the latest registered round")
        makes hiding immediate: the instant the next user message is sent it
        becomes the last message, so the previous round is no longer at the tail
        and hides at once -- without waiting for the new round's replies to
        finish streaming (the new round is not registered until then).

        Args:
            *events: The parameter-change event(s) from the ``objects`` watcher
                (unused; the log is read directly).
        """
        objects = self._chat_interface.objects
        present = set(id(message) for message in objects)

        # Drop rounds whose messages are no longer in the log (e.g. undone or
        # cleared), so ``_rounds`` doesn't grow without bound.
        self._rounds = [
            (messages, buttons)
            for messages, buttons in self._rounds
            if all(id(message) in present for message in messages)
        ]

        # A round's buttons are visible only when its last reply sits at the end
        # of the log, i.e. nothing has been sent after it.
        last_object = objects[-1] if objects else None
        for messages, buttons in self._rounds:
            visible = bool(messages) and messages[-1] is last_object
            for button in buttons:
                button.visible = visible

    def _serialize_history(self, instance: pmui.ChatInterface) -> list[dict[str, str]]:
        """Serialize the conversation for prompting, dropping unselected replies.

        Every model's reply is labeled with its (bare) model label while it is a
        candidate; the selected reply is relabeled with the ``Selected: `` prefix
        (see :meth:`_attach_selection_controls`). Excluding the bare labels
        therefore drops exactly the unselected candidates, while the selected
        reply -- whose label now carries the prefix -- is kept and, not being the
        user, serialized as an assistant turn.

        Args:
            instance: The chat interface to read the conversation from.

        Returns:
            The conversation in ``[{"role", "content"}]`` form.
        """
        return _serialize(
            instance,
            # Drop the help user (the selection controls) and every unselected
            # candidate (bare model labels). Selected replies carry the
            # ``Selected: `` prefix and so are not excluded.
            exclude_users=["help", *self._labels],
            # Everything that isn't the user role (i.e. the selected replies)
            # maps to the assistant role.
            default_role="assistant",
        )


def _serialize(instance: pmui.ChatInterface, **kwargs: Any) -> list[dict[str, str]]:
    """Serialize a chat interface's log into transformers message form.

    Wraps :meth:`ChatInterface.serialize` with the label-prefix suppression
    every caller here needs: ``_click_send`` wraps the typed text in a
    ``Markdown`` pane, so a message's object is a ``Viewable`` rather than a bare
    string, and by default the serializer prefixes such objects with their label
    (e.g. ``"Hi"`` becomes ``Markdown='Hi'``), which would corrupt the prompt
    fed to the chat template.

    Args:
        instance: The chat interface to serialize.
        **kwargs: Additional keyword arguments forwarded to ``serialize`` (e.g.
            ``exclude_users`` or ``default_role``).

    Returns:
        The conversation in ``[{"role", "content"}]`` form.
    """
    return instance.serialize(
        format="transformers",
        prefix_with_viewable_label=False,
        prefix_with_container_label=False,
        **kwargs,
    )


async def _aiter(iterator: Iterator[str]) -> Any:
    """Consume a blocking iterator off the event loop, yielding its items.

    :meth:`Model.stream_chat` returns a synchronous generator whose iteration
    blocks (each step waits on the model's next token). Advancing it directly in
    an async callback would stall the event loop and freeze the UI, so each step
    is run in a worker thread via :func:`asyncio.to_thread`.

    Args:
        iterator: The blocking iterator to consume.

    Yields:
        Each item produced by the iterator, in order.
    """
    # A unique sentinel marks exhaustion: ``StopIteration`` can't cross a thread
    # boundary through a future, so the worker returns this instead.
    done = object()

    def _next() -> Any:
        try:
            return next(iterator)
        except StopIteration:
            return done

    while True:
        item = await asyncio.to_thread(_next)
        if item is done:
            break
        yield item
