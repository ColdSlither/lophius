# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import copy
import math
import os
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from threading import Thread
from typing import TYPE_CHECKING, Any, Iterable, cast, overload

import torch
from panel.viewable import Viewer
from torch.nn import Module, ModuleList
from tqdm.auto import tqdm

# These symbols are imported from their defining submodules rather than from the
# top-level ``transformers`` package. At runtime ``transformers`` replaces itself
# with a ``_LazyModule`` whose ``__getattr__`` is typed as ``Any``; importing
# through it would taint every annotation with ``Unknown`` (e.g. resolving
# ``PreTrainedModel`` as ``PreTrainedModel | Unknown``). Importing from the
# submodules directly bypasses that fallback and yields precise types.
from transformers.configuration_utils import PretrainedConfig
from transformers.generation.streamers import TextIteratorStreamer
from transformers.modeling_utils import PreTrainedModel
from transformers.models.auto.modeling_auto import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
)
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.tokenization_utils_base import (
    BatchEncoding,
    PreTrainedTokenizerBase,
)
from transformers.trainer_utils import set_seed

from .prompts import Prompts
from .shared import _SEED, _free_memory, _is_oom_error

if TYPE_CHECKING:
    # Imported for annotations only. At runtime ``generate`` imports these
    # lazily from ``outputs`` (which imports :class:`Model` from this module),
    # so a top-level import here would create a circular import.
    from .outputs import Generation, Output, Outputs

# Substrings used to heuristically classify modules by their role. These two
# are used by :class:`Model` itself (to enumerate attention and normalization
# classes); the remaining role hints and the classification table they feed
# live in ``models_ui`` alongside the UI that consumes them.
_ATTENTION_NAME_HINTS: tuple[str, ...] = ("attention", "attn")
_NORM_NAME_HINTS: tuple[str, ...] = ("norm", "layernorm", "rmsnorm")


def _has_vision_config(config: PretrainedConfig | dict[str, Any]) -> bool:
    """Determine whether a configuration declares a vision sub-configuration.

    Works uniformly on both a raw configuration dictionary (as returned by
    :meth:`PretrainedConfig.get_config_dict`) and a live
    :class:`~transformers.PretrainedConfig` object, so that the model-class
    selection and the :attr:`Model.is_multimodal` property stay consistent.

    Args:
        config: A configuration dictionary or object.

    Returns:
        ``True`` if the configuration contains a ``vision_config``.
    """
    if isinstance(config, dict):
        return "vision_config" in config
    return hasattr(config, "vision_config")


def _model_class(
    pretrained_model_name_or_path: str | os.PathLike[str],
) -> type[AutoModelForImageTextToText] | type[AutoModelForCausalLM]:
    """Determine the appropriate ``AutoModel`` class for a pretrained model.

    The decision is based on whether the model's configuration declares a vision
    component, in which case an image-text-to-text class is required.

    Args:
        pretrained_model_name_or_path: A model identifier on the Hugging Face Hub
            or a path to a local directory containing the model configuration.

    Returns:
        ``AutoModelForImageTextToText`` if the configuration contains a vision
        sub-configuration, otherwise ``AutoModelForCausalLM``.
    """
    # ``get_config_dict`` returns a ``(config_dict, unused_kwargs)`` tuple; only
    # the config dictionary itself is relevant for detecting a vision component.
    config_dict, _ = PretrainedConfig.get_config_dict(pretrained_model_name_or_path)

    if _has_vision_config(config_dict):
        return AutoModelForImageTextToText
    else:
        return AutoModelForCausalLM


# The label used for the implicit, sole prompt group when the caller passes the
# prompts in one of the ungrouped forms (a string, a list, or a ``Prompts``)
# rather than the labeled ``dict`` form. An empty label signals that no real
# prompt groups exist.
_DEFAULT_PROMPT_GROUP = ""


def _normalize_prompts(
    prompts: str | list[str] | Prompts | dict[str, str | list[str] | Prompts],
) -> list[tuple[str, str]]:
    """Flatten a prompts specification into ``(group, prompt)`` pairs.

    Accepts the several forms of the ``generate`` ``prompts`` argument and
    reduces them all to a flat list of ``(group_label, prompt_text)`` pairs, so
    the generation machinery downstream can treat every case uniformly while the
    group labels are preserved for later faceting in the viewer.

    The ungrouped forms (a single string, a list of strings, or a
    :class:`Prompts`) are assigned to a single implicit group. The ``dict`` form
    maps an explicit label to each group. In every case a :class:`Prompts`
    contributes only its *active* prompts (iterating it yields those), which is
    the point of its active flag.

    Args:
        prompts: The prompts to generate for, in any accepted form.

    Returns:
        A list of ``(group_label, prompt_text)`` pairs, in group order and, for
        each group, in prompt order. The group label is the empty string for the
        ungrouped forms.

    Raises:
        TypeError: If ``prompts`` (or a ``dict`` value) is not one of the
            accepted forms.
        ValueError: If no prompts are given, or all prompts are empty/inactive.
    """
    # Normalize to a list of ``(label, group)`` entries. The ungrouped forms
    # fold into a single group with the empty label; the ``dict`` form keeps its
    # explicit labels. Annotating the entry type keeps the keys a plain ``str``
    # when the two shapes are unified.
    labeled_groups: list[tuple[str, str | list[str] | Prompts]]
    if isinstance(prompts, dict):
        # ``isinstance`` narrows the value type to ``object``, so cast back to
        # the validated dict type before reading its items.
        groups = cast(dict[str, str | list[str] | Prompts], prompts)
        labeled_groups = list(groups.items())
    else:
        labeled_groups = [(_DEFAULT_PROMPT_GROUP, prompts)]

    pairs: list[tuple[str, str]] = []
    for label, group in labeled_groups:
        if isinstance(group, str):
            texts: Iterable[str] = [group]
        elif isinstance(group, Prompts):
            # Iterating a ``Prompts`` yields only its active prompts. Snapshot
            # them into a list so the prompts to generate for are fixed at call
            # time, immune to any later change to the active flags.
            texts = list(group)
        elif isinstance(group, list):
            texts = group
        else:
            raise TypeError(
                "Each prompt group must be a string, a list of strings, or a "
                f"Prompts, not {type(group).__name__}."
            )
        for text in texts:
            pairs.append((label, str(text)))

    if not pairs:
        raise ValueError("No prompts to generate for.")

    return pairs


# The largest batch size worth attempting. Beyond roughly this many prompts
# generation typically stops being memory-bound and becomes compute-bound, so a
# larger batch buys no throughput; the automatic search never proposes a
# balanced batch larger than this.
_MAX_SENSIBLE_BATCH_SIZE = 128


class Model:
    """A thin, introspection-friendly wrapper around a Hugging Face model.

    This class loads a pretrained causal or multimodal language model together
    with its tokenizer and exposes a collection of convenience properties that
    summarize the model's architecture, size, and configuration. These
    properties are intended to surface the information a researcher most
    commonly wants when working with a language model, without having to dig
    through the underlying ``transformers`` objects.

    Attributes:
        model: The loaded Hugging Face model.
        tokenizer: The tokenizer associated with the model.
        source: The identifier or path the model was loaded from.
        model_kwargs: The keyword arguments passed to the model loader,
            reapplied on every :meth:`reload`.
        tokenizer_kwargs: The keyword arguments passed to the tokenizer loader,
            reapplied on every :meth:`reload_tokenizer`.
    """

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    source: str
    model_kwargs: dict[str, Any]
    tokenizer_kwargs: dict[str, Any]

    def __init__(
        self,
        pretrained_model_name_or_path: str | os.PathLike[str],
        model_kwargs: dict[str, Any] | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Load a pretrained model and its tokenizer.

        The model is loaded with automatic dtype selection and device placement,
        unless ``dtype`` and/or ``device_map`` are provided explicitly via
        ``model_kwargs``. The tokenizer is configured for decoder-only
        generation by ensuring a pad token exists and enabling left-padding.

        The supplied keyword arguments are remembered and reapplied whenever the
        model or tokenizer is rebuilt (see :meth:`reload` and
        :meth:`reload_tokenizer`), so any custom loading behavior is preserved
        across reloads.

        Args:
            pretrained_model_name_or_path: A model identifier on the Hugging Face
                Hub or a path to a local directory containing the model.
            model_kwargs: Optional keyword arguments forwarded to the model's
                ``from_pretrained``. Any keys given here override the defaults;
                in particular, the automatic ``dtype``/``device_map`` selection
                is only applied for keys not present here.
            tokenizer_kwargs: Optional keyword arguments forwarded to the
                tokenizer's ``from_pretrained``.
        """
        # Remember where the model came from (a Hub identifier or local path).
        self.source = os.fspath(pretrained_model_name_or_path)

        # Preserve the caller-supplied kwargs so they can be reapplied on every
        # reload. Copy them to decouple from the caller's dictionaries.
        self.model_kwargs = dict(model_kwargs) if model_kwargs else {}
        self.tokenizer_kwargs = dict(tokenizer_kwargs) if tokenizer_kwargs else {}

        self.model = _model_class(pretrained_model_name_or_path).from_pretrained(
            pretrained_model_name_or_path,
            **self._model_load_kwargs(),
        )

        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            **self.tokenizer_kwargs,
        )
        if tokenizer is None:
            raise ValueError(
                f"Could not load a tokenizer for '{pretrained_model_name_or_path}'."
            )
        self.tokenizer = tokenizer
        self._configure_tokenizer()

    def __repr__(self) -> str:
        """Return a concise representation identifying the wrapped model."""
        return f"{type(self).__name__}({self.source!r})"

    def _model_load_kwargs(self) -> dict[str, Any]:
        """Build the keyword arguments for loading the model.

        Starts from the automatic ``dtype``/``device_map`` defaults and layers
        the caller-supplied :attr:`model_kwargs` on top, so an explicitly
        provided ``dtype`` or ``device_map`` wins over the ``"auto"`` default
        while every other custom argument is preserved.

        Returns:
            The keyword arguments to pass to the model's ``from_pretrained``.
        """
        # Automatic dtype selection and device placement, used only for keys the
        # caller did not override in ``model_kwargs``.
        kwargs: dict[str, Any] = {"dtype": "auto", "device_map": "auto"}
        kwargs.update(self.model_kwargs)
        return kwargs

    def _configure_tokenizer(self) -> None:
        """Configure the tokenizer for decoder-only generation.

        Ensures a pad token exists (falling back to the EOS token) and enables
        left-padding. Shared by initial loading and tokenizer reloading so a
        freshly rebuilt tokenizer is set up identically.
        """
        # Fallback for tokenizers that don't declare a special pad token: reuse
        # the EOS token. If there is no EOS token either we can't construct a
        # usable pad token, so fail loudly rather than leave padding silently
        # broken.
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is None:
                raise ValueError(
                    f"The tokenizer for '{self.source}' has neither a pad token "
                    "nor an EOS token to fall back on."
                )
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Always use left-padding during generation.
        # Right-padding causes problems with batched inference because pad
        # tokens follow the prompt for shorter prompts, which doesn't match
        # the text structure the model was trained on.
        self.tokenizer.padding_side = "left"

    def reload(self) -> None:
        """Rebuild the model from its source using the current configuration.

        Many configuration options are consumed only once, when the model is
        constructed, to determine the shapes of its weight tensors and other
        structural properties. Editing the live :attr:`config` object therefore
        has no effect on an already-instantiated model. This method
        re-instantiates the model from :attr:`source`, passing the (possibly
        edited) configuration object, so that such construction-time options
        take effect.

        Weights are reloaded from ``source`` and matched against the new
        architecture; any tensors whose shapes no longer match the edited
        configuration are freshly initialized rather than causing a load error,
        so that dimensional changes are applied instead of rejected.

        The tokenizer is left untouched, as it is unaffected by the model
        configuration.
        """
        # Reapply the original loading kwargs (with the ``"auto"``
        # dtype/device_map defaults) so custom behavior is preserved.
        kwargs = self._model_load_kwargs()
        # Capture the current (edited) configuration before it is superseded;
        # ``self.config`` reads through to ``self.model.config``, which is about
        # to be replaced. This reload-specific config always wins over any
        # ``config`` the caller may have supplied in ``model_kwargs``.
        kwargs["config"] = self.config
        # Reinitialize (rather than reject) any weights whose shapes no longer
        # match after structural edits, so dimensional changes such as a
        # different ``hidden_size`` actually take effect.
        kwargs["ignore_mismatched_sizes"] = True

        self.model = _model_class(self.source).from_pretrained(self.source, **kwargs)

    def reload_tokenizer(self) -> None:
        """Rebuild the tokenizer from its source using the current config.

        Like model options, most tokenizer options are consumed only when the
        tokenizer is constructed, so editing the live :attr:`tokenizer_config`
        has no effect on an already-instantiated tokenizer. This method
        re-instantiates the tokenizer from :attr:`source`, passing the
        (possibly edited) construction keyword arguments as overrides, so that
        such options take effect. The rebuilt tokenizer is re-configured for
        decoder-only generation exactly as on initial load.
        """
        # Capture the current (edited) construction kwargs before the tokenizer
        # is superseded, and pass them as overrides so edits take effect. Any
        # kwargs loaded from the source's tokenizer config are overridden by
        # these, while unspecified ones keep their on-disk values. The
        # caller-supplied ``tokenizer_kwargs`` are layered on last so they are
        # preserved across reloads and take precedence over the edited config.
        overrides = dict(self.tokenizer_config)
        overrides.update(self.tokenizer_kwargs)

        tokenizer = AutoTokenizer.from_pretrained(self.source, **overrides)
        if tokenizer is None:
            raise ValueError(f"Could not load a tokenizer for '{self.source}'.")
        self.tokenizer = tokenizer
        self._configure_tokenizer()

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        max_context_tokens: int | None = None,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        """Stream a chat response to a conversation, token by token.

        The conversation is rendered into a prompt using the tokenizer's chat
        template (with a generation prompt appended), tokenized, and fed to the
        model's :meth:`~transformers.GenerationMixin.generate`. Generation runs
        on a background thread while a
        :class:`~transformers.TextIteratorStreamer` yields the newly generated
        text as it is produced, so callers can display the reply as it streams
        rather than waiting for it to complete.

        Args:
            messages: The conversation so far, as a list of
                ``{"role": ..., "content": ...}`` dictionaries in the format
                accepted by :meth:`~transformers.PreTrainedTokenizer.apply_chat_template`.
            system_prompt: An optional system prompt to prepend to the
                conversation as a leading ``system`` message. Ignored when empty
                or ``None``.
            max_context_tokens: An optional cap on the number of prompt tokens.
                When the rendered prompt is longer, the oldest conversation
                messages are dropped (keeping any system prompt) until it fits.
                Ignored when ``None``.
            generation_kwargs: Optional keyword arguments forwarded to
                ``generate`` (e.g. ``max_new_tokens`` or ``temperature``). A
                default ``max_new_tokens`` is applied only when not overridden
                here.

        Yields:
            Successive chunks of newly generated text. Concatenating every
            yielded chunk reconstructs the full reply.

        Raises:
            ValueError: If the tokenizer does not define a chat template, so the
                conversation cannot be formatted.
        """
        # Build the (system-prefixed, context-truncated) conversation shared
        # with ``generate``.
        conversation = self._build_conversation(
            messages, system_prompt, max_context_tokens
        )

        # Render the conversation into model inputs via the chat template,
        # appending a generation prompt so the model continues as the assistant.
        # ``return_dict=True`` with ``return_tensors="pt"`` yields a
        # ``BatchEncoding``, but the overloads don't narrow the declared union
        # return type on those arguments, so cast to the concrete type.
        inputs = cast(
            BatchEncoding,
            self.tokenizer.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            ),
        )
        # Place the inputs on the same device as the model's parameters so the
        # forward pass doesn't fail on a device mismatch.
        inputs = inputs.to(self.model.device)

        # ``skip_prompt`` drops the prompt tokens from the stream so only the
        # newly generated reply is yielded; ``skip_special_tokens`` keeps
        # control tokens (e.g. the EOS marker) out of the displayed text.
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        # A sensible default cap on the reply length, applied only when the
        # caller has not specified one.
        kwargs: dict[str, Any] = {"max_new_tokens": 512}
        kwargs.update(generation_kwargs or {})
        kwargs.update(inputs)
        kwargs["streamer"] = streamer

        # ``generate`` blocks until generation finishes, so run it on a
        # background thread and consume the streamer's queue here. The thread is
        # a daemon so it can't keep the process alive if generation outlives the
        # caller (e.g. the reply is never fully consumed). ``generate`` is
        # reached via dynamic submodule attribute lookup, which types as
        # ``Tensor | Module``; cast to a callable so it is accepted as a target.
        thread = Thread(
            target=cast(Callable[..., Any], self.model.generate),
            kwargs=kwargs,
            daemon=True,
        )
        thread.start()

        yield from streamer

    def _truncate_to_context(
        self,
        conversation: list[dict[str, str]],
        max_context_tokens: int,
        keep_leading: int = 0,
    ) -> list[dict[str, str]]:
        """Drop the oldest messages so the rendered prompt fits a token budget.

        The conversation is repeatedly re-rendered with the chat template (the
        only faithful measure of the prompt length, since the template adds
        control tokens around each message) and, while it exceeds
        ``max_context_tokens``, the oldest droppable message is removed. The
        first ``keep_leading`` messages are never dropped, which is used to
        preserve a leading system prompt.

        Args:
            conversation: The messages to fit, oldest first.
            max_context_tokens: The maximum allowed number of prompt tokens.
            keep_leading: The number of leading messages to always keep.

        Returns:
            The (possibly shortened) conversation. At least the ``keep_leading``
            messages are always returned, even if they alone exceed the budget.
        """
        conversation = list(conversation)
        while len(conversation) > keep_leading and (
            self._prompt_length(conversation) > max_context_tokens
        ):
            # Drop the oldest message that isn't protected by ``keep_leading``.
            del conversation[keep_leading]
        return conversation

    def _build_conversation(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None,
        max_context_tokens: int | None,
    ) -> list[dict[str, str]]:
        """Assemble the conversation fed to the chat template.

        Shared by :meth:`stream_chat` and :meth:`generate`: a leading ``system``
        message is prepended when a system prompt is given, and the oldest turns
        are dropped (never the system prompt) until the rendered prompt fits
        ``max_context_tokens``.

        Args:
            messages: The conversation so far, oldest first.
            system_prompt: An optional leading system prompt. Ignored when empty
                or ``None``.
            max_context_tokens: An optional cap on the number of prompt tokens.
                Ignored when ``None``.

        Returns:
            The (possibly truncated) conversation, with any system prompt
            prepended.

        Raises:
            ValueError: If the tokenizer does not define a chat template, so the
                conversation cannot be formatted.
        """
        if self.chat_template is None:
            raise ValueError(
                f"The tokenizer for '{self.source}' has no chat template, so a "
                "conversation cannot be formatted for chat."
            )

        # Prepend the system prompt (if any) as a leading ``system`` message, so
        # it becomes part of the templated conversation. A separate list is
        # built rather than mutating the caller's ``messages``.
        conversation = list(messages)
        if system_prompt:
            conversation = [{"role": "system", "content": system_prompt}, *conversation]

        # Drop the oldest turns until the rendered prompt fits the context
        # budget, always keeping the (leading) system prompt so the model's
        # instructions survive truncation.
        if max_context_tokens is not None:
            conversation = self._truncate_to_context(
                conversation,
                max_context_tokens,
                keep_leading=1 if system_prompt else 0,
            )

        return conversation

    def _prompt_length(self, conversation: list[dict[str, str]]) -> int:
        """Return the token count of the templated prompt for a conversation.

        Args:
            conversation: The messages to render, oldest first.

        Returns:
            The number of tokens in the prompt produced by the chat template
            with a generation prompt appended, matching what :meth:`stream_chat`
            feeds to the model.
        """
        token_ids = cast(
            list[int],
            self.tokenizer.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=True,
            ),
        )
        return len(token_ids)

    def __call__(
        self,
        prompts: str | list[str] | Prompts | dict[str, str | list[str] | Prompts],
        system_prompt: str | None = None,
        return_logits: bool = True,
        return_hidden_states: bool = False,
        return_attentions: bool = False,
        batch_size: int | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        show_progress: bool = True,
        top_logits: int = 100,
    ) -> Output:
        """Alias for :meth:`generate`, so a model can be called directly.

        Calling ``model(prompts, ...)`` is exactly equivalent to
        ``model.generate(prompts, ...)``; see :meth:`generate` for the full
        description of the arguments and the returned :class:`Output`.
        """
        return self.generate(
            prompts,
            system_prompt=system_prompt,
            return_logits=return_logits,
            return_hidden_states=return_hidden_states,
            return_attentions=return_attentions,
            batch_size=batch_size,
            generation_kwargs=generation_kwargs,
            show_progress=show_progress,
            top_logits=top_logits,
        )

    def generate(
        self,
        prompts: str | list[str] | Prompts | dict[str, str | list[str] | Prompts],
        system_prompt: str | None = None,
        return_logits: bool = True,
        return_hidden_states: bool = False,
        return_attentions: bool = False,
        batch_size: int | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        show_progress: bool = True,
        top_logits: int = 100,
    ) -> Output:
        """Generate completions for one or many prompts, capturing internals.

        Every prompt is wrapped as a single user turn, rendered with the chat
        template (optionally behind a shared ``system_prompt``), and completed
        by the model. Unlike :meth:`stream_chat`, this runs to completion (no
        streaming) and returns a rich :class:`Output` that pairs each prompt
        with its completion and, when requested, the internal signals produced
        along the way (logits, hidden states, and attentions).

        Prompts may be given as a single string, a list of strings, a
        :class:`Prompts` (only its active prompts are used), or a ``dict``
        mapping group labels to any of those. The group labels are retained in
        the :class:`Output` so the viewer can distinguish prompt groups.

        Prompts are processed in batches. Unless a ``batch_size`` is given
        explicitly, the batch size is discovered automatically: the prompts are
        split into as few batches as keep the (balanced) batch size sensible,
        and the batch count is increased -- shrinking every batch evenly -- only
        when a batch runs out of memory, down to a batch of one. Splitting into
        equal batches (rather than a large first batch and a small remainder)
        avoids an oversized batch becoming compute-bound and slowing the whole
        run (see :meth:`_auto_batched_generate`).

        Hidden states and attentions come entirely from the prefill step (the
        forward pass over the prompt), so when either is requested they are
        captured in a separate pass capped at a single new token. Capturing them
        during the full-length completion instead would retain a tensor for
        every generated position and almost certainly exhaust memory. Logits, by
        contrast, are captured during the main completion, as they are needed
        for every generated token.

        Args:
            prompts: The prompts to generate for, in any of the forms above.
            system_prompt: An optional system prompt prepended to every prompt.
            return_logits: Whether to capture per-step logits (truncated to the
                top ``top_logits`` tokens), over the whole completion. On by
                default: the truncation makes this cheap.
            return_hidden_states: Whether to capture the first-token hidden
                states, from a separate single-token prefill pass.
            return_attentions: Whether to capture the prompt's attention
                weights, from a separate single-token prefill pass. This forces
                the eager attention implementation, which is slower and more
                memory-hungry, since the fused kernels do not expose their
                weights.
            batch_size: An explicit batch size. When ``None`` (the default) the
                batch size is discovered automatically.
            generation_kwargs: Optional keyword arguments forwarded to
                ``generate`` (e.g. ``max_new_tokens`` or ``temperature``). A
                default ``max_new_tokens`` is applied only when not overridden.
            show_progress: Whether to display a progress bar over the prompts.
            top_logits: The number of highest-logit tokens to keep per generated
                position when capturing logits. The full vocabulary is truncated
                to this many, keeping the captured logits small enough that
                capturing them by default is practical.

        Returns:
            An :class:`Output` holding this model, the resolved generation
            settings, and one :class:`Generation` per prompt.

        Raises:
            ValueError: If no prompts are given, if ``batch_size`` is not
                positive, if ``top_logits`` is not positive, if the tokenizer
                does not left-pad, or if the tokenizer has no chat template.
        """
        # Imported lazily to break the circular import: ``outputs`` imports
        # ``Model`` from this module for its stored reference and annotations.
        from .outputs import Output

        if batch_size is not None and batch_size < 1:
            raise ValueError("'batch_size' must be a positive integer.")

        if top_logits < 1:
            raise ValueError("'top_logits' must be a positive integer.")

        # The result-slicing in ``Generation._from_batch`` assumes left-padding
        # throughout: it relies on every prompt in a batch being right-aligned
        # so that generation begins at the same column and the last prompt
        # position is the same column for every sequence. ``_configure_tokenizer``
        # sets this, but the user may have changed it, so fail loudly rather
        # than silently slice the wrong positions.
        if self.tokenizer.padding_side != "left":
            raise ValueError(
                "generate() requires a left-padding tokenizer (padding_side == "
                f"'left'), but it is '{self.tokenizer.padding_side}'. Batched "
                "generation and its output slicing depend on left-padding."
            )

        # Flatten every accepted prompt form into ``(group, prompt)`` pairs,
        # honoring the active flag of any ``Prompts``.
        pairs = _normalize_prompts(prompts)

        # A sensible default cap on the completion length, applied only when the
        # caller has not specified one. The remaining generation kwargs are
        # resolved once and stored on the ``Output`` so it records exactly how
        # it was produced (see the circular-reference note in the design).
        resolved_generation_kwargs: dict[str, Any] = {"max_new_tokens": 512}
        resolved_generation_kwargs.update(generation_kwargs or {})

        # Fix the seed so generation is fully deterministic, regardless of the
        # sampling parameters in ``generation_kwargs``. This matters when a
        # later capturing re-run splices logits into an existing ``Output``:
        # logits are indexed by generated token, so the re-run must reproduce
        # the exact same completions for them to line up. (Hidden states and
        # prompt attentions depend only on the prompt, so they would splice
        # correctly regardless; seeding also makes the completions themselves
        # reproducible.) Determinism holds only for a fixed batch size, since
        # batching can subtly change sampling. ``set_seed`` seeds every relevant
        # backend (Python, NumPy, and Torch CPU/CUDA), not just Torch.
        set_seed(_SEED)

        # Generation runs in up to two passes. The primary pass produces the
        # completions and, if requested, the per-token logits at the full
        # requested length. Hidden states and attentions are deliberately *not*
        # captured here: the model returns them for every generated position, so
        # retaining a long completion's worth would exhaust memory. They come
        # entirely from the prefill step instead, captured in a second pass
        # capped at a single new token (see below).
        generations, used_batch_size = self._generate_pass(
            pairs,
            system_prompt,
            return_logits=return_logits,
            return_hidden_states=False,
            return_attentions=False,
            generation_kwargs=resolved_generation_kwargs,
            batch_size=batch_size,
            show_progress=show_progress,
            top_logits=top_logits,
        )

        # Prefill pass: capture the requested prompt-only signals with a single
        # new token, then splice them into the primary generations (aligned by
        # prompt, since these signals depend only on the prompt). This keeps the
        # heavy hidden-state/attention tensors small regardless of completion
        # length. Its discovered batch size is discarded -- only the primary
        # pass's is stored, since that is what a logits re-run must reuse.
        if return_hidden_states or return_attentions:
            # Only ``max_new_tokens=1`` matters here. These signals come purely
            # from the forward pass over the prompt, which no generation kwarg
            # alters: every kwarg governs token selection, stopping, or caching
            # -- never the prompt's activations -- and the single generated
            # token is discarded anyway. So the original kwargs are deliberately
            # dropped. (The one forward-pass-affecting choice, the attention
            # implementation, is handled separately by ``_eager_attention``.)
            prefill_generations, _ = self._generate_pass(
                pairs,
                system_prompt,
                return_logits=False,
                return_hidden_states=return_hidden_states,
                return_attentions=return_attentions,
                generation_kwargs={"max_new_tokens": 1},
                batch_size=batch_size,
                show_progress=show_progress,
                # No logits captured in the prefill pass; the value is unused.
                top_logits=top_logits,
            )
            for generation, prefill in zip(generations, prefill_generations):
                if return_hidden_states:
                    generation.first_token_hidden_states = (
                        prefill.first_token_hidden_states
                    )
                if return_attentions:
                    generation.prompt_attentions = prefill.prompt_attentions
                    generation.attention_layer_indices = prefill.attention_layer_indices

        return Output(
            model=self,
            generations=generations,
            system_prompt=system_prompt,
            has_logits=return_logits,
            has_hidden_states=return_hidden_states,
            has_attentions=return_attentions,
            generation_kwargs=resolved_generation_kwargs,
            batch_size=used_batch_size,
            top_logits=top_logits,
        )

    def _generate_pass(
        self,
        pairs: list[tuple[str, str]],
        system_prompt: str | None,
        return_logits: bool,
        return_hidden_states: bool,
        return_attentions: bool,
        generation_kwargs: dict[str, Any],
        batch_size: int | None,
        show_progress: bool,
        top_logits: int,
    ) -> tuple[list[Generation], int]:
        """Run one generation pass over all prompts, batched.

        Wraps the batch dispatch shared by the two passes of :meth:`generate`:
        an explicit ``batch_size`` is honored literally (fixed-size chunks, no
        search), while ``None`` triggers the automatic balanced-batch search.
        Eager attention is enabled for the duration only when attentions are
        being captured, so the fast attention implementation is kept otherwise.

        Args:
            pairs: The ``(group, prompt)`` pairs to generate for.
            system_prompt: An optional system prompt prepended to every prompt.
            return_logits: Whether to capture logits.
            return_hidden_states: Whether to capture hidden states.
            return_attentions: Whether to capture attentions.
            generation_kwargs: The resolved keyword arguments for ``generate``.
            show_progress: Whether to display a progress bar over the prompts.
            top_logits: The number of highest-logit tokens to keep per position
                when capturing logits.

        Returns:
            A ``(generations, batch_size)`` tuple: one :class:`Generation` per
            prompt and the batch size used.
        """
        with self._eager_attention(return_attentions):
            if batch_size is not None:
                generations = self._run_all_batches(
                    pairs,
                    batch_size,
                    system_prompt,
                    return_logits,
                    return_hidden_states,
                    return_attentions,
                    generation_kwargs,
                    show_progress,
                    top_logits,
                )
                return generations, batch_size
            return self._auto_batched_generate(
                pairs,
                system_prompt,
                return_logits,
                return_hidden_states,
                return_attentions,
                generation_kwargs,
                show_progress,
                top_logits,
            )

    @contextmanager
    def _eager_attention(self, enabled: bool) -> Iterator[None]:
        """Temporarily switch to eager attention when capturing attentions.

        The fused attention kernels (SDPA, flash attention) do not return their
        weights, so capturing attentions requires the eager implementation. This
        context manager sets it for the duration of a capturing run and restores
        the original implementation afterwards, so the model's normal (faster)
        implementation is left in place for everything else. It is a no-op when
        ``enabled`` is false.

        Args:
            enabled: Whether to switch to eager attention. When false the
                context manager does nothing, leaving the model's attention
                implementation untouched.

        Yields:
            Nothing; the switch is active for the duration of the ``with`` body.
        """
        if not enabled:
            yield
            return

        previous = self.attention_implementation
        # ``set_attn_implementation`` is the supported way to switch a loaded
        # model's attention backend; guarded because not every model exposes it.
        with suppress(Exception):
            self.model.set_attn_implementation("eager")
        try:
            yield
        finally:
            if previous is not None:
                with suppress(Exception):
                    self.model.set_attn_implementation(previous)

    def _auto_batched_generate(
        self,
        pairs: list[tuple[str, str]],
        system_prompt: str | None,
        return_logits: bool,
        return_hidden_states: bool,
        return_attentions: bool,
        generation_kwargs: dict[str, Any],
        show_progress: bool,
        top_logits: int,
    ) -> tuple[list[Generation], int]:
        """Generate for every prompt, discovering a usable batch size.

        The search is parameterized by ``k``, the *number of batches*, rather
        than the batch size directly. For a given ``k`` every batch is the
        *balanced* size ``ceil(num_prompts / k)``, so no single batch is
        needlessly larger than the rest -- an unbalanced split (e.g. 64 + 36 for
        100 prompts) risks making the oversized first batch compute-bound and
        thus slower overall than a balanced one (50 + 50) with the same batch
        count. Fewer batches means less overhead, so it starts from the smallest
        ``k`` whose balanced size is sensible, attempts a full pass at that
        size, and -- only on an out-of-memory error -- increases ``k`` by one
        (shrinking every batch) and retries the whole pass. Because every batch
        in a pass is the same balanced size, the first batch is representative,
        so a pass that clears its first batch clears them all; the search
        therefore settles quickly.

        Args:
            pairs: The ``(group, prompt)`` pairs to generate for.
            system_prompt: An optional system prompt prepended to every prompt.
            return_logits: Whether to capture logits.
            return_hidden_states: Whether to capture hidden states.
            return_attentions: Whether to capture attentions.
            generation_kwargs: The resolved keyword arguments for ``generate``.
            show_progress: Whether to display a progress bar over the prompts.
            top_logits: The number of highest-logit tokens to keep per position
                when capturing logits.

        Returns:
            A ``(generations, batch_size)`` tuple: one :class:`Generation` per
            prompt and the balanced batch size that succeeded.

        Raises:
            torch.cuda.OutOfMemoryError: If even a single-prompt batch exhausts
                memory.
        """
        num_prompts = len(pairs)
        # Start with the fewest batches whose balanced size doesn't exceed the
        # sensible maximum: the smallest ``k`` with ``ceil(N / k) <= max``.
        num_batches = max(1, math.ceil(num_prompts / _MAX_SENSIBLE_BATCH_SIZE))
        while True:
            # The balanced batch size for splitting ``N`` prompts into ``k``.
            size = math.ceil(num_prompts / num_batches)
            try:
                return (
                    self._run_all_batches(
                        pairs,
                        size,
                        system_prompt,
                        return_logits,
                        return_hidden_states,
                        return_attentions,
                        generation_kwargs,
                        show_progress,
                        top_logits,
                    ),
                    size,
                )
            except Exception as error:
                # A genuine error, or a single prompt that still won't fit, is
                # fatal; only memory pressure with room left to shrink retries.
                if not _is_oom_error(error) or size == 1:
                    raise
                # Free the failed pass's memory and split into one more batch,
                # which lowers the balanced size, before retrying the pass.
                _free_memory()
                num_batches += 1

    def _run_all_batches(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int,
        system_prompt: str | None,
        return_logits: bool,
        return_hidden_states: bool,
        return_attentions: bool,
        generation_kwargs: dict[str, Any],
        show_progress: bool,
        top_logits: int,
    ) -> list[Generation]:
        """Run one full pass over the prompts in fixed-size batches.

        The prompts are processed in consecutive chunks of ``batch_size`` (the
        last chunk may be smaller). Any out-of-memory error is left to
        propagate so the caller's search can back off; a fresh progress bar
        spans the pass, so a retried pass simply starts a new bar.

        Args:
            pairs: The ``(group, prompt)`` pairs to generate for.
            batch_size: The number of prompts per batch.
            system_prompt: An optional system prompt prepended to every prompt.
            return_logits: Whether to capture logits.
            return_hidden_states: Whether to capture hidden states.
            return_attentions: Whether to capture attentions.
            generation_kwargs: The resolved keyword arguments for ``generate``.
            show_progress: Whether to display a progress bar over the prompts.
            top_logits: The number of highest-logit tokens to keep per position
                when capturing logits.

        Returns:
            One :class:`Generation` per prompt, in order.
        """
        generations: list[Generation] = []
        progress = tqdm(
            total=len(pairs),
            disable=not show_progress,
            desc=f"Generating ({self.source})",
            unit="prompt",
        )
        try:
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start : start + batch_size]
                generations.extend(
                    self._run_batch(
                        batch,
                        system_prompt,
                        return_logits,
                        return_hidden_states,
                        return_attentions,
                        generation_kwargs,
                        top_logits,
                    )
                )
                progress.update(len(batch))
        finally:
            progress.close()

        return generations

    def _run_batch(
        self,
        batch: list[tuple[str, str]],
        system_prompt: str | None,
        return_logits: bool,
        return_hidden_states: bool,
        return_attentions: bool,
        generation_kwargs: dict[str, Any],
        top_logits: int,
    ) -> list[Generation]:
        """Run generation for a single batch and slice the results per prompt.

        Each prompt is wrapped as a lone user turn and rendered with the chat
        template; the batch is left-padded (as the tokenizer is configured) and
        generated in one call with ``return_dict_in_generate`` so the requested
        internals come back alongside the sequences. The batched result is then
        split into one :class:`Generation` per prompt.

        Args:
            batch: The ``(group, prompt)`` pairs to generate for.
            system_prompt: An optional system prompt prepended to every prompt.
            return_logits: Whether to capture logits.
            return_hidden_states: Whether to capture hidden states.
            return_attentions: Whether to capture attentions.
            generation_kwargs: The resolved keyword arguments for ``generate``.
            top_logits: The number of highest-logit tokens to keep per position
                when capturing logits.

        Returns:
            One :class:`Generation` per prompt in ``batch``, in order.
        """
        # Imported lazily to break the circular import (see ``generate``).
        from .outputs import Generation, _TopLogitsCapturer

        # Render each prompt as a single user turn through the shared
        # conversation builder, so the system prompt is prepended exactly as in
        # ``stream_chat``. No context truncation is applied: a prompt is a
        # single turn, so truncation could only discard the prompt itself.
        rendered = [
            self.tokenizer.apply_chat_template(
                self._build_conversation(
                    [{"role": "user", "content": prompt}],
                    system_prompt,
                    max_context_tokens=None,
                ),
                add_generation_prompt=True,
                tokenize=False,
            )
            for _group, prompt in batch
        ]

        # Tokenize the whole batch at once. The tokenizer left-pads (see
        # ``_configure_tokenizer``), so every sequence is right-aligned and the
        # generated tokens start at the same column across the batch.
        inputs = cast(
            BatchEncoding,
            self.tokenizer(
                cast(list[str], rendered),
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ),
        ).to(self.model.device)

        kwargs: dict[str, Any] = dict(generation_kwargs)
        kwargs.update(inputs)
        kwargs["return_dict_in_generate"] = True
        kwargs["output_hidden_states"] = return_hidden_states
        kwargs["output_attentions"] = return_attentions

        # Logits are captured through a processor rather than
        # ``output_logits``: it keeps only the top-k per step (moved straight to
        # the CPU), instead of retaining every step's full vocabulary tensor.
        # It is prepended to any caller-supplied ``logits_processor`` so it runs
        # first -- before those and before the sampling warpers
        # (temperature/top-p/...) -- and therefore sees the raw logits, while
        # the caller's own processors still run afterwards.
        logits_capturer = None
        if return_logits:
            logits_capturer = _TopLogitsCapturer(top_logits)
            kwargs["logits_processor"] = [
                logits_capturer,
                *kwargs.get("logits_processor", []),
            ]

        # Inference only: disable autograd so no computation graph is retained,
        # which both speeds generation up and avoids holding activations alive.
        with torch.inference_mode():
            result = cast(Callable[..., Any], self.model.generate)(**kwargs)

        # The number of prompt columns (all sequences share it after padding),
        # used to separate prompt tokens from generated ones when slicing.
        prompt_length = int(inputs["input_ids"].shape[1])

        return Generation._from_batch(
            batch=batch,
            result=result,
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            prompt_length=prompt_length,
            tokenizer=self.tokenizer,
            attention_layer_indices=self.attention_layer_indices,
            logits_capturer=logits_capturer,
        )

    @property
    def chat(self) -> Viewer:
        """A chat viewer for interactively chatting with the model.

        Displaying this in a notebook brings up a chat interface backed by the
        wrapped model, streaming each reply as it is generated.

        Returns:
            A Panel component rendering an interactive chat with the model.
        """
        # Imported lazily to break the circular import: ``chat_ui`` imports
        # ``Model`` from this module for its type annotations.
        from .chat_ui import ModelChatViewer

        return ModelChatViewer(self)

    @property
    def config(self) -> PretrainedConfig:
        """The configuration object of the underlying model."""
        return self.model.config

    @property
    def text_config(self) -> PretrainedConfig:
        """The configuration of the language (text) component of the model.

        For multimodal models the top-level configuration is a composite that
        nests the language model's configuration (which holds the attributes a
        text-centric analysis cares about, such as ``num_attention_heads``)
        under a sub-config, alongside e.g. a ``vision_config``. This property
        resolves to that language sub-config, falling back to the top-level
        configuration for text-only models.

        Returns:
            The configuration object describing the language model.
        """
        # ``get_text_config`` is the canonical way to obtain the text sub-config
        # and correctly handles the various multimodal config layouts.
        with suppress(Exception):
            text_config = self.config.get_text_config()
            if text_config is not None:
                return text_config

        return self.config

    @property
    def language_model(self) -> PreTrainedModel:
        """The language (text) model within the overall model.

        For multimodal models the decoder stack lives under a dedicated language
        sub-model, separate from the vision tower. This property resolves to
        that language model, falling back to the base model for text-only
        models, so that text-centric statistics are computed over the correct
        component.

        Returns:
            The :class:`~transformers.PreTrainedModel` representing the language
            component.
        """
        # The language model is reached via dynamic submodule attribute lookup,
        # which types as a plain ``Module``; cast to its real ``PreTrainedModel``
        # type so callers get an accurate interface.

        # Most multimodal models.
        with suppress(Exception):
            return cast(PreTrainedModel, self.model.model.language_model)

        # Text-only models.
        return cast(PreTrainedModel, self.model.model)

    @property
    def layers(self) -> ModuleList:
        """The list of transformer decoder layers.

        This property transparently handles both multimodal models, where the
        language layers are nested under a language sub-model, and text-only
        models, where they live directly under the base model.

        Returns:
            The ``ModuleList`` containing the model's decoder layers.
        """
        # ``layers`` is reached via dynamic submodule attribute lookup, which
        # types as ``Tensor | Module``; cast to its real ``ModuleList`` type.
        return cast(ModuleList, self.language_model.layers)

    @property
    def num_layers(self) -> int:
        """The number of transformer decoder layers in the model."""
        return len(self.layers)

    @property
    def model_class(self) -> type[PreTrainedModel]:
        """The class of the underlying model (e.g. ``LlamaForCausalLM``)."""
        return type(self.model)

    @property
    def layer_classes(self) -> dict[type[Module], int]:
        """A count of the decoder layer classes used by the model.

        For a homogeneous model this contains a single entry. For hybrid models
        that interleave different block types (e.g. attention and state-space or
        Mamba layers) it contains one entry per distinct layer class, revealing
        the architecture's composition.

        Returns:
            A dictionary mapping each decoder layer class to the number of
            layers of that class, sorted by descending count.
        """
        counter: Counter[type[Module]] = Counter(type(layer) for layer in self.layers)
        return dict(counter.most_common())

    @property
    def layer_class_sequence(self) -> list[type[Module]]:
        """The decoder layer classes in their actual order within the model.

        This preserves the interleaving pattern of hybrid models, so that e.g.
        an alternating attention/Mamba stack can be read off directly.

        Returns:
            A list with one class per layer, in layer order.
        """
        return [type(layer) for layer in self.layers]

    @property
    def attention_layer_indices(self) -> list[int]:
        """The indices of the decoder layers that contain an attention module.

        A layer is considered an attention layer when any of its submodules is
        classified as attention (by the same name heuristic as
        :attr:`attention_classes`). For a homogeneous model this is every layer;
        for a hybrid model that interleaves attention with other block types
        (e.g. gated-delta-net or Mamba layers) it is the subset that actually
        attends.

        This is what maps the *compact* sequence of captured attentions (which
        includes only the attention layers) back to their true layer positions,
        so a hybrid model's attentions are labeled with their real layer
        numbers rather than consecutive ones.

        Returns:
            The zero-based indices of the attention-bearing decoder layers, in
            layer order.
        """
        indices: list[int] = []
        for index, layer in enumerate(self.layers):
            if any(
                hint in type(module).__name__.lower()
                for module in layer.modules()
                for hint in _ATTENTION_NAME_HINTS
            ):
                indices.append(index)
        return indices

    @property
    def model_type(self) -> str | None:
        """The model type string declared by the configuration (e.g. ``llama``)."""
        return getattr(self.config, "model_type", None)

    @property
    def modules(self) -> dict[str, Module]:
        """A mapping from qualified module name to module for every submodule.

        Returns:
            A dictionary whose keys are dot-separated module paths and whose
            values are the corresponding :class:`torch.nn.Module` instances. The
            root module is included under the empty-string key.
        """
        return dict(self.model.named_modules())

    @property
    def num_modules(self) -> int:
        """The total number of submodules in the model, including the root."""
        return sum(1 for _ in self.model.modules())

    @property
    def module_class_counts(self) -> dict[type[Module], int]:
        """A count of how often each module class appears in the model.

        Returns:
            A dictionary mapping module classes to the number of module
            instances of that class, sorted by descending count.
        """
        counter: Counter[type[Module]] = Counter(
            type(module) for module in self.model.modules()
        )
        return dict(counter.most_common())

    @property
    def num_parameters(self) -> int:
        """The total number of parameters in the model."""
        return sum(parameter.numel() for parameter in self.model.parameters())

    @property
    def num_trainable_parameters(self) -> int:
        """The number of parameters that require gradients."""
        return sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )

    @property
    def attention_classes(self) -> dict[type[Module], int]:
        """A count of the attention module classes used by the model.

        Attention modules are identified heuristically by searching the decoder
        layers' submodules for a class name containing an attention keyword. For
        a homogeneous model this typically contains a single entry; hybrid or
        mixed-attention models (e.g. alternating full and sliding-window
        attention) yield one entry per distinct attention class.

        Returns:
            A dictionary mapping each attention module class to the number of
            instances of that class, sorted by descending count.
        """
        counter: Counter[type[Module]] = Counter(
            module_class
            for module_class in self._module_classes_in_layers()
            if any(
                hint in module_class.__name__.lower() for hint in _ATTENTION_NAME_HINTS
            )
        )
        return dict(counter.most_common())

    @property
    def attention_implementation(self) -> str | None:
        """The attention implementation in use (e.g. ``sdpa`` or ``eager``)."""
        return getattr(self.config, "_attn_implementation", None)

    @property
    def norm_classes(self) -> list[type[Module]]:
        """The distinct normalization layer classes used by the model.

        Normalization modules are identified heuristically by searching every
        submodule for a class name containing a normalization keyword.

        Returns:
            A list of unique normalization module classes, sorted by class name.
        """
        norms: dict[type[Module], None] = {}
        for module in self.model.modules():
            module_class = type(module)
            lowered = module_class.__name__.lower()
            if any(hint in lowered for hint in _NORM_NAME_HINTS):
                norms.setdefault(module_class, None)
        return sorted(norms, key=lambda cls: cls.__name__)

    @property
    def dtypes(self) -> dict[torch.dtype, int]:
        """A count of parameters and buffers by their dtype.

        All tensor dtypes are counted, including non-floating-point buffers such
        as integer position-id or rotary-embedding index buffers.

        Returns:
            A dictionary mapping each :class:`torch.dtype` present in the model
            to the number of tensors (parameters and buffers) of that dtype,
            sorted by descending count.
        """
        counter: Counter[torch.dtype] = Counter()
        for parameter in self.model.parameters():
            counter[parameter.dtype] += 1
        for buffer in self.model.buffers():
            counter[buffer.dtype] += 1
        return dict(counter.most_common())

    @property
    def dtype(self) -> torch.dtype:
        """The floating-point dtype most commonly used by the model's parameters.

        Only the model's parameters (weights) are considered, so that integer
        buffers cannot be reported as the model's dtype.
        """
        counter: Counter[torch.dtype] = Counter(
            parameter.dtype
            for parameter in self.model.parameters()
            if parameter.is_floating_point()
        )
        most_common = counter.most_common(1)
        if most_common:
            return most_common[0][0]
        # Fall back to the overall most common dtype if there are somehow no
        # floating-point parameters.
        return next(iter(self.dtypes))

    @property
    def devices(self) -> list[torch.device]:
        """The distinct devices across which the model's parameters are placed."""
        seen: dict[torch.device, None] = {}
        for parameter in self.model.parameters():
            seen.setdefault(parameter.device, None)
        return list(seen)

    @property
    def vocab_size(self) -> int:
        """The size of the tokenizer's vocabulary, including added tokens."""
        return len(self.tokenizer)

    @property
    def hidden_size(self) -> int | None:
        """The dimensionality of the language model's hidden states, if declared."""
        return getattr(self.text_config, "hidden_size", None)

    @property
    def num_attention_heads(self) -> int | None:
        """The number of attention heads per layer, if declared."""
        return getattr(self.text_config, "num_attention_heads", None)

    @property
    def num_key_value_heads(self) -> int | None:
        """The number of key/value heads per layer (for grouped-query attention)."""
        return getattr(self.text_config, "num_key_value_heads", None)

    @property
    def intermediate_size(self) -> int | None:
        """The dimensionality of the feed-forward (MLP) intermediate layer, if declared."""
        return getattr(self.text_config, "intermediate_size", None)

    @property
    def head_dim(self) -> int | None:
        """The dimensionality of each attention head.

        Returns the explicitly declared ``head_dim`` if present, otherwise
        derives it from the hidden size and number of attention heads when both
        are available.

        Returns:
            The per-head dimensionality, or ``None`` if it cannot be determined.
        """
        head_dim = getattr(self.text_config, "head_dim", None)
        if head_dim is not None:
            return head_dim
        if self.hidden_size and self.num_attention_heads:
            return self.hidden_size // self.num_attention_heads
        return None

    @property
    def max_position_embeddings(self) -> int | None:
        """The maximum context length supported by the model, if declared."""
        return getattr(self.text_config, "max_position_embeddings", None)

    @property
    def is_multimodal(self) -> bool:
        """Whether the model declares a vision sub-configuration."""
        return _has_vision_config(self.config)

    @property
    def source_url(self) -> str | None:
        """The Hugging Face Hub URL the model was loaded from, if applicable.

        A source is considered a Hub repository identifier when it has the
        ``namespace/name`` form and does not point at an existing local path.

        Returns:
            The URL of the model's page on the Hugging Face Hub, or ``None`` if
            the model was loaded from a local path.
        """
        # Local paths take precedence over Hub identifiers.
        if os.path.exists(self.source):
            return None

        # Hub identifiers have exactly one slash separating owner and repo.
        parts = self.source.split("/")
        if len(parts) == 2 and all(parts):
            return f"https://huggingface.co/{self.source}"

        return None

    @property
    def tokenizer_class(self) -> type[PreTrainedTokenizerBase]:
        """The class of the tokenizer (e.g. ``LlamaTokenizerFast``)."""
        return type(self.tokenizer)

    @property
    def tokenizer_config(self) -> dict[str, Any]:
        """The tokenizer's construction keyword arguments.

        This is the tokenizer-side analogue of :attr:`config`: the keyword
        arguments the tokenizer was instantiated with (its ``init_kwargs``),
        which capture options such as ``model_max_length``,
        ``clean_up_tokenization_spaces``, or special-token settings. It is the
        configuration that :meth:`reload_tokenizer` re-applies.

        Non-JSON-serializable values (chiefly ``AddedToken`` objects) are
        converted to plain, serializable representations so the result can be
        rendered and edited in a JSON view.

        Returns:
            A dictionary of the tokenizer's construction keyword arguments.
        """
        init_kwargs = getattr(self.tokenizer, "init_kwargs", None) or {}
        # ``convert_added_tokens`` recursively turns ``AddedToken`` instances
        # into JSON-serializable dictionaries (as used when saving a tokenizer),
        # leaving all other values untouched.
        return type(self.tokenizer).convert_added_tokens(
            copy.deepcopy(init_kwargs), save=True
        )

    @property
    def chat_template(self) -> str | None:
        """The tokenizer's chat (prompt) template, if one is defined.

        Returns:
            The Jinja chat template string used to format conversations, or
            ``None`` if the tokenizer does not define one.
        """
        return getattr(self.tokenizer, "chat_template", None)

    def _module_classes_in_layers(self) -> Iterable[type[Module]]:
        """Yield the class of every submodule within the decoder layers.

        Yields:
            The class of each submodule found across all decoder layers.
        """
        for layer in self.layers:
            for module in layer.modules():
                yield type(module)

    def _repr_mimebundle_(
        self,
        include: Iterable[str] | None = None,
        exclude: Iterable[str] | None = None,
    ) -> Any:
        """Render a rich representation of the model for notebook environments.

        Args:
            include: MIME types to include in the bundle.
            exclude: MIME types to exclude from the bundle.

        Returns:
            The MIME bundle produced by the associated :class:`ModelViewer`.
        """
        # Imported lazily to break the circular import: ``models_ui`` imports
        # ``Model`` from this module for its type annotations.
        from .models_ui import ModelViewer

        return ModelViewer(self)._repr_mimebundle_(include, exclude)


# A single entry in the list accepted by :meth:`Models.__init__`. Each model may
# be given as an already-constructed :class:`Model`, a bare
# ``pretrained_model_name_or_path`` (a string or path), or a dictionary carrying
# that path alongside optional per-model ``model_kwargs`` and
# ``tokenizer_kwargs``.
ModelSpec = (
    Model | str | os.PathLike[str] | dict[str, str | os.PathLike[str] | dict[str, Any]]
)


class Models:
    """A wrapper around multiple :class:`Model` objects.

    A ``Models`` object holds a collection of models and exists to perform
    actions on all of them at once. The models it wraps can be specified in a
    mix of forms for convenience (see :meth:`__init__`): already-loaded
    :class:`Model` instances are used as-is, while strings and dictionaries are
    loaded into :class:`Model` instances on construction.

    Attributes:
        models: The wrapped models.
    """

    models: list[Model]

    def __init__(
        self,
        models: list[ModelSpec],
        model_kwargs: dict[str, Any] | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Create a collection of models from a mixed list of specifications.

        Each entry in ``models`` may be:

        * A :class:`Model` instance, which is used as-is. Such an entry is
          already loaded and carries its own keyword arguments, so the shared
          ``model_kwargs``/``tokenizer_kwargs`` below do not apply to it.
        * A ``pretrained_model_name_or_path`` (a string or path), which is
          loaded into a :class:`Model` using the shared keyword arguments.
        * A dictionary with a ``pretrained_model_name_or_path`` key and optional
          ``model_kwargs`` and ``tokenizer_kwargs`` keys. The per-entry keyword
          arguments are merged on top of the shared ones, so an entry can add to
          or override the shared defaults.

        Args:
            models: The models to wrap, in any combination of the forms above.
            model_kwargs: Optional keyword arguments applied to every entry that
                is not already a :class:`Model`. For dictionary entries, these
                are overridden by the entry's own ``model_kwargs``.
            tokenizer_kwargs: Optional keyword arguments applied to every entry
                that is not already a :class:`Model`. For dictionary entries,
                these are overridden by the entry's own ``tokenizer_kwargs``.

        Raises:
            TypeError: If an entry is not a :class:`Model`, string, path, or
                dictionary, or if a dictionary entry's
                ``pretrained_model_name_or_path`` is not a string or path or its
                ``model_kwargs``/``tokenizer_kwargs`` are not dictionaries.
            ValueError: If ``models`` is empty, or if a dictionary entry lacks a
                ``pretrained_model_name_or_path`` key.
        """
        # A ``Models`` collection is meaningless without any models to act on.
        if not models:
            raise ValueError("'models' must contain at least one model.")

        # Shared defaults applied to every non-``Model`` entry. Copied so the
        # caller's dictionaries are not retained or mutated.
        shared_model_kwargs = dict(model_kwargs) if model_kwargs else {}
        shared_tokenizer_kwargs = dict(tokenizer_kwargs) if tokenizer_kwargs else {}

        self.models = []
        for spec in models:
            if isinstance(spec, Model):
                # Already loaded and self-contained; the shared kwargs don't
                # apply.
                self.models.append(spec)
                continue

            if isinstance(spec, (str, os.PathLike)):
                # ``isinstance`` leaves a ``dict & PathLike`` intersection in
                # the union, so cast back to the validated type.
                path: str | os.PathLike[str] = cast(str | os.PathLike[str], spec)
                entry_model_kwargs: dict[str, Any] = {}
                entry_tokenizer_kwargs: dict[str, Any] = {}
            elif isinstance(spec, dict):
                if "pretrained_model_name_or_path" not in spec:
                    raise ValueError(
                        "A dictionary model specification must contain a "
                        "'pretrained_model_name_or_path' key."
                    )
                # Validate the value shapes, which also narrows the union
                # ``str | dict[str, Any]`` dict-value type to the concrete types
                # each key requires.
                raw_path = spec["pretrained_model_name_or_path"]
                if not isinstance(raw_path, (str, os.PathLike)):
                    raise TypeError(
                        "'pretrained_model_name_or_path' must be a string or "
                        f"path, not {type(raw_path).__name__}."
                    )
                # ``isinstance`` leaves a ``dict & PathLike`` intersection in
                # the union, so cast back to the validated type.
                path = cast(str | os.PathLike[str], raw_path)
                raw_model_kwargs = spec.get("model_kwargs") or {}
                raw_tokenizer_kwargs = spec.get("tokenizer_kwargs") or {}
                if not isinstance(raw_model_kwargs, dict) or not isinstance(
                    raw_tokenizer_kwargs, dict
                ):
                    raise TypeError(
                        "'model_kwargs' and 'tokenizer_kwargs' must be dictionaries."
                    )
                # ``isinstance`` narrows to ``dict[Unknown, Unknown]`` rather
                # than the ``dict[str, Any]`` union member, so cast back to the
                # validated type for the merge below.
                entry_model_kwargs = cast(dict[str, Any], raw_model_kwargs)
                entry_tokenizer_kwargs = cast(dict[str, Any], raw_tokenizer_kwargs)
            else:
                raise TypeError(
                    "Each model specification must be a Model, a string, a "
                    f"path, or a dictionary, not {type(spec).__name__}."
                )

            # Merge the per-entry kwargs on top of the shared ones so the entry
            # can override the shared defaults key by key.
            self.models.append(
                Model(
                    path,
                    model_kwargs={**shared_model_kwargs, **entry_model_kwargs},
                    tokenizer_kwargs={
                        **shared_tokenizer_kwargs,
                        **entry_tokenizer_kwargs,
                    },
                )
            )

    def __len__(self) -> int:
        """Return the number of wrapped models."""
        return len(self.models)

    def __repr__(self) -> str:
        """Return a concise representation listing the wrapped models."""
        return f"{type(self).__name__}({self.models!r})"

    @overload
    def __getitem__(self, index: int) -> Model: ...

    @overload
    def __getitem__(self, index: slice) -> Models: ...

    @overload
    def __getitem__(self, index: str) -> Model | Models: ...

    def __getitem__(self, index: int | slice | str) -> Model | Models:
        """Return the model(s) selected by an index, slice, or source.

        Indexing with a single integer returns the corresponding :class:`Model`.
        Indexing with a slice returns a new :class:`Models` holding the selected
        models, which are reused as-is (not reloaded). Indexing with a string
        selects models by their :attr:`Model.source`: a single match returns
        that :class:`Model`, while multiple matches return a new :class:`Models`
        holding all of them (in order). In every case the selected models are
        reused as-is.

        Args:
            index: An integer index, a slice, or a source string.

        Returns:
            The :class:`Model` at an integer index; a new :class:`Models` for a
            slice; and, for a source string, the matching :class:`Model` (one
            match) or a :class:`Models` of all matches (several).

        Raises:
            ValueError: If ``index`` is a slice that selects no models, since a
                :class:`Models` collection must contain at least one model.
            KeyError: If ``index`` is a source string that matches no model.
        """
        if isinstance(index, slice):
            selected = self.models[index]
            # A ``Models`` collection must be non-empty, so reject a slice that
            # selects nothing rather than letting the constructor raise a less
            # specific error.
            if not selected:
                raise ValueError("Slice selects no models.")
            # The already-loaded ``Model`` instances are passed straight through,
            # so the slice reuses them rather than reloading from source. A
            # ``list[Model]`` is not assignable to the invariant
            # ``list[ModelSpec]`` parameter, so cast to the (wider) spec list.
            return Models(cast(list[ModelSpec], selected))

        if isinstance(index, str):
            # Select every model loaded from the given source, preserving order.
            matches = [model for model in self.models if model.source == index]
            if not matches:
                raise KeyError(index)
            # A lone match is returned as a bare ``Model``; several matches are
            # wrapped in a new ``Models`` collection (reusing the instances).
            if len(matches) == 1:
                return matches[0]
            # As with the slice case, cast the ``list[Model]`` to the invariant
            # ``list[ModelSpec]`` parameter type.
            return Models(cast(list[ModelSpec], matches))

        return self.models[index]

    def __iter__(self) -> Iterator[Model]:
        """Iterate over the wrapped models, in order."""
        return iter(self.models)

    def __call__(
        self,
        prompts: str | list[str] | Prompts | dict[str, str | list[str] | Prompts],
        system_prompt: str | None = None,
        return_logits: bool = True,
        return_hidden_states: bool = False,
        return_attentions: bool = False,
        batch_size: int | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        show_progress: bool = True,
        top_logits: int = 100,
    ) -> Outputs:
        """Alias for :meth:`generate`, so a collection can be called directly.

        Calling ``models(prompts, ...)`` is exactly equivalent to
        ``models.generate(prompts, ...)``; see :meth:`generate` for the full
        description of the arguments and the returned :class:`Outputs`.
        """
        return self.generate(
            prompts,
            system_prompt=system_prompt,
            return_logits=return_logits,
            return_hidden_states=return_hidden_states,
            return_attentions=return_attentions,
            batch_size=batch_size,
            generation_kwargs=generation_kwargs,
            show_progress=show_progress,
            top_logits=top_logits,
        )

    def generate(
        self,
        prompts: str | list[str] | Prompts | dict[str, str | list[str] | Prompts],
        system_prompt: str | None = None,
        return_logits: bool = True,
        return_hidden_states: bool = False,
        return_attentions: bool = False,
        batch_size: int | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        show_progress: bool = True,
        top_logits: int = 100,
    ) -> Outputs:
        """Generate for the same prompts with every wrapped model.

        Each model runs :meth:`Model.generate` on the *same* prompts and
        settings, so the resulting :class:`Outputs` collects one
        :class:`Output` per model -- in :attr:`models` order -- all produced
        with identical generation parameters, ready to be compared side by side
        in the viewer. Every argument is forwarded unchanged to each model's
        :meth:`Model.generate`; see it for their full description and the shape
        of each :class:`Output`.

        Args:
            prompts: The prompts to generate for, in any of the forms accepted
                by :meth:`Model.generate`.
            system_prompt: An optional system prompt prepended to every prompt.
            return_logits: Whether to capture per-step logits.
            return_hidden_states: Whether to capture first-token hidden states.
            return_attentions: Whether to capture the prompt's attentions.
            batch_size: An explicit batch size, or ``None`` to discover one
                automatically (independently per model).
            generation_kwargs: Optional keyword arguments forwarded to
                ``generate``.
            show_progress: Whether to display a progress bar over the prompts.
            top_logits: The number of highest-logit tokens to keep per generated
                position when capturing logits.

        Returns:
            An :class:`Outputs` holding one :class:`Output` per wrapped model,
            in :attr:`models` order.
        """
        # Imported lazily to break the circular import: ``outputs`` imports
        # ``Model`` from this module for its stored reference and annotations.
        from .outputs import Outputs

        outputs = [
            model.generate(
                prompts,
                system_prompt=system_prompt,
                return_logits=return_logits,
                return_hidden_states=return_hidden_states,
                return_attentions=return_attentions,
                batch_size=batch_size,
                generation_kwargs=generation_kwargs,
                show_progress=show_progress,
                top_logits=top_logits,
            )
            for model in self.models
        ]
        return Outputs(outputs)

    @property
    def chat(self) -> Viewer:
        """A chat viewer for interactively chatting with all models at once.

        Displaying this in a notebook brings up a chat interface backed by every
        wrapped model. Each user message is answered by all models in turn, and
        the user selects which reply to continue the conversation from.

        Returns:
            A Panel component rendering an interactive multi-model chat.
        """
        # Imported lazily to break the circular import: ``chat_ui`` imports
        # ``Models`` from this module for its type annotations.
        from .chat_ui import ModelsChatViewer

        return ModelsChatViewer(self)

    def _repr_mimebundle_(
        self,
        include: Iterable[str] | None = None,
        exclude: Iterable[str] | None = None,
    ) -> Any:
        """Render a rich representation of the models for notebook environments.

        Args:
            include: MIME types to include in the bundle.
            exclude: MIME types to exclude from the bundle.

        Returns:
            The MIME bundle produced by the associated :class:`ModelsViewer`.
        """
        # Imported lazily to break the circular import: ``models_ui`` imports
        # ``Models`` from this module for its type annotations.
        from .models_ui import ModelsViewer

        return ModelsViewer(self)._repr_mimebundle_(include, exclude)
