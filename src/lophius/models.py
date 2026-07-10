# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import copy
import os
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import suppress
from threading import Thread
from typing import Any, Iterable, cast, overload

import torch
from panel.viewable import Viewer
from torch.nn import Module, ModuleList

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
