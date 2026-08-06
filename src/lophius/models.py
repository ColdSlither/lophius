# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Loading, inspecting, and generating with language models.

This module defines [`Model`][lophius.models.Model], a wrapper around a Hugging
Face causal or multimodal language model and its tokenizer that exposes the
model's architecture, size, and configuration through a single flat set of
properties, and generates completions that capture the model's internal signals.
[`Models`][lophius.models.Models] is the corresponding collection, which applies
the same operations to several models at once so their results can be compared.
"""

from __future__ import annotations

import copy
import math
import os
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from threading import Thread
from typing import TYPE_CHECKING, Any, cast, overload

import torch
from panel.viewable import Viewer
from torch.nn import Module, ModuleList
from tqdm.auto import tqdm
from transformers import (
    BatchEncoding,
    PretrainedConfig,
    PreTrainedTokenizerBase,
    TextIteratorStreamer,
    set_seed,
)

# The names below are imported from the modules that declare them rather than
# from the `transformers` package root. The root re-exports them through a lazy
# module whose `__getattr__` the type checker cannot follow, so it widens each one
# to `<the real type> | Unknown`, which silently defeats checking wherever they
# are used. Importing from the declaring module yields the precise type.
from transformers.modeling_utils import PreTrainedModel
from transformers.models.auto.modeling_auto import (
    MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
    MODEL_FOR_MULTIMODAL_LM_MAPPING_NAMES,
    AutoModelForCausalLM,
    AutoModelForMultimodalLM,
)
from transformers.models.auto.tokenization_auto import AutoTokenizer

from .prompts import Prompts
from .shared import _SEED, _free_memory, _has_role, _is_oom_error

if TYPE_CHECKING:
    # Imported for annotations only. At runtime `generate` imports these lazily
    # from `outputs` (which imports `Model` from this module), so a top-level
    # import here would create a circular import.
    from .outputs import Generation, Output, Outputs

# Class-name endings used to heuristically classify modules by their role.
# These two are used by `Model` itself (to enumerate attention and
# normalization classes); the remaining role hints and the classification table
# they feed live in `models_ui` alongside the UI that consumes them.
_ATTENTION_NAME_HINTS: tuple[str, ...] = ("attention", "attn")
_NORM_NAME_HINTS: tuple[str, ...] = ("norm", "normgated")

# The attribute names under which a decoder's stack of layers can be found, in
# priority order. `layers` is what essentially every architecture added since
# 2023 uses (Llama, Mistral, Qwen, Gemma, Phi, OLMo, ...), while the remaining
# names cover the older and the non-transformer lineages: `h` for the GPT-2
# family (GPT-2, GPT-J, GPT-Neo, GPT-BigCode, CodeGen, Bloom, Falcon, CTRL),
# `blocks` for the state-space and recurrent models (Mamba's `MambaBlock` list is
# actually named `layers`, but MPT, RWKV, xLSTM, and DBRX use `blocks`), and
# `block` for the T5 lineage.
_LAYER_LIST_NAMES: tuple[str, ...] = ("layers", "h", "blocks", "block")


def _layer_list(module: Module) -> ModuleList | None:
    """Return a module's list of layers, whatever it happens to be called.

    Args:
        module: The module to inspect. Only the module's own attributes are
            considered, not those of its submodules.

    Returns:
        The [`ModuleList`][torch.nn.ModuleList] of layers held directly by
            `module`, or `None` if it holds none.
    """
    for name in _LAYER_LIST_NAMES:
        candidate = getattr(module, name, None)
        if isinstance(candidate, ModuleList) and len(candidate) > 0:
            return candidate
    return None


# Submodule-path fragments that mark a component which is *not* the text decoder.
_NON_DECODER_PATH_HINTS: tuple[str, ...] = (
    "vision",
    "visual",
    "image",
    "video",
    "audio",
    "speech",
    "acoustic",
    "tower",
    "encoder",
    "projector",
    "perceiver",
    "resampler",
    "vqmodel",
    "vq_model",
    "quantizer",
    "talker",
    "token2wav",
    "codec",
    "vocoder",
    "mtp",
)

# Submodule-path fragments that mark the text decoder.
_DECODER_PATH_HINTS: tuple[str, ...] = (
    "language_model",
    "text_model",
    "text_decoder",
    "decoder",
    "thinker",
)


def _find_layer_list_owner(root: Module) -> Module | None:
    """Search a module tree for the submodule owning the text decoder's layers.

    Args:
        root: The module to search, inclusive.

    Returns:
        The submodule holding the decoder's layer list, or `None` if none was
            found.
    """
    # Candidates on a path naming a non-text component are rejected outright; of
    # the rest, one whose path names the language side wins, and otherwise the
    # shallowest does, since the decoder sits above its own internals.
    best: Module | None = None
    best_rank: tuple[int, int] | None = None

    for name, module in root.named_modules():
        if _layer_list(module) is None:
            continue

        lowered = name.lower()
        if any(hint in lowered for hint in _NON_DECODER_PATH_HINTS):
            continue

        # Ranked ascending, so a path naming the language side (rank 0) beats an
        # unmarked one (rank 1), and among equals the shallowest path (fewest
        # dot-separated components) wins.
        named = any(hint in lowered for hint in _DECODER_PATH_HINTS)
        rank = (0 if named else 1, lowered.count("."))
        if best_rank is None or rank < best_rank:
            best, best_rank = module, rank

    return best


def _decoder_of(module: Module) -> Module | None:
    """Return the decoder sub-module of a module, if it has a distinct one.

    Args:
        module: The module to descend into.

    Returns:
        The module's decoder, or `None` if it has none distinct from itself.
    """
    # `get_decoder` exists on every `PreTrainedModel` and is overridden by the
    # architectures whose layout its heuristic gets wrong, so it is the most
    # reliable single step. It returns `self` when it finds nothing further to
    # descend into. Reached via `getattr` because `module` is typed as a plain
    # `Module`, and guarded because it is documented to raise for "exotic models
    # that need a bespoke rule".
    get_decoder = cast(
        Callable[[], Module] | None, getattr(module, "get_decoder", None)
    )
    if get_decoder is not None:
        with suppress(Exception):
            decoder = get_decoder()
            if decoder is not None and decoder is not module:
                return decoder

    # `base_model` resolves `base_model_prefix`, which is how the older
    # architectures name their body: `transformer` (GPT-2, GPT-J, Falcon, MPT),
    # `gpt_neox`, `backbone` (Mamba, xLSTM), `rwkv`, and so on. None of those
    # names is in `get_decoder`'s candidate list.
    with suppress(Exception):
        base = cast(Module | None, getattr(module, "base_model", None))
        if base is not None and base is not module:
            return base

    return None


# Sub-configuration keys that declare a vision (image or video) component.
_VISION_CONFIG_KEYS: tuple[str, ...] = (
    "vision_config",
    "high_res_vision_config",
    "vision_encoder_config",
    "video_config",
    "audio_video_config",
)

# Sub-configuration keys that declare an audio component.
_AUDIO_CONFIG_KEYS: tuple[str, ...] = (
    "audio_config",
    "audio_encoder_config",
    "audio_video_config",
)

# Every non-text modality key, deduplicated while preserving order.
_MODALITY_CONFIG_KEYS: tuple[str, ...] = tuple(
    dict.fromkeys((*_VISION_CONFIG_KEYS, *_AUDIO_CONFIG_KEYS))
)


def _config_get(config: PretrainedConfig | dict[str, Any], key: str) -> Any:
    """Read a key from a configuration, whether object or dictionary.

    Args:
        config: A configuration dictionary or object.
        key: The key to read.

    Returns:
        The key's value, or `None` if the configuration does not carry it.
    """
    if isinstance(config, dict):
        return config.get(key)
    return getattr(config, key, None)


def _sub_configs(
    config: PretrainedConfig | dict[str, Any],
) -> list[PretrainedConfig | dict[str, Any]]:
    """Return the nested sub-configurations of a configuration.

    Args:
        config: A configuration dictionary or object.

    Returns:
        The values of `config` that are themselves configurations.
    """
    if isinstance(config, dict):
        values: Iterable[Any] = config.values()
    else:
        # `sub_configs` is the class-level declaration of which keys hold nested
        # configurations, so it identifies them without touching the rest of the
        # (potentially large) config.
        keys = getattr(type(config), "sub_configs", None) or {}
        values = (getattr(config, key, None) for key in keys)

    return [value for value in values if isinstance(value, (dict, PretrainedConfig))]


def _has_modality_config(
    config: PretrainedConfig | dict[str, Any],
    keys: tuple[str, ...],
    _seen: set[int] | None = None,
) -> bool:
    """Determine whether a configuration declares one of the given sub-configs.

    Nested sub-configurations are searched to any depth, so a modality declared
    below the top level counts as well as one declared at it.

    Args:
        config: A configuration dictionary or object.
        keys: The sub-configuration keys to look for.
        _seen: The identities of the configurations already visited, used
            internally to keep the recursion finite.

    Returns:
        `True` if any of `keys` is present at or below the configuration's top
            level.
    """
    # A key whose value is `None` is a declared-but-unused sub-config (composite
    # configs annotate every modality they *can* carry), so it does not count.
    if any(_config_get(config, key) is not None for key in keys):
        return True

    seen = _seen if _seen is not None else set()
    seen.add(id(config))

    return any(
        id(sub_config) not in seen and _has_modality_config(sub_config, keys, seen)
        for sub_config in _sub_configs(config)
    )


# The `AutoModel` classes share only the `from_pretrained` factory interface and
# are not related by inheritance, so this alias names the two the loader can
# choose between. `AutoModelForImageTextToText` is deliberately not among them:
# the multimodal mapping table embeds the image-text-to-text one verbatim, so it
# resolves every vision-language checkpoint to the very same class.
_AutoModelClass = type[AutoModelForMultimodalLM | AutoModelForCausalLM]


def _mapped_model_class(
    model_type: str | None, is_multimodal: bool
) -> _AutoModelClass | None:
    """Look up the `AutoModel` class for a declared `model_type`.

    Args:
        model_type: The `model_type` declared by the configuration, or `None` if
            it declares none.
        is_multimodal: Whether the configuration declares a non-text modality.

    Returns:
        The matching `AutoModel` class, or `None` if `model_type` is absent or
            appears in none of the mapping tables (e.g. a remote-code
            architecture).
    """
    if not model_type:
        return None

    # Neither table subsumes the other: the multimodal one holds no text-only
    # architecture, and the causal-LM one holds none of the audio ones.
    if not is_multimodal and model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        return AutoModelForCausalLM

    if model_type in MODEL_FOR_MULTIMODAL_LM_MAPPING_NAMES:
        return AutoModelForMultimodalLM

    if model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        return AutoModelForCausalLM

    return None


def _model_class(
    pretrained_model_name_or_path: str | os.PathLike[str],
) -> _AutoModelClass:
    """Determine the appropriate `AutoModel` class for a pretrained model.

    Args:
        pretrained_model_name_or_path: A model identifier on the Hugging Face Hub
            or a path to a local directory containing the model configuration.

    Returns:
        The `AutoModel` class to load the model with:
            [`AutoModelForCausalLM`][transformers.AutoModelForCausalLM] for
            text-only architectures, and
            [`AutoModelForMultimodalLM`][transformers.AutoModelForMultimodalLM]
            for those carrying a non-text modality.
    """
    # The mapping tables are authoritative: an architecture is loadable through an
    # `AutoModel` class exactly when it appears in that class's table.
    config_dict, _ = PretrainedConfig.get_config_dict(pretrained_model_name_or_path)

    is_multimodal = _has_modality_config(config_dict, _MODALITY_CONFIG_KEYS)

    mapped = _mapped_model_class(config_dict.get("model_type"), is_multimodal)
    if mapped is not None:
        return mapped

    # An architecture in no table (typically remote code) is classified purely by
    # the modalities its configuration declares.
    if is_multimodal:
        return AutoModelForMultimodalLM
    return AutoModelForCausalLM


# The label used for the implicit, sole prompt group when the caller passes the
# prompts in one of the ungrouped forms (a string, a list, or a `Prompts`)
# rather than the labeled `dict` form. An empty label signals that no real
# prompt groups exist.
_DEFAULT_PROMPT_GROUP = ""


def _normalize_prompts(
    prompts: str | list[str] | Prompts | dict[str, str | list[str] | Prompts],
) -> list[tuple[str, str]]:
    """Flatten a prompts specification into `(group, prompt)` pairs.

    The ungrouped forms (a single string, a list of strings, or a
    [`Prompts`][lophius.prompts.Prompts]) are assigned to a single implicit
    group. The `dict` form maps an explicit label to each group. In every case a
    [`Prompts`][lophius.prompts.Prompts] contributes only its *active* prompts.

    Args:
        prompts: The prompts to generate for, in any accepted form.

    Returns:
        A list of `(group_label, prompt_text)` pairs, in group order and, for
            each group, in prompt order. The group label is the empty string for
            the ungrouped forms.

    Raises:
        TypeError: If `prompts` (or a `dict` value) is not one of the accepted
            forms.
        ValueError: If no prompts are given, or all prompts are empty/inactive.
    """
    # The ungrouped forms fold into a single group with the empty label; the
    # `dict` form keeps its explicit labels. Annotating the entry type keeps the
    # keys a plain `str` when the two shapes are unified.
    labeled_groups: list[tuple[str, str | list[str] | Prompts]]
    if isinstance(prompts, dict):
        # `isinstance` narrows the value type to `object`, so cast back to the
        # validated dict type before reading its items.
        groups = cast(dict[str, str | list[str] | Prompts], prompts)
        labeled_groups = list(groups.items())
    else:
        labeled_groups = [(_DEFAULT_PROMPT_GROUP, prompts)]

    pairs: list[tuple[str, str]] = []
    for label, group in labeled_groups:
        if isinstance(group, str):
            texts: Iterable[str] = [group]
        elif isinstance(group, Prompts):
            # Iterating a `Prompts` yields only its active prompts. Snapshotting
            # them fixes the prompts to generate for at call time, immune to any
            # later change to the active flags.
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
    through the underlying `transformers` objects.

    Attributes:
        model: The loaded Hugging Face model.
        tokenizer: The tokenizer associated with the model.
        source: The identifier or path the model was loaded from.
        model_kwargs: The keyword arguments passed to the model loader,
            reapplied on every [`reload`][lophius.models.Model.reload].
        tokenizer_kwargs: The keyword arguments passed to the tokenizer loader,
            reapplied on every
            [`reload_tokenizer`][lophius.models.Model.reload_tokenizer].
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
        unless `dtype` and/or `device_map` are provided explicitly via
        `model_kwargs`. The tokenizer is configured for decoder-only generation
        by ensuring a pad token exists and enabling left-padding.

        The supplied keyword arguments are remembered and reapplied whenever the
        model or tokenizer is rebuilt (see [`reload`][lophius.models.Model.reload]
        and [`reload_tokenizer`][lophius.models.Model.reload_tokenizer]), so any
        custom loading behavior is preserved across reloads.

        Args:
            pretrained_model_name_or_path: A model identifier on the Hugging Face
                Hub or a path to a local directory containing the model.
            model_kwargs: Optional keyword arguments forwarded to the model's
                `from_pretrained`. Any keys given here override the defaults;
                in particular, the automatic `dtype`/`device_map` selection
                is only applied for keys not present here.
            tokenizer_kwargs: Optional keyword arguments forwarded to the
                tokenizer's `from_pretrained`.

        Raises:
            ValueError: If no tokenizer could be loaded for the model, or no
                token usable for padding could be found.
        """
        self.source = os.fspath(pretrained_model_name_or_path)

        # Preserved so they can be reapplied on every reload, and copied to
        # decouple from the caller's dictionaries.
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

        Returns:
            The keyword arguments to pass to the model's `from_pretrained`: the
                automatic `dtype`/`device_map` defaults, overridden by the
                caller-supplied `model_kwargs`.
        """
        # Automatic dtype selection and device placement, applied only for keys
        # the caller did not override.
        kwargs: dict[str, Any] = {"dtype": "auto", "device_map": "auto"}
        kwargs.update(self.model_kwargs)
        return kwargs

    def _configure_tokenizer(self) -> None:
        """Configure the tokenizer for decoder-only generation.

        Ensures a pad token exists and enables left-padding.

        Raises:
            ValueError: If no token could be found to pad with.
        """
        if self.tokenizer.pad_token is None:
            # Assigning an *id* to `pad_token_id` is equivalent to assigning the
            # corresponding text to `pad_token`: the tokenizer's `__setattr__`
            # decodes the id for the `_id`-suffixed form.
            self.tokenizer.pad_token_id = self._padding_token_id()

        # Right-padding causes problems with batched inference because pad tokens
        # follow the prompt for shorter prompts, which doesn't match the text
        # structure the model was trained on.
        self.tokenizer.padding_side = "left"

    def _padding_token_id(self) -> int:
        """Return a token id to pad with, when the tokenizer defines no pad token.

        Returns:
            The id of the token to use for padding.

        Raises:
            ValueError: If neither the tokenizer nor the configurations declare a
                token usable for padding.
        """
        # Padding is masked out of attention and trimmed from the output, so the
        # id only has to be a real, reserved one; it never reaches the model's
        # result. EOS is the conventional choice, and the alternatives below are
        # equally inert. `unk` is deliberately last: some tokenizers map it to a
        # meaningful token rather than a reserved one.
        #
        # Each candidate is sought on the tokenizer *and* in the configurations,
        # because special-token ids are frequently declared only in the latter --
        # they describe how the model was trained rather than what is in the
        # vocabulary. Inkling, for instance, leaves its tokenizer's pad, EOS, and
        # BOS unset while `config.json` declares `eos_token_id`.
        for name in ("eos_token_id", "bos_token_id", "unk_token_id"):
            declared = self._declared_token_ids(name)
            if declared:
                # The highest-precedence source's ids, and where it declares
                # several, any one of them pads equally well.
                return next(iter(declared[0]))

        raise ValueError(
            f"Neither the tokenizer nor the configuration of '{self.source}' "
            "declares a token usable for padding (no EOS, BOS, or unknown "
            "token), so batched generation is not possible. Set "
            "'tokenizer.pad_token' explicitly, or pass 'batch_size=1' to "
            "generate without padding."
        )

    def _declared_token_ids(self, name: str) -> list[set[int]]:
        """Collect a special token's ids from every source that declares them.

        Special token ids are frequently declared only in a model's
        configuration rather than on its tokenizer, since they describe how the
        model was trained rather than what is in the vocabulary. This gathers
        them from every source, so a caller sees them wherever they are declared.

        Args:
            name: The id attribute to look for, e.g. `"eos_token_id"`.

        Returns:
            One set of ids per source that declares any, in source precedence
                order. Empty if no source declares the token.
        """
        # In precedence order: the tokenizer, then the generation config
        # `generate` builds its stopping criteria from, then the text and
        # top-level model configs that config is in turn seeded from.
        generation_config = getattr(self.model, "generation_config", None)
        sources = (self.tokenizer, generation_config, self.text_config, self.config)

        declared: list[set[int]] = []
        for source in sources:
            value = getattr(source, name, None)
            if value is None:
                continue
            # A single id or several, depending on the model.
            if isinstance(value, (list, tuple, set)):
                ids = {int(token_id) for token_id in value}
            else:
                ids = {int(value)}
            if ids:
                declared.append(ids)
        return declared

    @property
    def eos_token_ids(self) -> set[int]:
        """The token ids at which the model stops generating.

        A model may declare its stop tokens on the tokenizer, in its generation
        config, or in its model config, and may declare several rather than one.
        This collects them from every such source, so it reflects what `generate`
        actually stops on.

        Returns:
            The end-of-sequence ids, or an empty set if the model declares none
                (in which case generation only stops on length).
        """
        # The union rather than the first source's set: the sources can disagree,
        # and trimming a completion at a token the model may have stopped on is
        # right even if only one source names it.
        return set().union(*self._declared_token_ids("eos_token_id"), set())

    def reload(self) -> None:
        """Rebuild the model from its source using the current configuration.

        Many configuration options are consumed only once, when the model is
        constructed, to determine the shapes of its weight tensors and other
        structural properties. Editing the live
        [`config`][lophius.models.Model.config] object therefore has no effect on
        an already-instantiated model. This method re-instantiates the model from
        `source`, applying the (possibly edited) configuration, so that such
        construction-time options take effect.

        Weights whose shapes no longer match the edited configuration are freshly
        initialized rather than causing a load error, so that dimensional changes
        are applied instead of rejected.

        The tokenizer is left untouched, as it is unaffected by the model
        configuration.
        """
        # Reapplying the original loading kwargs preserves any custom behavior.
        kwargs = self._model_load_kwargs()
        # Captured before it is superseded: `self.config` reads through to
        # `self.model.config`, which is about to be replaced. This
        # reload-specific config always wins over any the caller may have
        # supplied in `model_kwargs`.
        kwargs["config"] = self.config
        # Reinitializing (rather than rejecting) weights whose shapes no longer
        # match after structural edits is what lets dimensional changes such as a
        # different `hidden_size` actually take effect.
        kwargs["ignore_mismatched_sizes"] = True

        self.model = _model_class(self.source).from_pretrained(self.source, **kwargs)

    def reload_tokenizer(self) -> None:
        """Rebuild the tokenizer from its source using the current config.

        Like model options, most tokenizer options are consumed only when the
        tokenizer is constructed, so editing the live
        [`tokenizer_config`][lophius.models.Model.tokenizer_config] has no effect
        on an already-instantiated tokenizer. This method re-instantiates the
        tokenizer from `source`, applying the (possibly edited) construction
        keyword arguments, so that such options take effect.
        The rebuilt tokenizer is configured for decoder-only generation exactly as
        on initial load.

        Raises:
            ValueError: If no tokenizer could be loaded, or no token usable for
                padding could be found.
        """
        # Captured before the tokenizer is superseded, and passed as overrides so
        # the edits take effect; kwargs left unspecified keep their on-disk
        # values. The caller-supplied `tokenizer_kwargs` are layered on last so
        # they survive reloads and take precedence over the edited config.
        overrides = dict(self.tokenizer_config)
        overrides.update(self.tokenizer_kwargs)

        tokenizer = AutoTokenizer.from_pretrained(self.source, **overrides)
        if tokenizer is None:
            raise ValueError(f"Could not load a tokenizer for '{self.source}'.")
        self.tokenizer = tokenizer
        self._configure_tokenizer()

    def _stream_chat(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        max_context_tokens: int | None = None,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        """Stream a chat response to a conversation, token by token.

        The conversation is formatted with the tokenizer's chat template and
        completed by the model, which continues as the assistant. The reply is
        yielded as it is produced, so callers can display it as it streams.

        Args:
            messages: The conversation so far, as a list of
                `{"role": ..., "content": ...}` dictionaries in the format
                accepted by the tokenizer's `apply_chat_template`.
            system_prompt: An optional system prompt to prepend to the
                conversation as a leading `system` message. Ignored when empty
                or `None`.
            max_context_tokens: An optional cap on the number of prompt tokens.
                When the rendered prompt is longer, the oldest conversation
                messages are dropped (keeping any system prompt) until it fits.
                Ignored when `None`.
            generation_kwargs: Optional keyword arguments forwarded to
                `generate` (e.g. `max_new_tokens` or `temperature`). A default
                `max_new_tokens` is applied only when not overridden here.

        Yields:
            Successive chunks of newly generated text. Concatenating every
                yielded chunk reconstructs the full reply.

        Raises:
            ValueError: If the tokenizer does not define a chat template, so the
                conversation cannot be formatted.
        """
        conversation = self._build_conversation(
            messages, system_prompt, max_context_tokens
        )

        # A generation prompt is appended so the model continues as the
        # assistant. `return_dict=True` with `return_tensors="pt"` yields a
        # `BatchEncoding`, but the overloads don't narrow the declared union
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
        # The forward pass would fail on a device mismatch.
        inputs = inputs.to(self.model.device)

        # `skip_prompt` leaves only the newly generated reply in the stream;
        # `skip_special_tokens` keeps control tokens (e.g. the EOS marker) out of
        # the displayed text.
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        # A sensible default cap on the reply length, applied only when the caller
        # has not specified one.
        kwargs: dict[str, Any] = {"max_new_tokens": 512}
        kwargs.update(generation_kwargs or {})
        kwargs.update(inputs)
        kwargs["streamer"] = streamer

        # `generate` blocks until generation finishes, so it runs on a background
        # thread while the streamer's queue is consumed here. The thread is a
        # daemon so it can't keep the process alive if generation outlives the
        # caller (e.g. the reply is never fully consumed). `generate` is reached
        # via dynamic submodule attribute lookup, which types as
        # `Tensor | Module`, so it is cast to a callable to be accepted here.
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

        The first `keep_leading` messages are never dropped, which is used to
        preserve a leading system prompt.

        Args:
            conversation: The messages to fit, oldest first.
            max_context_tokens: The maximum allowed number of prompt tokens.
            keep_leading: The number of leading messages to always keep.

        Returns:
            The (possibly shortened) conversation. At least the `keep_leading`
                messages are always returned, even if they alone exceed the
                budget.
        """
        conversation = list(conversation)
        while len(conversation) > keep_leading and (
            self._prompt_length(conversation) > max_context_tokens
        ):
            # The oldest message that isn't protected by `keep_leading`.
            del conversation[keep_leading]
        return conversation

    def _build_conversation(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None,
        max_context_tokens: int | None,
    ) -> list[dict[str, str]]:
        """Assemble the conversation fed to the chat template.

        A leading `system` message is prepended when a system prompt is given, and
        the oldest turns are dropped (never the system prompt) until the rendered
        prompt fits `max_context_tokens`.

        Args:
            messages: The conversation so far, oldest first.
            system_prompt: An optional leading system prompt. Ignored when empty
                or `None`.
            max_context_tokens: An optional cap on the number of prompt tokens.
                Ignored when `None`.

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

        # A separate list, so the caller's `messages` is not mutated.
        conversation = list(messages)
        if system_prompt:
            conversation = [{"role": "system", "content": system_prompt}, *conversation]

        # The system prompt is always kept, so the model's instructions survive
        # truncation.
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
            The number of tokens in the prompt the model is fed for this
                conversation.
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
        """Alias for `generate`, so a model can be called directly.

        Calling `model(prompts, ...)` is exactly equivalent to
        `model.generate(prompts, ...)`; see
        [`generate`][lophius.models.Model.generate] for the full description of
        the arguments and the returned [`Output`][lophius.outputs.Output].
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

        Every prompt is wrapped as a single user turn, formatted with the chat
        template (optionally behind a shared `system_prompt`), and completed by
        the model. The result is a rich [`Output`][lophius.outputs.Output] that
        pairs each prompt with its completion and, when requested, the internal
        signals produced along the way (logits, hidden states, and attentions).

        Prompts may be given as a single string, a list of strings, a
        [`Prompts`][lophius.prompts.Prompts] (only its active prompts are used),
        or a `dict` mapping group labels to any of those. The group labels are
        retained in the [`Output`][lophius.outputs.Output], which makes it
        possible to tell prompt groups apart when analyzing the results.

        Generation is deterministic: a fixed seed is applied regardless of the
        chosen sampling parameters, so a run can be reproduced exactly (for a
        given batch size).

        Args:
            prompts: The prompts to generate for, in any of the forms above.
            system_prompt: An optional system prompt prepended to every prompt.
            return_logits: Whether to capture per-step logits (truncated to the
                top `top_logits` tokens), over the whole completion. On by
                default: the truncation makes this cheap.
            return_hidden_states: Whether to capture the first-token hidden
                states.
            return_attentions: Whether to capture the prompt's attention
                weights. This forces the eager attention implementation, which is
                slower and more memory-hungry, since the fused kernels do not
                expose their weights.
            batch_size: An explicit batch size. When `None` (the default) a
                usable batch size is discovered automatically, backing off
                whenever a batch runs out of memory.
            generation_kwargs: Optional keyword arguments forwarded to
                `generate` (e.g. `max_new_tokens` or `temperature`). A default
                `max_new_tokens` is applied only when not overridden.
            show_progress: Whether to display a progress bar over the prompts.
            top_logits: The number of highest-logit tokens to keep per generated
                position when capturing logits. Truncating the full vocabulary to
                this many keeps the captured logits small enough that capturing
                them by default is practical.

        Returns:
            An [`Output`][lophius.outputs.Output] holding this model, the
                resolved generation settings, and one
                [`Generation`][lophius.outputs.Generation] per prompt.

        Raises:
            ValueError: If no prompts are given, if `batch_size` is not positive,
                if `top_logits` is not positive, if the tokenizer does not
                left-pad, or if the tokenizer has no chat template.
        """
        # Imported lazily to break the circular import: `outputs` imports `Model`
        # from this module for its stored reference and annotations.
        from .outputs import Output

        if batch_size is not None and batch_size < 1:
            raise ValueError("'batch_size' must be a positive integer.")

        if top_logits < 1:
            raise ValueError("'top_logits' must be a positive integer.")

        # The result-slicing in `Generation._from_batch` assumes left-padding
        # throughout: it relies on every prompt in a batch being right-aligned so
        # that generation begins at the same column and the last prompt position
        # is the same column for every sequence. `_configure_tokenizer` sets this,
        # but the user may have changed it since, so this fails loudly rather than
        # silently slicing the wrong positions.
        if self.tokenizer.padding_side != "left":
            raise ValueError(
                "generate() requires a left-padding tokenizer (padding_side == "
                f"'left'), but it is '{self.tokenizer.padding_side}'. Batched "
                "generation and its output slicing depend on left-padding."
            )

        pairs = _normalize_prompts(prompts)

        # A sensible default cap on the completion length, applied only when the
        # caller has not specified one. The kwargs are resolved once here and
        # stored on the `Output`, so it records exactly how it was produced.
        resolved_generation_kwargs: dict[str, Any] = {"max_new_tokens": 512}
        resolved_generation_kwargs.update(generation_kwargs or {})

        # Determinism matters when a later capturing re-run splices logits into an
        # existing `Output`: logits are indexed by generated token, so the re-run
        # must reproduce the exact same completions for them to line up. (Hidden
        # states and prompt attentions depend only on the prompt, so they would
        # splice correctly regardless; seeding also makes the completions
        # themselves reproducible.) It holds only for a fixed batch size, since
        # batching can subtly change sampling. `set_seed` covers every relevant
        # backend (Python, NumPy, and Torch CPU/CUDA), not just Torch.
        set_seed(_SEED)

        # The primary pass produces the completions and, if requested, the
        # per-token logits at the full requested length. Hidden states and
        # attentions are deliberately *not* captured here: the model returns them
        # for every generated position, so retaining a long completion's worth
        # would exhaust memory. They come entirely from the prefill step instead,
        # captured in a second pass capped at a single new token (see below).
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

        # Capping the prefill pass at a single new token keeps the heavy
        # hidden-state/attention tensors small regardless of completion length.
        # The spliced signals align by prompt, since they depend only on the
        # prompt. This pass's discovered batch size is discarded; only the primary
        # pass's is stored, since that is what a logits re-run must reuse.
        if return_hidden_states or return_attentions:
            # The original kwargs are deliberately dropped. These signals come
            # purely from the forward pass over the prompt, which no generation
            # kwarg alters: every kwarg governs token selection, stopping, or
            # caching, never the prompt's activations, and the single generated
            # token is discarded anyway. (The one forward-pass-affecting choice,
            # the attention implementation, is handled by `_eager_attention`.)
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

        An explicit `batch_size` is honored literally, while `None` discovers a
        usable one automatically.

        Args:
            pairs: The `(group, prompt)` pairs to generate for.
            system_prompt: An optional system prompt prepended to every prompt.
            return_logits: Whether to capture logits.
            return_hidden_states: Whether to capture hidden states.
            return_attentions: Whether to capture attentions.
            generation_kwargs: The resolved keyword arguments for `generate`.
            batch_size: An explicit batch size, or `None` to discover one.
            show_progress: Whether to display a progress bar over the prompts.
            top_logits: The number of highest-logit tokens to keep per position
                when capturing logits.

        Returns:
            A `(generations, batch_size)` tuple: one
                [`Generation`][lophius.outputs.Generation] per prompt and the
                batch size used.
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
        weights, so capturing attentions requires the eager implementation. The
        original implementation is restored afterwards, so the model's normal
        (faster) implementation is left in place for everything else.

        Args:
            enabled: Whether to switch to eager attention. When false the
                context manager does nothing, leaving the model's attention
                implementation untouched.

        Yields:
            Nothing; the switch is active for the duration of the `with` body.
        """
        if not enabled:
            yield
            return

        previous = self.attention_implementation
        # `set_attn_implementation` is the supported way to switch a loaded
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

        The prompts are split into equal batches, as few as keep the batch size
        sensible. Only when a batch runs out of memory are the batches made
        smaller and the whole pass retried, down to a batch of one.

        Args:
            pairs: The `(group, prompt)` pairs to generate for.
            system_prompt: An optional system prompt prepended to every prompt.
            return_logits: Whether to capture logits.
            return_hidden_states: Whether to capture hidden states.
            return_attentions: Whether to capture attentions.
            generation_kwargs: The resolved keyword arguments for `generate`.
            show_progress: Whether to display a progress bar over the prompts.
            top_logits: The number of highest-logit tokens to keep per position
                when capturing logits.

        Returns:
            A `(generations, batch_size)` tuple: one
                [`Generation`][lophius.outputs.Generation] per prompt and the
                batch size that succeeded.

        Raises:
            torch.cuda.OutOfMemoryError: If even a single-prompt batch exhausts
                memory.
        """
        num_prompts = len(pairs)
        # The fewest batches whose balanced size doesn't exceed the sensible
        # maximum, since fewer batches means less overhead.
        num_batches = max(1, math.ceil(num_prompts / _MAX_SENSIBLE_BATCH_SIZE))
        while True:
            # Splitting into equal batches (rather than a large first batch and a
            # small remainder) avoids an oversized batch becoming compute-bound
            # and slowing the whole run.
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
                # One more batch lowers the balanced size. Because every batch in
                # a pass is the same size, the first is representative, so a pass
                # that clears its first batch clears them all and the search
                # settles quickly.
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

        Any out-of-memory error is left to propagate so the caller can back off.

        Args:
            pairs: The `(group, prompt)` pairs to generate for.
            batch_size: The number of prompts per batch.
            system_prompt: An optional system prompt prepended to every prompt.
            return_logits: Whether to capture logits.
            return_hidden_states: Whether to capture hidden states.
            return_attentions: Whether to capture attentions.
            generation_kwargs: The resolved keyword arguments for `generate`.
            show_progress: Whether to display a progress bar over the prompts.
            top_logits: The number of highest-logit tokens to keep per position
                when capturing logits.

        Returns:
            One [`Generation`][lophius.outputs.Generation] per prompt, in order.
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
        """Run generation for a single batch and split the results per prompt.

        Args:
            batch: The `(group, prompt)` pairs to generate for.
            system_prompt: An optional system prompt prepended to every prompt.
            return_logits: Whether to capture logits.
            return_hidden_states: Whether to capture hidden states.
            return_attentions: Whether to capture attentions.
            generation_kwargs: The resolved keyword arguments for `generate`.
            top_logits: The number of highest-logit tokens to keep per position
                when capturing logits.

        Returns:
            One [`Generation`][lophius.outputs.Generation] per prompt in `batch`,
                in order.
        """
        # Imported lazily to break the circular import (see `generate`).
        from .outputs import Generation, _TopLogitsCapturer

        # Going through the shared conversation builder prepends the system prompt
        # exactly as in `_stream_chat`. No context truncation is applied: a prompt
        # is a single turn, so truncation could only discard the prompt itself.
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

        # The tokenizer left-pads (see `_configure_tokenizer`), so every sequence
        # is right-aligned and the generated tokens start at the same column
        # across the batch.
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

        # A processor is used rather than `output_logits`, which would retain
        # every step's full vocabulary tensor instead of just the top-k. It is
        # prepended to any caller-supplied `logits_processor` so it runs first,
        # ahead of those and of the sampling warpers (temperature/top-p/...), and
        # therefore sees the raw logits; the caller's own processors still run
        # afterwards.
        logits_capturer = None
        if return_logits:
            logits_capturer = _TopLogitsCapturer(top_logits)
            kwargs["logits_processor"] = [
                logits_capturer,
                *kwargs.get("logits_processor", []),
            ]

        # Retaining no computation graph both speeds generation up and avoids
        # holding activations alive.
        with torch.inference_mode():
            result = cast(Callable[..., Any], self.model.generate)(**kwargs)

        # All sequences share this after padding, so it is where prompt tokens end
        # and generated ones begin.
        prompt_length = int(inputs["input_ids"].shape[1])

        return Generation._from_batch(
            batch=batch,
            result=result,
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            prompt_length=prompt_length,
            tokenizer=self.tokenizer,
            eos_token_ids=self.eos_token_ids,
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
        # Imported lazily to break the circular import: `chat_ui` imports `Model`
        # from this module for its type annotations.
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
        text-centric analysis cares about, such as `num_attention_heads`) under a
        sub-config, alongside e.g. a `vision_config`. This property resolves to
        that language sub-config, falling back to the top-level configuration for
        text-only models.

        Returns:
            The configuration object describing the language model.
        """
        # `get_text_config` is the canonical way to obtain the text sub-config and
        # correctly handles the various multimodal config layouts. It looks for a
        # sub-config under a fixed set of names and returns the config *itself*
        # when it finds none, which is how it reports having resolved nothing.
        with suppress(Exception):
            text_config = self.config.get_text_config()
            if text_config is not None and text_config is not self.config:
                return text_config

        # A config that nests its text config deeper than `get_text_config` looks
        # (e.g. the omni-style configs, which nest it under `thinker_config`) lands
        # here. The resolved decoder's own config is by construction the one that
        # module was built from, so it is the text config whatever the layout.
        with suppress(Exception):
            config = self.language_model.config
            if config is not None:
                return config

        # Reached only for a text-only model, whose top-level config already is
        # its text config.
        return self.config

    @property
    def language_model(self) -> PreTrainedModel:
        """The language (text) model within the overall model.

        For multimodal models the decoder stack lives under a dedicated language
        sub-model, separate from the vision tower or audio encoder. This property
        resolves to that language model, falling back to the base model for
        text-only models, so that text-centric statistics are computed over the
        correct component.

        Returns:
            The [`PreTrainedModel`][transformers.PreTrainedModel] representing the
                language component.
        """
        # Descending to a fixed point, rather than a fixed number of times, means
        # an architecture that wraps its decoder more deeply than today's cannot be
        # left half-resolved. Already-visited modules are tracked so that a pair of
        # modules reporting each other cannot loop forever; the module tree is
        # finite, so this always terminates.
        module: Module = self.model
        seen: set[int] = {id(module)}
        while (decoder := _decoder_of(module)) is not None:
            if id(decoder) in seen:
                break
            seen.add(id(decoder))
            module = decoder

        # `get_decoder` can stop short of the layer list, either because a
        # wrapper's own lookup does not recurse or because a composite model (e.g.
        # Qwen2.5-Omni's top-level `ForConditionalGeneration`) reports itself. A
        # modality-aware search of the subtree finishes the descent without
        # mistaking an encoder tower's layers for the decoder's.
        if _layer_list(module) is None:
            module = _find_layer_list_owner(module) or module

        return cast(PreTrainedModel, module)

    @property
    def layers(self) -> ModuleList:
        """The list of transformer decoder layers.

        This property transparently handles both multimodal models, where the
        language layers are nested under a language sub-model, and text-only
        models, where they live directly under the base model.

        Returns:
            The [`ModuleList`][torch.nn.ModuleList] containing the model's decoder
                layers.

        Raises:
            AttributeError: If no layer list could be located in the model.
        """
        layers = _layer_list(self.language_model)
        if layers is not None:
            return layers

        # A last resort for a layout in which the layer list sits beside, rather
        # than inside, the resolved language model. Searching from the root cannot
        # be the primary path: even with the modality filter, a model whose
        # decoder is unrecognizable is better served by the resolved one.
        owner = _find_layer_list_owner(self.model)
        if owner is not None:
            layers = _layer_list(owner)
            if layers is not None:
                return layers

        raise AttributeError(
            f"Could not locate the decoder layers of '{self.source}'. Looked for "
            f"a ModuleList under {_LAYER_LIST_NAMES} in the language model and "
            "across the whole model."
        )

    @property
    def num_layers(self) -> int:
        """The number of transformer decoder layers in the model."""
        return len(self.layers)

    @property
    def model_class(self) -> type[PreTrainedModel]:
        """The class of the underlying model (e.g. `LlamaForCausalLM`)."""
        return type(self.model)

    @property
    def layer_classes(self) -> dict[type[Module], int]:
        """A count of the decoder layer classes used by the model.

        For a homogeneous model this contains a single entry. For hybrid models
        that interleave different block types (e.g. attention and state-space or
        Mamba layers) it contains one entry per distinct layer class, revealing
        the architecture's composition.

        Returns:
            A dictionary mapping each decoder layer class to the number of layers
                of that class, sorted by descending count.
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
        classified as attention (by the same heuristic as
        [`attention_classes`][lophius.models.Model.attention_classes]). For a
        homogeneous model this is every layer; for a hybrid model that interleaves
        attention with other block types (e.g. gated-delta-net or Mamba layers) it
        is the subset that actually attends.

        Captured attentions cover only the attention layers, so this is what maps
        them back to their true layer positions.

        Returns:
            The zero-based indices of the attention-bearing decoder layers, in
                layer order.
        """
        indices: list[int] = []
        for index, layer in enumerate(self.layers):
            if any(
                _has_role(type(module), _ATTENTION_NAME_HINTS)
                for module in layer.modules()
            ):
                indices.append(index)
        return indices

    @property
    def model_type(self) -> str | None:
        """The model type string declared by the configuration (e.g. `llama`)."""
        return getattr(self.config, "model_type", None)

    @property
    def modules(self) -> dict[str, Module]:
        """A mapping from qualified module name to module for every submodule.

        Returns:
            A dictionary whose keys are dot-separated module paths and whose
                values are the corresponding [`Module`][torch.nn.Module]
                instances. The root module is included under the empty-string key.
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
            A dictionary mapping module classes to the number of module instances
                of that class, sorted by descending count.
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

        Attention modules are identified heuristically, by the decoder layers'
        submodules whose class name ends in an attention keyword. For a
        homogeneous model this typically contains a single entry; hybrid or
        mixed-attention models (e.g. alternating full and sliding-window
        attention) yield one entry per distinct attention class.

        Returns:
            A dictionary mapping each attention module class to the number of
                instances of that class, sorted by descending count.
        """
        counter: Counter[type[Module]] = Counter(
            module_class
            for module_class in self._module_classes_in_layers()
            if _has_role(module_class, _ATTENTION_NAME_HINTS)
        )
        return dict(counter.most_common())

    @property
    def attention_implementation(self) -> str | None:
        """The attention implementation in use (e.g. `sdpa` or `eager`)."""
        return getattr(self.config, "_attn_implementation", None)

    @property
    def norm_classes(self) -> list[type[Module]]:
        """The distinct normalization layer classes used by the model.

        Normalization modules are identified heuristically, by the submodules
        whose class name ends in a normalization keyword.

        Returns:
            A list of unique normalization module classes, sorted by class name.
        """
        norms: dict[type[Module], None] = {}
        for module in self.model.modules():
            module_class = type(module)
            if _has_role(module_class, _NORM_NAME_HINTS):
                norms.setdefault(module_class, None)
        return sorted(norms, key=lambda cls: cls.__name__)

    @property
    def dtypes(self) -> dict[torch.dtype, int]:
        """A count of parameters and buffers by their dtype.

        All tensor dtypes are counted, including non-floating-point buffers such
        as integer position-id or rotary-embedding index buffers.

        Returns:
            A dictionary mapping each [`dtype`][torch.dtype] present in the model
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
    def intermediate_size(self) -> int | list[int] | None:
        """The dimensionality of the feed-forward (MLP) intermediate layer.

        A model that sizes each layer independently (e.g. Gemma 3n) declares one
        size per layer rather than a single one.
        """
        return getattr(self.text_config, "intermediate_size", None)

    @property
    def head_dim(self) -> int | None:
        """The dimensionality of each attention head.

        Returns the explicitly declared `head_dim` if present, otherwise derives
        it from the hidden size and number of attention heads when both are
        available.

        Returns:
            The per-head dimensionality, or `None` if it cannot be determined.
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
        """Whether the model handles any modality beyond text.

        This covers audio as well as vision (image and video) components, so an
        audio-language model counts as multimodal just as a vision one does. It is
        equivalent to [`modalities`][lophius.models.Model.modalities] holding more
        than just `"text"`.
        """
        return _has_modality_config(self.config, _MODALITY_CONFIG_KEYS)

    @property
    def modalities(self) -> list[str]:
        """The modalities the model handles, in a stable order.

        Every model Lophius loads is a language model, so `"text"` is always
        present and comes first; any non-text modality the model declares follows
        it. A text-only model therefore yields `["text"]`, and
        [`is_multimodal`][lophius.models.Model.is_multimodal] is exactly the
        question of whether there is more than that.

        Returns:
            A list beginning with `"text"`, followed by `"vision"` and/or
                `"audio"` where declared.
        """
        modalities = ["text"]
        if _has_modality_config(self.config, _VISION_CONFIG_KEYS):
            modalities.append("vision")
        if _has_modality_config(self.config, _AUDIO_CONFIG_KEYS):
            modalities.append("audio")
        return modalities

    @property
    def source_url(self) -> str | None:
        """The Hugging Face Hub URL the model was loaded from, if applicable.

        A source is considered a Hub repository identifier when it has the
        `namespace/name` form and does not point at an existing local path.

        Returns:
            The URL of the model's page on the Hugging Face Hub, or `None` if the
                model was loaded from a local path.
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
        """The class of the tokenizer (e.g. `LlamaTokenizerFast`)."""
        return type(self.tokenizer)

    @property
    def tokenizer_config(self) -> dict[str, Any]:
        """The tokenizer's construction keyword arguments.

        This is the tokenizer-side analogue of
        [`config`][lophius.models.Model.config]: the keyword arguments the
        tokenizer was instantiated with, which capture options such as
        `model_max_length`, `clean_up_tokenization_spaces`, or special-token
        settings. It is the configuration that
        [`reload_tokenizer`][lophius.models.Model.reload_tokenizer] re-applies.

        Every value is JSON-serializable, so the result can be rendered and
        edited in a JSON view.

        Returns:
            A dictionary of the tokenizer's construction keyword arguments.
        """
        init_kwargs = getattr(self.tokenizer, "init_kwargs", None) or {}
        # `convert_added_tokens` recursively turns `AddedToken` instances into
        # JSON-serializable dictionaries (as used when saving a tokenizer),
        # leaving all other values untouched.
        return type(self.tokenizer).convert_added_tokens(
            copy.deepcopy(init_kwargs), save=True
        )

    @property
    def chat_template(self) -> str | None:
        """The tokenizer's chat (prompt) template, if one is defined.

        Returns:
            The Jinja chat template string used to format conversations, or `None`
                if the tokenizer does not define one.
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
            The MIME bundle produced by the associated
                [`ModelViewer`][lophius.models_ui.ModelViewer].
        """
        # Imported lazily to break the circular import: `models_ui` imports
        # `Model` from this module for its type annotations.
        from .models_ui import ModelViewer

        return ModelViewer(self)._repr_mimebundle_(include, exclude)


# A single entry in the list accepted by `Models`. Each model may be given as an
# already-constructed `Model`, a bare `pretrained_model_name_or_path` (a string
# or path), or a dictionary carrying that path alongside optional per-model
# `model_kwargs` and `tokenizer_kwargs`.
ModelSpec = (
    Model | str | os.PathLike[str] | dict[str, str | os.PathLike[str] | dict[str, Any]]
)


class Models:
    """A wrapper around multiple [`Model`][lophius.models.Model] objects.

    A `Models` object holds a collection of models and exists to perform actions
    on all of them at once. The models it wraps can be specified in a mix of
    forms for convenience (see below): already-loaded
    [`Model`][lophius.models.Model] instances are used as-is,
    while strings and dictionaries are loaded into
    [`Model`][lophius.models.Model] instances on construction.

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

        Each entry in `models` may be:

        * A [`Model`][lophius.models.Model] instance, which is used as-is. Such
          an entry is already loaded and carries its own keyword arguments, so
          the shared `model_kwargs`/`tokenizer_kwargs` below do not apply to it.
        * A `pretrained_model_name_or_path` (a string or path), which is loaded
          into a [`Model`][lophius.models.Model] using the shared keyword
          arguments.
        * A dictionary with a `pretrained_model_name_or_path` key and optional
          `model_kwargs` and `tokenizer_kwargs` keys. The per-entry keyword
          arguments are merged on top of the shared ones, so an entry can add to
          or override the shared defaults.

        Args:
            models: The models to wrap, in any combination of the forms above.
            model_kwargs: Optional keyword arguments applied to every entry that
                is not already a [`Model`][lophius.models.Model]. For dictionary
                entries, these are overridden by the entry's own `model_kwargs`.
            tokenizer_kwargs: Optional keyword arguments applied to every entry
                that is not already a [`Model`][lophius.models.Model]. For
                dictionary entries, these are overridden by the entry's own
                `tokenizer_kwargs`.

        Raises:
            TypeError: If an entry is not a [`Model`][lophius.models.Model],
                string, path, or dictionary, or if a dictionary entry's
                `pretrained_model_name_or_path` is not a string or path or its
                `model_kwargs`/`tokenizer_kwargs` are not dictionaries.
            ValueError: If `models` is empty, or if a dictionary entry lacks a
                `pretrained_model_name_or_path` key.
        """
        # A `Models` collection is meaningless without any models to act on.
        if not models:
            raise ValueError("'models' must contain at least one model.")

        # Copied so the caller's dictionaries are not retained or mutated.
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
                # `isinstance` leaves a `dict & PathLike` intersection in the
                # union, so cast back to the validated type.
                path: str | os.PathLike[str] = cast(str | os.PathLike[str], spec)
                entry_model_kwargs: dict[str, Any] = {}
                entry_tokenizer_kwargs: dict[str, Any] = {}
            elif isinstance(spec, dict):
                if "pretrained_model_name_or_path" not in spec:
                    raise ValueError(
                        "A dictionary model specification must contain a "
                        "'pretrained_model_name_or_path' key."
                    )
                # Validating the value shapes also narrows the union
                # `str | dict[str, Any]` dict-value type to the concrete types
                # each key requires.
                raw_path = spec["pretrained_model_name_or_path"]
                if not isinstance(raw_path, (str, os.PathLike)):
                    raise TypeError(
                        "'pretrained_model_name_or_path' must be a string or "
                        f"path, not {type(raw_path).__name__}."
                    )
                # `isinstance` leaves a `dict & PathLike` intersection in the
                # union, so cast back to the validated type.
                path = cast(str | os.PathLike[str], raw_path)
                raw_model_kwargs = spec.get("model_kwargs") or {}
                raw_tokenizer_kwargs = spec.get("tokenizer_kwargs") or {}
                if not isinstance(raw_model_kwargs, dict) or not isinstance(
                    raw_tokenizer_kwargs, dict
                ):
                    raise TypeError(
                        "'model_kwargs' and 'tokenizer_kwargs' must be dictionaries."
                    )
                # `isinstance` narrows to `dict[Unknown, Unknown]` rather than the
                # `dict[str, Any]` union member, so cast back to the validated
                # type for the merge below.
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

        Indexing with a single integer returns the corresponding
        [`Model`][lophius.models.Model]. Indexing with a slice returns a new
        [`Models`][lophius.models.Models] holding the selected models, which are
        reused as-is (not reloaded). Indexing with a string selects models by
        their `source`: a single match returns that
        [`Model`][lophius.models.Model], while multiple matches return a new
        [`Models`][lophius.models.Models] holding all of them (in order). In
        every case the selected models are reused as-is.

        Args:
            index: An integer index, a slice, or a source string.

        Returns:
            The [`Model`][lophius.models.Model] at an integer index; a new
                [`Models`][lophius.models.Models] for a slice; and, for a source
                string, the matching [`Model`][lophius.models.Model] (one match)
                or a [`Models`][lophius.models.Models] of all matches (several).

        Raises:
            ValueError: If `index` is a slice that selects no models, since a
                [`Models`][lophius.models.Models] collection must contain at
                least one model.
            KeyError: If `index` is a source string that matches no model.
        """
        if isinstance(index, slice):
            selected = self.models[index]
            # A `Models` collection must be non-empty, so rejecting this here
            # avoids the constructor raising a less specific error.
            if not selected:
                raise ValueError("Slice selects no models.")
            # Passing the already-loaded `Model` instances straight through means
            # the slice reuses them rather than reloading from source. A
            # `list[Model]` is not assignable to the invariant `list[ModelSpec]`
            # parameter, so cast to the (wider) spec list.
            return Models(cast(list[ModelSpec], selected))

        if isinstance(index, str):
            # Select every model loaded from the given source, preserving order.
            matches = [model for model in self.models if model.source == index]
            if not matches:
                raise KeyError(index)
            if len(matches) == 1:
                return matches[0]
            # As with the slice case, cast the `list[Model]` to the invariant
            # `list[ModelSpec]` parameter type.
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
        """Alias for `generate`, so a collection can be called directly.

        Calling `models(prompts, ...)` is exactly equivalent to
        `models.generate(prompts, ...)`; see
        [`generate`][lophius.models.Models.generate] for the full description of
        the arguments and the returned [`Outputs`][lophius.outputs.Outputs].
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

        Each model runs [`Model.generate`][lophius.models.Model.generate] on the
        *same* prompts and settings, so the resulting
        [`Outputs`][lophius.outputs.Outputs] collects one
        [`Output`][lophius.outputs.Output] per model, in `models` order, all
        produced with identical generation parameters, ready to be compared side
        by side. Every argument is forwarded unchanged to each model's
        [`Model.generate`][lophius.models.Model.generate]; see it for their full
        description and the shape of each [`Output`][lophius.outputs.Output].

        Args:
            prompts: The prompts to generate for, in any of the forms accepted
                by [`Model.generate`][lophius.models.Model.generate].
            system_prompt: An optional system prompt prepended to every prompt.
            return_logits: Whether to capture per-step logits.
            return_hidden_states: Whether to capture first-token hidden states.
            return_attentions: Whether to capture the prompt's attentions.
            batch_size: An explicit batch size, or `None` to discover one
                automatically (independently per model).
            generation_kwargs: Optional keyword arguments forwarded to
                `generate`.
            show_progress: Whether to display a progress bar over the prompts.
            top_logits: The number of highest-logit tokens to keep per generated
                position when capturing logits.

        Returns:
            An [`Outputs`][lophius.outputs.Outputs] holding one
                [`Output`][lophius.outputs.Output] per wrapped model, in `models`
                order.
        """
        # Imported lazily to break the circular import: `outputs` imports `Model`
        # from this module for its stored reference and annotations.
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
        # Imported lazily to break the circular import: `chat_ui` imports `Models`
        # from this module for its type annotations.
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
            The MIME bundle produced by the associated
                [`ModelsViewer`][lophius.models_ui.ModelsViewer].
        """
        # Imported lazily to break the circular import: `models_ui` imports
        # `Models` from this module for its type annotations.
        from .models_ui import ModelsViewer

        return ModelsViewer(self)._repr_mimebundle_(include, exclude)
