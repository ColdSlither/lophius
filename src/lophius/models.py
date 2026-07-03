# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import copy
import inspect
import json
import os
import re
import uuid
from collections import Counter
from contextlib import suppress
from typing import Any, Callable, Iterable, cast

import pandas as pd
import panel as pn
import panel_material_ui as pmui
import param
import torch
import transformers
from panel.viewable import Viewer
from torch.nn import Module, ModuleList

# These symbols are imported from their defining submodules rather than from the
# top-level ``transformers`` package. At runtime ``transformers`` replaces itself
# with a ``_LazyModule`` whose ``__getattr__`` is typed as ``Any``; importing
# through it would taint every annotation with ``Unknown`` (e.g. resolving
# ``PreTrainedModel`` as ``PreTrainedModel | Unknown``). Importing from the
# submodules directly bypasses that fallback and yields precise types.
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_utils import PreTrainedModel
from transformers.models.auto.modeling_auto import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
)
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

# Substrings used to heuristically classify modules by their role.
_ATTENTION_NAME_HINTS: tuple[str, ...] = ("attention", "attn")
_NORM_NAME_HINTS: tuple[str, ...] = ("norm", "layernorm", "rmsnorm")
_EMBEDDING_NAME_HINTS: tuple[str, ...] = ("embed", "embedding", "rotary")
_MLP_NAME_HINTS: tuple[str, ...] = (
    "mlp",
    "feedforward",
    "ffn",
    "gate",
    "expert",
    "moe",
)
_LINEAR_NAME_HINTS: tuple[str, ...] = ("linear",)
_ACTIVATION_NAME_HINTS: tuple[str, ...] = (
    "activation",
    "relu",
    "gelu",
    "silu",
    "swish",
    "sigmoid",
    "tanh",
    "softmax",
    "mish",
)
_CONVOLUTION_NAME_HINTS: tuple[str, ...] = ("conv",)
_MODULE_LIST_NAME_HINTS: tuple[str, ...] = ("modulelist", "sequential")
_LAYER_NAME_HINTS: tuple[str, ...] = ("layer", "block")
_VISION_NAME_HINTS: tuple[str, ...] = ("vision", "visual", "image")
_LANGUAGE_NAME_HINTS: tuple[str, ...] = ("language", "text", "causallm")

# Ordered table classifying a module by its role. Each entry pairs a category
# identifier with the name hints that select it, the Material Icons name shown
# on its tree node, and the ``_MATERIAL_COLORS`` key used to color-code that
# node in the Architecture tab. Entries are ordered by priority: the first
# category whose hints match the class name determines the node's role.
_MODULE_ROLES: tuple[tuple[str, tuple[str, ...], str, str], ...] = (
    ("module_list", _MODULE_LIST_NAME_HINTS, "format_list_numbered", "blue_grey"),
    ("vision", _VISION_NAME_HINTS, "visibility", "light_blue"),
    ("language", _LANGUAGE_NAME_HINTS, "translate", "indigo"),
    # Checked before attention/MLP/etc. so that container blocks such as
    # ``PixtralAttentionLayer`` are classified as layers by their ``Layer``/
    # ``Block`` suffix, not by the components they contain. Kept after norm so
    # that ``LayerNorm`` remains a normalization module.
    ("norm", _NORM_NAME_HINTS, "straighten", "green"),
    ("layer", _LAYER_NAME_HINTS, "layers", "deep_purple"),
    ("attention", _ATTENTION_NAME_HINTS, "hub", "red"),
    ("mlp", _MLP_NAME_HINTS, "account_tree", "orange"),
    ("embedding", _EMBEDDING_NAME_HINTS, "grid_on", "pink"),
    ("linear", _LINEAR_NAME_HINTS, "functions", "cyan"),
    ("activation", _ACTIVATION_NAME_HINTS, "trending_up", "amber"),
    ("convolution", _CONVOLUTION_NAME_HINTS, "align_vertical_center", "teal"),
)

# Category, icon, and color used for modules that don't match any known role.
_DEFAULT_ROLE_CATEGORY = "other"
_DEFAULT_ROLE_ICON = "widgets"
_DEFAULT_ROLE_COLOR = "brown"


def _module_role_icon(cls: type) -> str:
    """Return the Material Icons name for a module class based on its role.

    The role is inferred heuristically from the class name (e.g. attention,
    normalization, MLP, or embedding modules). Modules that don't match any
    known role use a neutral default icon.

    Args:
        cls: The module class to classify.

    Returns:
        A Material Icons name.
    """
    lowered = cls.__name__.lower()
    for _category, hints, icon, _color in _MODULE_ROLES:
        if any(hint in lowered for hint in hints):
            return icon
    return _DEFAULT_ROLE_ICON


def _module_role_category(cls: type) -> str:
    """Return the role category identifier for a module class.

    The category is inferred from the same priority-ordered heuristics as
    :func:`_module_role_icon`, and is used to color-code the module's node in
    the Architecture tab (see :func:`_module_color_css`). Modules that don't
    match any known role fall back to :data:`_DEFAULT_ROLE_CATEGORY`.

    Args:
        cls: The module class to classify.

    Returns:
        A role category identifier (e.g. ``"attention"`` or ``"norm"``).
    """
    lowered = cls.__name__.lower()
    for category, hints, _icon, _color in _MODULE_ROLES:
        if any(hint in lowered for hint in hints):
            return category
    return _DEFAULT_ROLE_CATEGORY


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
    """

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    source: str

    def __init__(
        self,
        pretrained_model_name_or_path: str | os.PathLike[str],
    ) -> None:
        """Load a pretrained model and its tokenizer.

        The model is loaded with automatic dtype selection and device placement.
        The tokenizer is configured for decoder-only generation by ensuring a
        pad token exists and enabling left-padding.

        Args:
            pretrained_model_name_or_path: A model identifier on the Hugging Face
                Hub or a path to a local directory containing the model.
        """
        # Remember where the model came from (a Hub identifier or local path).
        self.source = os.fspath(pretrained_model_name_or_path)

        self.model = _model_class(pretrained_model_name_or_path).from_pretrained(
            pretrained_model_name_or_path,
            dtype="auto",
            device_map="auto",
        )

        tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path)
        if tokenizer is None:
            raise ValueError(
                f"Could not load a tokenizer for '{pretrained_model_name_or_path}'."
            )
        self.tokenizer = tokenizer
        self._configure_tokenizer()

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
        # Capture the current (edited) configuration before it is superseded;
        # ``self.config`` reads through to ``self.model.config``, which is about
        # to be replaced.
        config = self.config

        self.model = _model_class(self.source).from_pretrained(
            self.source,
            config=config,
            dtype="auto",
            device_map="auto",
            # Reinitialize (rather than reject) any weights whose shapes no
            # longer match after structural edits, so dimensional changes such
            # as a different ``hidden_size`` actually take effect.
            ignore_mismatched_sizes=True,
        )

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
        # these, while unspecified ones keep their on-disk values.
        overrides = dict(self.tokenizer_config)

        tokenizer = AutoTokenizer.from_pretrained(self.source, **overrides)
        if tokenizer is None:
            raise ValueError(f"Could not load a tokenizer for '{self.source}'.")
        self.tokenizer = tokenizer
        self._configure_tokenizer()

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
        return ModelViewer(self)._repr_mimebundle_(include, exclude)


def _github_ref(version: str) -> tuple[str, bool]:
    """Derive the git ref to pin source links to from a package version.

    Release versions map to their ``v``-prefixed tag (e.g. ``v5.12.1``).
    Development builds report versions like ``5.12.0.dev0`` for which no such
    tag exists, so those fall back to the ``main`` branch to avoid dead links.

    A local version identifier (the PEP 440 ``+...`` suffix) is stripped before
    matching and the plain release tag is used. In general such a suffix can
    denote genuinely modified source (downstream patches, vendored fixes, ...),
    but for the packages linked here it does not: PyTorch's ``+cu130``-style
    suffix in e.g. ``2.12.1+cu130`` only records the build backend, so the
    ``v2.12.1`` tag still matches the installed source.

    Args:
        version: A package version string (e.g. ``transformers.__version__``).

    Returns:
        A ``(ref, is_pinned)`` tuple, where ``ref`` is a git tag or branch name
        and ``is_pinned`` indicates whether ``ref`` is a version tag that
        matches the installed code exactly. Line-number anchors are only
        meaningful when pinned, since ``main`` drifts from the installed files.
    """
    # Drop the local version identifier (build metadata such as ``+cu130``); it
    # doesn't correspond to a distinct source revision.
    release = version.split("+", 1)[0]
    # Anything beyond the ``major.minor.patch`` numbers (e.g. a ``.dev0`` or
    # ``rc1`` suffix) indicates an unreleased build without a matching tag.
    if re.fullmatch(r"\d+\.\d+(\.\d+)?", release):
        return f"v{release}", True
    return "main", False


# Source links for a package are pinned to the git tag matching its installed
# version (e.g. ``v5.12.1``), so that they keep pointing at the exact code being
# introspected even after upstream edits the files. Each entry maps a top-level
# package name to the metadata needed to build a GitHub source URL for one of
# its classes: the repository URL, the pinned ref (and whether it is an exact
# version tag), and the in-repository path prefix that precedes the module path
# (Transformers keeps its package under ``src/``; PyTorch does not).
_GITHUB_SOURCES: dict[str, tuple[str, str, bool, str]] = {
    "transformers": (
        "https://github.com/huggingface/transformers",
        *_github_ref(transformers.__version__),
        "src/",
    ),
    "torch": (
        "https://github.com/pytorch/pytorch",
        *_github_ref(torch.__version__),
        "",
    ),
}

# Human-readable names for the packages linked in source buttons, used to tell
# the two source repositories apart at a glance (e.g. "Source (PyTorch)").
_PACKAGE_DISPLAY_NAMES: dict[str, str] = {
    "transformers": "Transformers",
    "torch": "PyTorch",
}


def _source_package(cls: type) -> str | None:
    """Return the display name of the source package a class belongs to.

    Args:
        cls: The class whose defining package should be identified.

    Returns:
        The human-readable package name (e.g. ``"Transformers"`` or
        ``"PyTorch"``), or ``None`` if the class does not belong to a package
        with a known source repository.
    """
    module = getattr(cls, "__module__", "") or ""
    top_level = module.split(".", 1)[0]
    return _PACKAGE_DISPLAY_NAMES.get(top_level)


def _github_source_url(cls: type) -> str | None:
    """Build a link to the source file of a class in its GitHub repository.

    The link is derived from the class's module path, which mirrors the
    repository's directory layout (e.g. ``transformers.models.llama.modeling_llama``
    maps to ``src/transformers/models/llama/modeling_llama.py``, and
    ``torch.nn.modules.linear`` maps to ``torch/nn/modules/linear.py``). It is
    pinned to the git tag of the installed package version so that the link
    remains valid regardless of later changes on the ``main`` branch. When the
    defining line number can be determined, a line anchor is appended.

    Args:
        cls: The class whose source file should be linked.

    Returns:
        A URL pointing to the class's source file on GitHub, or ``None`` if the
        class does not belong to a package with a known source repository (i.e.
        ``transformers`` or ``torch``).
    """
    module = getattr(cls, "__module__", "") or ""
    top_level = module.split(".", 1)[0]
    source = _GITHUB_SOURCES.get(top_level)
    if source is None:
        return None
    repo, ref, ref_is_pinned, path_prefix = source

    path = path_prefix + module.replace(".", "/") + ".py"
    url = f"{repo}/blob/{ref}/{path}"

    # Only append a line anchor when linking to a version tag that matches the
    # installed code. On ``main`` the line numbers would almost certainly be
    # wrong, so the anchor is omitted and the link points at the file instead.
    if ref_is_pinned:
        with suppress(Exception):
            _, line_number = inspect.getsourcelines(cls)
            url += f"#L{line_number}"

    return url


def _class_link(cls: type) -> str:
    """Render a class name, linking to its GitHub source if available.

    Args:
        cls: The class to render.

    Returns:
        A fragment (rendered within Markdown) containing the class name in code
        formatting. When the class lives in ``transformers`` or ``torch`` it is
        hyperlinked to its source file via an HTML anchor that opens in a new
        tab; otherwise it is plain Markdown inline code.
    """
    name = cls.__name__
    url = _github_source_url(cls)
    if url is None:
        return f"`{name}`"
    # Use an inline HTML anchor (rather than a Markdown link) so ``target``
    # can be set, opening the source in a new tab instead of navigating away
    # from the notebook.
    return f'<a href="{url}" target="_blank" rel="noopener"><code>{name}</code></a>'


def _format_count(value: int) -> str:
    """Format an integer with thousands separators.

    Args:
        value: The integer to format.

    Returns:
        The integer rendered as a string with grouped thousands.
    """
    return f"{value:,}"


# A selection of Material design primary (500) colors, used to give each
# headline statistic its own distinct, recognizable hue.
_MATERIAL_COLORS: dict[str, str] = {
    "red": "#f44336",
    "pink": "#e91e63",
    "purple": "#9c27b0",
    "deep_purple": "#673ab7",
    "indigo": "#3f51b5",
    "blue": "#2196f3",
    "light_blue": "#03a9f4",
    "cyan": "#00bcd4",
    "teal": "#009688",
    "green": "#4caf50",
    "light_green": "#8bc34a",
    "lime": "#afb42b",
    "amber": "#ffc107",
    "orange": "#ff9800",
    "deep_orange": "#ff5722",
    "brown": "#795548",
    "blue_grey": "#607d8b",
}


# Prefix for the value assigned to a tree item's ``color`` attribute (which is
# reflected to the ``data-color`` HTML attribute) when color-coding modules in
# the Architecture tab. See :func:`_module_color_css` for the full mechanism.
_MODULE_COLOR_PREFIX = "module-"


def _module_color_value(category: str) -> str:
    """Return the tree-item ``color`` value used to color-code a category.

    Args:
        category: A module role category (see :func:`_module_role_category`).

    Returns:
        The (prefixed) value to assign to the tree item's ``color`` attribute.
    """
    return f"{_MODULE_COLOR_PREFIX}{category}"


def _module_color_css() -> str:
    """Generate the CSS that color-codes Architecture-tab tree nodes by role.

    ``pmui.Tree`` does not officially support arbitrary per-node colors, so this
    relies on a deliberate hack. A tree item's ``color`` attribute is reflected
    to a ``data-color`` HTML attribute on the node, which is normally used to
    tint the *selection* state from a small predefined palette. By assigning a
    non-palette value (``module-<category>``) to non-selectable nodes, that
    ``data-color`` becomes a stable, per-role hook that carries no built-in
    styling of its own, which this CSS then targets to color each node's icon
    and label. (The broken button colors that the non-standard value would
    otherwise cause are repaired by static rules in ``styles.css``.)

    The rules are generated here, rather than hand-written in ``styles.css``, so
    the node colors stay in lockstep with the role table (:data:`_MODULE_ROLES`)
    and the shared Material palette (:data:`_MATERIAL_COLORS`).

    Returns:
        A CSS string with one color rule per module role category.
    """
    # Pair every role category with its palette color, including the fallback
    # used for modules that match no known role.
    category_colors = [
        (category, color) for category, _hints, _icon, color in _MODULE_ROLES
    ]
    category_colors.append((_DEFAULT_ROLE_CATEGORY, _DEFAULT_ROLE_COLOR))

    rules: list[str] = []
    for category, color_key in category_colors:
        color = _MATERIAL_COLORS[color_key]
        selector = f'[data-color="{_module_color_value(category)}"]'
        # Color the node's icon and its label text. The icon selector excludes
        # icons inside the node's buttons (e.g. the "Source" button), whose
        # colors are governed separately so the button keeps its own styling.
        rules.append(
            f".MuiRichTreeView-root {selector} "
            f".material-icons:not(.MuiRichTreeView-root button *),\n"
            f".MuiRichTreeView-root {selector} .MuiTypography-root {{\n"
            f"    color: {color};\n"
            f"}}"
        )
    return "\n\n".join(rules)


def _apply_config_edits(config: PretrainedConfig, edits: dict[str, Any]) -> None:
    """Apply edited values from the config editor back onto a live config.

    The :class:`~panel.widgets.JSONEditor` serializes the configuration with
    :meth:`PretrainedConfig.to_dict`, which renders nested sub-configurations
    (e.g. ``vision_config`` or ``text_config``) as plain dictionaries. Writing
    such a dictionary straight back with ``setattr`` would *replace* the live
    :class:`~transformers.PretrainedConfig` sub-object with a bare ``dict``.
    That breaks later code that expects a real config object -- most visibly on
    reload, where ``transformers`` iterates ``config.sub_configs`` and assigns
    ``sub_config.dtype = ...``, raising ``AttributeError`` on a ``dict``.

    To avoid that, whenever the current attribute value is itself a
    :class:`~transformers.PretrainedConfig` and the edited value is a
    dictionary, the edit is applied *recursively* onto the existing sub-config
    object rather than overwriting it. All other values are set directly.

    Args:
        config: The live configuration (or sub-configuration) object to update.
        edits: A mapping of edited attribute names to their new values, as
            produced by the JSON editor.
    """
    for key, value in edits.items():
        current = getattr(config, key, None)
        # Recurse into live sub-configs so they keep their type rather than
        # being clobbered by a plain dict from the serialized editor value.
        if isinstance(current, PretrainedConfig) and isinstance(value, dict):
            _apply_config_edits(current, value)
            continue
        with suppress(Exception):
            setattr(config, key, value)


class _JSONEditor(pn.widgets.JSONEditor):
    """A :class:`~panel.widgets.JSONEditor` that is usable for live editing.

    This subclass works around two shortcomings of Panel's ``JSONEditor`` that
    make in-place editing of a value (e.g. changing a config field) unreliable.

    **1. Overly strict ``selection`` validation.** Panel declares ``selection``
    as a list whose items must be strings. While a value is being edited
    quickly, the bundled front-end editor briefly reports a selection
    containing ``None`` (an in-between state as the edited node is re-created).
    That transient update fails the item-type validation and raises a
    ``TypeError`` before any watcher can react, aborting the edit; typing slowly
    avoids the intermediate state and so appears to work. Overriding
    ``selection`` with a non-item-typed list tolerates those momentary ``None``
    entries. ``item_type=None`` must be passed *explicitly*: param inherits any
    slot left unset on an overriding parameter from the same-named parameter on
    the base class, so merely omitting ``item_type`` would silently re-inherit
    the parent's ``item_type=str`` and leave the constraint (and the bug) in
    place.

    **2. Echo of front-end edits back to the front-end.** The editor reports
    edits via a custom ``json_edit`` bokeh *event* (not a normal property
    change), which Panel handles by assigning to ``value``. That assignment
    propagates back out and pushes the ``data`` property to the front-end,
    re-rendering the editor and clobbering input that hasn't been committed yet
    -- so typing at anything above a crawl gets mangled. Panel already guards
    against such boomerangs in ``_update_model``, but only for changes recorded
    in ``self._events`` by the normal property-change path
    (``_comm_change``/``_server_change``); a ``json_edit`` event bypasses that
    registration, so the guard never fires. ``_process_event`` is overridden to
    register the incoming value under its model property name (``data``, to
    which ``value`` is renamed), exactly as the property path would, so the
    existing boomerang detection recognizes the round-trip and drops the echo
    instead of re-rendering the editor.
    """

    selection = param.List(
        default=[],
        item_type=None,
        doc="""
        Current selection. Overridden to explicitly drop the ``item_type=str``
        constraint so a transient ``None`` reported by the front-end during
        editing does not raise.""",
    )

    def _process_event(self, event: Any) -> None:
        # Record the front-end-originated value so Panel's boomerang detection
        # in ``_update_model`` drops the echo back to the editor. ``value`` is
        # renamed to the ``data`` model property (see the base class's
        # ``_rename``), and ``self._events`` is the same registry the normal
        # property-change path populates; a custom ``json_edit`` event would
        # otherwise bypass it, causing the edited field to be overwritten
        # mid-typing.
        if getattr(event, "event_name", None) == "json_edit":
            self._events["data"] = event.data
        super()._process_event(event)


class ModelViewer(Viewer):
    """A Panel viewer that renders a tabbed summary of a :class:`Model`.

    The viewer exposes six tabs:

    * **Model** -- basic information and statistics about the model, with links
      to the relevant Transformers and PyTorch source files.
    * **Architecture** -- a tree view of the model's modules and their
      subcomponents.
    * **Config** -- an editable JSON view of the model configuration.
    * **Tokenizer** -- tokenizer details and an editable chat template.
    * **Vocabulary** -- a read-only table of every token in the tokenizer's
      vocabulary and its per-token flags.
    * **Tokenizer Config** -- an editable JSON view of the tokenizer's
      construction configuration.

    Attributes:
        model: The model being displayed.
    """

    model: Model

    def __init__(self, model: Model, **params: Any) -> None:
        """Initialize the viewer.

        Args:
            model: The model to display.
            **params: Additional parameters forwarded to the Panel ``Viewer``.
        """
        self.model = model
        super().__init__(**params)

        # Each tab is a stable wrapper column whose single child is the built
        # tab content, in the same order as the menu items below. The wrappers
        # are the objects mounted by ``__panel__``; keeping them stable lets a
        # tab be rebuilt after a model reload by swapping the wrapper's child
        # (see ``_rebuild_dynamic_tabs``) without having to re-render the whole
        # viewer. ``TabMenu`` is a navigation widget that only reports the
        # active index, so the matching wrapper is shown separately (below).
        self._tabs: list[pn.Column] = [
            pn.Column(builder(), sizing_mode="stretch_width")
            for builder in (
                self._build_model_tab,
                self._build_architecture_tab,
                self._build_config_tab,
                self._build_tokenizer_tab,
                self._build_vocabulary_tab,
                self._build_tokenizer_config_tab,
            )
        ]

        self._menu = pmui.TabMenu(
            items=[
                {"label": "Model", "icon": "psychology"},
                {"label": "Architecture", "icon": "account_tree"},
                {"label": "Config", "icon": "tune"},
                {"label": "Tokenizer", "icon": "abc"},
                {"label": "Vocabulary", "icon": "menu_book"},
                {"label": "Tokenizer Config", "icon": "tune"},
            ],
            active=0,
            color="primary",
            sizing_mode="stretch_width",
        )

        # Every tab's content is mounted at once; only the active tab is left
        # visible. Rebuilding the content on each switch (e.g. via ``pn.bind``)
        # would re-render and re-lay-out the whole tab, causing a visible
        # half-second expand; toggling visibility keeps switching instant, as
        # ``pn.Tabs`` does.
        for index, tab in enumerate(self._tabs):
            tab.visible = pn.bind(
                lambda active, index=index: (active or 0) == index,
                self._menu.param.active,
            )

    def _rebuild_dynamic_tabs(self) -> None:
        """Rebuild the tabs whose content reflects the (reloaded) model.

        Every tab's content is a snapshot of the model or tokenizer taken when
        it was built, so reloading either (from an edited configuration) can
        make any tab stale: the *Model* and *Architecture* tabs reflect the
        model's statistics and module hierarchy; the *Config* and *Tokenizer
        Config* editors reflect the respective configurations (which
        ``transformers`` may normalize during reconstruction); and the
        *Tokenizer* and *Vocabulary* tabs reflect the tokenizer's tokens and
        settings. Since a reload may originate from either side and rebuilding
        is cheap, all tabs are rebuilt from scratch and swapped into their
        stable wrapper columns so the displayed information stays consistent.
        """
        builders = (
            self._build_model_tab,
            self._build_architecture_tab,
            self._build_config_tab,
            self._build_tokenizer_tab,
            self._build_vocabulary_tab,
            self._build_tokenizer_config_tab,
        )
        for tab, builder in zip(self._tabs, builders):
            tab.objects = [builder()]

    def _build_model_tab(self) -> pn.viewable.Viewable:
        """Build the *Model* tab with general information and statistics.

        The tab is organized into cards: a row of headline statistics rendered
        with :class:`~panel.indicators.Number`, followed by cards holding the
        textual details for the model and its architecture. All cards live in a
        :class:`~panel.layout.FlexBox` so the layout reflows to fit the
        available width.

        Returns:
            A Panel layout summarizing the model.
        """
        model = self.model

        # ----- Source heading --------------------------------------------------
        # Show where the model was loaded from, linking to the Hugging Face Hub
        # repository when the source is a Hub identifier.
        source_url = model.source_url
        if source_url is not None:
            # Inline HTML anchor so the Hub link opens in a new tab rather than
            # navigating away from the notebook.
            source_md = (
                f'# <a href="{source_url}" target="_blank" rel="noopener">'
                f"{model.source}</a>"
            )
        else:
            source_md = f"# {model.source}"
        heading = pmui.Typography(source_md, margin=(0, 10))

        # ----- Headline statistics --------------------------------------------
        # Each statistic is paired with a distinct Material design color so the
        # cards are easy to tell apart at a glance. They are split across two
        # rows; items use a uniform width so the two rows are pairwise aligned,
        # while the rows still reflow responsively on narrow screens.
        top_stats: list[tuple[str, int, str]] = [
            ("Parameters", model.num_parameters, _MATERIAL_COLORS["blue"]),
            ("Layers", model.num_layers, _MATERIAL_COLORS["deep_purple"]),
            ("Modules", model.num_modules, _MATERIAL_COLORS["indigo"]),
        ]
        if model.max_position_embeddings:
            top_stats.append(
                (
                    "Context length",
                    model.max_position_embeddings,
                    _MATERIAL_COLORS["red"],
                )
            )
        top_stats.append(("Vocabulary", model.vocab_size, _MATERIAL_COLORS["pink"]))
        bottom_stats: list[tuple[str, int, str]] = []
        if model.hidden_size:
            bottom_stats.append(
                ("Hidden size", model.hidden_size, _MATERIAL_COLORS["teal"])
            )
        if model.intermediate_size:
            bottom_stats.append(
                ("Intermediate size", model.intermediate_size, _MATERIAL_COLORS["cyan"])
            )
        if model.num_attention_heads:
            bottom_stats.append(
                (
                    "Attention heads",
                    model.num_attention_heads,
                    _MATERIAL_COLORS["orange"],
                )
            )
        if model.num_key_value_heads:
            bottom_stats.append(
                ("KV heads", model.num_key_value_heads, _MATERIAL_COLORS["amber"])
            )
        if model.head_dim:
            bottom_stats.append(
                ("Head dimension", model.head_dim, _MATERIAL_COLORS["deep_orange"])
            )

        stats_card = pmui.Card(
            objects=[
                self._stat_row(top_stats),
                self._stat_row(bottom_stats),
            ],
            title="Statistics",
            collapsible=False,
            margin=(5, 10),
            sizing_mode="stretch_width",
        )

        # ----- Model details ---------------------------------------------------
        model_card = pmui.Card(
            objects=[
                self._detail_list(
                    [
                        ("Class", _class_link(model.model_class)),
                        (
                            "Model type",
                            f"`{model.model_type}`" if model.model_type else "—",
                        ),
                        ("Multimodal", "Yes" if model.is_multimodal else "No"),
                        (
                            "Attention",
                            f"`{model.attention_implementation}`"
                            if model.attention_implementation
                            else "—",
                        ),
                        ("Dtype", f"`{model.dtype}`"),
                        (
                            "Devices",
                            ", ".join(f"`{device}`" for device in model.devices) or "—",
                        ),
                    ]
                ),
            ],
            title="Model",
            collapsible=False,
            margin=(5, 10),
            sizing_mode="stretch_width",
        )

        # ----- Architecture composition ---------------------------------------
        layer_lines = [
            f"- {_class_link(cls)} × {_format_count(count)}"
            for cls, count in model.layer_classes.items()
        ]
        attention_lines = [
            f"- {_class_link(cls)} × {_format_count(count)}"
            for cls, count in model.attention_classes.items()
        ]
        norm_lines = [f"- {_class_link(cls)}" for cls in model.norm_classes]

        architecture_card = pmui.Card(
            objects=[
                pmui.Typography(
                    "**Decoder layer classes**\n\n"
                    + ("\n".join(layer_lines) or "—")
                    + "\n\n**Attention classes**\n\n"
                    + ("\n".join(attention_lines) or "—")
                    + "\n\n**Normalization classes**\n\n"
                    + ("\n".join(norm_lines) or "—"),
                    margin=(0, 10),
                    styles={"font-size": "1rem"},
                ),
            ],
            title="Architecture",
            collapsible=False,
            margin=(5, 10),
            sizing_mode="stretch_width",
        )

        details = pn.Row(
            model_card,
            architecture_card,
            sizing_mode="stretch_width",
        )

        return self._tab_container(heading, stats_card, details)

    def _build_tokenizer_tab(self) -> pn.viewable.Viewable:
        """Build the *Tokenizer* tab with tokenizer details and the chat template.

        The tab shows the tokenizer's basic information alongside an editable
        :class:`~panel.widgets.CodeEditor` containing the chat (prompt) template.
        Edits are written back onto the live tokenizer.

        Returns:
            A Panel layout describing the tokenizer.
        """
        model = self.model
        tokenizer = model.tokenizer

        info_card = pmui.Card(
            objects=[
                self._detail_list(
                    [
                        ("Class", _class_link(model.tokenizer_class)),
                        ("Vocabulary size", _format_count(model.vocab_size)),
                        (
                            "Pad token",
                            f"`{tokenizer.pad_token}`" if tokenizer.pad_token else "—",
                        ),
                        (
                            "EOS token",
                            f"`{tokenizer.eos_token}`" if tokenizer.eos_token else "—",
                        ),
                        (
                            "BOS token",
                            f"`{tokenizer.bos_token}`" if tokenizer.bos_token else "—",
                        ),
                        ("Padding side", f"`{tokenizer.padding_side}`"),
                        ("Chat template", "Yes" if model.chat_template else "No"),
                    ]
                ),
            ],
            title="Tokenizer",
            collapsible=False,
            margin=(5, 10),
            # Flex-grow 1 (vs. 2 for the template card) yields a 1/3 share when
            # both cards fit on one line; the basis lets them wrap when narrow.
            styles={"flex": "1 1 300px"},
        )

        # Ace has no dedicated Jinja mode; its Django template mode highlights
        # the same `{{ ... }}` / `{% ... %}` syntax used by chat templates.
        chat_template_editor = pn.widgets.CodeEditor(
            value=model.chat_template or "",
            language="django",
            sizing_mode="stretch_width",
            min_height=400,
        )

        def _update_chat_template(event: Any) -> None:
            # Write the edited template back onto the live tokenizer.
            with suppress(Exception):
                tokenizer.chat_template = event.new or None

        chat_template_editor.param.watch(_update_chat_template, "value")

        chat_template_card = pmui.Card(
            objects=[chat_template_editor],
            title="Chat template",
            collapsible=False,
            margin=(5, 10),
            # Flex-grow 2 gives this card two thirds of the width on one line.
            styles={"flex": "2 1 500px"},
        )

        return self._tab_container(
            pn.FlexBox(
                info_card,
                chat_template_card,
                flex_wrap="wrap",
                justify_content="flex-start",
                sizing_mode="stretch_width",
            ),
        )

    def _build_architecture_tab(self) -> pn.viewable.Viewable:
        """Build the *Architecture* tab with a tree view of the model's modules.

        The module hierarchy is rendered with a :class:`panel_material_ui.Tree`,
        a Material UI tree view that provides proper expand/collapse behavior.
        Each node's label shows the submodule's attribute name and class, and
        its secondary text shows the module's one-line ``extra_repr``. A
        per-node button links to the class's source on GitHub.

        Returns:
            A Panel layout containing the module tree.
        """
        items = [self._module_tree_item(self.model.model)]

        tree = pmui.Tree(
            items=items,
            level_indent=12,
            multi_select=False,
            sizing_mode="stretch_width",
        )

        # A hidden pane whose contents are swapped for a ``window.open`` script
        # when a node's "source" action is clicked; rendering the script opens
        # the corresponding source file in a new browser tab.
        opener = pn.pane.HTML("", width=0, height=0, margin=0)

        def _open_source(item: dict[str, Any]) -> None:
            url = item.get("url")
            if not url:
                return
            # A nonce guarantees the object changes (and the script re-runs)
            # even when the same source is opened twice in a row.
            nonce = uuid.uuid4()
            # ``json.dumps`` produces a valid JS string literal (escaping quotes
            # and backslashes) for the JS context. Additionally escape ``<`` as
            # a unicode escape so the value can't terminate the enclosing
            # ``<script>`` element (e.g. via a ``</script>`` sequence).
            url_literal = json.dumps(url).replace("<", "\\u003c")
            opener.object = (
                f'<script>window.open({url_literal}, "_blank");</script>'
                f"<!-- {nonce} -->"
            )

        tree.on_action("source", _open_source)  # ty:ignore[invalid-argument-type]

        # Constrain the height and enable vertical scrolling; the tree otherwise
        # expands to the full height needed to contain every node.
        scroller = pn.Column(
            tree,
            height=700,
            scroll=True,
            sizing_mode="stretch_width",
        )

        return self._tab_container(scroller, opener)

    def _build_editable_config_tab(
        self,
        value: dict[str, Any],
        on_edit: Callable[[dict[str, Any]], None],
        alert_text: str,
        button_label: str,
        reload: Callable[[], None],
    ) -> pn.viewable.Viewable:
        """Build a tab with an editable JSON config and a reload control.

        This factors out the shared layout of the *Config* and *Tokenizer
        Config* tabs: an editable :class:`~panel.widgets.JSONEditor`, a warning
        that some edits require a reload, and a button that rebuilds the
        relevant object from the edited configuration.

        Args:
            value: The configuration dictionary to display in the editor.
            on_edit: Callback invoked with the editor's new value whenever it
                changes, responsible for applying the edits to the live object.
            alert_text: The warning message shown above the editor.
            button_label: The label for the reload button.
            reload: Callback that rebuilds the underlying object from the edited
                configuration. It is run with the button in its loading state,
                followed by a refresh of the model-derived tabs.

        Returns:
            A Panel layout containing the reload controls and the JSON editor.
        """
        editor = _JSONEditor(
            value=value,
            mode="form",
            menu=False,
            sizing_mode="stretch_width",
            height=700,
        )

        editor.param.watch(lambda event: on_edit(event.new), "value")

        # A prominent warning that many options are only consumed when the
        # underlying object is constructed, so editing them here has no effect
        # until it is reloaded.
        alert = pmui.Alert(
            object=alert_text,
            severity="warning",
            margin=(5, 10),
            # Opt out of the global ``stretch_width`` default: it would emit
            # ``width: 100%``, forcing the alert onto its own line and pushing
            # the button below it. With a fixed sizing mode the ``flex`` style
            # governs instead, letting the alert grow to fill the row while the
            # button keeps its natural width beside it.
            sizing_mode="fixed",
            styles={"flex": "1 1 400px"},
        )

        reload_button = pmui.Button(
            label=button_label,
            icon="refresh",
            button_type="primary",
            margin=(5, 10),
            # As with the alert, avoid the global ``stretch_width`` default so
            # the button sits beside the alert at its natural width.
            sizing_mode="fixed",
            styles={"flex": "0 0 auto"},
        )

        def _reload(event: Any) -> None:
            # Rebuild the underlying object from the current (edited)
            # configuration so that construction-time options take effect.
            reload_button.loading = True
            try:
                reload()
                # Refresh the tabs whose content is derived from the model so
                # they reflect the reloaded state.
                self._rebuild_dynamic_tabs()
            finally:
                reload_button.loading = False

        reload_button.on_click(_reload)

        controls = pn.FlexBox(
            alert,
            reload_button,
            flex_wrap="wrap",
            align_items="center",
            justify_content="flex-start",
            sizing_mode="stretch_width",
        )

        return self._tab_container(controls, editor)

    def _build_config_tab(self) -> pn.viewable.Viewable:
        """Build the *Config* tab with an editable JSON view of the config.

        Returns:
            A Panel layout containing a :class:`~panel.widgets.JSONEditor`.
        """

        def _update_config(new: dict[str, Any]) -> None:
            # Apply edits back onto the live configuration object. The config is
            # looked up fresh on every edit rather than captured once: reloading
            # the model replaces ``self.model`` (and ``transformers`` deep-copies
            # the config during ``from_pretrained``), so a captured reference
            # would go stale after the first reload and subsequent edits would
            # be written to an orphaned config that ``reload`` never reads.
            _apply_config_edits(self.model.config, new)

        return self._build_editable_config_tab(
            value=self.model.config.to_dict(),
            on_edit=_update_config,
            alert_text=(
                "Some configuration changes only take effect after the model "
                "is reloaded, since options such as dimensions and layer counts "
                "are only applied when the model is constructed."
            ),
            button_label="Reload model",
            reload=self.model.reload,
        )

    def _build_tokenizer_config_tab(self) -> pn.viewable.Viewable:
        """Build the *Tokenizer Config* tab with an editable JSON view.

        This is the tokenizer-side analogue of the *Config* tab: it exposes the
        tokenizer's construction keyword arguments for editing and offers a
        button that rebuilds the tokenizer from them.

        Returns:
            A Panel layout containing a :class:`~panel.widgets.JSONEditor`.
        """

        def _update_tokenizer_config(new: dict[str, Any]) -> None:
            # Apply edits back onto the live tokenizer's construction kwargs.
            # As with the model config, the tokenizer is looked up fresh on
            # every edit: reloading the tokenizer replaces ``self.tokenizer``,
            # so a captured reference would go stale after the first reload.
            init_kwargs = getattr(self.model.tokenizer, "init_kwargs", None)
            if init_kwargs is None:
                return
            for key, value in new.items():
                with suppress(Exception):
                    init_kwargs[key] = value

        return self._build_editable_config_tab(
            value=self.model.tokenizer_config,
            on_edit=_update_tokenizer_config,
            alert_text=(
                "Some tokenizer configuration changes only take effect after "
                "the tokenizer is reloaded, since many options are only applied "
                "when the tokenizer is constructed."
            ),
            button_label="Reload tokenizer",
            reload=self.model.reload_tokenizer,
        )

    def _build_vocabulary_tab(self) -> pn.viewable.Viewable:
        """Build the *Vocabulary* tab with a read-only table of every token.

        The tab renders the tokenizer's entire vocabulary in a
        :class:`~panel.widgets.Tabulator`, one row per token id. Alongside the
        id and token string, the columns expose the per-token
        :class:`~tokenizers.AddedToken` flags (``special``, ``single_word``,
        ``lstrip``, ``rstrip``, ``normalized``). Tokens that carry explicit
        added-token metadata are populated from it; ordinary vocabulary tokens
        fall back to the ``AddedToken`` defaults.

        The table is read-only: base vocabulary tokens are owned by the
        underlying model and have no supported in-place edit path, and the
        added-token flags are surfaced purely for inspection.

        Returns:
            A Panel layout containing the vocabulary table.
        """
        tokenizer = self.model.tokenizer

        # ``added_tokens_decoder`` maps ids to the rich ``AddedToken`` objects
        # that carry the flags; ``get_vocab`` covers the full token set
        # (base vocabulary plus added tokens) as a content-to-id mapping.
        added_tokens = tokenizer.added_tokens_decoder
        id_to_content = {index: token for token, index in tokenizer.get_vocab().items()}

        # The boolean ``AddedToken`` flags, in display order. ``normalized``
        # defaults to ``True`` while the rest default to ``False``.
        flag_defaults: dict[str, bool] = {
            "special": False,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": True,
        }

        rows: list[dict[str, Any]] = []
        for index in sorted(id_to_content):
            token = added_tokens.get(index)
            row: dict[str, Any] = {
                "id": index,
                "token": token.content if token is not None else id_to_content[index],
            }
            for flag, default in flag_defaults.items():
                row[flag] = bool(getattr(token, flag)) if token is not None else default
            rows.append(row)

        dataframe = pd.DataFrame(
            rows, columns=["id", "token", *flag_defaults]
        ).set_index("id")

        # Render the boolean flags as tick/cross marks for readability.
        formatters: dict[str, Any] = {
            flag: {"type": "tickCross"} for flag in flag_defaults
        }

        # Configure header filters explicitly. Because ``header_filters`` is a
        # dict, only the columns listed here get a filter, so the ``id`` index
        # and ``token`` column must be included alongside the flags.
        #
        # The default boolean filter is a two-state checkbox that, once clicked,
        # can only toggle between matching ``True`` and ``False`` with no way
        # back to the unfiltered state. A *tristate* ``tickCross`` filter adds a
        # third, indeterminate state whose ``None`` value applies no filter,
        # restoring the ability to clear the filter (checked → unchecked →
        # indeterminate → ...).
        header_filters: dict[str, Any] = {
            "id": {"type": "number"},
            "token": {"type": "input", "func": "like"},
        }
        for flag in flag_defaults:
            header_filters[flag] = {
                "type": "tickCross",
                "tristate": True,
                "indeterminateValue": None,
            }

        # Fixed widths for the id index (wide enough for large ids plus the
        # number filter) and each boolean flag column. The ``token`` column is
        # left unsized so that, under the ``fit_columns`` layout, it expands to
        # fill whatever width remains.
        widths: dict[str, int] = {"id": 110}
        for flag in flag_defaults:
            widths[flag] = 140

        table = pn.widgets.Tabulator(
            dataframe,
            formatters=formatters,
            widths=widths,
            # Stretch columns to fill the table width; columns without an
            # explicit width (here just ``token``) absorb the remaining space.
            layout="fit_columns",
            # The vocabulary is presented for inspection only.
            disabled=True,
            # Paginate locally so the (potentially very large) vocabulary stays
            # responsive, and expose header filters for quick token lookup.
            pagination="local",
            page_size=100,
            header_filters=header_filters,
            show_index=True,
            sizing_mode="stretch_width",
            height=700,
        )

        return self._tab_container(table)

    @staticmethod
    def _stat_row(stats: Iterable[tuple[str, int, str]]) -> pn.viewable.Viewable:
        """Render a row of headline statistics as colored number indicators.

        Each indicator has a uniform fixed width, so that when two rows are
        stacked the items line up pairwise. The row wraps responsively, so on
        narrow screens items flow onto additional lines rather than being cut
        off.

        Args:
            stats: An iterable of ``(label, value, color)`` triples.

        Returns:
            A wrapping :class:`~panel.layout.FlexBox` of
            :class:`~panel.indicators.Number` indicators.
        """
        return pn.FlexBox(
            *[
                pn.indicators.Number(
                    name=label,
                    value=value,
                    font_size="22pt",
                    title_size="12pt",
                    default_color=color,
                    margin=(10, 10),
                    # A uniform fixed width keeps the items of stacked rows
                    # aligned with one another. Centered text keeps each value
                    # and label centered within its box.
                    width=180,
                    styles={"text-align": "center"},
                    # Render the exact value with thousands separators.
                    format="{value:,}",
                )
                for label, value, color in stats
            ],
            flex_wrap="wrap",
            # Distribute the fixed-width items across the full available width.
            justify_content="space-between",
            sizing_mode="stretch_width",
        )

    @staticmethod
    def _tab_container(*objects: Any) -> pn.viewable.Viewable:
        """Wrap a tab's contents in a consistently padded column.

        All top-level cards are expected to use ``margin=(5, 10)``, so the
        container adds a little extra space at the top to keep the contents from
        squashing against the tab strip, while keeping the left edges aligned.

        Args:
            *objects: The Panel objects making up the tab's contents.

        Returns:
            A column laying out the contents with uniform padding.
        """
        return pn.Column(
            *objects,
            margin=(10, 0, 0, 0),
            sizing_mode="stretch_width",
        )

    def _module_tree_item(
        self, module: Module, name: str | None = None, qualified_name: str = ""
    ) -> dict[str, Any]:
        """Recursively build a :class:`panel_material_ui.Tree` item for a module.

        Args:
            module: The module to render.
            name: The name under which the module appears in its parent, or
                ``None`` for the root module.
            qualified_name: The dotted path from the root to this module, used as
                the item's stable unique id.

        Returns:
            A tree-item dictionary with a stable ``id`` (the module's qualified
            path), a ``label`` (the module's name and class), optional
            ``secondary`` text (its one-line ``extra_repr``), a ``source`` button
            linking to GitHub, and nested ``items`` for its child modules.
        """
        module_class = type(module)
        class_name = module_class.__name__
        label = f"{name}: {class_name}" if name else class_name

        # A unique id is essential: many modules (e.g. the repeated decoder or
        # vision-encoder layers) are structurally identical, and without an id
        # ``Tree`` identifies items by content, which collapses duplicates and
        # breaks per-node state such as the initial expansion.
        item: dict[str, Any] = {
            "id": qualified_name or "<root>",
            "label": label,
            "icon": _module_role_icon(module_class),
            # Color-code the node by its role. ``pmui.Tree`` has no official
            # per-node color support, so this abuses the ``color`` attribute:
            # it is reflected to a ``data-color`` HTML attribute (normally used
            # to tint the selection state from a fixed palette), and passing a
            # non-palette ``module-<category>`` value turns it into a per-role
            # styling hook that carries no built-in appearance of its own.
            # ``_module_color_css`` (generated in ``init``) then colors the
            # icon and label from it. Nodes are also made non-selectable: the
            # tree is used purely for display here, and a non-palette color
            # would otherwise break the selection highlight.
            "color": _module_color_value(_module_role_category(module_class)),
            "selectable": False,
        }

        # Show the module's one-line description as secondary text.
        extra = ""
        with suppress(Exception):
            extra = module.extra_repr()
        if extra:
            item["secondary"] = extra

        # Link the node to the class's source on GitHub via a button, labelled
        # with the defining package so Transformers and PyTorch modules are easy
        # to tell apart.
        url = _github_source_url(module_class)
        if url is not None:
            item["url"] = url
            package = _source_package(module_class)
            label = f"Source ({package})" if package else "Source"
            item["buttons"] = [{"action": "source", "icon": "code", "label": label}]

        children = list(module.named_children())
        if children:
            item["items"] = [
                self._module_tree_item(
                    child,
                    child_name,
                    f"{qualified_name}.{child_name}" if qualified_name else child_name,
                )
                for child_name, child in children
            ]
            # Mark parent nodes as open so the whole tree is expanded initially.
            # ``Tree`` derives its expanded paths from each item's ``open`` flag,
            # which is more robust than passing precomputed paths.
            item["open"] = True

        return item

    @staticmethod
    def _detail_list(rows: Iterable[tuple[str, str]]) -> pn.viewable.Viewable:
        """Render label/value pairs as a neatly aligned definition list.

        Each row places a bold label on the left and its value (which may itself
        contain Markdown, e.g. links) on the right, with the columns aligned via
        a flex layout so the values line up regardless of label length.

        Args:
            rows: An iterable of ``(label, value)`` pairs.

        Returns:
            A Panel column containing one aligned row per pair.
        """
        items = [
            pn.Row(
                pmui.Typography(
                    f"**{label}**",
                    margin=(0, 10, 0, 0),
                    width=180,
                    styles={"font-size": "1rem"},
                ),
                pmui.Typography(
                    value,
                    margin=0,
                    sizing_mode="stretch_width",
                    styles={"font-size": "1rem"},
                ),
                sizing_mode="stretch_width",
                margin=(2, 10),
            )
            for label, value in rows
        ]
        return pn.Column(*items, sizing_mode="stretch_width")

    def __panel__(self) -> pn.viewable.Viewable:
        """Return the Panel object used to render this viewer.

        Returns:
            The renderable Panel layout for the model summary: a Material tab
            menu above the content of the currently selected tab.
        """
        # Pin the overall height so the container doesn't collapse and re-expand
        # while switching tabs (which caused a visible height "flash"). The
        # value accommodates the tallest tab (the 700px editors plus the menu
        # bar and padding); shorter tabs simply leave whitespace below. Vertical
        # scrolling handles any content that exceeds this height.
        return pn.Column(
            self._menu,
            *self._tabs,
            height=830,
            scroll=True,
            sizing_mode="stretch_width",
        )
