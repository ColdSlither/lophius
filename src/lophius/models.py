# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
from collections import Counter
from contextlib import suppress
from typing import Any, Iterable

import panel as pn
import torch
from panel.viewable import Viewer
from torch.nn import Module, ModuleList
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

# Substrings used to heuristically classify modules by their role.
_ATTENTION_NAME_HINTS: tuple[str, ...] = ("attention", "attn")
_NORM_NAME_HINTS: tuple[str, ...] = ("norm", "layernorm", "rmsnorm")


def get_model_class(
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
    configs = PretrainedConfig.get_config_dict(pretrained_model_name_or_path)

    if any([("vision_config" in config) for config in configs]):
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
    """

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase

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
        self.model = get_model_class(pretrained_model_name_or_path).from_pretrained(
            pretrained_model_name_or_path,
            dtype="auto",
            device_map="auto",
        )

        # TODO: Why does this assignment require suppressing a warning, but the same
        #       assignment in Heretic doesn't? Ty unions "Unknown" to some imports.
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path)  # ty:ignore[invalid-assignment]

        # Fallback for tokenizers that don't declare a special pad token.
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # CRITICAL: Always use left-padding for decoder-only models during generation.
        #           Right-padding causes empty outputs because the model sees PAD tokens
        #           after the prompt and thinks the sequence is complete.
        self.tokenizer.padding_side = "left"

    @property
    def config(self) -> PretrainedConfig:
        """The configuration object of the underlying model."""
        return self.model.config

    @property
    def layers(self) -> ModuleList:
        """The list of transformer decoder layers.

        This property transparently handles both multimodal models, where the
        language layers are nested under a language sub-model, and text-only
        models, where they live directly under the base model.

        Returns:
            The ``ModuleList`` containing the model's decoder layers.
        """
        # Most multimodal models.
        with suppress(Exception):
            return self.model.model.language_model.layers

        # Text-only models.
        return self.model.model.layers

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
        """A count of parameters and buffers by their floating-point dtype.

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
        """The dtype most commonly used by the model's parameters."""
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
        """The dimensionality of the model's hidden states, if declared."""
        return getattr(self.config, "hidden_size", None)

    @property
    def num_attention_heads(self) -> int | None:
        """The number of attention heads per layer, if declared."""
        return getattr(self.config, "num_attention_heads", None)

    @property
    def num_key_value_heads(self) -> int | None:
        """The number of key/value heads per layer (for grouped-query attention)."""
        return getattr(self.config, "num_key_value_heads", None)

    @property
    def max_position_embeddings(self) -> int | None:
        """The maximum context length supported by the model, if declared."""
        return getattr(self.config, "max_position_embeddings", None)

    @property
    def is_multimodal(self) -> bool:
        """Whether the model declares a vision sub-configuration."""
        return hasattr(self.config, "vision_config")

    @property
    def tokenizer_class(self) -> type[PreTrainedTokenizerBase]:
        """The class of the tokenizer (e.g. ``LlamaTokenizerFast``)."""
        return type(self.tokenizer)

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


class ModelViewer(Viewer):
    """A Panel viewer that renders a summary of a :class:`Model`.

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
        self._layout = pn.pane.Markdown(f"## Model: `{model.model_class.__name__}`")

    def __panel__(self) -> pn.viewable.Viewable:
        """Return the Panel object used to render this viewer.

        Returns:
            The renderable Panel layout for the model summary.
        """
        return self._layout
