# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
from typing import Any, Iterable, Type

import panel as pn
from panel.viewable import Viewer
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


def get_model_class(
    pretrained_model_name_or_path: str | os.PathLike[str],
) -> Type[AutoModelForImageTextToText] | Type[AutoModelForCausalLM]:
    configs = PretrainedConfig.get_config_dict(pretrained_model_name_or_path)

    if any([("vision_config" in config) for config in configs]):
        return AutoModelForImageTextToText
    else:
        return AutoModelForCausalLM


class Model:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase

    def __init__(
        self,
        pretrained_model_name_or_path: str | os.PathLike[str],
    ):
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

    def _repr_mimebundle_(
        self,
        include: Iterable[str] | None = None,
        exclude: Iterable[str] | None = None,
    ):
        return ModelViewer(self)._repr_mimebundle_(include, exclude)


class ModelViewer(Viewer):
    model: Model

    def __init__(self, model: Model, **params: Any):
        self.model = model
        super().__init__(**params)
        self._layout = pn.pane.Markdown(f"## Model: `{model.model.__class__.__name__}`")

    def __panel__(self):
        return self._layout
