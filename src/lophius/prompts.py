# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Collections of text prompts to generate for.

This module defines [`Prompts`][lophius.prompts.Prompts], a collection of prompts
loaded from a local file, a Hugging Face dataset, or an explicit list. Each
prompt carries an *active* flag, so a subset of a larger collection can be
selected (interactively in a notebook or in code) and handed to
[`Model.generate`][lophius.models.Model.generate].
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from typing import Any, overload

from datasets import load_dataset

# Defaults used when loading prompts from a Hugging Face dataset. The split
# takes only the first 100 rows of the training split so that constructing a
# ``Prompts`` from a large dataset stays fast by default; the column is the one
# most datasets use to hold their primary text field.
_DEFAULT_SPLIT = "train[:100]"
_DEFAULT_COLUMN = "text"


class Prompts:
    """A collection of text prompts loaded from a file, a dataset, or a list.

    Prompts can be sourced in one of three ways:

    * From a **local text file**, in which case each nonempty line (after
      stripping surrounding whitespace) becomes one prompt.
    * From a **Hugging Face dataset**, in which case the values of a chosen
      column across a chosen split become the prompts.
    * From an **explicit list**, either of plain strings or of
      `(prompt, active)` tuples, which is used as-is.

    Which source is used is decided by the type and value of `source`; see below.

    Each prompt additionally carries an *active* flag. All prompts are active by
    default. Iterating over the collection yields only the active prompts, and
    the flags are preserved when the collection is sliced.

    Attributes:
        source: The identifier or path the prompts were loaded from, or `None`
            when constructed from an explicit list of strings.
        split: The dataset split the prompts were loaded from, or `None` when
            not loaded from a dataset.
        column: The dataset column the prompts were taken from, or `None` when
            not loaded from a dataset.
    """

    source: str | None
    split: str | None
    column: str | None
    # Each prompt paired with its active flag, so a prompt and its flag can
    # never fall out of sync.
    _prompts: list[tuple[str, bool]]

    def __init__(
        self,
        source: str | os.PathLike[str] | list[str] | list[tuple[str, bool]],
        split: str = _DEFAULT_SPLIT,
        column: str = _DEFAULT_COLUMN,
    ) -> None:
        """Load prompts from a file, a Hugging Face dataset, or a list.

        The source is interpreted as follows:

        * If `source` is a list, it is used directly as the prompts. Its items
          may be plain strings or `(prompt, active)` tuples; plain strings
          default to active.
        * Otherwise, if `source` is a path to an existing local file, the
          prompts are the nonempty lines of that file (each stripped of
          surrounding whitespace).
        * Otherwise, `source` is treated as a Hugging Face dataset identifier
          and the prompts are read from the given `column` of the given
          `split`.

        Prompts loaded from a file or dataset, and those given as plain strings,
        start out active; prompts given as `(prompt, active)` tuples use the
        flag from the tuple.

        Args:
            source: An explicit list of prompts (plain strings or
                `(prompt, active)` tuples), a path to a local text file, or a
                Hugging Face dataset identifier on the Hub.
            split: The dataset split to load. Only used when loading from a
                dataset. Defaults to the first 100 rows of the training split.
            column: The dataset column to read prompts from. Only used when
                loading from a dataset. Defaults to `"text"`.
        """
        if isinstance(source, list):
            # Explicit list of prompts: there is no path or dataset, so the
            # source and dataset metadata are recorded as unset.
            self.source = None
            self.split = None
            self.column = None
            # Items may be plain strings (active by default) or
            # ``(prompt, active)`` tuples. Coerce each into a ``(str, bool)``
            # pair so the element type is unambiguous.
            self._prompts = []
            for item in source:
                if isinstance(item, tuple):
                    prompt, active = item
                else:
                    prompt, active = item, True
                self._prompts.append((str(prompt), bool(active)))
            return

        # Remember where the prompts came from (a local path or a dataset ID).
        self.source = os.fspath(source)

        if os.path.isfile(self.source):
            # Local file: split/column are meaningless, so record them as unset.
            self.split = None
            self.column = None
            texts = self._load_from_file(self.source)
        else:
            # Hugging Face dataset: keep the split and column used so they are
            # visible via the corresponding properties.
            self.split = split
            self.column = column
            texts = self._load_from_dataset(self.source, split, column)

        # Every prompt loaded from a file or dataset starts out active.
        self._prompts = [(text, True) for text in texts]

    @staticmethod
    def _load_from_file(path: str) -> list[str]:
        """Load prompts from a local text file.

        Args:
            path: The path to the text file to read.

        Returns:
            The nonempty lines of the file, each stripped of surrounding
                whitespace, in file order.
        """
        with open(path, encoding="utf-8") as file:
            # Keep only nonempty lines after stripping surrounding whitespace,
            # so blank separator lines don't turn into empty prompts.
            return [stripped for line in file if (stripped := line.strip())]

    @staticmethod
    def _load_from_dataset(source: str, split: str, column: str) -> list[str]:
        """Load prompts from a column of a Hugging Face dataset split.

        Args:
            source: The dataset identifier on the Hugging Face Hub.
            split: The dataset split to load.
            column: The column to read prompts from.

        Returns:
            The column's values as strings, with empty or missing values
                skipped, in dataset order.

        Raises:
            ValueError: If the dataset split does not contain `column`.
        """
        dataset = load_dataset(source, split=split)

        if column not in dataset.column_names:
            raise ValueError(
                f"The dataset '{source}' (split '{split}') has no column "
                f"'{column}'. Available columns: {dataset.column_names}."
            )

        prompts: list[str] = []
        for value in dataset[column]:
            # Skip missing values, and coerce everything else to a string so
            # non-text columns still yield usable prompts. Blank values are
            # dropped to mirror the local-file behavior.
            if value is None:
                continue
            text = str(value).strip()
            if text:
                prompts.append(text)
        return prompts

    @property
    def source_url(self) -> str | None:
        """The Hugging Face Hub URL the prompts were loaded from, if applicable.

        A source has a Hub URL only when the prompts were loaded from a dataset
        (i.e. `split` is set).

        Returns:
            The URL of the dataset's page on the Hugging Face Hub, or `None`
                if the prompts were loaded from a local file or an explicit list.
        """
        # Only dataset-sourced prompts (where ``split`` is set) have a Hub URL.
        if self.split is None:
            return None
        return f"https://huggingface.co/datasets/{self.source}"

    @property
    def is_from_file(self) -> bool:
        """Whether the prompts were loaded from a local file."""
        # File-sourced prompts have a path but no dataset split.
        return self.source is not None and self.split is None

    @property
    def is_from_dataset(self) -> bool:
        """Whether the prompts were loaded from a Hugging Face dataset."""
        return self.split is not None

    @property
    def prompts(self) -> list[str]:
        """All prompts, regardless of their active flag, in order."""
        return [prompt for prompt, _active in self._prompts]

    @property
    def active_prompts(self) -> list[str]:
        """The active prompts, in order."""
        return [prompt for prompt, active in self._prompts if active]

    @property
    def inactive_prompts(self) -> list[str]:
        """The inactive prompts, in order."""
        return [prompt for prompt, active in self._prompts if not active]

    @property
    def flagged_prompts(self) -> list[tuple[str, bool]]:
        """Each prompt paired with its active flag, in order.

        Returns:
            A list of `(prompt, active)` tuples, one per prompt.
        """
        return list(self._prompts)

    @property
    def num_prompts(self) -> int:
        """The total number of prompts, regardless of their active flag."""
        return len(self._prompts)

    @property
    def num_active_prompts(self) -> int:
        """The number of active prompts."""
        return sum(active for _prompt, active in self._prompts)

    def set_active(self, index: int, active: bool) -> None:
        """Set whether the prompt at `index` is active.

        Args:
            index: The position of the prompt whose flag should be changed.
            active: The new active flag.
        """
        # Tuples are immutable, so replace the pair rather than mutating it,
        # preserving the prompt string and updating only its flag.
        prompt, _active = self._prompts[index]
        self._prompts[index] = (prompt, bool(active))

    def set_prompt(self, index: int, prompt: str) -> None:
        """Set the text of the prompt at `index`.

        Args:
            index: The position of the prompt whose text should be changed.
            prompt: The new prompt text.
        """
        # Tuples are immutable, so replace the pair rather than mutating it,
        # preserving the active flag and updating only the text.
        _prompt, active = self._prompts[index]
        self._prompts[index] = (str(prompt), active)

    def __len__(self) -> int:
        """Return the total number of prompts, regardless of their active flag."""
        return len(self._prompts)

    def __repr__(self) -> str:
        """Return a concise representation showing the source and prompt count."""
        origin = self.source if self.source is not None else "list"
        return (
            f"{type(self).__name__}({origin!r}, "
            f"num_prompts={self.num_prompts}, "
            f"num_active_prompts={self.num_active_prompts})"
        )

    @overload
    def __getitem__(self, index: int) -> str: ...

    @overload
    def __getitem__(self, index: slice) -> Prompts: ...

    def __getitem__(self, index: int | slice) -> str | Prompts:
        """Return the prompt at an index, or a sub-collection for a slice.

        Indexing with a single integer returns the corresponding prompt string.
        Indexing with a slice returns a new [`Prompts`][lophius.prompts.Prompts]
        holding the selected prompts, preserving each prompt's active flag.

        Args:
            index: An integer index or a slice.

        Returns:
            The prompt at `index` for an integer, or a new
                [`Prompts`][lophius.prompts.Prompts] for a slice.
        """
        if isinstance(index, slice):
            # Reconstruct from the ``(prompt, active)`` pairs so the sliced
            # prompts keep their active flags.
            return Prompts(self._prompts[index])
        prompt, _active = self._prompts[index]
        return prompt

    def __iter__(self) -> Iterator[str]:
        """Iterate over the active prompts, in order."""
        return iter(self.active_prompts)

    def _repr_mimebundle_(
        self,
        include: Iterable[str] | None = None,
        exclude: Iterable[str] | None = None,
    ) -> Any:
        """Render a rich representation of the prompts for notebook environments.

        Args:
            include: MIME types to include in the bundle.
            exclude: MIME types to exclude from the bundle.

        Returns:
            The MIME bundle produced by the associated
                [`PromptsViewer`][lophius.prompts_ui.PromptsViewer].
        """
        # Imported lazily to break the circular import: ``prompts_ui`` imports
        # ``Prompts`` from this module for its type annotations.
        from .prompts_ui import PromptsViewer

        return PromptsViewer(self)._repr_mimebundle_(include, exclude)
