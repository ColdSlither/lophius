# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os

from datasets import load_dataset

# Defaults used when loading prompts from a Hugging Face dataset. The split
# takes only the first 100 rows of the training split so that constructing a
# ``Prompts`` from a large dataset stays fast by default; the column is the one
# most datasets use to hold their primary text field.
_DEFAULT_SPLIT = "train[:100]"
_DEFAULT_COLUMN = "text"


class Prompts:
    """A collection of text prompts loaded from a file or a dataset.

    Prompts can be sourced in one of two ways:

    * From a **local text file**, in which case each nonempty line (after
      stripping surrounding whitespace) becomes one prompt.
    * From a **Hugging Face dataset**, in which case the values of a chosen
      column across a chosen split become the prompts.

    Which source is used is decided by whether ``source`` points at an existing
    local file; see :meth:`__init__`.

    Attributes:
        source: The identifier or path the prompts were loaded from.
        split: The dataset split the prompts were loaded from, or ``None`` when
            loaded from a local file.
        column: The dataset column the prompts were taken from, or ``None`` when
            loaded from a local file.
        prompts: The loaded prompts.
    """

    source: str
    split: str | None
    column: str | None
    prompts: list[str]

    def __init__(
        self,
        source: str | os.PathLike[str],
        split: str = _DEFAULT_SPLIT,
        column: str = _DEFAULT_COLUMN,
    ) -> None:
        """Load prompts from a local text file or a Hugging Face dataset.

        If ``source`` is a path to an existing local file, the prompts are the
        nonempty lines of that file (each stripped of surrounding whitespace).
        Otherwise ``source`` is treated as a Hugging Face dataset identifier and
        the prompts are read from the given ``column`` of the given ``split``.

        Args:
            source: A path to a local text file, or a Hugging Face dataset
                identifier on the Hub.
            split: The dataset split to load. Only used when loading from a
                dataset. Defaults to the first 100 rows of the training split.
            column: The dataset column to read prompts from. Only used when
                loading from a dataset. Defaults to ``"text"``.
        """
        # Remember where the prompts came from (a local path or a dataset ID).
        self.source = os.fspath(source)

        if os.path.isfile(self.source):
            # Local file: split/column are meaningless, so record them as unset.
            self.split = None
            self.column = None
            self.prompts = self._load_from_file(self.source)
        else:
            # Hugging Face dataset: keep the split and column used so they are
            # visible via the corresponding properties.
            self.split = split
            self.column = column
            self.prompts = self._load_from_dataset(self.source, split, column)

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
            ValueError: If the dataset split does not contain ``column``.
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

        A source is considered a Hub dataset identifier when the prompts were
        not loaded from a local file (i.e. :attr:`split` is set).

        Returns:
            The URL of the dataset's page on the Hugging Face Hub, or ``None``
            if the prompts were loaded from a local file.
        """
        # Local files (where ``split`` is ``None``) have no Hub URL.
        if self.split is None:
            return None
        return f"https://huggingface.co/datasets/{self.source}"

    @property
    def is_from_file(self) -> bool:
        """Whether the prompts were loaded from a local file."""
        return self.split is None

    @property
    def num_prompts(self) -> int:
        """The number of loaded prompts."""
        return len(self.prompts)

    def __len__(self) -> int:
        """Return the number of loaded prompts."""
        return len(self.prompts)

    def __getitem__(self, index: int) -> str:
        """Return the prompt at ``index``."""
        return self.prompts[index]

    def __iter__(self):
        """Iterate over the loaded prompts."""
        return iter(self.prompts)
