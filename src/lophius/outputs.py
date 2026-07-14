# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any, cast

import torch
from transformers.generation.utils import GenerateDecoderOnlyOutput
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from .models import Model

if TYPE_CHECKING:
    # Imported for annotations only (used in the ``_prompts`` return type, which
    # mirrors ``Model.generate``'s parameter); not needed at runtime.
    from .prompts import Prompts


class Generation:
    """The completion of a single prompt, with any captured internal signals.

    A ``Generation`` is the per-prompt unit of an :class:`Output`: it pairs one
    prompt with the text the model generated for it and, when the corresponding
    capture was requested at generation time, the internal signals produced
    along the way. Every stored tensor lives on the CPU and is detached from the
    autograd graph, so a ``Generation`` outlives the (GPU) generation call and
    can be inspected freely.

    Attributes:
        group: The label of the prompt group this prompt belonged to. The empty
            string when no prompt groups were used.
        prompt_text: The original prompt text (before chat templating).
        prompt_token_ids: The token ids of the templated prompt, with any
            left-padding removed.
        prompt_token_strings: The individual token strings of the prompt, one
            per id in :attr:`prompt_token_ids`.
        generated_text: The generated tokens decoded to text, with special
            tokens (including the end-of-sequence token) removed.
        generated_token_ids: The token ids the model generated, up to and
            including the first end-of-sequence token. Unlike
            :attr:`generated_text`, the end-of-sequence token is *retained*
            here, so the model's decision to stop is visible as an explicit
            token (and its logits are kept).
        generated_token_strings: The individual token strings of the generated
            tokens, one per id in :attr:`generated_token_ids`.
        logits: The raw per-step logits, a half-precision tensor of shape
            ``(num_generated, vocab)``, or ``None`` if logits were not captured.
        first_token_hidden_states: The hidden states of the last prompt
            position -- the representation from which the first token was
            generated -- across all layers, of shape ``(num_layers + 1,
            hidden)`` (the extra layer is the embedding output), or ``None`` if
            hidden states were not captured.
        prompt_attentions: The prompt's self-attention weights from the prefill
            step, of shape ``(num_layers, num_heads, prompt_len, prompt_len)``
            over the (unpadded) prompt positions, or ``None`` if attentions were
            not captured.
    """

    group: str
    prompt_text: str
    prompt_token_ids: list[int]
    prompt_token_strings: list[str]
    generated_text: str
    generated_token_ids: list[int]
    generated_token_strings: list[str]
    logits: torch.Tensor | None
    first_token_hidden_states: torch.Tensor | None
    prompt_attentions: torch.Tensor | None

    def __init__(
        self,
        group: str,
        prompt_text: str,
        prompt_token_ids: list[int],
        prompt_token_strings: list[str],
        generated_text: str,
        generated_token_ids: list[int],
        generated_token_strings: list[str],
        logits: torch.Tensor | None = None,
        first_token_hidden_states: torch.Tensor | None = None,
        prompt_attentions: torch.Tensor | None = None,
    ) -> None:
        """Store the completion and captured signals for a single prompt.

        This is a plain data container; instances are normally created by
        :meth:`_from_batch` rather than directly. See the class docstring for
        the meaning of each argument.
        """
        self.group = group
        self.prompt_text = prompt_text
        self.prompt_token_ids = prompt_token_ids
        self.prompt_token_strings = prompt_token_strings
        self.generated_text = generated_text
        self.generated_token_ids = generated_token_ids
        self.generated_token_strings = generated_token_strings
        self.logits = logits
        self.first_token_hidden_states = first_token_hidden_states
        self.prompt_attentions = prompt_attentions

    @property
    def num_prompt_tokens(self) -> int:
        """The number of (unpadded) prompt tokens."""
        return len(self.prompt_token_ids)

    @property
    def num_generated_tokens(self) -> int:
        """The number of tokens generated for this prompt."""
        return len(self.generated_token_ids)

    @classmethod
    def _from_batch(
        cls,
        batch: list[tuple[str, str]],
        result: GenerateDecoderOnlyOutput,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_length: int,
        tokenizer: PreTrainedTokenizerBase,
    ) -> list[Generation]:
        """Split a batched generation result into per-prompt ``Generation``s.

        The batch was left-padded before generation, so every sequence is
        right-aligned: the real prompt tokens occupy the trailing columns and
        the generated tokens begin at the shared column ``prompt_length``. This
        method undoes the padding and the batching, producing one
        :class:`Generation` per prompt with its signals sliced out and moved to
        the CPU.

        Args:
            batch: The ``(group, prompt)`` pairs generated for, in batch order.
            result: The object returned by ``generate`` with
                ``return_dict_in_generate=True``.
            input_ids: The (left-padded) prompt token ids of shape
                ``(batch, prompt_length)``.
            attention_mask: The prompt attention mask of the same shape, with
                ``0`` marking padding positions.
            prompt_length: The number of prompt columns (shared by the batch).
            tokenizer: The tokenizer, used to decode tokens and text.

        Returns:
            One :class:`Generation` per prompt in ``batch``, in order.
        """
        # The end-of-sequence ids, used to trim each generated sequence. A
        # tokenizer may define one id or several (some models have multiple stop
        # tokens); normalize both to a set for uniform membership tests.
        eos = tokenizer.eos_token_id
        if eos is None:
            eos_ids: set[int] = set()
        elif isinstance(eos, (list, tuple)):
            eos_ids = {int(token_id) for token_id in eos}
        else:
            eos_ids = {int(eos)}

        generations: list[Generation] = []
        for index, (group, prompt_text) in enumerate(batch):
            # The real prompt tokens are the trailing (unpadded) columns; under
            # left-padding the number of real tokens is the mask's sum and they
            # sit at the end, so slicing from ``prompt_length - num_real`` drops
            # the leading pad columns.
            num_real = int(attention_mask[index].sum().item())
            prompt_start = prompt_length - num_real
            prompt_ids = input_ids[index, prompt_start:].tolist()

            # The generated tokens follow the shared prompt columns. Batched
            # generation pads every sequence that stopped early out to the
            # longest one, so trim at (and including) the first end-of-sequence
            # token to drop that trailing padding, leaving just the tokens this
            # prompt actually produced. Cutting at the *first* such token is
            # also correct when the pad token equals the end-of-sequence token.
            # If none is present (generation hit its length cap) the whole
            # sequence is kept.
            full_generated = result.sequences[index, prompt_length:].tolist()
            generated_ids = full_generated
            for position, token_id in enumerate(full_generated):
                if token_id in eos_ids:
                    generated_ids = full_generated[: position + 1]
                    break
            num_generated = len(generated_ids)

            prompt_strings = cast(
                list[str], tokenizer.convert_ids_to_tokens(prompt_ids)
            )
            generated_strings = cast(
                list[str], tokenizer.convert_ids_to_tokens(generated_ids)
            )
            # ``decode`` is typed as returning ``str | list[str]`` (its
            # overloads don't narrow on a flat id list), so cast to ``str``.
            generated_text = cast(
                str, tokenizer.decode(generated_ids, skip_special_tokens=True)
            )

            # Each signal is present exactly when it was requested: the
            # corresponding ``output_*`` was passed to ``generate`` only then,
            # so the attribute being set is a sufficient (and self-describing)
            # guard -- no separate "was it requested" flag is needed.

            # Logits: ``result.logits`` is a tuple with one ``(batch, vocab)``
            # tensor per generation step (generated tokens only -- prompt
            # positions are not exposed), so step ``t`` aligns with generated
            # token ``t``. Gather this sequence's row across its first
            # ``num_generated`` steps (a sequence that stopped early has fewer
            # real steps than the batch) into ``(num_generated, vocab)``.
            logits = None
            if num_generated and result.logits:
                logits = torch.stack(
                    [
                        result.logits[step][index].to(torch.float16).cpu()
                        for step in range(num_generated)
                    ]
                )

            # Hidden states: the first-token representation is the last prompt
            # position of the prefill step (step 0), whose per-layer tensors are
            # ``(batch, prompt_length, hidden)`` -- unlike logits, these do
            # include the prompt positions. Under left-padding the last column
            # (``-1``) is a real token for every sequence, so it is taken
            # uniformly. Stacking over the layer tuple (which includes the
            # embedding output as layer 0) yields ``(num_layers + 1, hidden)``.
            hidden_states = None
            if result.hidden_states:
                prefill = result.hidden_states[0]
                hidden_states = torch.stack(
                    [layer[index, -1].to(torch.float16).cpu() for layer in prefill]
                )

            # Attentions: the prefill step (step 0) holds each layer's attention
            # over the whole prompt, ``(batch, heads, prompt_length,
            # prompt_length)``. Slicing off the leading pad rows (queries) and
            # columns (keys) from ``prompt_start`` leaves the attention among
            # the real prompt tokens, stacked over layers into
            # ``(num_layers, num_heads, prompt_len, prompt_len)``.
            attentions = None
            if result.attentions:
                prefill_attn = result.attentions[0]
                attentions = torch.stack(
                    [
                        layer[index, :, prompt_start:, prompt_start:]
                        .to(torch.float16)
                        .cpu()
                        for layer in prefill_attn
                    ]
                )

            generations.append(
                cls(
                    group=group,
                    prompt_text=prompt_text,
                    prompt_token_ids=prompt_ids,
                    prompt_token_strings=prompt_strings,
                    generated_text=generated_text,
                    generated_token_ids=generated_ids,
                    generated_token_strings=generated_strings,
                    logits=logits,
                    first_token_hidden_states=hidden_states,
                    prompt_attentions=attentions,
                )
            )

        return generations


class Output:
    """The result of generating for one or many prompts with a single model.

    An ``Output`` bundles the model that produced it, the settings it was
    produced with, and one :class:`Generation` per prompt. It holds a reference
    back to its :class:`Model`, so the viewer can surface live model details
    (source, tokenizer, architecture) without duplicating them here; the
    settings that describe *this* generation specifically (system prompt,
    generation kwargs, and which signals were captured) are snapshotted so they
    remain accurate even if the model is later reloaded.

    Attributes:
        model: The model that produced these generations.
        generations: One :class:`Generation` per prompt, in the order the
            prompts were given (grouped by prompt group).
        system_prompt: The system prompt applied to every prompt, if any.
        has_logits: Whether logits were captured.
        has_hidden_states: Whether hidden states were captured.
        has_attentions: Whether attentions were captured.
        generation_kwargs: The resolved keyword arguments passed to ``generate``.
        batch_size: The batch size used (the discovered size when it was found
            automatically), or ``None`` if generation processed everything in a
            single batch.
    """

    model: Model
    generations: list[Generation]
    system_prompt: str | None
    has_logits: bool
    has_hidden_states: bool
    has_attentions: bool
    generation_kwargs: dict[str, Any]
    batch_size: int | None

    def __init__(
        self,
        model: Model,
        generations: list[Generation],
        system_prompt: str | None = None,
        has_logits: bool = False,
        has_hidden_states: bool = False,
        has_attentions: bool = False,
        generation_kwargs: dict[str, Any] | None = None,
        batch_size: int | None = None,
    ) -> None:
        """Store the generations and the settings they were produced with.

        This is normally created by :meth:`Model.generate` rather than directly.
        See the class docstring for the meaning of each argument.
        """
        self.model = model
        self.generations = generations
        self.system_prompt = system_prompt
        self.has_logits = has_logits
        self.has_hidden_states = has_hidden_states
        self.has_attentions = has_attentions
        self.generation_kwargs = dict(generation_kwargs) if generation_kwargs else {}
        self.batch_size = batch_size

        # The current hidden-state selection made in the viewer's Hidden States
        # tab, as ``(generation_indices, layer_row)``, or ``None`` when nothing
        # is selected. Set by the viewer as the user selects points (see
        # :meth:`_set_hidden_state_selection`) and read back by
        # :attr:`selected_hidden_states`, so a visual selection can be pulled
        # into code.
        self._hidden_state_selection: tuple[list[int], int] | None = None

    @property
    def groups(self) -> list[str]:
        """The distinct prompt-group labels, in first-seen order.

        When no prompt groups were used every generation shares the implicit
        empty label, so this is simply ``[""]``.
        """
        seen: dict[str, None] = {}
        for generation in self.generations:
            seen.setdefault(generation.group, None)
        return list(seen)

    def group(self, label: str) -> list[Generation]:
        """Return the generations belonging to a prompt group.

        Args:
            label: The prompt-group label to select (the empty string selects
                the implicit group used when no groups were given).

        Returns:
            The generations whose group is ``label``, in order.
        """
        return [
            generation for generation in self.generations if generation.group == label
        ]

    @property
    def selected_hidden_states(self) -> torch.Tensor | None:
        """The hidden-state vectors currently selected in the viewer.

        When points are selected in the Hidden States tab's scatter plot (by
        dragging a selection box), this returns their first-token hidden states
        at the layer currently displayed, stacked into a ``(num_selected,
        hidden)`` tensor -- letting a visual selection be pulled straight into
        code (e.g. assigned to a variable in another notebook cell). The rows
        are in prompt order, and the layer is whichever the plot currently
        shows.

        Returns:
            A ``(num_selected, hidden)`` tensor of the selected layer's hidden
            states, or ``None`` if no points are selected (or hidden states
            were never captured).
        """
        if self._hidden_state_selection is None:
            return None
        indices, layer_row = self._hidden_state_selection
        if not indices:
            return None
        # A selection is only ever recorded from the Hidden States tab, which
        # exists only when hidden states were captured, so
        # ``first_token_hidden_states`` is present on every generation.
        return torch.stack(
            [
                cast(
                    torch.Tensor,
                    self.generations[index].first_token_hidden_states,
                )[layer_row]
                for index in indices
            ]
        )

    def _set_hidden_state_selection(
        self, indices: list[int] | None, layer_row: int
    ) -> None:
        """Record the current hidden-state selection made in the viewer.

        Called by the Hidden States tab as the user selects (or clears) points,
        so :attr:`selected_hidden_states` reflects the live selection. Passing
        an empty or ``None`` ``indices`` clears the selection.

        Args:
            indices: The indices of the selected generations (prompt order), or
                ``None``/empty to clear the selection.
            layer_row: The hidden-state tensor row (layer) currently displayed.
        """
        self._hidden_state_selection = (indices, layer_row) if indices else None

    def __len__(self) -> int:
        """Return the number of generations (one per prompt)."""
        return len(self.generations)

    def __getitem__(self, index: int) -> Generation:
        """Return the generation at ``index``."""
        return self.generations[index]

    def __iter__(self) -> Iterator[Generation]:
        """Iterate over the generations, in order."""
        return iter(self.generations)

    def _prompts(
        self,
    ) -> str | list[str] | Prompts | dict[str, str | list[str] | Prompts]:
        """Reconstruct the ``prompts`` argument that produced these generations.

        The generations retain each prompt's text and group in their original
        order (and, since generation groups prompts contiguously by group, that
        order round-trips faithfully). This rebuilds the value in the form
        :meth:`Model.generate` accepts: a plain list when there are no groups
        (the single implicit empty group), or a ``dict`` mapping each group
        label to its prompts otherwise.

        The return type mirrors :meth:`Model.generate`'s ``prompts`` parameter
        so the result can be fed straight back to it. (The ``str`` and
        ``Prompts`` union members are never actually produced here; they are
        included only to match that wider parameter type, since ``dict`` is
        invariant in its value type.)

        Returns:
            The prompts as a list (ungrouped) or a group-label-to-prompts dict.
        """
        groups = self.groups
        if groups == [""]:
            return [generation.prompt_text for generation in self.generations]
        grouped: dict[str, str | list[str] | Prompts] = {
            label: [generation.prompt_text for generation in self.group(label)]
            for label in groups
        }
        return grouped

    def _capture_signal(self, signal: str) -> None:
        """Re-run generation to capture a missing signal and splice it in.

        Re-runs generation for the same prompts with *only* the named signal
        requested (keeping generation cheap and memory-light), then splices the
        freshly captured tensors into the existing :class:`Generation`
        objects -- leaving any already-captured signals untouched.

        The original :attr:`generation_kwargs` and :attr:`batch_size` are
        reused so that, together with the fixed seed in :meth:`Model.generate`,
        the re-run reproduces the exact same completions -- which matters for
        logits, indexed by generated token, so the spliced tensors line up
        position for position. (Hidden states and attentions are prompt-only, so
        :meth:`Model.generate` captures them in its own single-token prefill
        pass, making this re-run cheap for them regardless of completion
        length.)

        Args:
            signal: Which signal to capture: ``"logits"``, ``"hidden_states"``,
                or ``"attentions"``.
        """
        # Re-run requesting only this signal, at the original batch size so the
        # deterministic completions are reproduced exactly (a different batch
        # size could change sampling and misalign a logits splice).
        fresh_output = self.model.generate(
            self._prompts(),
            system_prompt=self.system_prompt,
            return_logits=signal == "logits",
            return_hidden_states=signal == "hidden_states",
            return_attentions=signal == "attentions",
            batch_size=self.batch_size,
            generation_kwargs=self.generation_kwargs,
        )

        # Splice the newly captured tensor into each existing generation,
        # position-aligned by the reproduced completions, and record that the
        # signal is now present.
        for existing, fresh in zip(self.generations, fresh_output.generations):
            if signal == "logits":
                existing.logits = fresh.logits
            elif signal == "hidden_states":
                existing.first_token_hidden_states = fresh.first_token_hidden_states
            elif signal == "attentions":
                existing.prompt_attentions = fresh.prompt_attentions

        if signal == "logits":
            self.has_logits = True
        elif signal == "hidden_states":
            self.has_hidden_states = True
        elif signal == "attentions":
            self.has_attentions = True

    def _repr_mimebundle_(
        self,
        include: Iterable[str] | None = None,
        exclude: Iterable[str] | None = None,
    ) -> Any:
        """Render a rich representation of the output for notebook environments.

        Args:
            include: MIME types to include in the bundle.
            exclude: MIME types to exclude from the bundle.

        Returns:
            The MIME bundle produced by the associated :class:`OutputViewer`.
        """
        # Imported lazily to break the circular import: ``outputs_ui`` imports
        # ``Output`` from this module for its type annotations.
        from .outputs_ui import OutputViewer

        return OutputViewer(self)._repr_mimebundle_(include, exclude)
