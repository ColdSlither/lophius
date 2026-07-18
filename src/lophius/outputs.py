# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any, cast, overload

import torch
from transformers.generation.logits_process import LogitsProcessor
from transformers.generation.utils import GenerateDecoderOnlyOutput
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from .models import Model

if TYPE_CHECKING:
    # Imported for annotations only (used in the ``_prompts`` return type, which
    # mirrors ``Model.generate``'s parameter); not needed at runtime.
    from .prompts import Prompts


class _TopLogitsCapturer(LogitsProcessor):
    """A logits processor that captures per-step top-k logit data.

    Injected at the *front* of the logits-processor chain during generation, so
    it sees each step's **raw** logits (before any temperature/top-p/top-k
    warping). For every step it records, for the whole batch, the top-``k``
    token ids, their raw logits, and their full-vocabulary softmax
    probabilities, plus the full-vocabulary entropy of the distribution -- then
    returns the logits unchanged, so generation is entirely unaffected.

    Capturing here (rather than via ``generate``'s ``output_logits``) is what
    makes storing logits cheap: ``output_logits`` would retain every step's full
    ``(batch, vocab)`` tensor, whereas this keeps only the top ``k`` per step
    and moves it straight to the CPU, so the vocabulary-sized tensors never
    accumulate on the GPU. The probabilities are stored directly because they
    cannot be recovered from truncated logits (the softmax normalizer needs the
    whole vocabulary), and the entropy is computed over the full distribution
    before truncation so it reflects the model's true uncertainty.

    The chosen token is not known here (it is selected later, after the whole
    processor chain), so it is captured only when it happens to fall within the
    top ``k`` -- essentially always under greedy decoding.

    Attributes:
        top_token_ids: Per-step ids of the top-k tokens, each ``(batch, k)`` on
            the CPU.
        top_logits: Per-step raw logits of those tokens, each ``(batch, k)`` on
            the CPU.
        top_probs: Per-step probabilities of those tokens, each ``(batch, k)``
            on the CPU.
        entropy: Per-step full-vocabulary entropy, each ``(batch,)`` on the CPU.
    """

    def __init__(self, k: int) -> None:
        """Initialize the capturer.

        Args:
            k: The number of highest-logit tokens to keep per step.
        """
        self.k = k
        self.top_token_ids: list[torch.Tensor] = []
        self.top_logits: list[torch.Tensor] = []
        self.top_probs: list[torch.Tensor] = []
        self.entropy: list[torch.Tensor] = []

    def __repr__(self) -> str:
        """Return a concise representation showing the capture width and progress."""
        return f"{type(self).__name__}(k={self.k}, num_steps={len(self.top_token_ids)})"

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        """Capture this step's top-k data and return the logits unchanged.

        Args:
            input_ids: The sequences so far (unused).
            scores: The raw logits for this step, of shape ``(batch, vocab)``.

        Returns:
            ``scores`` unchanged.
        """
        # Cap k at the vocabulary size (tiny vocabularies, or an over-large k).
        k = min(self.k, scores.shape[-1])

        # Full-vocabulary softmax, used for both the stored probabilities and
        # the entropy. Done in the logits' dtype (float32 here, as ``generate``
        # upcasts before the processor chain).
        log_probs = torch.log_softmax(scores, dim=-1)
        probs = log_probs.exp()

        # Full-vocabulary entropy (in nats): ``-sum(p * log p)``.
        entropy = -(probs * log_probs).sum(dim=-1)

        # The top-k tokens by logit. ``topk`` on the logits and on the
        # probabilities would give the same ordering (softmax is monotonic), so
        # gather the probabilities at the same indices to stay consistent.
        top_logits, top_ids = scores.topk(k, dim=-1)
        top_probs = probs.gather(dim=-1, index=top_ids)

        # Move the (small) captured tensors to the CPU immediately, so the
        # vocabulary-sized work stays transient on the GPU and only the compact
        # top-k accumulates (on the CPU) across steps.
        self.top_token_ids.append(top_ids.cpu())
        self.top_logits.append(top_logits.to(torch.float16).cpu())
        self.top_probs.append(top_probs.to(torch.float16).cpu())
        self.entropy.append(entropy.to(torch.float16).cpu())

        return scores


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
        top_token_ids: For each generated position, the ids of the tokens with
            the highest logits, of shape ``(num_generated, k)``, or ``None`` if
            logits were not captured. The full vocabulary is truncated to the
            top ``k`` at generation time to keep memory small (see
            :meth:`Model.generate`'s ``top_logits``). The chosen token is only
            present when it falls within the top ``k`` (essentially always under
            greedy decoding); when it does not, it is simply absent.
        top_logits: The raw logits of the tokens in :attr:`top_token_ids`, of
            shape ``(num_generated, k)``, or ``None`` if not captured.
        top_probs: The full-vocabulary softmax probabilities of the tokens in
            :attr:`top_token_ids`, of shape ``(num_generated, k)``, or ``None``
            if not captured. Stored directly (rather than recovered from the
            truncated logits, which is impossible without the full normalizer)
            so the true probabilities are preserved.
        entropy: The full-vocabulary entropy (in nats) of each generated
            position's probability distribution, of shape ``(num_generated,)``,
            or ``None`` if not captured. Computed over the whole distribution
            before truncation, so it reflects the model's true uncertainty.
        first_token_hidden_states: The hidden states of the last prompt
            position -- the representation from which the first token was
            generated -- across all layers, of shape ``(num_layers + 1,
            hidden)`` (the extra layer is the embedding output), or ``None`` if
            hidden states were not captured.
        prompt_attentions: The prompt's self-attention weights from the prefill
            step: a list with one entry per *attention* layer, each a tensor of
            shape ``(num_heads, prompt_len, prompt_len)`` over the (unpadded)
            prompt positions. Stored per-layer (not stacked) because layers may
            differ in head count. Only attention-bearing layers appear, in
            order; the corresponding true layer numbers are in
            :attr:`attention_layer_indices`. ``None`` if attentions were not
            captured.
        attention_layer_indices: The zero-based decoder-layer index of each
            entry in :attr:`prompt_attentions`, so a hybrid model's attentions
            can be labeled with their real layer numbers. ``None`` if attentions
            were not captured.
    """

    group: str
    prompt_text: str
    prompt_token_ids: list[int]
    prompt_token_strings: list[str]
    generated_text: str
    generated_token_ids: list[int]
    generated_token_strings: list[str]
    top_token_ids: torch.Tensor | None
    top_logits: torch.Tensor | None
    top_probs: torch.Tensor | None
    entropy: torch.Tensor | None
    first_token_hidden_states: torch.Tensor | None
    prompt_attentions: list[torch.Tensor] | None
    attention_layer_indices: list[int] | None

    def __init__(
        self,
        group: str,
        prompt_text: str,
        prompt_token_ids: list[int],
        prompt_token_strings: list[str],
        generated_text: str,
        generated_token_ids: list[int],
        generated_token_strings: list[str],
        top_token_ids: torch.Tensor | None = None,
        top_logits: torch.Tensor | None = None,
        top_probs: torch.Tensor | None = None,
        entropy: torch.Tensor | None = None,
        first_token_hidden_states: torch.Tensor | None = None,
        prompt_attentions: list[torch.Tensor] | None = None,
        attention_layer_indices: list[int] | None = None,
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
        self.top_token_ids = top_token_ids
        self.top_logits = top_logits
        self.top_probs = top_probs
        self.entropy = entropy
        self.first_token_hidden_states = first_token_hidden_states
        self.prompt_attentions = prompt_attentions
        self.attention_layer_indices = attention_layer_indices

    def __repr__(self) -> str:
        """Return a concise representation showing the group and text lengths."""
        return (
            f"{type(self).__name__}(group={self.group!r}, "
            f"num_prompt_tokens={self.num_prompt_tokens}, "
            f"num_generated_tokens={self.num_generated_tokens})"
        )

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
        attention_layer_indices: list[int],
        logits_capturer: _TopLogitsCapturer | None = None,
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
            attention_layer_indices: The decoder-layer index of each captured
                attention layer, mapping the compact captured attentions back to
                their true layer positions.
            logits_capturer: The processor that captured per-step top-k logit
                data during generation, or ``None`` if logits were not captured.

        Returns:
            One :class:`Generation` per prompt in ``batch``, in order.
        """
        # Stack each per-step captured buffer into a single tensor indexed by
        # ``[step, batch, k]`` (or ``[step, batch]`` for entropy), so a
        # sequence's data is a simple slice below. Done once for the batch, and
        # bundled as one value so a single ``None`` check narrows all four.
        captured: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None
        if logits_capturer is not None and logits_capturer.top_token_ids:
            captured = (
                torch.stack(logits_capturer.top_token_ids),
                torch.stack(logits_capturer.top_logits),
                torch.stack(logits_capturer.top_probs),
                torch.stack(logits_capturer.entropy),
            )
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

            # Each signal is present exactly when it was requested, so the
            # source being set is a sufficient (and self-describing) guard -- no
            # separate "was it requested" flag is needed.

            # Logits: the capturer recorded one ``(batch, k)`` row per
            # generation step (generated tokens only, so step ``t`` aligns with
            # generated token ``t``). Slice this sequence's column across its
            # first ``num_generated`` steps into ``(num_generated, k)`` (a
            # sequence that stopped early has fewer real steps than the batch),
            # and the entropy into ``(num_generated,)``.
            top_token_ids = top_logits = top_probs = entropy = None
            if num_generated and captured is not None:
                cap_ids, cap_logits, cap_probs, cap_entropy = captured
                top_token_ids = cap_ids[:num_generated, index]
                top_logits = cap_logits[:num_generated, index]
                top_probs = cap_probs[:num_generated, index]
                entropy = cap_entropy[:num_generated, index]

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

            # Attentions: the prefill step (step 0) holds each attention layer's
            # attention over the whole prompt, ``(batch, heads, prompt_length,
            # prompt_length)``. Slicing off the leading pad rows (queries) and
            # columns (keys) from ``prompt_start`` leaves the attention among
            # the real prompt tokens. Kept as a per-layer list (one
            # ``(num_heads, prompt_len, prompt_len)`` tensor each) since layers
            # may differ in head count. Only attention-bearing layers are
            # captured, in order, so ``attention_layer_indices`` records their
            # true layer positions.
            attentions = None
            layer_indices = None
            if result.attentions:
                prefill_attn = result.attentions[0]
                attentions = [
                    layer[index, :, prompt_start:, prompt_start:]
                    .to(torch.float16)
                    .cpu()
                    for layer in prefill_attn
                ]
                layer_indices = list(attention_layer_indices)

            generations.append(
                cls(
                    group=group,
                    prompt_text=prompt_text,
                    prompt_token_ids=prompt_ids,
                    prompt_token_strings=prompt_strings,
                    generated_text=generated_text,
                    generated_token_ids=generated_ids,
                    generated_token_strings=generated_strings,
                    top_token_ids=top_token_ids,
                    top_logits=top_logits,
                    top_probs=top_probs,
                    entropy=entropy,
                    first_token_hidden_states=hidden_states,
                    prompt_attentions=attentions,
                    attention_layer_indices=layer_indices,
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
        top_logits: The number of highest-logit tokens kept per generated
            position when logits were captured.
    """

    model: Model
    generations: list[Generation]
    system_prompt: str | None
    has_logits: bool
    has_hidden_states: bool
    has_attentions: bool
    generation_kwargs: dict[str, Any]
    batch_size: int | None
    top_logits: int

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
        top_logits: int = 100,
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
        self.top_logits = top_logits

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

    def __repr__(self) -> str:
        """Return a concise representation showing the model and captured signals."""
        return (
            f"{type(self).__name__}(model={self.model!r}, "
            f"num_generations={len(self.generations)}, "
            f"has_logits={self.has_logits}, "
            f"has_hidden_states={self.has_hidden_states}, "
            f"has_attentions={self.has_attentions})"
        )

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
            top_logits=self.top_logits,
        )

        # Splice the newly captured tensor into each existing generation,
        # position-aligned by the reproduced completions, and record that the
        # signal is now present.
        for existing, fresh in zip(self.generations, fresh_output.generations):
            if signal == "logits":
                existing.top_token_ids = fresh.top_token_ids
                existing.top_logits = fresh.top_logits
                existing.top_probs = fresh.top_probs
                existing.entropy = fresh.entropy
            elif signal == "hidden_states":
                existing.first_token_hidden_states = fresh.first_token_hidden_states
            elif signal == "attentions":
                existing.prompt_attentions = fresh.prompt_attentions
                existing.attention_layer_indices = fresh.attention_layer_indices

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


class Outputs:
    """A wrapper around multiple :class:`Output` objects.

    An ``Outputs`` object holds a collection of outputs and exists to display
    and compare them together. It is the multi-model analogue of an
    :class:`Output`: :meth:`Models.generate` produces one, collecting the
    :class:`Output` of every model for the same prompts and settings so the
    per-model results can be viewed side by side.

    Unlike :class:`Models`, this performs no loading or processing: it simply
    wraps an already-produced list of :class:`Output` objects.

    Attributes:
        outputs: The wrapped outputs.
    """

    outputs: list[Output]

    def __init__(self, outputs: list[Output]) -> None:
        """Wrap a list of outputs.

        Args:
            outputs: The outputs to wrap, in order (typically one per model, as
                produced by :meth:`Models.generate`).

        Raises:
            ValueError: If ``outputs`` is empty, since an ``Outputs`` collection
                must contain at least one output.
        """
        # An ``Outputs`` collection is meaningless without any outputs to act
        # on. Copy the list so the caller's list is not retained or mutated.
        if not outputs:
            raise ValueError("'outputs' must contain at least one output.")
        self.outputs = list(outputs)

    def __len__(self) -> int:
        """Return the number of wrapped outputs."""
        return len(self.outputs)

    def __repr__(self) -> str:
        """Return a concise representation listing the wrapped outputs."""
        return f"{type(self).__name__}({self.outputs!r})"

    @overload
    def __getitem__(self, index: int) -> Output: ...

    @overload
    def __getitem__(self, index: slice) -> Outputs: ...

    @overload
    def __getitem__(self, index: str) -> Output | Outputs: ...

    def __getitem__(self, index: int | slice | str) -> Output | Outputs:
        """Return the output(s) selected by an index, slice, or model source.

        Mirroring :meth:`Models.__getitem__`: indexing with a single integer
        returns the corresponding :class:`Output`; a slice returns a new
        :class:`Outputs` holding the selected outputs (reused as-is); and a
        string selects outputs by their producing model's
        :attr:`Model.source`, returning that :class:`Output` for a single match
        or a new :class:`Outputs` of all matches (in order) for several.

        Args:
            index: An integer index, a slice, or a model source string.

        Returns:
            The :class:`Output` at an integer index; a new :class:`Outputs` for
            a slice; and, for a source string, the matching :class:`Output`
            (one match) or an :class:`Outputs` of all matches (several).

        Raises:
            ValueError: If ``index`` is a slice that selects no outputs, since
                an :class:`Outputs` collection must contain at least one output.
            KeyError: If ``index`` is a source string that matches no output.
        """
        if isinstance(index, slice):
            selected = self.outputs[index]
            # An ``Outputs`` collection must be non-empty, so reject a slice
            # that selects nothing rather than letting the constructor raise a
            # less specific error.
            if not selected:
                raise ValueError("Slice selects no outputs.")
            return Outputs(selected)

        if isinstance(index, str):
            # Select every output whose model was loaded from the given source,
            # preserving order.
            matches = [
                output for output in self.outputs if output.model.source == index
            ]
            if not matches:
                raise KeyError(index)
            # A lone match is returned as a bare ``Output``; several matches are
            # wrapped in a new ``Outputs`` collection (reusing the instances).
            if len(matches) == 1:
                return matches[0]
            return Outputs(matches)

        return self.outputs[index]

    def __iter__(self) -> Iterator[Output]:
        """Iterate over the wrapped outputs, in order."""
        return iter(self.outputs)

    def _repr_mimebundle_(
        self,
        include: Iterable[str] | None = None,
        exclude: Iterable[str] | None = None,
    ) -> Any:
        """Render a rich representation of the outputs for notebook environments.

        Args:
            include: MIME types to include in the bundle.
            exclude: MIME types to exclude from the bundle.

        Returns:
            The MIME bundle produced by the associated :class:`OutputsViewer`.
        """
        # Imported lazily to break the circular import: ``outputs_ui`` imports
        # ``Outputs`` from this module for its type annotations.
        from .outputs_ui import OutputsViewer

        return OutputsViewer(self)._repr_mimebundle_(include, exclude)
