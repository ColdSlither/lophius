# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import asyncio
import inspect
import json
import re
import uuid
from collections import Counter
from contextlib import suppress
from typing import Any, Callable, Iterable

import pandas as pd
import panel as pn
import panel_material_ui as pmui
import param
import torch
import transformers
from panel.viewable import Viewer
from torch.nn import Module

# These symbols are imported from their defining submodules rather than from the
# top-level ``transformers`` package. At runtime ``transformers`` replaces itself
# with a ``_LazyModule`` whose ``__getattr__`` is typed as ``Any``; importing
# through it would taint every annotation with ``Unknown``. Importing from the
# submodule directly bypasses that fallback and yields precise types.
from transformers.configuration_utils import PretrainedConfig

from .models import _ATTENTION_NAME_HINTS, _NORM_NAME_HINTS, Model, Models
from .shared import (
    _MATERIAL_COLORS,
    _TOKEN_COLUMN_STYLESHEET,
    _VIEWER_HEIGHT,
    _defer,
    _in_colab,
    _link_switch_visibility,
    _token_text,
)

# Substrings used to heuristically classify modules by their role in the UI.
# ``_ATTENTION_NAME_HINTS`` and ``_NORM_NAME_HINTS`` are shared with (and
# imported from) ``models``, which uses them for its own introspection.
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
_AUDIO_NAME_HINTS: tuple[str, ...] = (
    "audio",
    "speech",
    "sound",
    "acoustic",
    "spectrogram",
)
_LANGUAGE_NAME_HINTS: tuple[str, ...] = ("language", "text", "causallm")

# Attention variants that don't follow the plain "attention"/"attn" naming
# convention (e.g. ``Qwen3_5GatedDeltaNet``, a gated linear-attention layer),
# but should still be classified -- and colored -- as attention in the
# Architecture tab. This extends, rather than modifies, the shared
# ``_ATTENTION_NAME_HINTS``: that set also drives functionality outside the UI
# (e.g. :attr:`Model.attention_classes` and :attr:`Model.attention_layer_indices`,
# which force eager attention and slice out real attention weights), where
# these variants deliberately do *not* count as attention, since they produce
# no such weights to capture.
_LINEAR_ATTENTION_NAME_HINTS: tuple[str, ...] = ("deltanet", "delta_net")
_UI_ATTENTION_NAME_HINTS: tuple[str, ...] = (
    *_ATTENTION_NAME_HINTS,
    *_LINEAR_ATTENTION_NAME_HINTS,
)

# Ordered table classifying a module by its role. Each entry pairs a category
# identifier with the name hints that select it, the Material Icons name shown
# on its tree node, and the ``_MATERIAL_COLORS`` key used to color-code that
# node in the Architecture tab. Entries are ordered by priority: the first
# category whose hints match the class name determines the node's role.
_MODULE_ROLES: tuple[tuple[str, tuple[str, ...], str, str], ...] = (
    ("module_list", _MODULE_LIST_NAME_HINTS, "format_list_numbered", "blue_grey"),
    # Checked before attention/MLP/etc. so that container blocks such as
    # ``PixtralAttentionLayer`` are classified as layers by their ``Layer``/
    # ``Block`` suffix, not by the components they contain. Kept after norm so
    # that ``LayerNorm`` remains a normalization module.
    ("norm", _NORM_NAME_HINTS, "straighten", "green"),
    ("layer", _LAYER_NAME_HINTS, "layers", "deep_purple"),
    ("attention", _UI_ATTENTION_NAME_HINTS, "hub", "red"),
    ("mlp", _MLP_NAME_HINTS, "account_tree", "orange"),
    ("embedding", _EMBEDDING_NAME_HINTS, "grid_on", "pink"),
    ("linear", _LINEAR_NAME_HINTS, "functions", "cyan"),
    ("activation", _ACTIVATION_NAME_HINTS, "trending_up", "amber"),
    ("convolution", _CONVOLUTION_NAME_HINTS, "align_vertical_center", "teal"),
    # Modality categories are matched last, as a fallback. A module whose name
    # mentions a modality (e.g. ``Gemma3VisionEncoderLayer`` or
    # ``WhisperAudioEncoderLayer``) should still be classified by its more
    # specific structural role -- layer, attention, MLP, ... -- whenever one
    # applies, and only be tagged with the modality when nothing more
    # fine-grained matches (e.g. a top-level ``...LanguageModel``,
    # ``...VisionModel``, or ``...AudioModel`` container).
    ("language", _LANGUAGE_NAME_HINTS, "translate", "indigo"),
    ("vision", _VISION_NAME_HINTS, "visibility", "light_blue"),
    ("audio", _AUDIO_NAME_HINTS, "graphic_eq", "purple"),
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


# A module's structural signature: its class name, its one-line ``extra_repr``
# description, and a tuple of its named children's own signatures (in
# iteration order). Recursive, since a child's signature has this same shape.
_ModuleSignature = tuple[str, str, tuple[tuple[str, "_ModuleSignature"], ...]]


def _module_signature(module: Module) -> _ModuleSignature:
    """Compute a structural signature used to detect interchangeable subtrees.

    Two modules share a signature exactly when they are structurally
    identical: the same class, the same one-line ``extra_repr`` description,
    and the same child names each recursively holding an identical signature.
    Parameter and buffer *values* are deliberately not considered (only
    structure), and a child's position among its siblings is irrelevant --
    only its name and subtree matter -- so the signature can be compared
    between children at different positions (e.g. two entries of a
    ``ModuleList``).

    Args:
        module: The module to compute a signature for.

    Returns:
        A hashable, equality-comparable value that is equal for two modules
        exactly when they are structurally identical.
    """
    extra = ""
    with suppress(Exception):
        extra = module.extra_repr()
    children = tuple(
        (child_name, _module_signature(child))
        for child_name, child in module.named_children()
    )
    return (type(module).__name__, extra, children)


def _is_ordered_list(children: list[tuple[str, Module]]) -> bool:
    """Determine whether a module's children form a positionally named list.

    A container such as :class:`~torch.nn.ModuleList` or
    :class:`~torch.nn.Sequential` names its children by their consecutive
    position (``"0"``, ``"1"``, ``"2"``, ...). Detecting this from the names
    themselves (rather than checking the parent's class) means the same
    aggregation applies uniformly to any module with this naming convention,
    including custom container types.

    Args:
        children: The module's named children, in iteration order.

    Returns:
        ``True`` if the children are named exactly ``"0"`` through
        ``str(len(children) - 1)``, in that order.
    """
    return [name for name, _child in children] == [
        str(index) for index in range(len(children))
    ]


def _aggregate_children(
    children: list[tuple[str, Module]],
) -> list[tuple[str, Module]]:
    """Collapse runs of structurally identical, positionally named children.

    When ``children`` form an ordered list (see :func:`_is_ordered_list`),
    consecutive children with an identical structural signature (see
    :func:`_module_signature`) are collapsed into a single entry, so that e.g.
    a hundred identical decoder layers render as one aggregated item rather
    than a hundred separate ones. The displayed name of an aggregated run is
    the index range it spans (e.g. ``"0-2"``); a run of one keeps its bare
    index. Children that are not an ordered list (e.g. the fixed, differently
    named submodules of a decoder layer) are returned unchanged, since their
    position carries no ordering to aggregate over.

    Only one representative child (the first of each run) is kept, since the
    aggregated entries are structurally identical and would otherwise render
    the same subtree redundantly.

    Args:
        children: The module's named children, in iteration order.

    Returns:
        A list of ``(display_name, representative_child)`` pairs, one per
        aggregated run (or per child, if no aggregation applies).
    """
    if not _is_ordered_list(children):
        return children

    signatures = [_module_signature(child) for _name, child in children]

    groups: list[tuple[str, Module]] = []
    index = 0
    total = len(children)
    while index < total:
        end = index + 1
        while end < total and signatures[end] == signatures[index]:
            end += 1
        start_name, start_child = children[index]
        if end - index > 1:
            end_name, _end_child = children[end - 1]
            display_name = f"{start_name}-{end_name}"
        else:
            display_name = start_name
        groups.append((display_name, start_child))
        index = end

    return groups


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


# JavaScript represents all numbers as IEEE 754 doubles, whose integers are
# only exact up to 2**53 - 1. Bokeh (which Panel serializes through to the
# browser) mirrors this limit and emits a "out of range integer may result in
# loss of precision" ``BokehUserWarning`` for any integer beyond it. Hugging
# Face uses such out-of-range values as "unbounded" sentinels -- most notably a
# tokenizer's ``model_max_length``, set to ``int(1e30)`` -- which end up in the
# JSON config editors and trip the warning.
_MAX_SAFE_INT = 2**53 - 1


def _json_safe(value: Any) -> Any:
    """Recursively make a JSON-editor value safe to serialize to the browser.

    Integers whose magnitude exceeds JavaScript's safe range (see
    :data:`_MAX_SAFE_INT`) are converted to ``float`` so Bokeh serializes them
    on its float path instead of emitting an "out of range integer" warning.
    The values this affects are large "unbounded" sentinels (e.g. a tokenizer's
    ``model_max_length`` of ``int(1e30)``) that originate from a ``float``
    literal and so round-trip through ``float`` losslessly anyway; they can't be
    represented exactly in the browser regardless. Containers are copied so the
    live configuration is left untouched. ``bool`` is passed through unchanged
    (it is a subclass of ``int`` but never out of range).

    Args:
        value: A value from a configuration dictionary (possibly nested).

    Returns:
        The value with any out-of-range integers converted to floats.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and not -_MAX_SAFE_INT <= value <= _MAX_SAFE_INT:
        return float(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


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

    def __init__(self, model: Model, defer_build: bool = True, **params: Any) -> None:
        """Initialize the viewer.

        Args:
            model: The model to display.
            defer_build: Whether to build the UI itself, deferred past the
                initial render behind a loading spinner. This is the default
                for standalone use. A parent that drives the build (and the
                loading state) itself -- notably :class:`ModelsViewer` -- passes
                ``False`` and calls :meth:`_ensure_built` directly, so the inner
                viewer does not show a second, redundant spinner of its own.
            **params: Additional parameters forwarded to the Panel ``Viewer``.
        """
        self.model = model
        super().__init__(**params)

        # The tab menu and the per-tab wrapper columns are created by
        # ``_ensure_built``; ``_built`` guards it so the (idempotent) build
        # runs at most once.
        self._menu: pmui.TabMenu | None = None
        self._tabs: list[pn.Column] = []
        self._built = False

        # Stable top-level container returned by ``__panel__``. Its ``loading``
        # flag is toggled to block interaction (with a spinner overlay) while
        # the UI is being built or the model is reloaded, either of which can
        # take long enough to otherwise let the user act on a half-rendered or
        # stale state. Its height is pinned (see ``_VIEWER_HEIGHT``) so it
        # doesn't collapse and re-expand while switching tabs, which caused a
        # visible height "flash".
        self._container = pn.Column(
            height=_VIEWER_HEIGHT,
            scroll=True,
            sizing_mode="stretch_width",
        )

        if defer_build:
            # Standalone use: show a spinner immediately and build after the
            # initial render (see ``_defer``), so the empty, blocked spinner
            # renders first and the finished UI appears only once built.
            # Building eagerly here would hand the browser a fully built tree
            # with no spinner, leaving the user watching it mount piecemeal
            # with no indication that loading is still in progress.
            self._container.loading = True
            _defer(self._build_and_reveal)

    def __repr__(self) -> str:
        """Return a concise representation showing the wrapped model."""
        return f"{type(self).__name__}({self.model!r})"

    def _build_and_reveal(self) -> None:
        """Build the UI (if needed) and clear the loading spinner.

        Used for standalone rendering, where this viewer owns its own spinner.
        """
        self._ensure_built()
        self._container.loading = False

    def _ensure_built(self) -> None:
        """Build the tab menu and tab contents and mount them in the container.

        Idempotent: the build runs at most once, guarded by ``_built``, so it
        is safe to call from either the deferred standalone path or directly
        from a parent viewer. Does not touch the loading state -- the caller
        owns the spinner.
        """
        if self._built:
            return
        self._built = True

        # Each tab is a stable wrapper column whose single child is the built
        # tab content, in the same order as the menu items below. Keeping the
        # wrappers stable lets a tab be rebuilt after a model reload by swapping
        # the wrapper's child (see ``_rebuild_dynamic_tabs``) without having to
        # re-render the whole viewer. ``TabMenu`` is a navigation widget that
        # only reports the active index, so the matching wrapper is shown
        # separately (below).
        self._tabs = [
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

        # A ``TabMenu`` (a pure navigation widget) above the wrapper columns,
        # rather than a ``Tabs`` layout holding them: ``Tabs`` renders *only*
        # the active child into the DOM (its React component mounts
        # ``objects[active]`` alone), so every switch re-attaches the incoming
        # tab's whole widget tree from scratch -- taking seconds for heavy
        # tabs like Vocabulary, on every visit. With the menu, all tab
        # contents stay mounted side by side and switching only flips their
        # ``visible`` flags.
        self._menu = pmui.TabMenu(
            items=[
                {"label": "Model", "icon": "psychology"},
                {"label": "Architecture", "icon": "schema"},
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
        # visible.
        active = self._menu.active or 0
        for index, tab in enumerate(self._tabs):
            tab.visible = index == active

        # The switch happens *client-side*: a JS callback on the menu's
        # active index flips the wrappers' visibility directly in the
        # browser, so the view changes in the same frame as the click --
        # regardless of whether (or when) the click reaches the kernel over
        # the notebook's unreliable comm channel. The browser is the *sole*
        # writer of this state: any kernel-side write would race the browser
        # and echo stale state (see ``_link_switch_visibility``). In
        # particular, there is deliberately *no* Python watcher mirroring the
        # switch.
        _link_switch_visibility(
            self._menu,
            "active",
            {index: tab for index, tab in enumerate(self._tabs)},
        )

        # Mount the fully built UI. The caller owns the loading spinner.
        self._container.objects = [self._menu, *self._tabs]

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
        # The container's loading overlay is managed by the (async) caller that
        # triggers the rebuild (e.g. the reload handler), so it stays up across
        # both the model reload and this rebuild rather than flickering between
        # them.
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
        # Use ``pn.pane.Markdown`` (which renders to HTML in Python) rather than
        # ``pmui.Typography`` (which renders markdown client-side,
        # asynchronously, causing the card to appear collapsed until the
        # frontend finishes rendering).
        heading = pn.pane.Markdown(source_md, margin=(0, 10))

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
                pn.pane.Markdown(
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

        def _reload_colab(event: Any) -> None:
            # A *synchronous* handler, used only in Colab. A coroutine handler
            # (as used elsewhere) is scheduled by param as a detached task off
            # the button's ``clicks`` watcher dispatch, and Colab does not push
            # the model changes such a task produces -- so the reload would
            # happen but the rebuilt tabs would never reach the browser. Run
            # synchronously instead: the whole reload and tab rebuild then
            # execute inline within the frontend-triggered ``clicks`` dispatch,
            # whose resulting changes Colab does deliver. The loading overlays
            # are skipped because showing them relies on a mid-handler push
            # Colab cannot perform anyway; the UI simply blocks until the
            # rebuilt tabs appear.
            reload()
            self._rebuild_dynamic_tabs()

        async def _reload(event: Any) -> None:
            # Rebuild the underlying object from the current (edited)
            # configuration so that construction-time options take effect. This
            # is a coroutine so the loading states set below are flushed to the
            # browser (at the ``await`` yield) before the blocking reload runs;
            # a synchronous handler would only push the final, cleared state.
            reload_button.loading = True
            # Block the whole viewer, not just the button: the reload and the
            # subsequent tab rebuild replace every tab's content, so the user
            # must not interact with the stale UI while that happens.
            self._container.loading = True
            # Yield so both loading overlays are shown before the reload begins.
            await asyncio.sleep(0)
            try:
                reload()
                # Refresh the tabs whose content is derived from the model so
                # they reflect the reloaded state.
                self._rebuild_dynamic_tabs()
            finally:
                reload_button.loading = False
                self._container.loading = False

        reload_button.on_click(_reload_colab if _in_colab() else _reload)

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
            # Convert any out-of-range integer sentinels to floats so the editor
            # can be serialized to the browser without a precision warning.
            value=_json_safe(self.model.config.to_dict()),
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
            # Convert any out-of-range integer sentinels (chiefly a large
            # ``model_max_length``) to floats so the editor serializes cleanly.
            value=_json_safe(self.model.tokenizer_config),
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
                # Decode the id to its real text (fixing byte-level BPE and
                # SentencePiece representations), with whitespace made visible.
                "token": _token_text(tokenizer, index),
            }
            for flag, default in flag_defaults.items():
                row[flag] = bool(getattr(token, flag)) if token is not None else default
            rows.append(row)

        # The row dicts are built in column order (``id``, ``token``, then the
        # flags), which pandas preserves, so no explicit ``columns`` argument is
        # needed to order them.
        dataframe = pd.DataFrame(rows).set_index("id")

        # Display labels for the columns, kept separate from the (stable) column
        # keys used everywhere else so the labels can change independently. The
        # flag keys double as ``AddedToken`` attribute names, so they are shown
        # with a friendlier title.
        titles: dict[str, str] = {
            "id": "ID",
            "token": "Token",
            "special": "Special",
            "single_word": "Single word",
            "lstrip": "Left strip",
            "rstrip": "Right strip",
            "normalized": "Normalized",
        }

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
            titles=titles,
            formatters=formatters,
            widths=widths,
            # Stretch columns to fill the table width; columns without an
            # explicit width (here just ``token``) absorb the remaining space.
            layout="fit_columns",
            # The vocabulary is presented for inspection only.
            disabled=True,
            selectable=False,
            sortable=False,
            # No pagination: Tabulator's default virtual-DOM row renderer keeps
            # even a very large vocabulary responsive by rendering only the rows
            # in view, and the whole set scrolls within the fixed height below.
            pagination=None,
            header_filters=header_filters,
            show_index=True,
            stylesheets=[
                _TOKEN_COLUMN_STYLESHEET,
                # Bold the token strings.
                '[tabulator-field="token"] { font-weight: bold; }',
            ],
            # No left/right margin, so the table spans the full tab width
            # rather than leaving Panel's default side gaps.
            margin=(5, 0),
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

        Consecutive children that form an ordered list (e.g. the entries of a
        :class:`~torch.nn.ModuleList`) and are structurally identical -- same
        class, same ``extra_repr``, and recursively identical subtrees -- are
        aggregated into a single child item labeled with the index range they
        span (e.g. ``"0-23"``), rather than rendered once per index. This keeps
        long, homogeneous stacks (decoder layers, vision blocks, ...) readable;
        see :func:`_aggregate_children`.

        Args:
            module: The module to render.
            name: The name under which the module appears in its parent, or
                ``None`` for the root module.
            qualified_name: The dotted path from the root to this module, used as
                the item's stable unique id.

        Returns:
            A tree-item dictionary with a stable ``id`` (the module's qualified
            path), a ``label`` (the module's name and class, or an aggregated
            index range and class when several identical children were
            collapsed), optional ``secondary`` text (its one-line
            ``extra_repr``), a ``source`` button linking to GitHub, and nested
            ``items`` for its child modules.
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
                for child_name, child in _aggregate_children(children)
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
                pn.pane.Markdown(
                    f"**{label}**",
                    margin=(0, 10, 0, 0),
                    width=180,
                    styles={"font-size": "1rem"},
                ),
                pn.pane.Markdown(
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
        # The stable container built in ``__init__``, which shows a loading
        # spinner until its deferred content (the tab menu and tabs) is built.
        return self._container


class ModelsViewer(Viewer):
    """A Panel viewer that renders a :class:`Models` collection.

    The viewer shows a :class:`panel_material_ui.Select` above a
    :class:`ModelViewer`. The select switches between the wrapped models, and
    the ``ModelViewer`` below it displays whichever model is currently selected.

    Attributes:
        models: The model collection being displayed.
    """

    models: Models

    def __init__(self, models: Models, **params: Any) -> None:
        """Initialize the viewer.

        Args:
            models: The model collection to display.
            **params: Additional parameters forwarded to the Panel ``Viewer``.
        """
        self.models = models
        super().__init__(**params)

        # Build a distinct display label for each model, mapping it to a
        # persistent ``ModelViewer`` for that model. Several models can share
        # the same ``source`` (e.g. the same checkpoint loaded twice with
        # different kwargs), so duplicate labels are disambiguated with a
        # positional suffix to keep the select's options -- and thus its
        # selection -- unambiguous. The viewers are created once and reused, so
        # per-model UI state (active tab, unsaved config edits, and any reloads,
        # which a ``ModelViewer`` applies to its own model and reflects in its
        # own tabs) persists across switching.
        self._viewers: dict[str, ModelViewer] = {}
        label_counts: Counter[str] = Counter(model.source for model in models.models)
        seen: Counter[str] = Counter()
        for model in models.models:
            label = model.source
            if label_counts[label] > 1:
                seen[label] += 1
                label = f"{label} ({seen[label]})"
            # ``defer_build=False``: this viewer, not the inner ``ModelViewer``,
            # drives the build (in ``_build_all``) and owns the single loading
            # spinner, so the inner viewer never shows a spinner of its own.
            self._viewers[label] = ModelViewer(model, defer_build=False)

        # A stable wrapper column that mounts every ``ModelViewer`` at once
        # (see ``_build_all``); only the selected one is left visible.
        # Switching the select just toggles which is visible (client-side, see
        # ``_build_all``). ``min_height`` matches the inner ``ModelViewer``
        # container's pinned height so the wrapper reserves the viewer's space
        # while it is still empty during the initial build, rather than
        # collapsing to nothing and making the loading spinner cover only the
        # select.
        self._viewer_container = pn.Column(
            min_height=_VIEWER_HEIGHT,
            sizing_mode="stretch_width",
        )

        self._select = pmui.Select(
            options=list(self._viewers),
            value=next(iter(self._viewers)),
            label="Model",
            margin=(5, 10),
            sizing_mode="stretch_width",
        )
        # The switch happens client-side: a JS callback on the select
        # (attached in ``_build_all``) toggles the pre-built viewers'
        # visibility directly in the browser, so the displayed model changes
        # in the same frame as the selection -- regardless of whether (or
        # when) the change event reaches the kernel over the notebook's
        # unreliable comm channel. The browser is the *sole* writer of these
        # visibilities; there is deliberately no Python watcher mirroring the
        # switch (see ``_link_switch_visibility``).

        # The overall container (select + viewer) returned by ``__panel__``. Its
        # ``loading`` flag shows a spinner over the whole viewer (the select
        # included) during the one-time initial build in ``_build_all``. Once
        # built, switching models is an instant, client-side visibility toggle
        # that needs no spinner.
        self._container = pn.Column(
            self._select,
            self._viewer_container,
            sizing_mode="stretch_width",
        )

        # Build and mount every inner viewer up front, deferred behind the
        # spinner. Pre-building is what makes the client-side switching
        # possible at all: visibility can only be toggled on views that are
        # already mounted in the browser. It also keeps every later switch
        # free of heavy work.
        self._container.loading = True
        _defer(self._build_all)

    def __repr__(self) -> str:
        """Return a concise representation showing the wrapped models."""
        return f"{type(self).__name__}({self.models!r})"

    def _build_all(self) -> None:
        """Build and mount every inner viewer; show the initially selected one.

        Deferred behind the loading spinner by ``__init__``. Every viewer is
        built *and mounted* here at once; only the selected one is left
        visible. Switching then merely toggles visibility -- client-side via
        the select's JS callback -- doing no build or mount/unmount work.
        """
        try:
            selected = self._select.value
            for label, viewer in self._viewers.items():
                viewer._ensure_built()
                viewer._container.visible = label == selected
            # The client-side switch (see ``__init__``). Registered here, just
            # before the mount below, and not earlier: Panel resolves the
            # callback's container references to their front-end models when
            # it processes the (re-)rendered tree, and skips a callback it has
            # already attached -- so registering before the containers exist
            # in that tree would permanently bake in unresolved references.
            # The mount right after this triggers the processing pass that
            # attaches the callback with every container resolvable.
            _link_switch_visibility(
                self._select,
                "value",
                {label: viewer._container for label, viewer in self._viewers.items()},
            )
            # Mount all viewers at once; only the selected one is shown.
            self._viewer_container.objects = list(self._viewers.values())
        finally:
            self._container.loading = False

    def __panel__(self) -> pn.viewable.Viewable:
        """Return the Panel object used to render this viewer.

        Returns:
            The renderable Panel layout: a model selector above the
            :class:`ModelViewer` for the currently selected model.
        """
        # The stable container built in ``__init__`` (select + viewer), whose
        # loading spinner covers both during the one-time initial build.
        return self._container
