"""Presentation metadata for the two frozen model systems.

The UI never hardcodes V2/V21 vocabulary at call sites: everything that
labels, groups or describes a model system lives here and is keyed by
``ModelCard.system`` ("v21" | "v2"). Accessors are defensive — they use
``getattr`` with honest fallbacks so the UI still works against a core
that predates the two-system contract fields.

Scientific-honesty rules:

- No seed is ever "best"; replicates of one system are equal-status.
- Metric captions state exactly what is known: V2.1 has development
  cross-validation only (no external test yet); V2 is the frozen,
  historical TEST reference.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

DISCLAIMER_TEXT = "Research Prototype — Not for Clinical Diagnostic Use"

#: Display order for system groups (V2.1 is the default family).
SYSTEM_ORDER: tuple[str, ...] = ("v21", "v2")

#: Full label per system (status line, identity rows).
SYSTEM_LABELS = {
    "v21": "V2.1 Final — M1",
    "v2": "V2 Frozen — historical TEST reference",
}

#: Short group header per system (selector grouping).
SYSTEM_GROUP_LABELS = {
    "v21": "V2.1 Final (M1)",
    "v2": "V2 Frozen (historical)",
}

#: Honest metric caption per system — never a ranking.
SYSTEM_METRIC_CAPTIONS = {
    "v21": (
        "Development cross-validation accuracy 0.920±0.030 (83 volumes); "
        "independent external test not yet measured."
    ),
    "v2": (
        "Frozen TEST 0.825±0.137 (n=21 volumes) — historical reference."
    ),
}

#: Fallback action labels for a legacy core that predates the contract
#: (the frozen V2 vocabulary was the only one that existed then).
_LEGACY_V2_ACTIONS = ("-32", "-8", "-1", "+1", "+8", "+32", "SELECT", "STOP")


def system_of(card: Any) -> str:
    """System key ("v21" | "v2") for a model card; legacy cards are V2."""
    system = getattr(card, "system", None) if card is not None else None
    return system if system in SYSTEM_LABELS else "v2"


def system_label(system: str) -> str:
    return SYSTEM_LABELS.get(system, system)


def system_group_label(system: str) -> str:
    return SYSTEM_GROUP_LABELS.get(system, system)


def system_metric_caption(system: str) -> str:
    return SYSTEM_METRIC_CAPTIONS.get(system, "")


def action_names_of(*sources: Any) -> Tuple[str, ...]:
    """Action labels from the first source that carries ``action_names``.

    Sources are typically a ModelCard and/or an EpisodeResult. The legacy
    V2 tuple is the last resort for a pre-contract core.
    """
    for source in sources:
        names = getattr(source, "action_names", None) if source is not None \
            else None
        if names:
            return tuple(str(n) for n in names)
    return _LEGACY_V2_ACTIONS


def state_dim_of(card: Any) -> Optional[int]:
    dim = getattr(card, "state_dim", None) if card is not None else None
    return int(dim) if dim else None


def group_cards(cards: Sequence[Any]) -> list[tuple[str, list[Any]]]:
    """Group model cards by system in :data:`SYSTEM_ORDER`.

    Systems with no cards are omitted; unknown systems sort last.
    """
    grouped: dict[str, list[Any]] = {}
    for card in cards:
        grouped.setdefault(system_of(card), []).append(card)
    ordered = [(s, grouped[s]) for s in SYSTEM_ORDER if s in grouped]
    for system in sorted(set(grouped) - set(SYSTEM_ORDER)):
        ordered.append((system, grouped[system]))
    return ordered


def episode_summary_text(result: Any) -> str:
    """One-line plain-language summary of a finished episode.

    Includes the truncation / forced-classification wording when the
    prediction was computed at the step limit
    (``Prediction.forced_at_truncation``).
    """
    metrics = result.metrics
    n_visited = metrics.n_unique_visited
    n_slices = metrics.n_slices
    n_selected = metrics.n_selected
    forced = bool(getattr(result.prediction, "forced_at_truncation", False))
    if metrics.termination == "stop":
        return (f"The agent inspected {n_visited} of {n_slices} scans and "
                f"selected {n_selected} before deciding to stop.")
    if forced:
        return (f"Episode reached the step limit; diagnosis was computed "
                f"from the {n_selected} selected scan"
                f"{'s' if n_selected != 1 else ''}.")
    return (f"Episode reached the step limit after inspecting "
            f"{n_visited} of {n_slices} scans; {n_selected} "
            f"scan{'s were' if n_selected != 1 else ' was'} selected.")
