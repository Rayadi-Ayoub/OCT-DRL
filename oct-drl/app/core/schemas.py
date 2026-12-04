"""Data contracts for OCT-DRL Studio.

Pure-Python dataclasses shared by the core backend, the FastAPI layer and the
desktop UI. Nothing in this module imports Qt, FastAPI, torch, or the
scientific ``src`` package — it is the stable seam every layer codes against.

Field semantics follow the frozen scientific definitions (Reward V2,
reports/05_reward_v2_design.md and the Phase-5C/5D frozen documents):

- VISITED != SELECTED. ``visited_indices`` = every B-scan position the agent
  navigated to (inspection, exposure cost). ``selected_indices`` = B-scans
  committed with a successful SELECT (evidence).
- InspectionRatio = n_unique_visited / N_volume.
- SelectionRatio = n_selected / N_volume (n_selected counts unique successful
  selections).
- Diagnostic labels: 0 = AMD, 1 = DME (repository convention; never flipped).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

LABEL_NAMES = {0: "AMD", 1: "DME"}
ACTION_NAMES = ("-32", "-8", "-1", "+1", "+8", "+32", "SELECT", "STOP")
ACTION_NAMES_V21 = ("-1/16", "+1/16", "-1/64", "+1/64",
                    "-1", "+1", "SELECT", "STOP")
N_ACTIONS = 8


# ---------------------------------------------------------------- datasets
@dataclass(frozen=True)
class DatasetInfo:
    dataset_id: str
    name: str
    root: str
    n_volumes: int
    has_labels: bool
    has_masks: bool
    is_builtin: bool
    # "train+val" for the builtin research cohort; arbitrary for external.
    origin: str
    notes: str = ""


@dataclass(frozen=True)
class VolumeInfo:
    volume_id: str            # unique within dataset, e.g. "AMD0803"
    dataset_id: str
    disease: str              # "AMD" / "DME" / "" when unknown
    label: Optional[int]      # 0/1, None when unlabeled (evaluation-only info)
    n_slices: int
    has_mask: bool
    max_burden: Optional[float]
    lesion_slices: Optional[int]
    split: str                # "train" / "val" / "external"


# ---------------------------------------------------------------- models
@dataclass(frozen=True)
class ModelCard:
    """One frozen replicate of one system (V2 C4 or V2.1 "M1").

    Seeds within a system are equals: none is ranked or called "best".
    ``system`` selects the execution path ("v2" = in-process frozen env;
    "v21" = subprocess worker in the v21_finalization tree).
    """
    model_id: str             # C4-S1/S2/S3 or V21-S0/S1/S2
    training_seed: int
    checkpoint_episode: int
    checkpoint_path: str      # repo-relative (system root for V2.1)
    checkpoint_size: int
    checkpoint_sha256: str
    config: dict              # frozen configuration snapshot
    system: str = "v2"        # "v2" | "v21"
    state_dim: int = 1042
    action_names: tuple = ACTION_NAMES
    component_keys: tuple = ()   # reward trace keys; () = system default
    emb_subdir: str = "embeddings"  # "embeddings_final" for V2.1
    description: str = ""


@dataclass(frozen=True)
class ProvenanceInfo:
    app_version: str
    protocol_commit: str           # 0bbc550
    implementation_commit: str     # f39fe1d
    results_commit: str            # 68d100c
    classifier_path: str
    classifier_md5: str
    frozen_conclusions: tuple      # human-readable frozen scientific status
    disclaimer: str


# ---------------------------------------------------------------- episodes
@dataclass(frozen=True)
class TrajectoryStep:
    t: int
    action: int                    # 0..7 index into ACTION_NAMES
    action_name: str
    position: int                  # B-scan index AFTER the action
    reward: float
    components: dict               # Reward-V2 component vector (display only)
    q_values: tuple                # 8 Q-values the agent saw (agent-internal)
    revisit: bool                  # position already visited before this step
    selected_new: bool             # this step successfully selected a new scan
    note: str = ""                 # e.g. "invalid_stop", "boundary"


@dataclass(frozen=True)
class MetricsBlock:
    n_slices: int
    start_pos: int
    n_steps: int
    n_unique_visited: int
    inspection_ratio: float        # n_unique_visited / N
    n_selected: int
    selection_ratio: float         # n_selected / N
    n_revisits: int
    revisit_fraction: float        # revisits / n_steps
    truncated: bool
    invalid_stop: bool
    termination: str               # "stop" | "truncated"
    stop_pos: Optional[int]


@dataclass(frozen=True)
class Prediction:
    probs: Optional[tuple]         # (p_AMD, p_DME) or None (zero-select)
    predicted_label: Optional[int]
    predicted_name: Optional[str]
    true_label: Optional[int]      # evaluation-only when present
    true_name: Optional[str]
    correct: Optional[bool]
    forced_at_truncation: bool = False  # V2.1: forced cls at time limit


@dataclass(frozen=True)
class EpisodeResult:
    """One greedy episode of one frozen model on one volume."""
    model: ModelCard
    volume: VolumeInfo
    dataset_id: str
    start_pos: int
    steps: tuple                   # tuple[TrajectoryStep, ...]
    visited_indices: tuple         # unique, in visit order
    selected_indices: tuple        # unique successful SELECTs, chronological
    metrics: MetricsBlock
    prediction: Prediction
    provenance: ProvenanceInfo
    system: str = "v2"             # "v2" | "v21"
    action_names: tuple = ()       # the action names of the executing system

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- pipeline
@dataclass(frozen=True)
class StageInfo:
    """Descriptor for one processing stage of a volume (viewer page)."""
    stage_id: str                  # raw | mask | burden | embedding | state
    title: str
    available: bool
    agent_visible: bool            # True = part of agent observation
    description: str


# ---------------------------------------------------------------- errors
class AppError(Exception):
    """Base class for expected, user-presentable application errors."""


class DatasetCompatibilityError(AppError):
    """Raised when an external dataset fails structural validation.

    ``problems`` carries every validation problem found (never just the
    first), so API consumers and the UI can present the full list.
    """

    def __init__(self, message: str, problems: Optional[list] = None) -> None:
        super().__init__(message)
        self.problems: list = list(problems) if problems else [message]


class UnknownDatasetError(AppError):
    pass


class UnknownVolumeError(AppError):
    pass


class UnknownModelError(AppError):
    pass
