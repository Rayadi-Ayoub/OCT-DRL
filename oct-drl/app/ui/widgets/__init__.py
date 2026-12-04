"""Scientific UI widgets for OCT-DRL Studio.

Every widget renders exclusively from the design tokens in
``app.ui.theme`` (no hardcoded hex values) and follows the frozen
information rules: agent-visible content is always distinguishable from
evaluation-only context, and VISITED != SELECTED everywhere.
"""

from .badges import InfoBadge
from .oct_canvas import OctCanvas
from .scan_strip import ScanStrip
from .timeline import TrajectoryTimeline
from .metric_cards import MetricCard, MetricGrid
from .empty_state import EmptyState, ErrorState, LoadingState

__all__ = [
    "InfoBadge",
    "OctCanvas",
    "ScanStrip",
    "TrajectoryTimeline",
    "MetricCard",
    "MetricGrid",
    "EmptyState",
    "ErrorState",
    "LoadingState",
]
