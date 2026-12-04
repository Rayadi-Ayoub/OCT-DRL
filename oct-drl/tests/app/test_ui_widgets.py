"""Offscreen tests for app/ui/widgets (QT_QPA_PLATFORM=offscreen).

Also renders the cross-widget composite demo to %TEMP%/widgets_demo.png.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QHBoxLayout, QVBoxLayout, QWidget

from app.core.schemas import ACTION_NAMES, TrajectoryStep
from app.ui.theme import COLORS
from app.ui.widgets import (
    EmptyState, ErrorState, InfoBadge, LoadingState, MetricCard, MetricGrid,
    OctCanvas, ScanStrip, TrajectoryTimeline,
)

DEMO_PNG = os.path.join(tempfile.gettempdir(), "widgets_demo.png")


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication(["test"])
    yield app


# ------------------------------------------------------------- synthetic data
def _synthetic_steps(n: int = 64, seed: int = 5) -> list[TrajectoryStep]:
    """Trajectory covering every action class, incl. an invalid STOP."""
    rng = np.random.default_rng(seed)
    steps: list[TrajectoryStep] = []
    pos = 112
    for t in range(n):
        action = t % 8 if t < 16 else int(rng.integers(0, 8))
        name = ACTION_NAMES[action]
        note = ""
        if name in ("-32", "-8", "-1", "+1", "+8", "+32"):
            pos = int(np.clip(pos + int(name), 0, 223))
        elif name == "STOP" and t < n - 8:
            note = "invalid_stop"
        steps.append(TrajectoryStep(
            t=t, action=action, action_name=name, position=pos,
            reward=float(rng.normal(0.0, 0.05)), components={},
            q_values=tuple(float(v) for v in rng.normal(0.0, 1.0, 8)),
            revisit=bool(rng.random() < 0.2),
            selected_new=name == "SELECT",
            note=note))
    assert {s.action_name for s in steps} == set(ACTION_NAMES)
    assert any(s.note == "invalid_stop" for s in steps)
    return steps


def _distinct_sampled_colors(widget, stride: int = 7) -> set:
    img = widget.grab().toImage()
    assert not img.isNull()
    return {img.pixel(x, y)
            for x in range(0, img.width(), stride)
            for y in range(0, img.height(), stride)}


# ------------------------------------------------------------------ InfoBadge
def test_info_badge_kinds_render(qapp):
    for kind in ("agent", "eval", "neutral", "ok", "warn", "danger"):
        badge = InfoBadge(f"kind {kind}", kind=kind)
        badge.resize(badge.sizeHint())
        assert len(_distinct_sampled_colors(badge, stride=2)) > 1


def test_info_badge_factories(qapp):
    agent, ev = InfoBadge.agent_visible(), InfoBadge.eval_only()
    assert agent.kind() == "agent" and ev.kind() == "eval"
    assert agent.text() and ev.text()
    assert agent.sizeHint().height() > 0


# ------------------------------------------------------------------ OctCanvas
def test_oct_canvas_full_cycle(qapp):
    canvas = OctCanvas()
    canvas.resize(420, 360)
    canvas.grab()  # empty placeholder state must paint fine

    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (224, 224), dtype=np.uint8)
    canvas.set_image(img)
    canvas.set_caption("B-scan 112 / 224")
    canvas.set_markers([64, 128], colors=[COLORS["selected"], COLORS["stop"]])
    assert len(_distinct_sampled_colors(canvas)) > 8

    mask = np.zeros((128, 128), dtype=np.uint8)  # lower-res mask: upscaled
    mask[32:96, 40:88] = 1
    canvas.set_mask(mask, visible=True)
    canvas.grab()
    canvas.set_mask(mask, visible=False)
    canvas.grab()
    canvas.set_mask(None, visible=True)  # mask None edge case
    canvas.grab()

    canvas.clear()
    colors = _distinct_sampled_colors(canvas)
    assert colors  # placeholder text over black


def test_oct_canvas_bad_shape_raises(qapp):
    canvas = OctCanvas()
    with pytest.raises(ValueError):
        canvas.set_image(np.zeros((4, 4, 3), dtype=np.uint8))


# ------------------------------------------------------------------ ScanStrip
@pytest.mark.parametrize("n", [8, 16, 224, 512])
def test_scan_strip_renders_at_all_scales(qapp, n):
    strip = ScanStrip()
    strip.resize(600, 64)
    strip.set_volume(n)
    rng = np.random.default_rng(n)
    visited = sorted(rng.choice(n, size=max(1, n // 3), replace=False).tolist())
    strip.set_visited(visited)
    strip.set_selected(visited[::3])  # overlap: selected drawn above visited
    strip.set_start(0)
    strip.set_current(n // 2)
    strip.set_stop(n - 1)
    strip.set_burden(rng.random(n).astype(np.float32))
    assert len(_distinct_sampled_colors(strip, stride=3)) > 4


def test_scan_strip_click_emits_index(qapp):
    strip = ScanStrip()
    strip.resize(600, 64)
    strip.set_volume(16)
    received: list[int] = []
    strip.indexClicked.connect(received.append)
    target = 11
    QTest.mouseClick(strip, Qt.LeftButton,
                     pos=strip._cell_rect(target).center().toPoint())
    qapp.processEvents()
    assert received == [target]


def test_scan_strip_empty_volume_guarded(qapp):
    strip = ScanStrip()
    strip.resize(300, 64)
    strip.set_volume(0)  # N=0 must not raise
    strip.set_burden(np.zeros(0, dtype=np.float32))
    strip.set_visited([3])  # out-of-range indices are dropped
    strip.grab()
    received: list[int] = []
    strip.indexClicked.connect(received.append)
    QTest.mouseClick(strip, Qt.LeftButton, pos=QPoint(150, 40))
    qapp.processEvents()
    assert received == []


def test_scan_strip_legend_order(qapp):
    items = ScanStrip().legend_items()
    labels = [label for _, label in items]
    hexes = [hexv for hexv, _ in items]
    assert labels.index("Visited") < labels.index("Selected")
    assert hexes[labels.index("Visited")] == COLORS["visited"]
    assert hexes[labels.index("Selected")] == COLORS["selected"]


# ---------------------------------------------------------- TrajectoryTimeline
def test_timeline_full_cycle(qapp):
    timeline = TrajectoryTimeline()
    timeline.resize(760, 46)
    steps = _synthetic_steps(64)
    timeline.set_steps(steps)
    timeline.set_position(20)
    assert len(_distinct_sampled_colors(timeline, stride=3)) > 3


def test_timeline_click_emits_step(qapp):
    timeline = TrajectoryTimeline()
    timeline.resize(760, 46)
    timeline.set_steps(_synthetic_steps(64))
    received: list[int] = []
    timeline.stepActivated.connect(received.append)
    target = 42
    QTest.mouseClick(timeline, Qt.LeftButton,
                     pos=timeline._cell_rect(target).center().toPoint())
    qapp.processEvents()
    assert received == [target]


def test_timeline_set_position_emits_nothing(qapp):
    timeline = TrajectoryTimeline()
    timeline.resize(760, 46)
    timeline.set_steps(_synthetic_steps(64))
    received: list[int] = []
    timeline.stepActivated.connect(received.append)
    timeline.set_position(7)
    qapp.processEvents()
    assert received == []


def test_timeline_tooltip_format(qapp):
    step = TrajectoryStep(t=3, action=4, action_name="+8", position=214,
                          reward=-0.02, components={},
                          q_values=(0.0,) * 8, revisit=False,
                          selected_new=False, note="")
    # user-visible positions are 1-based everywhere
    assert TrajectoryTimeline._tooltip_for(step) == "t=3 · +8 → pos 215 · r=-0.020"


def test_timeline_magnitude_from_delta_position(qapp):
    """Move intensity comes from |Δposition|, never from the action name —
    fractional V21 names like '-1/16' must render correctly."""
    names = ("-1/16", "+1/16", "-1/64", "+1/64", "-1", "+1",
             "SELECT", "STOP")

    def step(t, action, position):
        return TrajectoryStep(t=t, action=action, action_name=names[action],
                              position=position, reward=0.0, components={},
                              q_values=(0.0,) * 8, revisit=False,
                              selected_new=False, note="")

    timeline = TrajectoryTimeline()
    timeline.set_steps([
        step(0, 5, 100),   # +1: first step, no previous → base intensity
        step(1, 0, 100),   # -1/16: Δposition 0 → base intensity
        step(2, 5, 101),   # +1: Δposition 1 → slightly stronger
        step(3, 4, 133),   # fractional name, Δposition 32 → full strength
    ])
    base = timeline._fill_for(1)
    small = timeline._fill_for(2)
    strong = timeline._fill_for(3)
    # stronger moves blend further toward accent_dim
    assert strong != small != base
    expected_base = 0.15
    expected_full = 0.15 + 0.55
    # verify exact blend fractions (|Δ| 0 → 0.15, |Δ| 32 → 0.70)
    from app.ui.widgets.timeline import _blend
    assert base == _blend(COLORS["surface_hover"], COLORS["accent_dim"],
                          expected_base)
    assert strong == _blend(COLORS["surface_hover"], COLORS["accent_dim"],
                            expected_full)
    # SELECT / STOP keep their semantic colors regardless of Δposition
    timeline.set_steps([step(0, 6, 100), step(1, 7, 100)])
    assert timeline._fill_for(0) == QColor(COLORS["selected"])
    assert timeline._fill_for(1) == QColor(COLORS["stop"])


def test_timeline_empty(qapp):
    timeline = TrajectoryTimeline()
    timeline.resize(300, 46)
    timeline.set_steps([])
    timeline.grab()  # placeholder must paint fine


# ---------------------------------------------------------------- QValueBars
def test_qvalue_bars_set_labels(qapp):
    """QValueBars takes its action labels at runtime (contract: card/result
    action_names), never from a module constant."""
    from app.ui.pages.agent import QValueBars

    bars = QValueBars()
    bars.resize(320, 220)
    v21_labels = ["-1/16", "+1/16", "-1/64", "+1/64", "-1", "+1",
                  "SELECT", "STOP"]
    bars.set_labels(v21_labels)
    assert bars.labels() == tuple(v21_labels)
    bars.set_q_values([0.1 * (i - 3) for i in range(8)], chosen=6)
    assert bars._chosen == 6
    bars.grab()
    assert len(_distinct_sampled_colors(bars, stride=3)) > 2

    # a shorter label set invalidates an out-of-range chosen index
    bars.set_labels(["-1", "+1", "SELECT", "STOP"])
    assert bars._chosen is None
    bars.set_q_values([0.5, -0.2, 0.1, 0.0], chosen=2)
    assert bars._chosen == 2
    bars.grab()


def test_qvalue_bars_default_labels_and_clear(qapp):
    from app.ui.pages.agent import QValueBars

    bars = QValueBars()
    assert len(bars.labels()) == 8  # generic placeholders until set_labels
    bars.resize(320, 220)
    bars.grab()  # empty placeholder must paint fine
    bars.set_q_values([0.0] * 8, chosen=0)
    bars.clear()
    assert bars._q is None and bars._chosen is None
    bars.grab()


# -------------------------------------------------------------- MetricCard(s)
def test_metric_cards_and_grid(qapp):
    grid = MetricGrid()
    grid.resize(700, 240)
    for i, tone in enumerate(("neutral", "ok", "warn", "danger")):
        card = MetricCard(f"Metric {i}", value="0.42", unit="of 224",
                          note=f"tone {tone}", tone=tone)
        assert card.tone() == tone
        grid.add_card(card, i // 2, i % 2)
    assert len(_distinct_sampled_colors(grid, stride=5)) > 3

    grid.cards()[0].set_value("0.99", note="updated", tone="ok")
    grid.grab()
    grid.clear()
    assert grid.cards() == []


def test_metric_card_defaults(qapp):
    card = MetricCard("Inspection ratio")
    assert card.tone() == "neutral"
    card.resize(card.sizeHint())
    card.grab()


# -------------------------------------------------------------- state panels
def test_state_panels_render(qapp):
    empty = EmptyState("▦", "No volume selected", "Pick a volume.")
    error = ErrorState("Episode failed", "Checkpoint hash mismatch.")
    loading = LoadingState("Running greedy episode…")
    for panel in (empty, error, loading):
        panel.resize(320, 240)
        assert len(_distinct_sampled_colors(panel, stride=5)) > 1
    assert loading.progress_bar().minimum() == loading.progress_bar().maximum() == 0


# ----------------------------------------------------------- composite demo
def test_composite_demo_png(qapp):
    """Render the cross-widget demo window to %TEMP%/widgets_demo.png."""
    from app.ui.theme import qss
    qapp.setStyleSheet(qss())

    rng = np.random.default_rng(9)
    n = 224

    canvas = OctCanvas()
    img = rng.integers(0, 70, (224, 224), dtype=np.uint8)
    yy = np.arange(224)[:, None]
    img = np.clip(img + 90 * np.exp(-((yy - 90) ** 2) / 900.0)
                  + 70 * np.exp(-((yy - 150) ** 2) / 500.0), 0, 255).astype(np.uint8)
    mask = np.zeros((128, 128), dtype=np.uint8)
    yy2, xx2 = np.mgrid[0:128, 0:128]
    mask[((yy2 - 70) ** 2) / 900.0 + ((xx2 - 60) ** 2) / 1600.0 < 1.0] = 1
    canvas.set_image(img)
    canvas.set_mask(mask, visible=True)
    canvas.set_caption("AMD0803 · B-scan 112 / 224")
    canvas.set_markers([64, 128, 190])

    steps = _synthetic_steps(64)
    visited = sorted({s.position for s in steps})
    selected = sorted({s.position for s in steps if s.selected_new})

    strip = ScanStrip()
    strip.set_volume(n)
    strip.set_visited(visited)
    strip.set_selected(selected)
    strip.set_start(112)
    strip.set_current(steps[20].position)
    strip.set_stop(steps[-1].position)
    burden = rng.random(n).astype(np.float32) ** 3
    burden[n // 4: n // 3] += 0.8
    strip.set_burden(burden)

    timeline = TrajectoryTimeline()
    timeline.set_steps(steps)
    timeline.set_position(20)

    grid = MetricGrid()
    grid.add_card(MetricCard("Inspection ratio", "0.231",
                             note="visited ≠ selected"), 0, 0)
    grid.add_card(MetricCard("Selected B-scans", str(len(selected)),
                             unit=f"of {n}", note="evidence committed",
                             tone="ok"), 0, 1)
    grid.add_card(MetricCard("Termination", "STOP",
                             note="invalid STOP at t=6", tone="warn"), 1, 0)
    grid.add_card(MetricCard("Prediction", "DME", unit="p=0.81",
                             note="evaluation-only context", tone="neutral"),
                  1, 1)

    win = QWidget()
    win.setObjectName("root")
    win.setWindowTitle("OCT-DRL Studio — widget demo")
    root = QVBoxLayout(win)
    badges = QHBoxLayout()
    badges.addWidget(InfoBadge.agent_visible())
    badges.addWidget(InfoBadge.eval_only())
    badges.addStretch(1)
    root.addLayout(badges)
    top = QHBoxLayout()
    top.addWidget(canvas, stretch=3)
    top.addWidget(grid, stretch=2)
    root.addLayout(top, stretch=1)
    root.addWidget(strip)
    root.addWidget(timeline)
    win.resize(1200, 800)
    win.show()
    QTest.qWait(50)

    pix = win.grab()
    assert not pix.isNull() and pix.width() == 1200
    assert pix.save(DEMO_PNG, "PNG")
    assert os.path.getsize(DEMO_PNG) > 0
    win.close()
