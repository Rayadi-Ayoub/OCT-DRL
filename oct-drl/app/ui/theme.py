"""Design tokens for the OCT-DRL Studio dark theme.

Single source of truth for every UI color, font and spacing value. Widgets
and pages import COLORS/METRICS from here — no hardcoded hex values elsewhere.

Style direction: modern medical research workstation. Deep neutral dark
surfaces, one restrained clinical-teal accent, semantic colors reserved for
scientific meaning (visited vs selected vs stop), generous but disciplined
spacing, no gradients, no glow.
"""

# ------------------------------------------------------------------- palette
COLORS = {
    # surfaces ( darkest -> lightest )
    "bg":            "#101418",   # application background
    "surface":       "#171c22",   # panels, sidebar
    "surface_alt":   "#1e242c",   # cards, raised content
    "surface_hover": "#252c36",
    "border":        "#2c343f",
    "border_strong": "#3a4450",

    # text
    "text":          "#e8edf2",
    "text_dim":      "#9aa7b4",
    "text_faint":    "#67727f",

    # brand / interaction
    "accent":        "#2ea6a4",   # clinical teal
    "accent_hover":  "#3abdbb",
    "accent_dim":    "#1e6f6e",
    "focus":         "#57c7c5",

    # semantic — scientific meaning, never reuse for decoration
    "visited":       "#4a7fb5",   # inspected (visited) B-scans — steel blue
    "selected":      "#e0a458",   # selected B-scans — amber
    "current":       "#2ea6a4",   # current position marker — accent
    "stop":          "#c9637a",   # STOP / termination — muted red
    "start":         "#8b7fd4",   # start position — muted violet
    "ok":            "#58a877",   # correct / pass
    "warn":          "#d4a24e",
    "danger":        "#c0576a",

    # imagery
    "scan_bg":       "#000000",
    "mask_overlay":  "#e0a458",   # lesion mask tint (evaluation-only)
    "agent_badge":   "#2ea6a4",   # "agent-visible" badge
    "eval_badge":    "#8b7fd4",   # "evaluation-only" badge
}

# --------------------------------------------------------------- typography
FONTS = {
    "family": "Segoe UI",
    "family_mono": "Cascadia Mono",
    "size_base": 10,       # pt
    "size_small": 9,
    "size_h2": 12,
    "size_h1": 15,
    "size_display": 22,    # big metric numbers
}

# ------------------------------------------------------------------- layout
METRICS = {
    "sidebar_w": 216,          # px
    "page_margin": 20,
    "card_radius": 8,
    "card_pad": 14,
    "gap": 12,
    "control_h": 30,
    "border_w": 1,
}


def qss() -> str:
    """Full application stylesheet, generated from the tokens above."""
    c, f, m = COLORS, FONTS, METRICS
    return f"""
* {{ font-family: "{f['family']}"; font-size: {f['size_base']}pt;
    color: {c['text']}; outline: none; }}
QMainWindow, QWidget#root {{ background: {c['bg']}; }}
QWidget#sidebar {{ background: {c['surface']};
    border-right: 1px solid {c['border']}; }}
QLabel.h1 {{ font-size: {f['size_h1']}pt; font-weight: 600; }}
QLabel.h2 {{ font-size: {f['size_h2']}pt; font-weight: 600; }}
QLabel.dim {{ color: {c['text_dim']}; }}
QLabel.faint {{ color: {c['text_faint']}; }}
QLabel.mono, QPlainTextEdit.mono {{ font-family: "{f['family_mono']}";
    font-size: {f['size_small']}pt; }}
QFrame.card {{ background: {c['surface_alt']};
    border: 1px solid {c['border']}; border-radius: {m['card_radius']}px; }}
QPushButton {{ background: {c['surface_alt']}; border: 1px solid {c['border']};
    border-radius: 6px; padding: 5px 14px; min-height: {m['control_h'] - 10}px; }}
QPushButton:hover {{ background: {c['surface_hover']};
    border-color: {c['border_strong']}; }}
QPushButton:disabled {{ color: {c['text_faint']}; }}
QPushButton.primary {{ background: {c['accent_dim']};
    border-color: {c['accent']}; }}
QPushButton.primary:hover {{ background: {c['accent']}; }}
QToolButton.nav {{ text-align: left; padding: 8px 14px; border: none;
    border-radius: 6px; color: {c['text_dim']}; }}
QToolButton.nav:hover {{ background: {c['surface_hover']}; color: {c['text']}; }}
QToolButton.nav:checked {{ background: {c['accent_dim']}; color: {c['text']}; }}
QComboBox, QSpinBox, QLineEdit {{ background: {c['bg']};
    border: 1px solid {c['border']}; border-radius: 6px;
    padding: 4px 8px; min-height: {m['control_h'] - 12}px;
    selection-background-color: {c['accent_dim']}; }}
QComboBox:hover, QSpinBox:hover, QLineEdit:hover {{
    border-color: {c['border_strong']}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QTableWidget, QTableView {{ background: {c['surface']};
    alternate-background-color: {c['surface_alt']};
    gridline-color: {c['border']}; border: 1px solid {c['border']};
    border-radius: 6px; selection-background-color: {c['accent_dim']}; }}
QHeaderView::section {{ background: {c['surface']}; color: {c['text_dim']};
    border: none; border-bottom: 1px solid {c['border']}; padding: 6px; }}
QSlider::groove:horizontal {{ height: 4px; background: {c['border']};
    border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -5px 0;
    border-radius: 7px; background: {c['accent']}; }}
QSlider::sub-page:horizontal {{ background: {c['accent_dim']};
    border-radius: 2px; }}
QProgressBar {{ background: {c['surface']}; border: 1px solid {c['border']};
    border-radius: 5px; height: 10px; text-align: center; }}
QProgressBar::chunk {{ background: {c['accent_dim']}; border-radius: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {c['border']};
    border-radius: 5px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {c['border_strong']}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {c['border']};
    border-radius: 5px; min-width: 30px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
QToolTip {{ background: {c['surface_alt']}; color: {c['text']};
    border: 1px solid {c['border']}; padding: 6px; }}
QStatusBar {{ background: {c['surface']}; border-top: 1px solid {c['border']}; }}
QSplitter::handle {{ background: {c['border']}; }}
QTabWidget::pane {{ border: 1px solid {c['border']}; border-radius: 6px; }}
QTabBar::tab {{ background: {c['surface']}; color: {c['text_dim']};
    padding: 7px 16px; border-top-left-radius: 6px;
    border-top-right-radius: 6px; }}
QTabBar::tab:selected {{ background: {c['surface_alt']}; color: {c['text']}; }}
"""
