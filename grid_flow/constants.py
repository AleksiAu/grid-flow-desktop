"""Numeric, geometric and visual constants used across the application."""

from __future__ import annotations

from PySide6.QtGui import QColor

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

KIND_OPTIONS: tuple[str, ...] = ("producer", "consumer", "substation", "connection_point")

NODE_COLUMNS: list[str] = [
    "id", "name", "kind", "x", "y", "gen_mw", "load_mw", "is_slack",
    "active", "is_connection_point", "free_capacity_mw",
    "attach_load_to_parent", "parent_station_id",
]
LINE_COLUMNS: list[str] = [
    "id", "from_bus", "to_bus", "x_pu", "limit_mw", "active", "separator_closed",
]

EPS: float = 1e-9
SCALE: float = 70.0          # scene-units per model-unit
MODEL_FORMAT_VERSION: int = 2

# ---------------------------------------------------------------------------
# Node geometry
# ---------------------------------------------------------------------------

NODE_RADIUS: float = 18.0
ARROW_TIP_LENGTH: float = 12.0
ARROW_BASE_LENGTH: float = 6.0
ARROW_HALF_WIDTH: float = 5.0
LINE_HIT_WIDTH: float = 14.0

# ---------------------------------------------------------------------------
# Timers (ms)
# ---------------------------------------------------------------------------

SOLVE_DEBOUNCE_MS: int = 60
DRAG_DEBOUNCE_MS: int = 180

# ---------------------------------------------------------------------------
# Loading thresholds (%)
# ---------------------------------------------------------------------------

LOADING_THRESH_LOW: float = 60.0
LOADING_THRESH_HIGH: float = 90.0

# ---------------------------------------------------------------------------
# Scene / view
# ---------------------------------------------------------------------------

SCENE_HALF_W: float = 2300.0
SCENE_HALF_H: float = 1700.0
ZOOM_FACTOR: float = 1.15

# ---------------------------------------------------------------------------
# Solver defaults for new lines
# ---------------------------------------------------------------------------

DEFAULT_X_PU: float = 0.16
DEFAULT_LIMIT_MW: float = 120.0

# ---------------------------------------------------------------------------
# IEC symbol detail colours
# ---------------------------------------------------------------------------

_SYMBOL_LIGHT = QColor("#ffffff")
_SYMBOL_DARK = QColor("#1a1a2e")


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def is_negligible(value: float, eps: float = EPS) -> bool:
    """Return True when *value* is close enough to zero to be ignored."""
    return abs(value) < eps


def loading_color(pct: float) -> QColor:
    """Map a loading percentage to a traffic-light colour."""
    if pct < LOADING_THRESH_LOW:
        return QColor("#2ca25f")
    if pct < LOADING_THRESH_HIGH:
        return QColor("#f0b429")
    return QColor("#de3d3d")


def symbol_detail_color(fill: QColor) -> QColor:
    """Choose white or dark symbol detail based on fill brightness."""
    return _SYMBOL_LIGHT if fill.lightness() < 160 else _SYMBOL_DARK
