"""Main application window.

GridDesktopWindow owns the data (nodes_df, lines_df) and connects to signals
emitted by GridView and NodeItem instead of holding app back-references in the
graphics layer.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import pandas as pd
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .constants import (
    DEFAULT_LIMIT_MW,
    DEFAULT_X_PU,
    DRAG_DEBOUNCE_MS,
    EPS,
    KIND_OPTIONS,
    LINE_COLUMNS,
    MODEL_FORMAT_VERSION,
    NODE_COLUMNS,
    SCALE,
    SCENE_HALF_H,
    SCENE_HALF_W,
    SOLVE_DEBOUNCE_MS,
    loading_color,
)
from .graphics import GridView, LineItem, NodeItem
from .model import (
    default_lines_df,
    default_nodes_df,
    next_free_id,
    sanitize,
)
from .solver import PYPSA_AVAILABLE, empty_stats, run_power_flow

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Mode tip strings
# ---------------------------------------------------------------------------

_MODE_TIPS: dict[str, str] = {
    "Edit":              "Valitse solmu tai johto muokkaamista varten.",
    "Add node":          "Klikkaa tyhjää kanvasta lisätäksesi solmun.",
    "Connect nodes":     (
        "Klikkaa lähtösolmu, sitten kohdesolmu. "
        "'Keep source' mahdollistaa nopean haaroituksen."
    ),
    "Toggle separators": "Klikkaa johtoa avataksesi/sulkeaksesi erottimen.",
}


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class GridDesktopWindow(QMainWindow):
    """Interactive 2D grid power-flow editor."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("2D Grid Flow Desktop")
        self.resize(1460, 920)

        # Data model
        self.nodes_df, self.lines_df, _ = sanitize(default_nodes_df(), default_lines_df())
        self.flow_nodes: pd.DataFrame = pd.DataFrame()
        self.flow_lines: pd.DataFrame = pd.DataFrame()
        self.flow_stats: dict[str, Any] = {}
        self.flow_error: str | None = None

        # Scene state
        self.node_items: dict[str, NodeItem] = {}
        self.line_items: dict[str, LineItem] = {}
        self.node_to_lines: dict[str, set[str]] = {}

        # Selection
        self.selected_node_id: str | None = None
        self.selected_line_id: str | None = None
        self.connect_source_id: str | None = None

        # Internal flags
        self._updating_forms = False
        self._dragging = False
        self._dirty_after_drag = False
        self._is_rebuilding = False
        self._last_selected_kind = "substation"
        self._mode_hint = ""

        # Debounce timer for solver
        self.solve_timer = QTimer(self)
        self.solve_timer.setSingleShot(True)
        self.solve_timer.timeout.connect(self._run_and_refresh)

        self._build_ui()
        self._rebuild_scene()
        self._run_and_refresh()

    # -----------------------------------------------------------------------
    # DataFrame helpers
    # -----------------------------------------------------------------------

    def _node_index(self, node_id: str) -> int | None:
        idx = self.nodes_df.index[self.nodes_df["id"] == node_id]
        return int(idx[0]) if len(idx) > 0 else None

    def _line_index(self, line_id: str) -> int | None:
        idx = self.lines_df.index[self.lines_df["id"] == line_id]
        return int(idx[0]) if len(idx) > 0 else None

    def _node_ids_set(self) -> set[str]:
        return set(self.nodes_df["id"].tolist())

    # -----------------------------------------------------------------------
    # UI construction
    # -----------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QHBoxLayout(root)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # Canvas (left, wider)
        self.scene = QGraphicsScene(self)
        self.scene.setSceneRect(
            QRectF(-SCENE_HALF_W, -SCENE_HALF_H, 2 * SCENE_HALF_W, 2 * SCENE_HALF_H)
        )
        self.scene.setBackgroundBrush(QColor("#111821"))
        self.view = GridView(self.scene)
        self.view.setMinimumWidth(980)
        self.view.node_clicked.connect(self._on_view_node_clicked)
        self.view.line_clicked.connect(self._on_view_line_clicked)
        self.view.canvas_clicked.connect(self._on_view_canvas_clicked)
        self.view.zoom_fit_requested.connect(self._zoom_to_fit)
        main_layout.addWidget(self.view, 4)

        # Control panel (right)
        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(6, 4, 6, 4)
        panel_layout.setSpacing(8)
        main_layout.addWidget(panel, 2)

        panel_layout.addWidget(self._build_mode_panel())
        panel_layout.addWidget(self._build_solve_panel())
        panel_layout.addWidget(self._build_stats_panel())

        self.selection_stack = QStackedWidget()
        self.selection_stack.addWidget(self._build_empty_panel())
        self.selection_stack.addWidget(self._build_node_panel())
        self.selection_stack.addWidget(self._build_line_panel())
        panel_layout.addWidget(self.selection_stack, 1)

        panel_layout.addWidget(self._build_io_panel())

        self.hint_label = QLabel()
        self.hint_label.setWordWrap(True)
        panel_layout.addWidget(self.hint_label)

        self.statusBar().showMessage("Valmis.")
        self._on_mode_changed(self.mode_combo.currentText())

    def _build_mode_panel(self) -> QGroupBox:
        box = QGroupBox("Kanvastila")
        form = QFormLayout(box)
        form.setContentsMargins(10, 10, 10, 10)
        form.setSpacing(8)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Edit", "Add node", "Connect nodes", "Toggle separators"])
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        form.addRow("Tila", self.mode_combo)

        self.keep_source = QCheckBox("Säilytä lähtösolmu yhdistyksen jälkeen")
        self.keep_source.setChecked(True)
        form.addRow("", self.keep_source)

        self.new_node_is_connection_point = QCheckBox("Uudet solmut ovat liityntäpisteitä")
        self.new_node_is_connection_point.setChecked(False)
        form.addRow("", self.new_node_is_connection_point)

        self.new_node_free_capacity = QDoubleSpinBox()
        self.new_node_free_capacity.setDecimals(1)
        self.new_node_free_capacity.setRange(0.0, 1_000_000.0)
        self.new_node_free_capacity.setSuffix(" MW")
        self.new_node_free_capacity.setEnabled(False)
        self.new_node_is_connection_point.toggled.connect(self.new_node_free_capacity.setEnabled)
        form.addRow("Vapaa kapas. (uusi)", self.new_node_free_capacity)

        fit_btn = QPushButton("Sovita näkymä  (Ctrl+0)")
        fit_btn.clicked.connect(self._zoom_to_fit)
        form.addRow("", fit_btn)

        return box

    def _build_solve_panel(self) -> QGroupBox:
        box = QGroupBox("Tehonlaskenta")
        form = QFormLayout(box)
        form.setContentsMargins(10, 10, 10, 10)
        form.setSpacing(8)

        self.engine_combo = QComboBox()
        engines = ["PyPSA LPF", "Internal DC"] if PYPSA_AVAILABLE else ["Internal DC"]
        self.engine_combo.addItems(engines)
        self.engine_combo.currentTextChanged.connect(self._schedule_solve)
        form.addRow("Laskin", self.engine_combo)

        self.auto_solve = QCheckBox("Automaattinen laskenta")
        self.auto_solve.setChecked(True)
        form.addRow("", self.auto_solve)

        run_btn = QPushButton("Laske nyt")
        run_btn.clicked.connect(self._run_and_refresh)
        form.addRow("", run_btn)

        return box

    def _build_stats_panel(self) -> QGroupBox:
        box = QGroupBox("Verkkotunnusluvut")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(10, 10, 10, 10)
        self.stats_label = QLabel("-")
        self.stats_label.setWordWrap(True)
        layout.addWidget(self.stats_label)
        return box

    def _build_empty_panel(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(8, 8, 8, 8)
        txt = QLabel(
            "Valitse solmu tai johto muokkaamista varten.\n\n"
            "Symbolit:\n"
            "○  Tuottaja (generaattori)\n"
            "□  Sähköasema (kiskosolmu)\n"
            "▽  Kuluttaja (kuorma)\n"
            "◇  Liityntäpiste (kapasiteetti)\n\n"
            "Add node -tilassa klikkaa tyhjää kanvasta.\n"
            "Ctrl+0 sovittaa näkymän."
        )
        txt.setWordWrap(True)
        layout.addWidget(txt)
        layout.addStretch(1)
        return w

    def _build_node_panel(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        f.setContentsMargins(8, 8, 8, 8)
        f.setSpacing(6)

        self.node_id_label = QLabel("-")
        f.addRow("Solmu-ID", self.node_id_label)

        self.node_name = QLineEdit()
        f.addRow("Nimi", self.node_name)

        self.node_kind = QComboBox()
        self.node_kind.addItems(KIND_OPTIONS)
        f.addRow("Tyyppi", self.node_kind)

        self.node_gen = QDoubleSpinBox()
        self.node_gen.setDecimals(2)
        self.node_gen.setRange(0.0, 1_000_000.0)
        self.node_gen.setSuffix(" MW")
        f.addRow("Tuotanto", self.node_gen)

        self.node_load = QDoubleSpinBox()
        self.node_load.setDecimals(2)
        self.node_load.setRange(0.0, 1_000_000.0)
        self.node_load.setSuffix(" MW")
        f.addRow("Kulutus", self.node_load)

        self.node_free_capacity = QDoubleSpinBox()
        self.node_free_capacity.setDecimals(1)
        self.node_free_capacity.setRange(0.0, 1_000_000.0)
        self.node_free_capacity.setSuffix(" MW")
        f.addRow("Vapaa kapasiteetti", self.node_free_capacity)

        self.node_attach_load = QCheckBox("Liitä kuorma asemalle (visuaalinen)")
        f.addRow("", self.node_attach_load)
        self.node_parent_station = QComboBox()
        f.addRow("Yläasema", self.node_parent_station)

        self.node_slack = QCheckBox("Slack-solmu")
        f.addRow("", self.node_slack)
        self.node_active = QCheckBox("Aktiivinen")
        self.node_active.setChecked(True)
        f.addRow("", self.node_active)

        self.node_kind.currentTextChanged.connect(self._sync_node_form_fields)
        self.node_attach_load.toggled.connect(self._sync_node_form_fields)

        buttons = QWidget()
        bl = QHBoxLayout(buttons)
        bl.setContentsMargins(0, 0, 0, 0)
        apply_btn = QPushButton("Tallenna solmu")
        apply_btn.clicked.connect(self._apply_node_form)
        del_btn = QPushButton("Poista solmu")
        del_btn.clicked.connect(self._delete_selected_node)
        bl.addWidget(apply_btn)
        bl.addWidget(del_btn)
        f.addRow(buttons)
        return w

    def _build_line_panel(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        f.setContentsMargins(8, 8, 8, 8)
        f.setSpacing(6)

        self.line_id_label = QLabel("-")
        self.line_from_to = QLabel("-")
        f.addRow("Johto-ID", self.line_id_label)
        f.addRow("Väli", self.line_from_to)

        self.line_x = QDoubleSpinBox()
        self.line_x.setDecimals(4)
        self.line_x.setRange(0.0010, 100.0)
        f.addRow("Reaktanssi x (pu)", self.line_x)

        self.line_limit = QDoubleSpinBox()
        self.line_limit.setDecimals(1)
        self.line_limit.setRange(1.0, 1_000_000.0)
        self.line_limit.setSuffix(" MW")
        f.addRow("Kapasiteetti", self.line_limit)

        self.line_active = QCheckBox("Johto aktiivinen")
        self.line_active.setChecked(True)
        f.addRow("", self.line_active)

        self.line_sep = QCheckBox("Erotin kiinni")
        self.line_sep.setChecked(True)
        f.addRow("", self.line_sep)

        buttons = QWidget()
        bl = QHBoxLayout(buttons)
        bl.setContentsMargins(0, 0, 0, 0)
        apply_btn = QPushButton("Tallenna johto")
        apply_btn.clicked.connect(self._apply_line_form)
        del_btn = QPushButton("Poista johto")
        del_btn.clicked.connect(self._delete_selected_line)
        bl.addWidget(apply_btn)
        bl.addWidget(del_btn)
        f.addRow(buttons)
        return w

    def _build_io_panel(self) -> QGroupBox:
        box = QGroupBox("Mallitiedosto")
        layout = QHBoxLayout(box)
        layout.setContentsMargins(10, 10, 10, 10)
        new_btn = QPushButton("Tyhjennä")
        new_btn.clicked.connect(self._new_empty_model)
        save_btn = QPushButton("Tallenna JSON")
        save_btn.clicked.connect(self._save_json)
        load_btn = QPushButton("Lataa JSON")
        load_btn.clicked.connect(self._load_json)
        layout.addWidget(new_btn)
        layout.addWidget(save_btn)
        layout.addWidget(load_btn)
        return box

    # -----------------------------------------------------------------------
    # Node form helpers
    # -----------------------------------------------------------------------

    def _refresh_parent_station_combo(self, selected: str = "") -> None:
        current_id = self.selected_node_id or ""
        stations = (
            self.nodes_df[self.nodes_df["kind"].isin(["substation", "connection_point"])]
            ["id"].astype(str).tolist()
        )
        if current_id:
            stations = [s for s in stations if s != current_id]
        self.node_parent_station.clear()
        self.node_parent_station.addItem("-")
        for sid in stations:
            self.node_parent_station.addItem(sid)
        if selected and selected in stations:
            self.node_parent_station.setCurrentText(selected)
        else:
            self.node_parent_station.setCurrentIndex(0)

    def _sync_node_form_fields(self) -> None:
        if not hasattr(self, "node_kind"):
            return
        prev = (
            self.node_parent_station.currentText()
            if hasattr(self, "node_parent_station") else ""
        )
        self._refresh_parent_station_combo("" if prev == "-" else str(prev))

        kind = self.node_kind.currentText()
        is_cp = kind == "connection_point"
        is_consumer = kind == "consumer"

        self.node_gen.setEnabled(not is_cp)
        self.node_load.setEnabled(not is_cp)
        self.node_free_capacity.setEnabled(is_cp)
        self.node_attach_load.setEnabled(is_consumer)
        if not is_consumer and self.node_attach_load.isChecked():
            self.node_attach_load.setChecked(False)
        self.node_parent_station.setEnabled(is_consumer and self.node_attach_load.isChecked())

    # -----------------------------------------------------------------------
    # Zoom-to-fit
    # -----------------------------------------------------------------------

    def _zoom_to_fit(self) -> None:
        if not self.node_items:
            return
        rect = self.scene.itemsBoundingRect()
        if rect.isNull():
            return
        self.view.fitInView(rect.adjusted(-60.0, -60.0, 60.0, 60.0), Qt.KeepAspectRatio)

    # -----------------------------------------------------------------------
    # Scene management
    # -----------------------------------------------------------------------

    def _rebuild_scene(self) -> None:
        self._is_rebuilding = True
        self.scene.clear()
        self.node_items.clear()
        self.line_items.clear()
        self.node_to_lines = {nid: set() for nid in self.nodes_df["id"].tolist()}

        for row in self.nodes_df.itertuples(index=False):
            item = NodeItem(str(row.id), str(row.kind))
            item.setPos(QPointF(float(row.x) * SCALE, -float(row.y) * SCALE))
            # Connect signals – no app reference inside NodeItem.
            item.moved.connect(self._on_node_moved)
            item.drag_started.connect(self._on_drag_started)
            item.drag_ended.connect(self._on_drag_ended)
            self.node_items[str(row.id)] = item
            self.scene.addItem(item)

        for row in self.lines_df.itertuples(index=False):
            n0 = self.node_items.get(str(row.from_bus))
            n1 = self.node_items.get(str(row.to_bus))
            if n0 is None or n1 is None:
                continue
            li = LineItem(str(row.id), n0, n1)
            self.line_items[str(row.id)] = li
            self.scene.addItem(li)
            self.node_to_lines[str(row.from_bus)].add(str(row.id))
            self.node_to_lines[str(row.to_bus)].add(str(row.id))

        self._is_rebuilding = False
        self._update_visuals()

    def _update_visuals(self) -> None:
        line_res = (
            {str(r.id): r for r in self.flow_lines.itertuples(index=False)}
            if len(self.flow_lines) else {}
        )
        node_res = (
            {str(r.id): r for r in self.flow_nodes.itertuples(index=False)}
            if len(self.flow_nodes) else {}
        )
        self._update_node_visuals(node_res)
        self._update_line_visuals(line_res)
        self._update_stats_label()

    def _update_node_visuals(self, node_res: dict[str, Any]) -> None:
        label_color = QColor("#f2f4f8")
        for node_id, item in self.node_items.items():
            rows = self.nodes_df[self.nodes_df["id"] == node_id]
            if rows.empty:
                continue
            row = rows.iloc[0]
            active = bool(row["active"])
            kind = str(row["kind"])
            slack = bool(row["is_slack"])
            is_conn = bool(row["is_connection_point"])
            is_attached_visual = (kind == "consumer") and bool(row.get("attach_load_to_parent", False))
            cap_cfg = float(row["free_capacity_mw"])
            used_cap = 0.0
            free_cap = cap_cfg

            if not active:
                fill = QColor("#4c5664")
            elif kind == "producer":
                fill = QColor("#1e90ff")
            elif kind == "consumer":
                fill = QColor("#ff7f24")
            elif kind == "connection_point":
                fill = QColor("#f6d365")
            else:
                fill = QColor("#e8e8f0")

            pen = QPen(QColor("#ffd166"), 2.8) if slack else QPen(QColor("#111111"), 1.4)
            item.set_appearance(kind, pen, fill)

            nr = node_res.get(node_id)
            cp_disp = 0.0
            if nr is not None:
                p_display_mw = float(nr.net_balanced_mw)
                if is_attached_visual:
                    p_display_mw = float(row["gen_mw"]) - float(row["load_mw"])
                text = f"{row['name']}\nP {p_display_mw:+.1f} MW"
                if is_conn and hasattr(nr, "connection_used_mw"):
                    used_cap = float(nr.connection_used_mw)
                    free_cap = float(nr.connection_free_mw)
                if is_conn and hasattr(nr, "connection_dispatch_mw"):
                    cp_disp = float(nr.connection_dispatch_mw)
            else:
                text = str(row["name"])
                if is_attached_visual:
                    p_display_mw = float(row["gen_mw"]) - float(row["load_mw"])
                    text += f"\nP {p_display_mw:+.1f} MW"

            if is_conn:
                text += f"\nVapaa {free_cap:.1f} MW"
            item.label.setText(text)
            item.label.setBrush(label_color)

            tip_parts = [
                f"{row['name']} ({node_id})",
                f"Tyyppi: {kind}",
                f"Tuotanto: {float(row['gen_mw']):.1f} MW",
                f"Kulutus: {float(row['load_mw']):.1f} MW",
            ]
            if kind == "consumer" and bool(row.get("attach_load_to_parent", False)):
                parent = str(row.get("parent_station_id", "")) or "-"
                tip_parts.append(f"Liitetty asemaan: {parent} (visuaalinen kuormaliitos)")
            if is_conn:
                tip_parts.extend([
                    "Liityntäpiste: kyllä",
                    f"Kapasiteetti: {cap_cfg:.1f} MW",
                    f"Käytössä: {used_cap:.1f} MW",
                    f"Vapaa: {free_cap:.1f} MW",
                    f"Dispatch: {cp_disp:+.1f} MW",
                ])
            item.setToolTip("\n".join(tip_parts))

    def _update_line_visuals(self, line_res: dict[str, Any]) -> None:
        label_color = QColor("#e8edf5")
        for line_id, item in self.line_items.items():
            rows = self.lines_df[self.lines_df["id"] == line_id]
            if rows.empty:
                continue
            row = rows.iloc[0]
            active = bool(row["active"])
            closed = bool(row["separator_closed"])
            lr = line_res.get(line_id)
            load_pct = float(lr.loading_pct) if lr else 0.0
            flow = float(lr.flow_mw) if lr else 0.0
            visual_only = bool(getattr(lr, "visual_only", False)) if lr else False

            width = 2.2
            if visual_only:
                color, style, text = QColor("#9da9b8"), Qt.DotLine, "VISUAL"
            elif not active:
                color, style, text = QColor("#7c8797"), Qt.DotLine, "OFF"
            elif not closed:
                color, style, text = QColor("#ffffff"), Qt.DashLine, "AUKI"
            else:
                color = loading_color(load_pct)
                style = Qt.SolidLine
                text = f"{load_pct:.0f}% | {flow:+.1f} MW"

            pen = QPen(color, width, style)
            pen.setCapStyle(Qt.RoundCap)
            item.setPen(pen)
            item.label.setText(text)
            item.label.setBrush(label_color)
            item.set_flow_indicator(flow, active, closed, color)

            tip_parts = [
                f"{row['id']}: {row['from_bus']} → {row['to_bus']}",
                f"X = {float(row['x_pu']):.4f} pu",
                f"Kapasiteetti = {float(row['limit_mw']):.1f} MW",
                f"Tehovirta = {flow:+.2f} MW",
                f"Kuormitus = {load_pct:.1f} %",
            ]
            if visual_only:
                tip_parts.append("Visuaalinen johto (ei mukana laskennassa)")
            item.setToolTip("\n".join(tip_parts))
            item._refresh_arrow()

    def _update_stats_label(self) -> None:
        if not self.flow_stats:
            self.stats_label.setText("Ei tuloksia.")
            return
        s = self.flow_stats
        lines = [
            f"Laskin: {s.get('engine', '-')}",
            f"Tuotanto yht.: {s.get('total_gen_mw', 0.0):.1f} MW",
            f"Kulutus yht.:  {s.get('total_load_mw', 0.0):.1f} MW",
            f"Slack: {s.get('slack_id', '-')}",
            f"Slack-säätö:   {s.get('slack_adjust_mw', 0.0):+.1f} MW",
            f"Max. kuormitus: {s.get('max_loading_pct', 0.0):.1f} %",
            f"Ylikuormitettuja johtoja: {s.get('overloaded_count', 0)}",
        ]
        cp_n = int(s.get("connection_point_count", 0))
        if cp_n > 0:
            lines.extend([
                f"Liityntäpisteitä: {cp_n}",
                f"LP tuonti-dispatch: {s.get('cp_dispatch_import_mw', 0.0):.1f} MW",
                f"LP vienti-dispatch: {s.get('cp_dispatch_export_mw', 0.0):.1f} MW",
                f"Vapain LP-kapasiteetti: {s.get('min_connection_free_mw', 0.0):.1f} MW",
                f"Ylikuormitettuja LP: {s.get('connection_overloaded_count', 0)}",
            ])
        vis_n = int(s.get("attached_load_node_count", 0))
        if vis_n > 0:
            lines.extend([
                f"Liitettyä kuormasolmuja: {vis_n}",
                f"Siirretty asemille: {s.get('attached_load_transferred_mw', 0.0):.1f} MW",
                f"Visuaalisia johtoja: {s.get('visual_line_count', 0)}",
            ])
        if self.flow_error:
            lines.append(f"⚠ {self.flow_error}")
        self.stats_label.setText("\n".join(lines))

    # -----------------------------------------------------------------------
    # Slot: view signals → mode dispatch
    # -----------------------------------------------------------------------

    def _on_view_node_clicked(self, node_id: str) -> None:
        mode = self.mode_combo.currentText()
        if mode == "Connect nodes":
            self._connect_click(node_id)
        else:
            self._select_node(node_id)

    def _on_view_line_clicked(self, line_id: str) -> None:
        mode = self.mode_combo.currentText()
        if mode == "Toggle separators":
            self._toggle_separator(line_id)
        else:
            self._select_line(line_id)

    def _on_view_canvas_clicked(self, scene_pos: QPointF) -> None:
        mode = self.mode_combo.currentText()
        if mode == "Add node":
            self._add_node_at(scene_pos)
        else:
            self._clear_selection()

    # -----------------------------------------------------------------------
    # Slot: NodeItem drag signals
    # -----------------------------------------------------------------------

    def _on_drag_started(self) -> None:
        self._dragging = True

    def _on_drag_ended(self) -> None:
        self._dragging = False
        if self._dirty_after_drag and self.auto_solve.isChecked():
            self._schedule_solve()

    def _on_node_moved(self, node_id: str, pos: QPointF) -> None:
        if self._is_rebuilding:
            return
        for line_id in self.node_to_lines.get(node_id, set()):
            li = self.line_items.get(line_id)
            if li is not None:
                li.update_geometry()
        idx = self._node_index(node_id)
        if idx is not None:
            self.nodes_df.at[idx, "x"] = float(pos.x() / SCALE)
            self.nodes_df.at[idx, "y"] = float(-pos.y() / SCALE)
            self._dirty_after_drag = True
            if self.auto_solve.isChecked() and not self._dragging:
                self.solve_timer.start(DRAG_DEBOUNCE_MS)

    # -----------------------------------------------------------------------
    # Solve scheduling
    # -----------------------------------------------------------------------

    def _schedule_solve(self) -> None:
        if self.auto_solve.isChecked():
            self.solve_timer.start(SOLVE_DEBOUNCE_MS)

    def _run_and_refresh(self) -> None:
        t0 = time.perf_counter()
        self.flow_error = None
        self.nodes_df, self.lines_df, errs = sanitize(self.nodes_df, self.lines_df)

        if len(self.nodes_df) == 0:
            engine = self.engine_combo.currentText()
            self.flow_nodes = self.nodes_df.copy()
            self.flow_lines = pd.DataFrame(
                columns=["id", "flow_mw", "loading_pct", "active", "separator_closed", "visual_only"]
            )
            self.flow_stats = empty_stats(engine)
            base_msg = "Lisää vähintään yksi solmu tehonlaskentaa varten."
            self.flow_error = f"{'; '.join(errs)}; {base_msg}" if errs else base_msg
            self._update_visuals()
            self._dirty_after_drag = False
            self.statusBar().showMessage(self.flow_error)
            return

        if errs:
            self.flow_error = "; ".join(errs)

        engine = self.engine_combo.currentText()
        self.flow_nodes, self.flow_lines, self.flow_stats, run_err = run_power_flow(
            self.nodes_df, self.lines_df, engine,
        )
        if run_err:
            self.flow_error = (
                run_err if not self.flow_error else f"{self.flow_error}; {run_err}"
            )

        cp_short = float(self.flow_stats.get("cp_dispatch_shortfall_mw", 0.0))
        if cp_short > EPS:
            self._append_error(f"LP-kapasiteettivaje: {cp_short:.1f} MW (slack kompensoi).")
        cp_over = int(self.flow_stats.get("connection_overloaded_count", 0))
        if cp_over > 0:
            self._append_error(f"{cp_over} liityntäpistettä ylittää kapasiteetin.")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        status = (
            f"{engine} | {len(self.nodes_df)} solmua, {len(self.lines_df)} johtoa"
            f" | Laskenta-aika {elapsed_ms:.1f} ms"
        )
        if self.flow_error:
            status += f" | ⚠ {self.flow_error}"
        self.statusBar().showMessage(status)

        self._update_visuals()
        self._dirty_after_drag = False

    def _append_error(self, msg: str) -> None:
        self.flow_error = msg if not self.flow_error else f"{self.flow_error}; {msg}"

    # -----------------------------------------------------------------------
    # Mode / selection
    # -----------------------------------------------------------------------

    def _on_mode_changed(self, mode: str) -> None:
        # Disable rubber-band in Add-node mode so clicks don't start a selection rect.
        if hasattr(self, "view"):
            drag = QGraphicsView.NoDrag if mode == "Add node" else QGraphicsView.RubberBandDrag
            self.view.setDragMode(drag)
        self._mode_hint = _MODE_TIPS.get(mode, "")
        if mode != "Connect nodes":
            self.connect_source_id = None
        self._refresh_connect_selection()

    def _refresh_connect_selection(self) -> None:
        for item in self.node_items.values():
            item.setOpacity(1.0)
        extra = ""
        if (
            self.mode_combo.currentText() == "Connect nodes"
            and self.connect_source_id in self.node_items
        ):
            self.node_items[self.connect_source_id].setOpacity(0.72)
            extra = f"\nLähtösolmu: {self.connect_source_id}"
        if hasattr(self, "hint_label"):
            self.hint_label.setText(self._mode_hint + extra)

    def _clear_selection(self) -> None:
        self.selected_node_id = None
        self.selected_line_id = None
        self.selection_stack.setCurrentIndex(0)

    def _select_node(self, node_id: str) -> None:
        if node_id not in self._node_ids_set():
            return
        self.selected_node_id = node_id
        self.selected_line_id = None
        row = self.nodes_df[self.nodes_df["id"] == node_id].iloc[0]

        self._updating_forms = True
        self.node_id_label.setText(node_id)
        self.node_name.setText(str(row["name"]))
        self.node_kind.setCurrentText(str(row["kind"]))
        self.node_gen.setValue(float(row["gen_mw"]))
        self.node_load.setValue(float(row["load_mw"]))
        self.node_free_capacity.setValue(float(row["free_capacity_mw"]))
        self.node_attach_load.setChecked(bool(row["attach_load_to_parent"]))
        self._refresh_parent_station_combo(str(row["parent_station_id"]))
        self.node_slack.setChecked(bool(row["is_slack"]))
        self.node_active.setChecked(bool(row["active"]))
        self._sync_node_form_fields()
        self._updating_forms = False
        self.selection_stack.setCurrentIndex(1)

    def _select_line(self, line_id: str) -> None:
        if self._line_index(line_id) is None:
            return
        self.selected_node_id = None
        self.selected_line_id = line_id
        row = self.lines_df[self.lines_df["id"] == line_id].iloc[0]

        self._updating_forms = True
        self.line_id_label.setText(line_id)
        self.line_from_to.setText(f"{row['from_bus']} ↔ {row['to_bus']}")
        self.line_x.setValue(float(row["x_pu"]))
        self.line_limit.setValue(float(row["limit_mw"]))
        self.line_active.setChecked(bool(row["active"]))
        self.line_sep.setChecked(bool(row["separator_closed"]))
        self._updating_forms = False
        self.selection_stack.setCurrentIndex(2)

    # -----------------------------------------------------------------------
    # Data mutations
    # -----------------------------------------------------------------------

    def _add_node_at(self, scene_pos: QPointF) -> None:
        node_id = next_free_id("N", self.nodes_df["id"].astype(str).tolist())
        name = f"Node {node_id[1:]}" if len(node_id) > 1 else node_id
        kind = self._last_selected_kind if self._last_selected_kind in KIND_OPTIONS else "substation"
        is_conn = self.new_node_is_connection_point.isChecked()
        if is_conn:
            kind = "connection_point"
        free_cap = float(self.new_node_free_capacity.value()) if kind == "connection_point" else 0.0

        new_row = {
            "id": node_id, "name": name, "kind": kind,
            "x": float(scene_pos.x() / SCALE), "y": float(-scene_pos.y() / SCALE),
            "gen_mw": 0.0, "load_mw": 0.0, "is_slack": False, "active": True,
            "is_connection_point": kind == "connection_point",
            "free_capacity_mw": free_cap,
            "attach_load_to_parent": False, "parent_station_id": "",
        }
        self.nodes_df = pd.concat(
            [self.nodes_df, pd.DataFrame([new_row], columns=NODE_COLUMNS)],
            ignore_index=True,
        )
        self._rebuild_scene()
        self._select_node(node_id)
        self._schedule_solve()

    def _connect_click(self, node_id: str) -> None:
        if self.connect_source_id is None:
            self.connect_source_id = node_id
            self._refresh_connect_selection()
            return
        if self.connect_source_id == node_id:
            return

        frm, to = self.connect_source_id, node_id
        already_exists = (
            ((self.lines_df["from_bus"] == frm) & (self.lines_df["to_bus"] == to))
            | ((self.lines_df["from_bus"] == to) & (self.lines_df["to_bus"] == frm))
        )
        if already_exists.any():
            if not self.keep_source.isChecked():
                self.connect_source_id = node_id
            self._refresh_connect_selection()
            return

        line_id = next_free_id("L", self.lines_df["id"].astype(str).tolist())
        new_line = {
            "id": line_id, "from_bus": frm, "to_bus": to,
            "x_pu": DEFAULT_X_PU, "limit_mw": DEFAULT_LIMIT_MW,
            "active": True, "separator_closed": True,
        }
        self.lines_df = pd.concat(
            [self.lines_df, pd.DataFrame([new_line], columns=LINE_COLUMNS)],
            ignore_index=True,
        )
        self._rebuild_scene()
        self._select_line(line_id)
        self.connect_source_id = frm if self.keep_source.isChecked() else node_id
        self._refresh_connect_selection()
        self._schedule_solve()

    def _toggle_separator(self, line_id: str) -> None:
        idx = self._line_index(line_id)
        if idx is None:
            return
        self.lines_df.at[idx, "separator_closed"] = not bool(
            self.lines_df.at[idx, "separator_closed"]
        )
        self._select_line(line_id)
        self._schedule_solve()
        self._update_visuals()

    def _apply_node_form(self) -> None:
        if self._updating_forms or self.selected_node_id is None:
            return
        idx = self._node_index(self.selected_node_id)
        if idx is None:
            return

        kind = self.node_kind.currentText()
        is_cp = kind == "connection_point"
        attach_load = (kind == "consumer") and self.node_attach_load.isChecked()
        parent_id = str(self.node_parent_station.currentText()).strip()
        if parent_id == "-":
            parent_id = ""
        if attach_load and not parent_id:
            QMessageBox.warning(
                self, "Solmuasetukset",
                "Valitse yläasema, kun 'Liitä kuorma asemalle' on aktiivinen.",
            )
            return

        df = self.nodes_df
        df.at[idx, "name"] = self.node_name.text().strip() or self.selected_node_id
        df.at[idx, "kind"] = kind
        df.at[idx, "gen_mw"] = 0.0 if is_cp else float(self.node_gen.value())
        df.at[idx, "load_mw"] = 0.0 if is_cp else float(self.node_load.value())
        df.at[idx, "active"] = self.node_active.isChecked()
        df.at[idx, "is_connection_point"] = is_cp
        df.at[idx, "free_capacity_mw"] = float(self.node_free_capacity.value()) if is_cp else 0.0
        df.at[idx, "attach_load_to_parent"] = attach_load
        df.at[idx, "parent_station_id"] = parent_id if attach_load else ""

        if self.node_slack.isChecked():
            df["is_slack"] = False
            df.at[idx, "is_slack"] = True
        else:
            df.at[idx, "is_slack"] = False

        self._last_selected_kind = kind
        self._update_visuals()
        self._schedule_solve()

    def _apply_line_form(self) -> None:
        if self._updating_forms or self.selected_line_id is None:
            return
        idx = self._line_index(self.selected_line_id)
        if idx is None:
            return
        df = self.lines_df
        df.at[idx, "x_pu"] = float(self.line_x.value())
        df.at[idx, "limit_mw"] = float(self.line_limit.value())
        df.at[idx, "active"] = self.line_active.isChecked()
        df.at[idx, "separator_closed"] = self.line_sep.isChecked()
        self._update_visuals()
        self._schedule_solve()

    def _delete_selected_node(self) -> None:
        if self.selected_node_id is None:
            return
        answer = QMessageBox.question(
            self, "Poista solmu",
            f"Poistetaanko solmu {self.selected_node_id} ja kaikki sen johdot?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        nid = self.selected_node_id
        self.nodes_df = self.nodes_df[self.nodes_df["id"] != nid].reset_index(drop=True)
        self.lines_df = self.lines_df[
            (self.lines_df["from_bus"] != nid) & (self.lines_df["to_bus"] != nid)
        ].reset_index(drop=True)
        self._clear_selection()
        self._rebuild_scene()
        self._schedule_solve()

    def _delete_selected_line(self) -> None:
        if self.selected_line_id is None:
            return
        answer = QMessageBox.question(
            self, "Poista johto",
            f"Poistetaanko johto {self.selected_line_id}?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self.lines_df = self.lines_df[
            self.lines_df["id"] != self.selected_line_id
        ].reset_index(drop=True)
        self._clear_selection()
        self._rebuild_scene()
        self._schedule_solve()

    # -----------------------------------------------------------------------
    # Model I/O
    # -----------------------------------------------------------------------

    def _new_empty_model(self) -> None:
        answer = QMessageBox.question(
            self, "Tyhjennä malli",
            "Tyhjennetäänkö kaikki solmut ja johdot?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self.nodes_df = pd.DataFrame(columns=NODE_COLUMNS)
        self.lines_df = pd.DataFrame(columns=LINE_COLUMNS)
        self.flow_nodes = pd.DataFrame()
        self.flow_lines = pd.DataFrame()
        self.flow_stats = {}
        self.flow_error = "Tyhjä malli. Lisää solmuja 'Add node' -tilassa."
        self.connect_source_id = None
        self._clear_selection()
        self._rebuild_scene()
        self._update_stats_label()
        self._refresh_connect_selection()
        self.statusBar().showMessage(self.flow_error)

    def _save_json(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Tallenna malli", "grid_model.json", "JSON (*.json)"
        )
        if not path:
            return
        payload = {
            "version": MODEL_FORMAT_VERSION,
            "nodes": self.nodes_df[NODE_COLUMNS].to_dict(orient="records"),
            "lines": self.lines_df[LINE_COLUMNS].to_dict(orient="records"),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        self.statusBar().showMessage(f"Tallennettu: {path}")

    def _load_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Lataa malli", "", "JSON (*.json)"
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            version = payload.get("version", 1)
            if version > MODEL_FORMAT_VERSION:
                QMessageBox.warning(
                    self, "Versiovaroitus",
                    f"Tiedoston versio {version}, sovellus tukee enintään versiota "
                    f"{MODEL_FORMAT_VERSION}. Osa ominaisuuksista ei välttämättä lataudu oikein.",
                )
            nodes = pd.DataFrame(payload.get("nodes", []))
            lines = pd.DataFrame(payload.get("lines", []))
            nodes, lines, errs = sanitize(nodes, lines)
            if errs:
                QMessageBox.warning(self, "Latausvaroitus", "\n".join(errs))
            self.nodes_df = nodes
            self.lines_df = lines
            self._clear_selection()
            self._rebuild_scene()
            self._run_and_refresh()
            self.statusBar().showMessage(f"Ladattu: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Latausvirhe", str(exc))
