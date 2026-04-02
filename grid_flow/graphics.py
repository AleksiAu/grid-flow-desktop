"""Qt graphics items and view.

NodeItem and LineItem emit Qt signals instead of holding a back-reference to
the main window.  GridView emits node_clicked / line_clicked / canvas_clicked
signals so the window can route events without the view knowing about modes.
"""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

from .constants import (
    ARROW_BASE_LENGTH,
    ARROW_HALF_WIDTH,
    ARROW_TIP_LENGTH,
    LINE_HIT_WIDTH,
    NODE_RADIUS,
    ZOOM_FACTOR,
    is_negligible,
    symbol_detail_color,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_item(item: QGraphicsItem | None) -> NodeItem | LineItem | None:
    """Walk the parent chain to find the first NodeItem or LineItem."""
    cur = item
    while cur is not None:
        if isinstance(cur, (NodeItem, LineItem)):
            return cur
        cur = cur.parentItem()
    return None


# ---------------------------------------------------------------------------
# NodeItem
# ---------------------------------------------------------------------------

class NodeItem(QGraphicsObject):
    """Custom node graphic with IEC-inspired symbol per node kind.

    Symbols
    -------
    producer        ○  circle + sine wave        (IEC 60617 generator)
    substation      □  square + busbar stubs      (busbar + feeders)
    consumer        ▽  downward triangle + ground (load)
    connection_point ◇ diamond + centre dot       (connection point)
    """

    # Signals – consumed by GridDesktopWindow, no direct app reference needed.
    moved = Signal(str, QPointF)   # (node_id, new_scene_pos)
    drag_started = Signal()
    drag_ended = Signal()

    R = NODE_RADIUS

    def __init__(self, node_id: str, kind: str = "substation", parent=None) -> None:
        super().__init__(parent)
        self.node_id = node_id
        self._kind: str = kind
        self._pen: QPen = QPen(QColor("#111111"), 1.2)
        self._fill: QColor = QColor("#f5f5f5")

        self.setFlag(QGraphicsItem.ItemIsSelectable, True)
        self.setFlag(QGraphicsItem.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.ItemSendsGeometryChanges, True)
        self.setZValue(20)

        self.label = QGraphicsSimpleTextItem("", self)
        self.label.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self.label.setPos(self.R + 4, -self.R)
        self.label.setZValue(24)

    # ---- Appearance API ----

    def set_appearance(self, kind: str, pen: QPen, fill: QColor) -> None:
        """Update symbol kind and colours without a full scene rebuild."""
        changed = self._kind != kind
        self._kind = kind
        self._pen = pen
        self._fill = fill
        if changed:
            self.prepareGeometryChange()
        self.update()

    # ---- QGraphicsItem interface ----

    def boundingRect(self) -> QRectF:
        R = self.R + 4.0
        return QRectF(-R, -R, 2.0 * R, 2.0 * R)

    def shape(self) -> QPainterPath:
        """Hit area matches the drawn symbol outline."""
        R = self.R
        path = QPainterPath()
        kind = self._kind
        if kind == "producer":
            path.addEllipse(QRectF(-R, -R, 2.0 * R, 2.0 * R))
        elif kind == "consumer":
            path.moveTo(0.0, R * 0.9)
            path.lineTo(-R * 0.9, -R * 0.65)
            path.lineTo(R * 0.9, -R * 0.65)
            path.closeSubpath()
        elif kind == "connection_point":
            path.moveTo(0.0, -R)
            path.lineTo(R, 0.0)
            path.lineTo(0.0, R)
            path.lineTo(-R, 0.0)
            path.closeSubpath()
        else:  # substation (default)
            path.addRect(QRectF(-R, -R, 2.0 * R, 2.0 * R))
        return path

    def paint(self, painter: QPainter, option: Any, widget: Any = None) -> None:  # noqa: ANN401
        R = self.R
        kind = self._kind
        fill = self._fill
        detail = symbol_detail_color(fill)
        painter.setRenderHint(QPainter.Antialiasing)

        # Selection highlight (behind the symbol)
        if self.isSelected():
            sel_pen = QPen(QColor("#ffe066"), 2.5, Qt.DashLine)
            painter.setPen(sel_pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(QRectF(-R - 3.5, -R - 3.5, 2 * (R + 3.5), 2 * (R + 3.5)))

        painter.setPen(self._pen)
        painter.setBrush(QBrush(fill))

        if kind == "producer":
            # IEC generator: circle + sine wave
            painter.drawEllipse(QRectF(-R, -R, 2.0 * R, 2.0 * R))
            wave_pen = QPen(detail, 1.6)
            wave_pen.setCapStyle(Qt.RoundCap)
            painter.setPen(wave_pen)
            pts = [
                QPointF(
                    -R * 0.62 + (i / 16.0) * 2.0 * R * 0.62,
                    -math.sin((i / 16.0) * 2.0 * math.pi) * R * 0.34,
                )
                for i in range(17)
            ]
            for i in range(len(pts) - 1):
                painter.drawLine(pts[i], pts[i + 1])

        elif kind == "substation":
            # Square + busbar + three feeder stubs
            painter.drawRect(QRectF(-R, -R, 2.0 * R, 2.0 * R))
            bar_pen = QPen(detail, 3.2)
            bar_pen.setCapStyle(Qt.FlatCap)
            painter.setPen(bar_pen)
            painter.drawLine(QPointF(-R * 0.60, -R * 0.25), QPointF(R * 0.60, -R * 0.25))
            stub_pen = QPen(detail, 1.8)
            stub_pen.setCapStyle(Qt.RoundCap)
            painter.setPen(stub_pen)
            for xf in (-0.38, 0.0, 0.38):
                painter.drawLine(
                    QPointF(R * xf, -R * 0.25),
                    QPointF(R * xf,  R * 0.52),
                )

        elif kind == "consumer":
            # Downward triangle + ground lines
            tri = QPainterPath()
            tri.moveTo(0.0, R * 0.88)
            tri.lineTo(-R * 0.88, -R * 0.60)
            tri.lineTo( R * 0.88, -R * 0.60)
            tri.closeSubpath()
            painter.drawPath(tri)
            gnd_pen = QPen(self._pen.color(), 2.2)
            gnd_pen.setCapStyle(Qt.FlatCap)
            painter.setPen(gnd_pen)
            painter.drawLine(QPointF(-R * 0.50, R * 0.90), QPointF(R * 0.50, R * 0.90))
            painter.drawLine(QPointF(-R * 0.28, R * 0.90 + 4.0), QPointF(R * 0.28, R * 0.90 + 4.0))

        elif kind == "connection_point":
            # Diamond + centre dot
            diamond = QPainterPath()
            diamond.moveTo(0.0, -R)
            diamond.lineTo(R, 0.0)
            diamond.lineTo(0.0,  R)
            diamond.lineTo(-R, 0.0)
            diamond.closeSubpath()
            painter.drawPath(diamond)
            painter.setBrush(QBrush(detail))
            painter.setPen(QPen(Qt.NoPen))
            dot_r = R * 0.22
            painter.drawEllipse(QRectF(-dot_r, -dot_r, 2.0 * dot_r, 2.0 * dot_r))

    # ---- Qt item callbacks ----

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value: Any) -> Any:
        if change == QGraphicsItem.ItemPositionHasChanged:
            self.moved.emit(self.node_id, self.pos())
        return super().itemChange(change, value)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.drag_started.emit()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton:
            self.drag_ended.emit()


# ---------------------------------------------------------------------------
# LineItem
# ---------------------------------------------------------------------------

class LineItem(QGraphicsPathItem):
    """Graphics item for a transmission line between two NodeItems."""

    def __init__(self, line_id: str, n0: NodeItem, n1: NodeItem, parent=None) -> None:
        super().__init__(parent)
        self.line_id = line_id
        self.n0 = n0
        self.n1 = n1
        self._arrow_flow_mw = 0.0
        self._arrow_active = False
        self._arrow_closed = False
        self._arrow_color = QColor("#ffffff")

        self.setFlag(QGraphicsItem.ItemIsSelectable, True)
        self.setZValue(8)

        self.label = QGraphicsSimpleTextItem("", self)
        self.label.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self.label.setZValue(12)

        self.arrow = QGraphicsPathItem(self)
        self.arrow.setZValue(13)
        self.arrow.setPen(QPen(Qt.NoPen))
        self.arrow.setBrush(QColor("#ffffff"))
        self.arrow.setVisible(False)

        self.update_geometry()

    def update_geometry(self) -> None:
        """Recalculate path and arrow after either endpoint node moves."""
        p0 = self.n0.scenePos()
        p1 = self.n1.scenePos()
        path = QPainterPath()
        path.moveTo(p0)
        path.lineTo(p1)
        self.setPath(path)
        mid = QPointF((p0.x() + p1.x()) * 0.5, (p0.y() + p1.y()) * 0.5)
        self.label.setPos(mid + QPointF(6.0, -8.0))
        self._refresh_arrow()

    def set_flow_indicator(
        self, flow_mw: float, active: bool, closed: bool, color: QColor
    ) -> None:
        self._arrow_flow_mw = flow_mw
        self._arrow_active = active
        self._arrow_closed = closed
        self._arrow_color = QColor(color)
        self._refresh_arrow()

    def _refresh_arrow(self) -> None:
        if (
            not self._arrow_active
            or not self._arrow_closed
            or is_negligible(self._arrow_flow_mw, 0.02)
        ):
            self.arrow.setVisible(False)
            return

        p0 = self.n0.scenePos()
        p1 = self.n1.scenePos()
        if self._arrow_flow_mw < 0:
            p0, p1 = p1, p0

        dx = float(p1.x() - p0.x())
        dy = float(p1.y() - p0.y())
        length = math.hypot(dx, dy)
        if length < 1.0:
            self.arrow.setVisible(False)
            return

        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux
        cx = p0.x() + dx * 0.58
        cy = p0.y() + dy * 0.58
        tip = QPointF(cx + ux * ARROW_TIP_LENGTH, cy + uy * ARROW_TIP_LENGTH)
        bx = cx - ux * ARROW_BASE_LENGTH
        by = cy - uy * ARROW_BASE_LENGTH
        left  = QPointF(bx + nx * ARROW_HALF_WIDTH, by + ny * ARROW_HALF_WIDTH)
        right = QPointF(bx - nx * ARROW_HALF_WIDTH, by - ny * ARROW_HALF_WIDTH)

        tri = QPainterPath()
        tri.moveTo(tip)
        tri.lineTo(left)
        tri.lineTo(right)
        tri.closeSubpath()
        self.arrow.setPath(tri)
        self.arrow.setBrush(self._arrow_color)
        self.arrow.setVisible(True)

    def shape(self) -> QPainterPath:
        s = QPainterPathStroker()
        s.setWidth(max(LINE_HIT_WIDTH, self.pen().widthF() + 8.0))
        return s.createStroke(self.path())


# ---------------------------------------------------------------------------
# GridView
# ---------------------------------------------------------------------------

class GridView(QGraphicsView):
    """Canvas view.

    Emits signals for clicks so the main window handles all mode logic.
    Middle-mouse panning and scroll-wheel zoom are handled internally.
    """

    node_clicked = Signal(str)        # node_id
    line_clicked = Signal(str)        # line_id
    canvas_clicked = Signal(QPointF)  # empty-space left-click
    zoom_fit_requested = Signal()

    def __init__(self, scene: QGraphicsScene, parent=None) -> None:
        super().__init__(scene, parent)
        self.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self._panning = False
        self._pan_start = QPoint()

    # ---- Input events ----

    def wheelEvent(self, event) -> None:
        z = ZOOM_FACTOR if event.angleDelta().y() > 0 else (1.0 / ZOOM_FACTOR)
        self.scale(z, z)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_0 and event.modifiers() & Qt.ControlModifier:
            self.zoom_fit_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MiddleButton:
            self._panning = True
            self._pan_start = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return

        if event.button() == Qt.LeftButton:
            p = self.mapToScene(event.pos())
            item = resolve_item(self.itemAt(event.pos()))
            if isinstance(item, NodeItem):
                self.node_clicked.emit(item.node_id)
                event.accept()
                return
            if isinstance(item, LineItem):
                self.line_clicked.emit(item.line_id)
                event.accept()
                return
            # Empty canvas – emit signal and fall through to super() for
            # rubber-band selection (disabled in "Add node" mode via dragMode).
            self.canvas_clicked.emit(p)

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._panning:
            d = event.pos() - self._pan_start
            self._pan_start = event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MiddleButton and self._panning:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)
