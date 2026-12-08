"""Calibrated Line Measurement DataBrowserPlugIn for TemDataBrowser.

Provides a toggleable toolbar button (Ctrl + M) that places an interactive
draggable line segment directly on the active image view with a live
calibrated distance label matching the X/Y axis units.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import pyqtgraph as pg
from qtpy import QtCore, QtGui, QtWidgets

from ScopeFoundry.data_browser.data_browser_plug_in import DataBrowserPlugIn


def format_distance(
    distance: float,
    axis_unit: str,
    axis_prefix: str = "",
    axis_scale: Optional[float] = None,
) -> str:
    """Format a scalar distance using the same unit/prefix as the X/Y plot axes."""
    unit = (axis_unit or "").strip()
    prefix = (axis_prefix or "").strip()
    val = float(distance)
    aval = abs(val)

    if unit == "m":
        if prefix and axis_scale and axis_scale > 0:
            scaled = val * float(axis_scale)
            return f"{scaled:.3f} {prefix}{unit}"
        if aval == 0.0:
            return "0.000 nm"
        if aval >= 1e-3:
            return f"{val * 1e3:.3f} mm"
        if aval >= 1e-6:
            return f"{val * 1e6:.3f} µm"
        if aval >= 1e-9:
            return f"{val * 1e9:.3f} nm"
        if aval >= 1e-12:
            return f"{val * 1e12:.2f} pm"
        return f"{val * 1e12:.3f} pm"

    if not unit or unit == "pixels":
        return f"{val:.2f} pixels"

    if prefix and axis_scale and axis_scale > 0:
        scaled = val * float(axis_scale)
        return f"{scaled:.4g} {prefix}{unit}"

    return f"{val:.4g} {unit}"


def compute_line_measurement(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    axis_unit: str,
    axis_prefix: str = "",
    axis_scale: Optional[float] = None,
) -> Dict[str, object]:
    """Compute calibrated distance, deltas, angle, and formatted label between two points."""
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    dx = x2 - x1
    dy = y2 - y1
    dist = math.hypot(dx, dy)
    angle_deg = math.degrees(math.atan2(dy, dx))
    label = format_distance(dist, axis_unit, axis_prefix=axis_prefix, axis_scale=axis_scale)
    return {
        "p1": (x1, y1),
        "p2": (x2, y2),
        "dx": dx,
        "dy": dy,
        "distance": dist,
        "angle_deg": angle_deg,
        "unit": (axis_unit or "pixels").strip() or "pixels",
        "label": label,
    }


class MeasurePlugIn(DataBrowserPlugIn):
    """Interactive calibrated distance measurement line on the active image view."""

    name = "measure_line"
    button_text = "Measure"
    show_keyboard_key = QtCore.Qt.Key_M
    description = "Draw a calibrated measurement line on the current image (Ctrl + M)"

    def __init__(self, databrowser) -> None:
        super().__init__(databrowser)
        self._roi: Optional[pg.LineSegmentROI] = None
        self._label: Optional[pg.TextItem] = None
        self._attached_view = None
        self._connected_image_items = set()
        self._connected_viewboxes = set()
        self._reset_on_next_image: bool = False
        self.last_measurement: Optional[Dict[str, object]] = None

        self._refresh_timer = QtCore.QTimer(self.q_object)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(30)
        self._refresh_timer.timeout.connect(self._on_refresh_timeout)

        self.databrowser.settings.view_name.add_listener(self._on_view_changed)

    def get_show_hide_button(self) -> QtWidgets.QPushButton:
        """Return the toggle button with native Qt styling matching sibling toolbar buttons."""
        self.show_button.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.MinimumExpanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        return self.show_button

    def setup(self) -> None:
        # No side panel needed; the line and label live directly on the active image.
        self.ui = None

    def show(self) -> None:
        if not self.is_loaded:
            self.setup()
            self.is_loaded = True
        self._reset_on_next_image = False
        self._ensure_active_view_connected()
        self._attach_to_active_view()
        self._update_measurement()

    def hide(self) -> None:
        self._refresh_timer.stop()
        self._reset_on_next_image = False
        self._detach()

    def update(self, fname: Optional[str] = None) -> None:
        if not self.is_showing:
            return
        # Mark for re-centering once the newly selected file finishes loading
        self._reset_on_next_image = True
        self._ensure_active_view_connected()
        self._refresh_timer.start()

    def _on_view_changed(self) -> None:
        if not self.is_showing:
            return
        self._detach()
        self._ensure_active_view_connected()
        self._attach_to_active_view()
        self._update_measurement()

    def _get_active_image_view(self):
        view = getattr(self.databrowser, "current_view", None)
        if view is None or not hasattr(view, "imview") or view.imview is None:
            return None
        return view

    def _get_viewbox_for_view(self, view):
        if hasattr(view, "plt") and view.plt is not None:
            return view.plt.getViewBox()
        if hasattr(view, "imview") and view.imview is not None:
            return view.imview.getView()
        return None

    def _get_axis_unit_info(self, view) -> Tuple[str, str, Optional[float]]:
        """Return (labelUnits, labelUnitPrefix, autoSIPrefixScale) from the active PlotItem."""
        plt = getattr(view, "plt", None)
        if plt is not None:
            ax = plt.getAxis("bottom")
            axis_unit = (getattr(ax, "labelUnits", "") or "").strip()
            axis_prefix = (getattr(ax, "labelUnitPrefix", "") or "").strip()
            axis_scale = getattr(ax, "autoSIPrefixScale", None)
            if axis_unit:
                return axis_unit, axis_prefix, axis_scale
        return "pixels", "", 1.0

    def _ensure_active_view_connected(self) -> None:
        view = self._get_active_image_view()
        if view is None:
            return
        img_item = view.imview.getImageItem()
        if img_item is not None:
            item_id = id(img_item)
            if item_id not in self._connected_image_items:
                img_item.sigImageChanged.connect(self._on_source_image_changed)
                self._connected_image_items.add(item_id)
        vb = self._get_viewbox_for_view(view)
        if vb is not None:
            vb_id = id(vb)
            if vb_id not in self._connected_viewboxes:
                vb.sigRangeChanged.connect(self._on_viewbox_range_changed)
                self._connected_viewboxes.add(vb_id)

    def _on_source_image_changed(self) -> None:
        if not self.is_showing:
            return
        self._refresh_timer.start()

    def _on_viewbox_range_changed(self) -> None:
        if not self.is_showing or self._roi is None:
            return
        # Keep label prefix synced if zooming changes the X/Y axis SI prefix
        self._update_measurement()

    def _on_refresh_timeout(self) -> None:
        if not self.is_showing:
            return
        view = self._get_active_image_view()
        if view is None:
            self._detach()
            return
        if self._roi is None or self._attached_view is not view:
            self._reset_on_next_image = False
            self._attach_to_active_view()
        elif self._reset_on_next_image:
            self._reset_on_next_image = False
            self._recenter_line()
        else:
            self._ensure_line_in_bounds()
        self._update_measurement()

    def _default_endpoints(self, rect: QtCore.QRectF) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        y_mid = rect.top() + rect.height() * 0.5
        x1 = rect.left() + rect.width() * 0.3
        x2 = rect.left() + rect.width() * 0.7
        return (x1, y_mid), (x2, y_mid)

    def _attach_to_active_view(self) -> None:
        view = self._get_active_image_view()
        if view is None:
            self._detach()
            return

        if self._roi is not None and self._attached_view is view:
            self._ensure_line_in_bounds()
            return

        self._detach()
        img_item = view.imview.getImageItem()
        vb = self._get_viewbox_for_view(view)
        if img_item is None or vb is None or img_item.image is None:
            return

        parent_rect = img_item.mapRectToParent(img_item.boundingRect()).normalized()
        if parent_rect.width() <= 0 or parent_rect.height() <= 0:
            return

        p1, p2 = self._default_endpoints(parent_rect)

        roi = pg.LineSegmentROI(
            [p1, p2],
            pen=pg.mkPen("#00e5ff", width=2),
            hoverPen=pg.mkPen("#ffff00", width=3),
            handlePen=pg.mkPen("#ffffff", width=2),
            handleHoverPen=pg.mkPen("#ffff00", width=3),
        )
        roi.setZValue(100)
        roi.sigRegionChanged.connect(self._update_measurement)

        label = pg.TextItem(
            text="",
            color=(255, 255, 255),
            fill=pg.mkBrush(0, 0, 0, 185),
            border=pg.mkPen("#00e5ff", width=1),
            anchor=(0.5, 1.15),
        )
        font = QtGui.QFont()
        font.setBold(True)
        font.setPointSize(10)
        label.setFont(font)
        label.setZValue(101)

        # ignoreBounds=True ensures ViewBox.autoRange() always frames the image
        # and is never zoomed out by the measurement overlay when changing files.
        vb.addItem(roi, ignoreBounds=True)
        vb.addItem(label, ignoreBounds=True)
        self._roi = roi
        self._label = label
        self._attached_view = view

    def _detach(self) -> None:
        if self._attached_view is not None:
            vb = self._get_viewbox_for_view(self._attached_view)
            if vb is not None:
                if self._roi is not None:
                    try:
                        vb.removeItem(self._roi)
                    except Exception:
                        pass
                if self._label is not None:
                    try:
                        vb.removeItem(self._label)
                    except Exception:
                        pass
        self._roi = None
        self._label = None
        self._attached_view = None
        self.last_measurement = None

    def get_endpoints(self) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """Return ((x1, y1), (x2, y2)) of the line in ViewBox coordinates."""
        if self._roi is None:
            return None
        handles = self._roi.getHandles()
        if len(handles) < 2:
            return None
        p1 = self._roi.mapToParent(handles[0].pos())
        p2 = self._roi.mapToParent(handles[1].pos())
        return (float(p1.x()), float(p1.y())), (float(p2.x()), float(p2.y()))

    def set_endpoints(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
    ) -> None:
        """Programmatically move the measurement line endpoints in ViewBox coordinates."""
        if self._roi is None:
            return
        handles = self._roi.getHandles()
        if len(handles) < 2:
            return
        local1 = self._roi.mapFromParent(QtCore.QPointF(float(p1[0]), float(p1[1])))
        local2 = self._roi.mapFromParent(QtCore.QPointF(float(p2[0]), float(p2[1])))
        self._roi.movePoint(handles[0], local1, finish=False)
        self._roi.movePoint(handles[1], local2, finish=True)
        self._update_measurement()

    def _recenter_line(self) -> None:
        if self._roi is None or self._attached_view is None:
            return
        img_item = self._attached_view.imview.getImageItem()
        if img_item is None or img_item.image is None:
            return
        parent_rect = img_item.mapRectToParent(img_item.boundingRect()).normalized()
        if parent_rect.width() <= 0 or parent_rect.height() <= 0:
            return
        p1, p2 = self._default_endpoints(parent_rect)
        self.set_endpoints(p1, p2)

    def _ensure_line_in_bounds(self) -> None:
        if self._roi is None or self._attached_view is None:
            return
        img_item = self._attached_view.imview.getImageItem()
        if img_item is None or img_item.image is None:
            return
        parent_rect = img_item.mapRectToParent(img_item.boundingRect()).normalized()
        if parent_rect.width() <= 0 or parent_rect.height() <= 0:
            return

        endpoints = self.get_endpoints()
        if endpoints is None:
            return
        (x1, y1), (x2, y2) = endpoints
        pt1 = QtCore.QPointF(x1, y1)
        pt2 = QtCore.QPointF(x2, y2)
        line_len = math.hypot(x2 - x1, y2 - y1)
        diag = math.hypot(parent_rect.width(), parent_rect.height())
        if (
            not (parent_rect.contains(pt1) and parent_rect.contains(pt2))
            or (diag > 0 and line_len < 0.01 * diag)
        ):
            p1, p2 = self._default_endpoints(parent_rect)
            self.set_endpoints(p1, p2)

    def _update_measurement(self) -> None:
        if self._roi is None or self._label is None or self._attached_view is None:
            return
        endpoints = self.get_endpoints()
        if endpoints is None:
            return
        p1, p2 = endpoints
        axis_unit, axis_prefix, axis_scale = self._get_axis_unit_info(self._attached_view)
        m = compute_line_measurement(
            p1,
            p2,
            axis_unit,
            axis_prefix=axis_prefix,
            axis_scale=axis_scale,
        )
        self.last_measurement = m

        mx = 0.5 * (p1[0] + p2[0])
        my = 0.5 * (p1[1] + p2[1])
        self._label.setText(str(m["label"]))
        self._label.setPos(mx, my)

        statusbar = getattr(getattr(self.databrowser, "ui", None), "statusbar", None)
        if statusbar is not None:
            dx_str = format_distance(
                abs(float(m["dx"])),
                axis_unit,
                axis_prefix=axis_prefix,
                axis_scale=axis_scale,
            )
            dy_str = format_distance(
                abs(float(m["dy"])),
                axis_unit,
                axis_prefix=axis_prefix,
                axis_scale=axis_scale,
            )
            statusbar.showMessage(
                f"Distance: {m['label']}  |  Δx = {dx_str}, Δy = {dy_str}  |  θ = {m['angle_deg']:.1f}°"
            )
