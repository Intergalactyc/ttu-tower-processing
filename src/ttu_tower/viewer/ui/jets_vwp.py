"""The Event sub-tab's VWP section: the radar's VAD winds at the two levels
beside booms 8 and 10 against the tower there, with their agreement, then the whole VWP profile over
the same hours; as wind speed, the fit's RMS or the change between scans, with
a filter on either or both of the latter.
"""
import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QPainter, QPicture, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from ttu_tower.constants import HEIGHTS, SITE_ELEVATION
from ttu_tower.viewer.timeaxis import display_offset_s, slot_seconds, slot_to_unix, unix_to_slot
from ttu_tower.viewer.ui import tables
from ttu_tower.vwp.products import FT
from ttu_tower.vwp.quality import QualityFilter, agreement

MATCHED = {8: 3700 * FT, 10: 4000 * FT}  # boom -> the VWP level nearest it (m MSL)
QUANTITIES = {  # column -> (label, colormap)
    "ws": ("wind speed", pg.colormap.get("viridis")),
    "rms": ("RMS", pg.colormap.get("magma")),
    "change": ("change between scans", pg.colormap.get("magma")),
}
Z_TOP = 3000.0  # m above the tower base
_HALF_CELL = 155.0  # m; half the VWP's usual 1000 ft level spacing
_MAX_VOLUME_S = 720.0
_COLORS = {8: "#257de0", 10: "#f47230"}  # a height's tower line and VWP dots
_EVENT_PEN = pg.mkPen("#e6007e", width=2)
_EVENT_BRUSH = (230, 0, 126, 18)


def cells(winds: pd.DataFrame, volumes: np.ndarray) -> np.ndarray:
    """(t0, t1, z0, z1) of each wind's cell: to the next volume (12 min at most),
    and midway to the levels above and below (155 m at most). `winds` in time and
    height order, `volumes` every volume's start (unix s), winds or not.
    """
    t, z = winds["t"].to_numpy(float), winds["z"].to_numpy(float)
    ends = np.minimum(np.append(volumes[1:], np.inf), volumes + _MAX_VOLUME_S)
    t1 = ends[np.searchsorted(volumes, t)]
    same = t[1:] == t[:-1]
    half = np.where(same, np.minimum(np.diff(z) / 2, _HALF_CELL), _HALF_CELL)
    below, above = np.append(_HALF_CELL, half)[: len(z)], np.append(half, _HALF_CELL)[: len(z)]
    return np.column_stack([t, t1, np.maximum(z - below, 0.0), z + above])


class _Cells(pg.GraphicsObject):
    """Filled rectangles, and arrows of a fixed size on screen pointing downwind."""

    ARROW = 15.0  # px

    def __init__(self):
        super().__init__()
        self._picture = QPicture()
        self._bounds = QRectF()
        self._arrows = np.empty((0, 4))

    def set_data(self, boxes: np.ndarray, colors: np.ndarray, arrows: np.ndarray) -> None:
        """boxes (t0, t1, z0, z1); colors rgba 0-255; arrows (t, z, eastward, northward)."""
        self.prepareGeometryChange()
        self._picture = QPicture()
        painter = QPainter(self._picture)
        for (t0, t1, z0, z1), color in zip(boxes, colors):
            painter.fillRect(QRectF(t0, z0, t1 - t0, z1 - z0), pg.mkColor(*(int(c) for c in color)))
        painter.end()
        self._bounds = QRectF() if not len(boxes) else QRectF(
            QPointF(boxes[:, 0].min(), boxes[:, 2].min()), QPointF(boxes[:, 1].max(), boxes[:, 3].max()))
        self._arrows = arrows
        self.update()

    def boundingRect(self):
        return self._bounds

    def paint(self, painter, *_):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.drawPicture(0, 0, self._picture)
        if not len(self._arrows):
            return
        to_screen = painter.transform()
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for color, width in (("#ffffff", 3.6), ("#000000", 1.2)):  # a white edge, so they show on dark cells
            painter.setPen(pg.mkPen(color, width=width))
            painter.setBrush(pg.mkBrush(color))
            for t, z, east, north in self._arrows:
                centre = to_screen.map(QPointF(t, z))
                along = QPointF(east, -north)
                across = QPointF(north, east)
                tip = centre + along * (self.ARROW / 2)
                neck = tip - along * 5.0
                painter.drawLine(centre - along * (self.ARROW / 2), neck)
                painter.drawPolygon(QPolygonF([tip, neck + across * 2.5, neck - across * 2.5]))
        painter.restore()


def _plot(height: int, left: str, unit: str) -> tuple[pg.PlotWidget, pg.DateAxisItem, pg.LinearRegionItem]:
    axis = pg.DateAxisItem(orientation="bottom", utcOffset=0)
    plot = pg.PlotWidget(axisItems={"bottom": axis})
    plot.setMinimumHeight(height)
    plot.setMouseEnabled(x=True, y=False)
    plot.getPlotItem().setLabel("left", left, units=unit)
    plot.getPlotItem().getAxis("left").setWidth(58)  # the plots' time axes line up
    plot.getPlotItem().getAxis("left").enableAutoSIPrefix(False)
    span = pg.LinearRegionItem(movable=False, brush=_EVENT_BRUSH, pen=_EVENT_PEN)
    span.setZValue(-5)
    plot.addItem(span, ignoreBounds=True)
    return plot, axis, span


class VwpSection(QWidget):
    wanted = Signal()  # the stored VWP, not loaded yet
    settingsChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.quantity = QComboBox()
        for key, (label, _) in QUANTITIES.items():
            self.quantity.addItem(label, key)
        self.quantity.setItemData(1, "how badly one uniform wind fits the radar's velocities around the circle; the "
                                     "radar has already dropped winds above 5 m/s", Qt.ItemDataRole.ToolTipRole)
        self.quantity.setItemData(2, "the vector difference from the same level's previous and next scans (within "
                                     "25 min), averaged", Qt.ItemDataRole.ToolTipRole)
        self.hours = QSpinBox()
        self.hours.setRange(1, 72)
        self.hours.setValue(18)
        self.hours.setSuffix(" h")
        self.hours.setToolTip("how far back from the event's end the plots reach")
        self.apply = QCheckBox("filter:")
        self.apply.setToolTip("remove VWP winds failing the checked tests; the tower's winds are never touched")
        defaults = QualityFilter()
        self.use_rms, self.max_rms = self._threshold("RMS ≤", defaults.max_rms, "a wind above this is removed")
        self.use_change, self.max_change = self._threshold(
            "scan change ≤", defaults.max_change, "a wind changing more than this between scans is removed, and so is "
                                                  "one with no other scan within 25 min to compare with")
        self.show_removed = QCheckBox("show removed")
        self.show_removed.setChecked(True)
        self.show_removed.setToolTip("draw the removed winds as open circles (matched heights) or faded (full profile)")

        top = QHBoxLayout()
        top.addWidget(QLabel("show"))
        top.addWidget(self.quantity)
        top.addWidget(QLabel("over the"))
        top.addWidget(self.hours)
        top.addWidget(QLabel("to the event's end"))
        top.addStretch(1)
        filters = QHBoxLayout()
        for w in (self.apply, self.use_rms, self.max_rms, self.use_change, self.max_change, self.show_removed):
            filters.addWidget(w)
        filters.addStretch(1)
        self.message = QLabel()
        self.message.setWordWrap(True)

        self._axes, self._spans = [], []
        splitter = QSplitter(Qt.Orientation.Vertical)
        self.matched, axis, span = _plot(150, "wind speed", "m/s")
        self._axes.append(axis)
        self._spans.append(span)
        self.stats = tables.new_table()
        self.stats.setToolTip(
            "VWP wind speed against the tower's 10-min mean for the slot the radar volume starts in. "
            "Event: the marked event; full period: the hours shown, up to the event's end. Errors are VWP − tower in m/s (ME negative: the VWP reads slow); R² is the square of R.")
        comparison = QWidget()
        column = QVBoxLayout(comparison)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.matched, stretch=1)
        column.addWidget(self.stats)
        splitter.addWidget(comparison)
        self.map, axis, span = _plot(170, "height", "m")
        span.setBrush(pg.mkBrush(0, 0, 0, 0))
        span.setZValue(5)
        self._axes.append(axis)
        self._spans.append(span)
        self.cells = _Cells()
        self.map.addItem(self.cells)
        tower_top = pg.InfiniteLine(HEIGHTS[10], angle=0, pen=pg.mkPen("#000000", style=Qt.PenStyle.DotLine),
                                    label="tower top", labelOpts={"position": 0.05, "color": "#000000", "fill": (255, 255, 255, 190)})
        tower_top.setZValue(6)
        self.map.addItem(tower_top, ignoreBounds=True)
        self.colorbar = pg.ColorBarItem(values=(0, 20), colorMap=QUANTITIES["ws"][1], label="wind speed (m/s)",
                                        interactive=False)
        self.map.getPlotItem().layout.addItem(self.colorbar, 2, 5)
        self.map.getPlotItem().layout.setContentsMargins(1, 8, 1, 1)
        self.map.scene().sigMouseMoved.connect(self._on_hover)
        splitter.addWidget(self.map)
        splitter.setSizes([430, 250])
        self.matched.setXLink(self.map)
        self.hover = QLabel(" ")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.addLayout(top)
        layout.addLayout(filters)
        layout.addWidget(self.message)
        layout.addWidget(splitter, stretch=1)
        layout.addWidget(self.hover)

        self.winds: pd.DataFrame | None = None  # with_quality's table plus `t`, once loaded
        self.shown = pd.DataFrame()  # the event's winds up to Z_TOP, with `kept`
        self._boxes = np.empty((0, 4))
        self._volumes = np.empty(0)
        self._requested = False
        self._problem = ""
        self._stale = False
        self.event = None  # (profiles, first slot, last slot)
        self.tz = "UTC"
        for box in (self.apply, self.use_rms, self.use_change, self.show_removed):
            box.toggled.connect(self._on_setting)
        for spin in (self.hours, self.max_rms, self.max_change):
            spin.valueChanged.connect(self._on_setting)
        self.quantity.currentIndexChanged.connect(self._on_setting)
        self._enable()

    @staticmethod
    def _threshold(text: str, value: float, tip: str) -> tuple[QCheckBox, QDoubleSpinBox]:
        box, spin = QCheckBox(text), QDoubleSpinBox()
        box.setChecked(True)
        spin.setRange(0.1, 50.0)
        spin.setSingleStep(0.25)
        spin.setDecimals(2)
        spin.setSuffix(" m/s")
        spin.setValue(value)
        box.setToolTip(tip)
        spin.setToolTip(tip)
        return box, spin

    def sizeHint(self):
        return QSize(520, 600)

    # --- settings --------------------------------------------------------------------------------

    def filter(self) -> QualityFilter:
        return QualityFilter(self.apply.isChecked(), self.use_rms.isChecked(), self.max_rms.value(),
                             self.use_change.isChecked(), self.max_change.value())

    def settings(self) -> dict:
        return {**self.filter().to_dict(), "quantity": self.quantity.currentData(), "hours": self.hours.value(),
                "show_removed": self.show_removed.isChecked()}

    def set_settings(self, values: dict) -> None:
        """From a save; anything missing or unusable keeps its present value."""
        for name in ("apply", "use_rms", "use_change", "show_removed"):
            if isinstance(values.get(name), bool):
                getattr(self, name).setChecked(values[name])
        for name in ("max_rms", "max_change", "hours"):
            v = values.get(name)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                spin = getattr(self, name)
                spin.setValue(int(v) if spin is self.hours else float(v))
        i = self.quantity.findData(values.get("quantity"))
        if i >= 0:
            self.quantity.setCurrentIndex(i)

    def _enable(self) -> None:
        on = self.apply.isChecked()
        for w in (self.use_rms, self.use_change, self.show_removed):
            w.setEnabled(on)
        self.max_rms.setEnabled(on and self.use_rms.isChecked())
        self.max_change.setEnabled(on and self.use_change.isChecked())

    def _on_setting(self, *_) -> None:
        self._enable()
        self.settingsChanged.emit()
        self.redraw()

    # --- data ------------------------------------------------------------------------------------

    def set_winds(self, table: pd.DataFrame | None, volumes: np.ndarray | None = None, problem: str = "") -> None:
        """The whole stored VWP (`with_quality`) and every volume's start (unix s); or why there is none."""
        self._problem = problem
        if table is not None:
            self._volumes = np.asarray(volumes, dtype=float)
            t = (table["time"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds()
            self.winds = table.assign(t=t).sort_values(["t", "z"], ignore_index=True)
        self.redraw()

    def set_event(self, profiles, first: int | None, last: int | None, tz: str) -> None:
        self.event = None if profiles is None or first is None else (profiles, first, last)
        self.tz = tz
        self.redraw()

    def showEvent(self, ev):
        super().showEvent(ev)
        if self._stale:
            self.redraw()

    # --- drawing ---------------------------------------------------------------------------------

    def redraw(self) -> None:
        if not self.isVisible():
            self._stale = True
            return
        self._stale = False
        if self.winds is None and not self._requested:
            self._requested = True
            self.wanted.emit()
        for item in [i for i in self.matched.getPlotItem().items if i not in self._spans]:
            self.matched.removeItem(item)
        self.stats.setRowCount(0)
        self.shown, self._boxes = pd.DataFrame(), np.empty((0, 4))
        self.cells.set_data(self._boxes, np.empty((0, 4)), np.empty((0, 4)))
        for span in self._spans:
            span.setVisible(self.event is not None)
        self.hover.setText(" ")
        if self.event is None:
            self.message.setText("no event picked")
            return

        profiles, first, last = self.event
        t1 = float(slot_to_unix(last + 1))
        t0 = t1 - 3600.0 * self.hours.value()
        for axis in self._axes:
            axis.utcOffset = display_offset_s(self.tz)
            axis.picture = None
            axis.update()
        for plot in (self.matched, self.map):
            plot.getPlotItem().export_tz = self.tz
        for span in self._spans:
            span.setRegion((float(slot_to_unix(first)), t1))
        self.map.setXRange(t0, t1, padding=0.01)
        self.map.setYRange(0, Z_TOP, padding=0)

        volumes = np.empty(0)
        if self.winds is not None:
            a, b = np.searchsorted(self.winds["t"], [t0, t1])
            window = self.winds.iloc[a:b]
            self.shown = window[window["z"] <= Z_TOP].copy()
            self.shown["kept"] = self.filter().keep(self.shown)
            volumes = self._volumes[slice(*np.searchsorted(self._volumes, [t0, t1]))]
        self._draw_matched(profiles, t0, t1)
        self._compare(profiles, float(slot_to_unix(first)), t0, t1)
        self._draw_map(profiles, t0, t1, volumes)
        self._describe(volumes)

    def _tower(self, profiles, boom: int, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray]:
        a, b = int(unix_to_slot(t0)), int(unix_to_slot(t1 - 1))
        a, b = max(a, int(profiles.slots[0])), min(b, int(profiles.slots[-1]))
        slots = np.arange(a, b + 1)
        if boom not in profiles.booms:
            return slot_to_unix(slots), np.full(slots.size, np.nan)
        ws = profiles.ws[slots - int(profiles.slots[0]), list(profiles.booms).index(boom)]
        return slot_to_unix(slots) + slot_seconds() / 2, ws

    def level(self, boom: int) -> pd.DataFrame:
        """The shown winds at the VWP level matched to `boom`."""
        if self.shown.empty:
            return self.shown
        return self.shown[np.isclose(self.shown["z_msl"], MATCHED[boom], atol=1.0)]

    def _draw_matched(self, profiles, t0: float, t1: float) -> None:
        key = self.quantity.currentData()
        f = self.filter()
        limit = {"rms": f.max_rms if f.use_rms else None, "change": f.max_change if f.use_change else None}.get(key)
        plot = self.matched
        plot.getPlotItem().setLabel("left", QUANTITIES[key][0], units="m/s")
        names = []
        for boom, level in MATCHED.items():
            color, z = _COLORS[boom], level - SITE_ELEVATION
            if key == "ws":
                x, y = self._tower(profiles, boom, t0, t1)
                item = plot.plot(x, y, pen=pg.mkPen(color, width=2), connect="finite")
                item.export_label = f"tower {HEIGHTS[boom]:g} m"
                names.append(f"<span style='color:{color}'>━</span> tower {HEIGHTS[boom]:g} m")
            names.append(f"<span style='color:{color}'>●</span> VWP {z:.0f} m")
            winds = self.level(boom)
            if not len(winds):
                continue
            kept = winds["kept"].to_numpy(bool)
            groups = [(kept, "")]
            if self.show_removed.isChecked():
                groups.insert(0, (~kept, " (removed)"))
            for mask, suffix in groups:
                if mask.any():
                    dots = plot.plot(winds["t"].to_numpy()[mask], winds[key].to_numpy()[mask], pen=None, symbol="o",
                                     symbolSize=5, symbolPen=pg.mkPen(color, width=1.0),
                                     symbolBrush=None if suffix else pg.mkBrush(color))
                    dots.export_label = f"VWP {z:.0f} m{suffix}"
        if f.apply and self.show_removed.isChecked():
            names.append("○ removed")
        plot.setTitle(" &nbsp; ".join(names), size="9pt")
        if f.apply and limit is not None:
            plot.addItem(pg.InfiniteLine(limit, angle=0, pen=pg.mkPen("#555555", style=Qt.PenStyle.DashLine)))
        plot.enableAutoRange(axis="y")
        plot.setLimits(yMin=0)

    def _pairs(self, profiles, boom: int, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(VWP speed, tower speed, kept) for each wind at `boom`'s matched level in [t0, t1)."""
        if self.winds is None or boom not in profiles.booms:
            return np.empty(0), np.empty(0), np.empty(0, bool)
        winds = self.winds.iloc[slice(*np.searchsorted(self.winds["t"], [t0, t1]))]
        winds = winds[np.isclose(winds["z_msl"], MATCHED[boom], atol=1.0)]
        index = unix_to_slot(winds["t"].to_numpy()) - int(profiles.slots[0])
        inside = (index >= 0) & (index < len(profiles.slots))
        tower = np.full(len(winds), np.nan)
        tower[inside] = profiles.ws[index[inside], list(profiles.booms).index(boom)]
        return winds["ws"].to_numpy(float), tower, self.filter().keep(winds)

    def _compare(self, profiles, event_start: float, t0: float, t1: float) -> None:
        """Each pair's agreement over the event and over the hours shown: every
        wind, and without the removed ones. The event counts whole, even if fewer hours are shown.
        """
        rows = []
        for boom, level in MATCHED.items():
            pair = f"VWP {level - SITE_ELEVATION:.0f} / tower {HEIGHTS[boom]:g} m"
            for period, start in (("event", event_start), ("full period", t0)):
                vwp, tower, kept = self._pairs(profiles, boom, start, t1)
                row = {"pair": pair, "period": period}
                rows.append({**row, "winds": "all", **agreement(vwp, tower)})
                if self.apply.isChecked():
                    rows.append({**row, "winds": "without removed", **agreement(vwp[kept], tower[kept])})
                else:
                    rows.append({**row, "winds": "without removed (filter off)"})
        texts = ("pair", "period", "winds", "n")
        tables.fill(self.stats, pd.DataFrame(rows),
                    fmt=lambda col, v: f"{v:.2f}" if col not in texts and np.isfinite(v) else None)
        tables.fit_rows(self.stats)

    def _draw_map(self, profiles, t0: float, t1: float, volumes: np.ndarray) -> None:
        key = self.quantity.currentData()
        label, colormap = QUANTITIES[key]
        shown = self.shown
        visible = shown
        if len(shown) and not self.show_removed.isChecked():
            visible = shown[shown["kept"]]
        values = visible[key].to_numpy(float) if len(visible) else np.empty(0)
        finite = values[np.isfinite(values)]
        top = float(np.percentile(finite, 98)) if finite.size else 1.0
        if key == "ws":  # the tower's speeds fit on it too, so events compare
            speeds = np.concatenate([self._tower(profiles, boom, t0, t1)[1] for boom in MATCHED])
            top = max(top, float(np.nanmax(speeds)) if np.isfinite(speeds).any() else 0.0)
        top = max(np.ceil(top), 1.0)
        self.colorbar.setColorMap(colormap)
        self.colorbar.setLevels((0.0, top))
        self.colorbar.getAxis("left").setLabel(f"{label} (m/s)")
        if not len(visible):
            return
        self._boxes = cells(shown, volumes)[shown["kept"].to_numpy() | self.show_removed.isChecked()]
        ok = np.isfinite(values)
        colors = np.full((len(values), 4), 200.0)  # no value (no scan to compare with): grey
        colors[ok] = colormap.map(np.clip(values[ok] / top, 0, 1), mode="byte")
        colors[:, 3] = np.where(visible["kept"], 255, 45)
        self.cells.set_data(self._boxes, colors, self._arrows(visible[visible["kept"]], volumes))

    @staticmethod
    def _arrows(winds: pd.DataFrame, volumes: np.ndarray) -> np.ndarray:
        """About 20 volumes' winds, leaving out levels too close together to tell apart."""
        picks = volumes[np.unique(np.linspace(0, len(volumes) - 1, 20).astype(int))]
        some = winds[winds["t"].isin(picks) & (winds["ws"] > 0)]
        out, last_t, last_z = [], None, -np.inf
        for t, z, u, v, ws in some[["t", "z", "u", "v", "ws"]].itertuples(index=False):
            if t != last_t or z - last_z > 180:
                out.append((t, z, u / ws, v / ws))
                last_t, last_z = t, z
        return np.array(out).reshape(-1, 4)

    def _describe(self, volumes: np.ndarray) -> None:
        if self.winds is None:
            self.message.setText(self._problem or "loading the VWP…")
            return
        if not len(volumes):
            self.message.setText("no VWP stored for these hours")
            return
        parts = [f"{len(volumes)} radar volumes"]
        for boom, z in MATCHED.items():
            winds = self.level(boom)
            n = len(winds)
            count = f"{int(winds['kept'].sum())} of {n} winds kept" if n and self.apply.isChecked() else f"{n} winds"
            parts.append(f"{count} at {z - SITE_ELEVATION:.0f} m")
        self.message.setText("; ".join(parts))

    def _on_hover(self, pos) -> None:
        vb = self.map.getPlotItem().getViewBox()
        text = " "
        if len(self._boxes) and vb.sceneBoundingRect().contains(pos):
            p = vb.mapSceneToView(pos)
            b = self._boxes
            hit = np.flatnonzero((b[:, 0] <= p.x()) & (p.x() < b[:, 1]) & (b[:, 2] <= p.y()) & (p.y() < b[:, 3]))
            if hit.size:
                rows = self.shown if self.show_removed.isChecked() else self.shown[self.shown["kept"]]
                w = rows.iloc[hit[0]]
                change = f"{w.change:.1f} m/s" if np.isfinite(w.change) else "none to compare"
                text = (f"{w.time.tz_convert(self.tz):%m-%d %H:%M}, {w.z:.0f} m: {w.ws:.1f} m/s from {w.wd:.0f}°, "
                        f"RMS {w.rms:.1f} m/s, scan change {change}{'' if w.kept else ' (removed)'}")
        self.hover.setText(text)
