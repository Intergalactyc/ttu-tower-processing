"""One quantity against another, slot by slot: by default panel A's against
panel B's, one boom (or pair) each, over the viewed interval or the whole
period. Points or a density map, optionally colored by stability;
correlation statistics; trend, binned central line, y = x; and any of the
curve fits (with limits and binning), fitted only on request; and a function
typed by hand (piecewise), drawn but not fitted. A lasso
(Shift-drag, or any drag in brush mode) selects slots for linked brushing.

A third quantity z (a panel's, any of the run's, or the boom height, which
stacks every boom both panels have) can color the points, and is the third
axis of the 3D view. By boom height, x or y can instead stay fixed at one boom,
paired by slot with each boom of the other, and a fit can be fitted to each
boom's points separately (a curve per boom, the results in a table).
"""
import html
import itertools
import warnings
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
import pyqtgraph as pg
import shiboken6
from PySide6.QtCore import QItemSelectionModel, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from ttu_tower.constants import HEIGHTS
from ttu_tower.viewer import brush, curvefits, expression
from ttu_tower.viewer.timeaxis import slot_to_unix
from ttu_tower.viewer.timeline import class_choices, in_class, joined
from ttu_tower.viewer.ui import style, tables
from ttu_tower.viewer.ui.axes import SwitchLogAxis
from ttu_tower.viewer.ui.function_overlay import FunctionOverlay
from ttu_tower.viewer.ui import variant_combo
from ttu_tower.viewer.ui.timeline_plot import brush_mode
from ttu_tower.viewer.ui.search_combo import SearchCombo
from ttu_tower.viewer.ui.view_state import LateCombo, put_combo
from ttu_tower.viewer.ui.wrap_tabs import FitScroll, Fold, Split, keep_tall

_POINT = "#1f4e9c"
_FIT = "#2ca02c"
_FIT_COLORS = (_FIT, "#9467bd", "#e377c2", "#17becf", "#bcbd22", "#8c564b", "#ff7f0e")
_SUBSETS_LABELS = (("to all points shown", "all"), ("to the selected only", "selected"),
                   ("to all but the selected", "unselected"))
_fit_ids = itertools.count(1)
_PCT = "#6a3d9a"
_OVERLAY = "#8c564b"
_NO_Z = "#bbbbbb"
Z_MAPS = {"sequential": "viridis", "diverging": "RdBu_r"}  # matplotlib names, for the figures too
HEIGHT = 3  # the z source that stacks the booms, z their heights
HEIGHT_VARIABLES = {"zA": "the height of panel A's boom shown, m", "zB": "of panel B's"}  # for the overlay


def z_levels(v: np.ndarray, centred: bool) -> tuple[float, float]:
    """Color limits: the 2nd-98th percentiles, or ± the 98th of |v| about 0."""
    if v.size == 0:
        return 0.0, 1.0
    if centred:
        lim = float(np.percentile(np.abs(v), 98)) or 1.0
        return -lim, lim
    lo, hi = (float(p) for p in np.percentile(v, [2, 98]))
    return (lo, hi) if hi > lo else (lo - 0.5, lo + 0.5)


def z_fractions(v: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((v - lo) / (hi - lo), 0.0, 1.0)


class LassoViewBox(pg.ViewBox):
    """A brushing drag draws a lasso and hands its polygon (view coordinates)
    to `lasso(px, py, mode)`; other drags pan and zoom as usual.
    """

    def __init__(self, lasso, **kwargs):
        super().__init__(**kwargs)
        self.lasso = lasso
        self.brush_always = False
        self._path: list = []
        self._line = None

    def mouseDragEvent(self, ev, axis=None):
        mode = brush_mode(ev, self.brush_always) if axis is None else None
        if mode is None:
            super().mouseDragEvent(ev, axis)
            return
        ev.accept()
        if ev.isStart() or self._line is None:
            self._path = [self.mapToView(ev.buttonDownPos())]
            self._line = pg.PlotCurveItem(pen=pg.mkPen(style.SELECTED_COLOR, width=1.5))
            self.addItem(self._line, ignoreBounds=True)
        self._path.append(self.mapToView(ev.pos()))
        px, py = np.array([p.x() for p in self._path]), np.array([p.y() for p in self._path])
        self._line.setData(np.append(px, px[0]), np.append(py, py[0]))
        if ev.isFinish():
            self.removeItem(self._line)
            self._line = None
            self.lasso(px, py, mode)


_WIDTH_TIP = ("each bin's width in x's units (e.g. 0.25 for 0.25 m/s of wind speed); the edges fall at its "
              "multiples (0, 0.25, 0.5, …)")


def _bin_width(text: str) -> float:
    """A bin width as typed; 0 (which binning refuses, saying why) where it isn't a number."""
    try:
        width = float(text)
    except ValueError:
        return 0.0
    return width if np.isfinite(width) else 0.0


def _x_limits(ends) -> tuple[float, float] | None:
    """Limits as typed (blank: open), None without any; reversed (which fitting refuses, saying why)
    where they aren't numbers or are out of order.
    """
    if not any(text.strip() for text in ends):
        return None
    try:
        lo, hi = (float(text) if text.strip() else end for text, end in zip(ends, (-np.inf, np.inf)))
    except ValueError:
        return np.inf, -np.inf
    return (lo, hi) if lo < hi else (np.inf, -np.inf)


@dataclass
class FitSpec:
    """One fit's curve and options."""
    name: str | None = None
    pct: tuple = (0.0, 100.0)
    bins: int = 0
    bin_method: str = "mean"
    bin_log: bool = False
    min_count: int = 1
    settings: dict = field(default_factory=dict)  # the curve's own settings, as typed
    subset: str = "all"  # "all" the points shown, only the "selected", or all but them ("unselected")
    shown_bins: bool = True  # the bins of the plot's binned line (none while it's off), not its own
    errors: str = "y"  # least squares in "y" or "ln y" (relative), unless the curve has its own
    per_boom: bool = False  # by boom height: fitted to each boom's points separately
    boom_curves: bool = True  # draw every boom's curve (else only the booms picked in the table)
    bin_by: str = "count"  # its own bins: "count" (how many: `bins`) or "width" (`bin_width`)
    bin_width: str = ""  # in x's units, as typed
    lim: tuple = ("", "")  # x limits in x's units, as typed; blank: open


@dataclass
class PerBoomFit:
    """A fit at each boom: its FitResult, or why it failed there."""
    fits: dict

    @property
    def fitted(self) -> dict:
        return {b: r for b, r in sorted(self.fits.items(), key=lambda kv: HEIGHTS[kv[0]]) if not isinstance(r, str)}

    @property
    def label(self) -> str:
        return "\n".join(f"{style.member_label(b)}: {r if isinstance(r, str) else r.label}"
                         for b, r in sorted(self.fits.items(), key=lambda kv: HEIGHTS[kv[0]]))


class FitEntry:
    def __init__(self, spec: FitSpec, color: str):
        self.spec, self.color = spec, color
        self.shown = True
        self.result = self.inputs = None  # the fit and what it was fitted to
        self.failed = None  # inputs it failed on: not retried by "auto"
        self.error = ""
        self.scores = None  # RMSE over the points shown and over the displayed bins (see `_scores`)
        self.boom_scores = {}  # per boom: RMSE, NRMSE_IQR, r, ρ (x vs y) and N over its points shown
        self.id = next(_fit_ids)


class _FitsState:
    """Every fit's options, for a saved view."""

    def __init__(self, view):
        self.view = view

    def get_state(self):
        v = self.view
        v.current_entry.spec = v._spec_from_form()
        return {"fits": [dict(vars(e.spec), pct=list(e.spec.pct), lim=list(e.spec.lim), shown=e.shown) for e in v.fits],
                "current": v.current}

    def put_state(self, value) -> bool:
        fits = (value or {}).get("fits") or []
        fields = set(FitSpec.__dataclass_fields__)
        specs = [_renamed(FitSpec(**({"shown_bins": False} | {k: (tuple(v) if k in ("pct", "lim") else v)  # older: own bins
                                                                for k, v in f.items() if k in fields})))
                 for f in fits]
        self.view.set_fits(specs, int((value or {}).get("current", 0)), [bool(f.get("shown", True)) for f in fits])
        return True


def _renamed(spec: FitSpec) -> FitSpec:
    """A saved fit under a curve's former name, as it is called now."""
    if spec.name not in curvefits.RENAMED:
        return spec
    name, settings = curvefits.RENAMED[spec.name]
    return replace(spec, name=name, settings={**settings, **spec.settings})


class _FitCombo(QComboBox):
    def put_state(self, value) -> bool:
        old = (value or {}).get("data")
        if old in curvefits.RENAMED:
            value = {"data": curvefits.RENAMED[old][0], "text": curvefits.RENAMED[old][0]}
        return put_combo(self, value)


def _fit_job(name, x, y, opts, settings=()):
    """Runs on a worker thread."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return curvefits.fit(name, x, y, opts, **dict(settings))


def _fit_per_boom_job(name, x, y, members, opts, settings=()):
    """Runs on a worker thread: {boom: FitResult, or the error's text}."""
    out = {}
    for b in np.unique(members).tolist():
        mine = members == b
        try:
            out[b] = _fit_job(name, x[mine], y[mine], opts, settings)
        except (ValueError, RuntimeError, TypeError) as exc:
            out[b] = str(exc)
    return out


class ScatterView(QWidget):
    STATE_FIELDS = ("source.0", "member.0", "source.1", "member.1", "source.2", "z_quantity", "z_variant", "member.2",
                    "boom_mode.0", "boom_mode.1",
                    "display", "color_by", "log_x", "sides.x", "log_y", "sides.y", "log_z", "sides.z", "z_map",
                    "points_shown", "ring", "only_class", "trend", "mid", "mid_method", "mid_by",
                    "mid_bins", "mid_width", "mid_each", "mid_over", "mid_pct.0", "mid_pct.1", "mid_lim.0", "mid_lim.1", "mid_style",
                    "auto_axes", "unit", "pct.0", "pct.1",
                    "pct_show", "fit_lim.0", "fit_lim.1", "lim_show", "fit_bin_by", "fit_bins", "fit_bin_width", "fit_bin_method", "fit_bin_log", "fit_min_count", "fit_shown_bins",
                    "fit_errors", "fit_per_boom", "fit_boom_curves",
                    "fit_name", "fit_auto",
                    "fit_settings", "fit_subset", "fits_state", "overlay", "overlay_on",
                    "fold", "split")  # saved in a view, restored in this order

    pointClicked = Signal(int, object)  # slot, the point's member (its boom, by height)
    brushed = Signal(object, str)  # the lassoed slots, and "replace" / "add" / "remove"

    def __init__(self, runner=None, parent=None):
        super().__init__(parent)
        self.runner = runner
        self.datas = [None, None]
        self.catalog = None
        self.z_data = None  # z's own quantity, when it isn't a panel's
        self.z_loader = None  # (quantity, variant, on_done): loads z's own quantity, every member
        self._z_request = None
        self.x_range = None  # None: the whole period
        self.stability = None  # (Curve of class codes, names)
        self.slots = np.empty(0, dtype=np.int64)
        self.x = self.y = self.z = np.empty(0)
        self.point_member = None  # each point's boom, by height
        self.empty_reason = None
        self._binning = None  # the binned line's (count, method, log, (lo, hi), width or None, whole), None while it's off
        self.fits: list[FitEntry] = [FitEntry(FitSpec(), _FIT)]
        self.current = 0  # the fit the form edits
        self._pending: set[int] = set()  # fits being fitted
        self._loading_form = False
        self.fits_state = _FitsState(self)
        self.window3d = None

        self.source = [QComboBox(), QComboBox(), QComboBox()]
        self.member = [QComboBox(), QComboBox(), LateCombo()]
        for axis in (0, 1, 2):
            src = self.source[axis]
            src.addItem("panel A", 0)
            src.addItem("panel B", 1)
            if axis == 2:
                src.addItem("a quantity", 2)
                src.addItem("boom height", HEIGHT)
                src.setToolTip("z: a panel's quantity, any of the run's, or the boom height (every boom both panels "
                               "have, one point per slot and boom; a slot quantity's value is at every boom)")
            src.setCurrentIndex(axis)
            src.currentIndexChanged.connect(lambda *_, a=axis: self._sync_members(a))
            self.member[axis].currentIndexChanged.connect(lambda *_: self.recompute())
        self.boom_mode = [QComboBox(), QComboBox()]  # by boom height: x's and y's boom each, or fixed
        for axis, box in enumerate(self.boom_mode):
            box.addItem("each boom", "each")
            box.addItem("fixed at", "fixed")
            box.setToolTip(f"by boom height: {'xy'[axis]} at each boom (the points' boom, z its height), or fixed "
                           f"at the boom chosen beside it, paired by slot with each boom of the other axis")
            box.currentIndexChanged.connect(lambda *_: self.recompute())
        swap = QPushButton("⇄")
        swap.setToolTip("swap x and y")
        swap.setMaximumWidth(30)
        swap.clicked.connect(self._swap)
        self.z_quantity = SearchCombo()
        self.z_quantity.addItem("—", None)
        self.z_quantity.setToolTip("z's quantity (type to search)")
        self.z_quantity.currentIndexChanged.connect(self._on_z_quantity)
        self.z_variant = QComboBox()
        self.z_variant.currentIndexChanged.connect(self._load_z)
        self.z_pick = QWidget()
        pick = QHBoxLayout(self.z_pick)
        pick.setContentsMargins(0, 0, 0, 0)
        pick.addWidget(self.z_quantity, stretch=1)
        pick.addWidget(self.z_variant)
        self.log_z = QCheckBox("log z")
        self.z_map = QComboBox()
        self.z_map.addItem("sequential colors", "sequential")
        self.z_map.addItem("diverging about 0", "diverging")
        self.z_map.setToolTip("z's color scale (2nd-98th percentiles; diverging: symmetric about 0)")
        self.view3d_button = QPushButton("3D view…")
        self.view3d_button.setToolTip("x, y and z in a window of their own, to turn with the mouse")
        self.view3d_button.clicked.connect(self.open_3d)

        self.display = QComboBox()
        for label in ("points", "density", "density (log)", "lines only"):
            self.display.addItem(label, label)
        self.display.setToolTip("how the data are drawn; lines only: not at all, leaving the binned line, fits and "
                                "overlay (still computed from the same points)")
        self.color_by = QComboBox()
        for label in ("single color", "stability", "z"):
            self.color_by.addItem(label, label)
        self.points_shown = QComboBox()
        self.points_shown.addItem("all slots", "all")
        self.points_shown.addItem("selection only", "selected")
        self.points_shown.addItem("all but the selection", "unselected")
        self.points_shown.setToolTip("with slots brushed: every slot, only the brushed ones, or all but those (the statistics, "
                                     "lines and fits then use only those too)")
        self.ring = QCheckBox("ring the selection")
        self.ring.setChecked(True)
        self.ring.setToolTip("circle the brushed slots' points")
        self.points_shown.currentIndexChanged.connect(lambda *_: self.redraw())
        self.only_class = LateCombo()  # its classes come with the stability criterion
        self.only_class.addItem("all classes", None)
        self.only_class.setToolTip("only the slots of one stability class (the statistics, lines and fits use only "
                                   "those too)")
        self.only_class.currentIndexChanged.connect(lambda *_: self.redraw())
        self.only_class.setEnabled(False)  # until the run has stability classes
        self.ring.toggled.connect(lambda *_: self.redraw())
        self.log_x, self.log_y = QCheckBox("log x"), QCheckBox("log y")
        self.sides = {}
        for axis in ("x", "y", "z"):
            side = QComboBox()
            side.addItem(f"all {axis}", 0)
            side.addItem(f"{axis} > 0", 1)
            side.addItem(f"{axis} < 0", -1)
            side.setToolTip(f"every {axis}, or only one side of 0 (the statistics, lines and fits use the same "
                            f"points); a log axis shows one side, the negative one as −{axis} (its magnitudes)")
            side.currentIndexChanged.connect(lambda *_: self.redraw())
            self.sides[axis] = side
        self.trend, self.mid, self.unit = QCheckBox("trend (linear)"), QCheckBox("binned"), QCheckBox("y = x")
        self.mid_method = QComboBox()
        self.mid_method.addItems(list(curvefits.BIN_STATS))
        self.mid_method.setToolTip("the value of y drawn for each bin")
        self.mid_by = QComboBox()
        self.mid_by.addItem("number", "count")
        self.mid_by.addItem("width", "width")
        self.mid_by.setToolTip("the bins: so many over the x span (equal in log x on a log axis), or each of a fixed "
                               "width in x's units")
        self.mid_width = QLineEdit()
        self.mid_width.setPlaceholderText("in x units")
        self.mid_width.setMaximumWidth(80)
        self.mid_width.setToolTip(_WIDTH_TIP)
        self.mid_width.textChanged.connect(lambda *_: self.redraw())
        self.mid_each = QCheckBox("each boom")
        self.mid_each.setToolTip("by boom height: a binned line for each boom, in its boom's color, instead of one over "
                                 "every boom (a fit to all the booms \"as displayed\" still bins them together)")
        self.mid_each.toggled.connect(lambda *_: self.redraw())
        self.mid_style = QComboBox()
        for label in ("line", "points", "line + points"):
            self.mid_style.addItem(label, label)
        self.mid_style.setToolTip("draw the bins as a line, as a point each (at its bin's center), or both")
        self.mid_over = QComboBox()
        self.mid_over.addItem("all x", "all")
        self.mid_over.addItem("x from", "values")
        self.mid_over.addItem("x percentiles", "percentiles")
        self.mid_over.setToolTip("where the bins lie: over (nearly) all x shown, its 0.5th to 99.5th percentiles, or only "
                                 "between these limits. A number of bins is split over that range; of the bins of "
                                 "a fixed width, those entirely within the limits are kept")
        self.mid_pct = [QDoubleSpinBox(), QDoubleSpinBox()]
        for box, value in zip(self.mid_pct, (0.0, 100.0)):
            box.setRange(0.0, 100.0)
            box.setDecimals(1)
            box.setSuffix(" %")
            box.setValue(value)
            box.setToolTip("a percentile of x, of the points shown")
            box.valueChanged.connect(lambda *_: self.redraw())
        self.mid_lim = [QLineEdit(), QLineEdit()]
        for edit, end in zip(self.mid_lim, ("start", "end")):
            edit.setPlaceholderText(end)
            edit.setMaximumWidth(80)
            edit.setToolTip(f"in x's units, as plotted; blank: the {end} of \"all x\"")
            edit.textChanged.connect(lambda *_: self.redraw())
        self.auto_axes = QCheckBox("auto-resize axes")
        self.auto_axes.setChecked(True)
        self.auto_axes.setToolTip("frame the points again at every change; untick to keep the zoom and pan you set "
                                  "(an axis is still framed anew when its quantity, or log scale, changes)")
        self.auto_axes.toggled.connect(lambda on: self.redraw() if on else None)
        self._framed = [None, None]  # what x and y showed when each was last framed
        self.mid_bins = QSpinBox()
        self.mid_bins.setRange(3, 200)
        self.mid_bins.setValue(25)
        for w in (self.display, self.color_by, self.mid_method, self.mid_by, self.mid_over, self.mid_style, self.z_map):
            w.currentIndexChanged.connect(lambda *_: self.redraw())
        for axis, box in (("x", self.log_x), ("y", self.log_y), ("z", self.log_z)):
            box.toggled.connect(lambda on, a=axis: self._on_log(a, on))
        for w in (self.trend, self.mid, self.unit):
            w.toggled.connect(lambda *_: self.redraw())
        self.mid_bins.valueChanged.connect(lambda *_: self.redraw())

        self.fit_name = _FitCombo()
        self.fit_name.addItem("none", None)
        for name in curvefits.FITS:
            self.fit_name.addItem(name, name)
        self.pct = [QDoubleSpinBox(), QDoubleSpinBox()]
        for box, value in zip(self.pct, (0.0, 100.0)):
            box.setRange(0.0, 100.0)
            box.setValue(value)
            box.setSuffix(" %")
            box.setDecimals(1)
        self.pct_show = QCheckBox("show")
        self.pct_show.setToolTip("mark these percentiles of x (of the points shown) with dashed lines")
        self.pct_show.toggled.connect(lambda *_: self.redraw())
        self.fit_lim = [QLineEdit(), QLineEdit()]
        for edit, end in zip(self.fit_lim, ("lowest", "highest")):
            edit.setPlaceholderText(end)
            edit.setMaximumWidth(100)
            edit.setToolTip(f"fit only to points between these x, in x's units as plotted; blank: no {end} x. With x "
                            "percentiles set too, both limits hold")
            edit.textChanged.connect(lambda *_: (self.redraw() if self.lim_show.isChecked() else self._show_stats()))
        self.lim_show = QCheckBox("show")
        self.lim_show.setToolTip("mark these limits with dashed lines")
        self.lim_show.toggled.connect(lambda *_: self.redraw())
        self.fit_bin_by = QComboBox()
        self.fit_bin_by.addItem("number", "count")
        self.fit_bin_by.addItem("width", "width")
        self.fit_bin_by.setToolTip("the fit's own bins: so many over the x span, or each of a fixed width in x's units")
        self.fit_bin_width = QLineEdit()
        self.fit_bin_width.setPlaceholderText("in x units")
        self.fit_bin_width.setMaximumWidth(80)
        self.fit_bin_width.setToolTip(_WIDTH_TIP)
        self.fit_bin_width.textChanged.connect(lambda *_: self._show_stats())
        self.fit_bins = QSpinBox()
        self.fit_bins.setRange(0, 500)
        self.fit_bins.setSpecialValueText("no binning")
        self.fit_bin_method = QComboBox()
        self.fit_bin_method.addItems(["mean", *(m for m in curvefits.BIN_STATS if m != "mean")])
        self.fit_bin_method.setToolTip("the value of y the fit takes from each bin")
        self.fit_bin_log = QCheckBox("log bins")
        self.fit_bin_log.setToolTip("bins equal in log x (geometric centres), so each decade of x weighs alike; "
                                    "only positive x is binned")
        self.fit_bin_log.toggled.connect(lambda *_: self._show_stats())
        self.fit_min_count = QSpinBox()
        self.fit_min_count.setRange(1, 10_000)
        self.fit_shown_bins = QCheckBox("as displayed")
        self.fit_shown_bins.setChecked(True)
        self.fit_shown_bins.setToolTip("fit to the bins of the binned line (its number or width, statistic, log bins "
                                       "and limits), or to the points while it's off; untick for bins of "
                                       "the fit's own")
        self.fit_shown_bins.toggled.connect(lambda *_: (self._show_stats(), self._enable_controls()))
        self.fit_errors = QComboBox()
        self.fit_errors.addItem("in y", "y")
        self.fit_errors.addItem("relative (in ln y)", "ln y")
        self.fit_errors.currentIndexChanged.connect(lambda *_: self._show_stats())
        self.fit_per_boom = QCheckBox("fit each boom separately")
        self.fit_per_boom.setToolTip("by boom height: a fit to each boom's points of its own (the same curve and "
                                     "options), its results in the table below")
        self.fit_per_boom.toggled.connect(lambda *_: (self._show_stats(), self._enable_controls()))
        self.fit_boom_curves = QCheckBox("draw every boom's curve")
        self.fit_boom_curves.setChecked(True)
        self.fit_boom_curves.setToolTip("every boom's fitted curve, in its boom's color; untick to draw only the "
                                        "booms picked in the table")
        self.fit_boom_curves.toggled.connect(lambda *_: self._on_boom_curves())
        self.copy_booms = QPushButton("copy table")
        self.copy_booms.setToolTip("the per-boom results, tab-separated, for a spreadsheet")
        self.copy_booms.clicked.connect(lambda *_: self.copy_boom_table())
        self.boom_table = tables.new_table()
        self.boom_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.boom_table.setToolTip("the fit at each boom; pick rows to draw only those booms' curves (with "
                                   "\"draw every boom's curve\" off)")
        self.boom_table.itemSelectionChanged.connect(self._on_boom_pick)
        self.boom_table.hide()
        self._boom_frame = None  # the table's contents, for copying
        self._boom_rows: list = []  # the boom in each row
        self.boom_pick: set = set()  # the booms picked in the table
        for w in (self.fit_name, self.fit_bin_by, self.fit_bin_method):
            w.currentIndexChanged.connect(lambda *_: (self._show_stats(), self._enable_controls()))
        for w in (*self.pct, self.fit_bins, self.fit_min_count):
            w.valueChanged.connect(lambda *_: (self._show_stats(), self._enable_controls()))
        self.fit_button = QPushButton("Fit")
        self.fit_button.setToolTip("fit the chosen curve to the points shown now (the fit stays put when the "
                                   "interval or settings change, until pressed again)")
        self.fit_button.clicked.connect(lambda *_: self.run_fit())
        self.fit_subset = QComboBox()
        for label, key in _SUBSETS_LABELS:
            self.fit_subset.addItem(label, key)
        self.fit_subset.setToolTip("fit to every point shown, only the selected ones (Shift-drag a lasso), or all "
                                   "but the selected (e.g. without a group of outliers)")
        self.fit_subset.currentIndexChanged.connect(lambda *_: self._show_stats())
        self.fit_list = QListWidget()
        self.fit_list.setToolTip("the fits drawn together: tick to show, pick one to edit it below")
        self.fit_list.currentRowChanged.connect(self._on_fit_row)
        self.fit_list.itemChanged.connect(self._on_fit_checked)
        self.add_fit_button = QPushButton("+ fit")
        self.add_fit_button.setToolTip("another fit, starting as a copy of this one: change its curve or options to "
                                       "compare them")
        self.add_fit_button.clicked.connect(lambda *_: self.add_fit())
        self.remove_fit = QPushButton("remove")
        self.remove_fit.setToolTip("remove the fit being edited")
        self.remove_fit.clicked.connect(lambda *_: self.remove_current_fit())
        self.fit_auto = QCheckBox("auto")
        self.fit_auto.setToolTip("refit by itself whenever what's fitted changes: the quantities or booms, the "
                                 "interval, the axes, the slots shown, or the fit's settings")
        self.fit_auto.toggled.connect(lambda *_: self._maybe_autofit())
        self._auto_timer = QTimer(self)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.setInterval(300)  # one fit after a burst of changes
        self._auto_timer.timeout.connect(self._autofit)
        self.fit_status = QLabel()
        self.fit_status.setTextFormat(Qt.TextFormat.RichText)
        self.fit_status.setWordWrap(True)
        self.fit_settings: dict[str, QLineEdit] = {}  # the chosen fit's own settings
        self.fit_settings_row = QHBoxLayout()
        self.fit_name.currentIndexChanged.connect(lambda *_: self._build_fit_settings())
        self.fit_name.currentIndexChanged.connect(self._on_fit_choice)

        self.stats = QLabel()
        self.stats.setTextFormat(Qt.TextFormat.RichText)
        self.stats.setWordWrap(True)
        self.vb = LassoViewBox(self._on_lasso)
        self.axes = {side: SwitchLogAxis(orientation=side) for side in ("bottom", "left")}
        self.plot = pg.PlotWidget(viewBox=self.vb, axisItems=self.axes)
        self.plot.getPlotItem().export_layout = "per curve"  # CSV: x and y columns per curve
        self.plot.setToolTip("Shift-drag (or drag in brush mode) to lasso slots; Ctrl adds, Alt removes")
        self.selection = np.empty(0, dtype=np.int64)
        self.plot.getPlotItem().showGrid(x=True, y=True, alpha=0.15)
        self.legend = self.plot.getPlotItem().addLegend(offset=(5, 5), labelTextSize="8pt")
        self.zbar_axis = SwitchLogAxis(orientation="right")
        self.zbar = pg.PlotWidget(axisItems={"right": self.zbar_axis})
        bar = self.zbar.getPlotItem()
        bar.hideAxis("left")
        bar.hideAxis("bottom")
        bar.showAxis("right")
        bar.setMouseEnabled(x=False, y=False)
        bar.hideButtons()
        bar.setMenuEnabled(False)
        self.zbar_image = pg.ImageItem(np.linspace(0.0, 1.0, 256)[None, :], axisOrder="col-major", levels=(0.0, 1.0))
        bar.addItem(self.zbar_image)
        self.zbar.setFixedWidth(95)
        self.zbar.hide()

        axes = QGridLayout()
        for row, label in enumerate(("x", "y", "z")):
            axes.addWidget(QLabel(label), row, 0)
            axes.addWidget(self.source[row], row, 1)
            if row < 2:
                axes.addWidget(self.boom_mode[row], row, 2)
                axes.addWidget(self.member[row], row, 3)
            else:
                axes.addWidget(self.member[row], row, 2, 1, 2)
        axes.addWidget(self.z_pick, 3, 1, 1, 3)
        axes.addWidget(swap, 0, 4, 2, 1)
        axes.setColumnStretch(3, 1)
        look = QHBoxLayout()
        for w in (self.display, self.color_by, self.log_x, self.sides["x"], self.log_y, self.sides["y"]):
            look.addWidget(w)
        look.addStretch(1)
        z_row = QHBoxLayout()
        z_row.addWidget(QLabel("z"))
        for w in (self.z_map, self.log_z, self.sides["z"]):
            z_row.addWidget(w)
        z_row.addStretch(1)
        z_row.addWidget(self.view3d_button)
        chosen = QHBoxLayout()
        chosen.addWidget(QLabel("show"))
        chosen.addWidget(self.points_shown)
        chosen.addWidget(self.ring)
        chosen.addWidget(self.only_class)
        chosen.addStretch(1)
        lines = QHBoxLayout()
        for w in (self.trend, self.unit):
            lines.addWidget(w)
        lines.addStretch(1)
        lines.addWidget(self.auto_axes)
        binned = QHBoxLayout()
        for w in (self.mid, self.mid_method, self.mid_by, self.mid_bins, self.mid_width, self.mid_each):
            binned.addWidget(w)
        binned.addStretch(1)
        self.mid_limits = QWidget()  # shown while the binned line is
        limits = QHBoxLayout(self.mid_limits)
        limits.setContentsMargins(0, 0, 0, 0)
        self.mid_to = QLabel("to")
        for w in (QLabel("bins over"), self.mid_over, self.mid_pct[0], self.mid_lim[0], self.mid_to, self.mid_pct[1],
                  self.mid_lim[1]):
            limits.addWidget(w)
        limits.addStretch(1)
        limits.addWidget(self.mid_style)
        fit_page = QWidget()
        form = QFormLayout(fit_page)
        list_row = QHBoxLayout()
        list_row.addWidget(self.fit_list, stretch=1)
        list_buttons = QVBoxLayout()
        list_buttons.addWidget(self.add_fit_button)
        list_buttons.addWidget(self.remove_fit)
        list_buttons.addStretch(1)
        list_row.addLayout(list_buttons)
        form.addRow("fits", list_row)
        fit_row = QHBoxLayout()
        fit_row.addWidget(self.fit_name, stretch=1)
        fit_row.addWidget(self.fit_subset, stretch=1)
        fit_row.addWidget(self.fit_button)
        fit_row.addWidget(self.fit_auto)
        form.addRow("fit", fit_row)
        pct_row = QHBoxLayout()
        pct_row.addWidget(self.pct[0])
        pct_row.addWidget(QLabel("to"))
        pct_row.addWidget(self.pct[1])
        pct_row.addWidget(self.pct_show)
        pct_row.addStretch(1)
        pct_row.addWidget(QLabel("errors"))
        pct_row.addWidget(self.fit_errors)
        form.addRow("x percentiles", pct_row)
        lim_row = QHBoxLayout()
        for w in (self.fit_lim[0], QLabel("to"), self.fit_lim[1], self.lim_show):
            lim_row.addWidget(w)
        lim_row.addStretch(1)
        form.addRow("x limits", lim_row)
        bin_row = QHBoxLayout()
        bin_row.addWidget(self.fit_shown_bins)
        bin_row.addWidget(self.fit_bin_by)
        bin_row.addWidget(self.fit_bins)
        bin_row.addWidget(self.fit_bin_width)
        bin_row.addWidget(self.fit_bin_method)
        bin_row.addStretch(1)
        form.addRow("bins", bin_row)
        bin_row2 = QHBoxLayout()  # a row of its own, or the form outgrows the dock
        bin_row2.addWidget(self.fit_bin_log)
        bin_row2.addWidget(QLabel("min per bin"))
        bin_row2.addWidget(self.fit_min_count)
        bin_row2.addStretch(1)
        form.addRow("", bin_row2)
        boom_row = QHBoxLayout()
        boom_row.addWidget(self.fit_per_boom)
        boom_row.addWidget(self.fit_boom_curves)
        boom_row.addStretch(1)
        boom_row.addWidget(self.copy_booms)
        form.addRow("per boom", boom_row)
        form.addRow(self.fit_settings_row)
        form.addRow(self.fit_status)
        form.addRow(self.boom_table)
        self.overlay_on = QCheckBox("overlay a function (drawn, not fitted)")
        self.overlay_on.setToolTip("draw y(x) typed by hand, in pieces over x ranges if need be; in the values "
                                   "plotted (−x where a log axis shows the negative side)")
        self.overlay = FunctionOverlay(HEIGHT_VARIABLES)
        self.overlay.scores = None  # as a fit's: RMSE over the points and the displayed bins
        self.overlay_on.toggled.connect(lambda on: self.lower_tabs.setTabText(1, "overlay (on)" if on else "overlay"))
        self.overlay_on.toggled.connect(lambda *_: self.redraw())
        overlay_page = QWidget()
        overlay_layout = QVBoxLayout(overlay_page)
        overlay_layout.addWidget(self.overlay_on)
        overlay_layout.addWidget(self.overlay)
        overlay_layout.addStretch(1)
        self.lower_tabs = QTabWidget()  # the fit and the overlay share the space under the plot
        self.lower_tabs.addTab(fit_page, "curve fit")
        self.lower_tabs.addTab(overlay_page, "overlay")
        self.overlay.changed.connect(self.redraw)
        self.overlay.from_fit.clicked.connect(self._overlay_from_fit)

        options = QWidget()
        options_layout = QVBoxLayout(options)
        options_layout.setContentsMargins(0, 0, 0, 0)
        for rows in (axes, look, z_row, chosen, lines, binned):
            options_layout.addLayout(rows)
        options_layout.addWidget(self.mid_limits)
        self.fold = Fold(options, self._options_summary)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addWidget(self.fold)
        plots = QWidget()
        plots_layout = QHBoxLayout(plots)
        plots_layout.setContentsMargins(0, 0, 0, 0)
        plots_layout.setSpacing(0)
        plots_layout.addWidget(keep_tall(self.plot), stretch=1)
        plots_layout.addWidget(self.zbar)
        below = QWidget()
        below_layout = QVBoxLayout(below)
        below_layout.setContentsMargins(0, 0, 0, 0)
        below_layout.addWidget(self.stats)
        below_layout.addWidget(self.lower_tabs, stretch=1)
        self.split = Split(Qt.Orientation.Vertical)  # drag to trade the plot's height for the fit's
        self.split.addWidget(plots)
        self.split.addWidget(FitScroll(below, floor=QSize(240, 40)))  # squeezed or shut, it scrolls
        self.split.setCollapsible(0, False)
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 0)
        layout.addWidget(self.split, stretch=1)
        self._items: list = []
        self.drawn_lines: list = []  # what's drawn, for figure_spec
        self.drawn_groups: list = []
        self.drawn_vlines: list = []
        self.drawn_z = None  # z's coloring: (lo, hi) as plotted, colormap name
        self._drawn_slots = np.empty(0, dtype=np.int64)  # what a clicked point's index refers to
        self._drawn_members = None
        self._enable_controls()

    # --- sources -----------------------------------------------------------------------------------

    def set_sources(self, datas, x_range, stability=None) -> None:
        """`x_range`: (x0, x1) unix seconds, or None for the whole period."""
        changed = [d is not o for d, o in zip(datas, self.datas)]
        self.datas, self.x_range, self.stability = list(datas), x_range, stability
        self._fill_classes()
        for axis in (0, 1, 2):
            source = self.source[axis].currentData()
            if source in (0, 1) and changed[source]:
                self._sync_members(axis, recompute=False)
        self.recompute()

    def _data(self, axis: int):
        source = self.source[axis].currentData()
        if source == 2:
            return self.z_data
        return None if source == HEIGHT else self.datas[source]

    def by_height(self) -> bool:
        return self.source[2].currentData() == HEIGHT

    def boom_fixed(self, axis: int) -> bool:
        """By boom height, x's (0) or y's (1) boom fixed at its member rather than each boom."""
        return axis < 2 and self.by_height() and self.boom_mode[axis].currentData() == "fixed"

    def _sync_members(self, axis: int, recompute: bool = True) -> None:
        box, data = self.member[axis], self._data(axis)
        current = box.currentData()
        box.blockSignals(True)
        box.clear()
        if data is not None:
            for i, member in enumerate(data.curves):
                box.addItem(style.member_label(member) or "value", member)
            other = self.member[0 if axis == 2 else 1 - axis].currentData()
            i = box.findData(current)
            if i < 0 and other is not None:
                i = box.findData(other)  # the same boom on every axis by default
            box.setCurrentIndex(max(i, 0))
            if axis == 2:
                box.take_pending()
        box.blockSignals(False)
        if recompute:
            self.recompute()

    # --- z's own quantity --------------------------------------------------------------------------

    def set_catalog(self, catalog) -> None:
        """The run's quantities, for z to choose from (loaded here, every member)."""
        self.catalog = catalog
        self.z_quantity.fill_quantities([q for qs in catalog.grouped().values() for q in qs if not q.categorical])
        self._on_z_quantity()

    def _z_quantity(self):
        key = self.z_quantity.currentData()
        return self.catalog[key] if self.catalog is not None and key in self.catalog.quantities else None

    def _on_z_quantity(self, *_) -> None:
        q, variant = self._z_quantity(), self.z_variant.currentData()
        self.z_variant.blockSignals(True)
        self.z_variant.clear()
        for v in q.variants if q is not None else ():
            self.z_variant.addItem(variant_combo.label(v), v)
        i = self.z_variant.findData(variant)
        self.z_variant.setCurrentIndex(i if i >= 0 else max(self.z_variant.findData("mrd"), 0))
        self.z_variant.setEnabled(self.z_variant.count() > 1)
        self.z_variant.blockSignals(False)
        self._load_z()

    def _load_z(self, *_) -> None:
        q, variant = self._z_quantity(), self.z_variant.currentData()
        self.z_data, self._z_request = None, (q.key, variant) if q is not None else None
        if q is not None and self.z_loader is not None:
            request = self._z_request
            self.z_loader(q, variant, lambda data: self._z_loaded(request, data))
        if self.source[2].currentData() == 2:
            self._sync_members(2)

    def _z_loaded(self, request, data) -> None:
        if not shiboken6.isValid(self) or request != self._z_request:
            return
        self.z_data = data
        if self.source[2].currentData() == 2:
            self._sync_members(2)

    def _z_at(self, slots: np.ndarray) -> np.ndarray:
        """z at these slots (NaN where it has none)."""
        z = np.full(slots.size, np.nan)
        data, member = self._data(2), self.member[2].currentData()
        if data is None or data.quantity.categorical or member not in data.curves:
            return z
        curve = data.curves[member]
        _, ic, iz = np.intersect1d(curve.slots, slots, assume_unique=True, return_indices=True)
        z[iz] = curve.y[ic]
        return z

    def _stacked(self, dx, dy):
        """(slots, x, y, booms): every boom both panels have, one after another;
        a slot quantity's value is at every boom. A fixed axis (`boom_fixed`) is its one
        member at every boom of the other, paired by slot. None where none that varies is per boom.
        """
        datas, fixed = (dx, dy), [self.boom_fixed(a) for a in (0, 1)]
        kinds = [d.quantity.kind for d, f in zip(datas, fixed) if not f]
        if "pair" in kinds or "boom" not in kinds:
            return None
        sets = [set(d.curves) for d, f in zip(datas, fixed) if not f and d.quantity.kind == "boom"]
        held = [datas[a].curves.get(self.member[a].currentData()) if fixed[a] else None for a in (0, 1)]
        booms = sorted(set.intersection(*sets))
        if any(f and h is None for f, h in zip(fixed, held)):
            booms = []
        parts = []
        for b in booms:
            cx, cy = (held[a] if fixed[a] else d.curves[b] if d.quantity.kind == "boom"
                      else next(iter(d.curves.values())) for a, d in enumerate(datas))
            slots, x, y = joined(cx, cy)
            parts.append((slots, x, y, np.full(slots.size, b)))
        if not parts:
            return np.empty(0, dtype=np.int64), np.empty(0), np.empty(0), np.empty(0, dtype=np.int64)
        return tuple(np.concatenate(p) for p in zip(*parts))

    def _swap(self) -> None:
        a, b = self.source[0].currentIndex(), self.source[1].currentIndex()
        ma, mb = self.member[0].currentData(), self.member[1].currentData()
        fa, fb = self.boom_mode[0].currentIndex(), self.boom_mode[1].currentIndex()
        for w in self.source + self.member + self.boom_mode:
            w.blockSignals(True)
        self.source[0].setCurrentIndex(b)
        self.source[1].setCurrentIndex(a)
        self._sync_members(0, recompute=False)
        self._sync_members(1, recompute=False)
        self.member[0].setCurrentIndex(max(self.member[0].findData(mb), 0))
        self.member[1].setCurrentIndex(max(self.member[1].findData(ma), 0))
        self.boom_mode[0].setCurrentIndex(fb)
        self.boom_mode[1].setCurrentIndex(fa)
        for w in self.source + self.member + self.boom_mode:
            w.blockSignals(False)
        self.recompute()

    def recompute(self) -> None:
        dx, dy = self._data(0), self._data(1)
        mx, my = self.member[0].currentData(), self.member[1].currentData()
        self.slots, self.x, self.y, self.z = np.empty(0, dtype=np.int64), np.empty(0), np.empty(0), np.empty(0)
        self.point_member, self.empty_reason = None, None
        if dx is None or dy is None:
            self.redraw()
            return
        if dx.quantity.categorical or dy.quantity.categorical:
            self.empty_reason = "categorical quantities can't be scattered"
            self.redraw()
            return
        members = None
        if self.by_height():
            stacked = self._stacked(dx, dy)
            if self.boom_fixed(0) and self.boom_fixed(1):
                self.empty_reason = "by boom height, x's or y's boom must vary (both are fixed)"
            elif stacked is None and (self.boom_fixed(0) or self.boom_fixed(1)):
                self.empty_reason = "by boom height, the axis whose boom varies needs a quantity per boom"
            elif stacked is None:
                self.empty_reason = "z = boom height needs x or y per boom (and neither per boom pair)"
            if stacked is None:
                self.redraw()
                return
            slots, x, y, members = stacked
            z = np.array([HEIGHTS[int(b)] for b in members], dtype=float)
        else:
            if mx not in dx.curves or my not in dy.curves:
                self.redraw()
                return
            slots, x, y = joined(dx.curves[mx], dy.curves[my])
            z = self._z_at(slots)
        ok = np.isfinite(x) & np.isfinite(y)
        if self.x_range is not None:
            t = slot_to_unix(slots)
            ok &= (t >= self.x_range[0]) & (t < self.x_range[1])
        self.slots, self.x, self.y, self.z = slots[ok], x[ok], y[ok], z[ok]
        self.point_member = members[ok] if members is not None else None
        self.redraw()

    # --- drawing -----------------------------------------------------------------------------------

    def class_shown(self) -> str | None:
        """The one stability class shown, or None for all."""
        name = self.only_class.currentData()
        shown = self.stability is not None and name in class_choices(self.stability[1])
        return name if name is not None and shown else None

    def _fill_classes(self) -> None:
        names = class_choices(self.stability[1]) if self.stability is not None else []
        if [self.only_class.itemData(i) for i in range(self.only_class.count())] == [None] + names:
            return
        current = self.only_class.currentData()
        self.only_class.blockSignals(True)
        self.only_class.clear()
        self.only_class.addItem("all classes", None)
        for name in names:
            self.only_class.addItem(name, name)
        self.only_class.setCurrentIndex(max(self.only_class.findData(current), 0))
        self.only_class.take_pending()
        self.only_class.setEnabled(bool(names))
        self.only_class.blockSignals(False)

    def shown_subset(self) -> str:
        """"all" the slots, only the "selected", or all but them ("unselected"); all while nothing is brushed."""
        return self.points_shown.currentData() if self.selection.size > 0 else "all"

    def _keep(self) -> np.ndarray:
        """The points on the chosen side of 0 of x and y (one side where an axis is
        log), only the brushed ones or all but them if so chosen.
        """
        keep = np.ones(self.x.size, dtype=bool)
        subset = self.shown_subset()
        if subset != "all":
            keep &= np.isin(self.slots, self.selection, invert=subset == "unselected")
        if self.class_shown() is not None:
            keep &= in_class(self.stability, self.slots, self.class_shown())
        for axis, values in (("x", self.x), ("y", self.y)):
            if self.side(axis):
                keep &= values * self.side(axis) > 0
        return keep

    def _shown(self):
        keep = self._keep()
        return self.slots[keep], (self.x * self.sign("x"))[keep], (self.y * self.sign("y"))[keep]

    def shown_z(self) -> np.ndarray:
        """z at the shown points (−z on a log z's negative side), NaN off z's chosen side."""
        z = self.z[self._keep()]
        side = self.side("z")
        return np.where(z * side > 0, z * self.sign("z"), np.nan) if side else z

    def _z_view(self, z: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log10(z) if self.log_z.isChecked() else z

    def _log_box(self, axis: str) -> QCheckBox:
        return {"x": self.log_x, "y": self.log_y, "z": self.log_z}[axis]

    def side(self, axis: str) -> int:
        """The side of 0 shown: 1, -1, or 0 for both (never on a log axis)."""
        side = self.sides[axis].currentData()
        return side or (1 if self._log_box(axis).isChecked() else 0)

    def sign(self, axis: str) -> int:
        """-1 where a log axis shows its negative side (as −x), else 1."""
        return -1 if self._log_box(axis).isChecked() and self.side(axis) < 0 else 1

    def _on_log(self, axis: str, on: bool) -> None:
        """A log axis shows one side: the positive one, unless it has only negative values."""
        box = self.sides[axis]
        if on and box.currentData() == 0:
            values = {"x": self.x, "y": self.y, "z": self.z}[axis]
            box.blockSignals(True)
            box.setCurrentIndex(box.findData(1 if (values > 0).any() or not (values < 0).any() else -1))
            box.blockSignals(False)
        self.redraw()

    def has_z(self) -> bool:
        return bool(np.isfinite(self.z).any())

    def colors_by_z(self) -> bool:
        return self.color_by.currentData() == "z" and self.display.currentData() == "points" and self.has_z()

    def shows_data(self) -> bool:
        return self.display.currentData() != "lines only"

    def z_colormap(self) -> str:
        centred = self.z_map.currentData() == "diverging" and not self.log_z.isChecked()
        return Z_MAPS["diverging" if centred else "sequential"]

    def _options_summary(self) -> str:
        """The folded options in a line: the axes (and z where it colors or stacks the points)."""
        parts = []
        for axis, name in ((1, "y"), (0, "x"), (2, "z")):
            title = self.axis_title(axis)
            if not title or (axis == 2 and not (self.by_height() or self.colors_by_z())):
                continue
            parts.append(f"{name}: {title}{' (log)' if self._log_box(name).isChecked() else ''}")
        return "   ".join(parts) or "options"

    def axis_title(self, axis: int) -> str:
        """x, y or z as plotted (−q on a log axis's negative side)."""
        if axis == 2 and self.by_height():
            fixed = [a for a in (0, 1) if self.boom_fixed(a)]
            return f"height of {'yx'[fixed[0]]}'s boom [m]" if len(fixed) == 1 else "height [m]"
        data = self._data(axis)
        if data is None:
            return ""
        name = "xyz"[axis]
        minus = "−" if self.sign(name) < 0 else ""
        member = "each boom" if self.by_height() and not self.boom_fixed(axis) else self.member[axis].currentText()
        side = self.side(name)
        only = f" ({'>' if side > 0 else '<'} 0 only)" if side and not self._log_box(name).isChecked() else ""
        return f"{minus}{data.quantity.title} · {member}{only}"

    def _to_view(self, x, y):
        with np.errstate(divide="ignore", invalid="ignore"):
            return (np.log10(x) if self.log_x.isChecked() else x), (np.log10(y) if self.log_y.isChecked() else y)

    def _enable_controls(self) -> None:
        """Grey out what can't apply to what's shown."""
        points = self.display.currentData() == "points"
        brushed = self.selection.size > 0
        self.points_shown.setEnabled(brushed)
        self.ring.setEnabled(brushed and self.shows_data())
        self.color_by.setEnabled(points)
        self.color_by.setToolTip("only points are colored" if not points else "color the points")
        self.color_by.model().item(1).setEnabled(self.stability is not None)
        self.color_by.model().item(2).setEnabled(self.has_z())
        z_source = self.source[2].currentData()
        self.z_pick.setVisible(z_source == 2)
        one_fixed = self.boom_fixed(0) or self.boom_fixed(1)
        for axis, box in enumerate(self.member):
            each = self.by_height() and not self.boom_fixed(axis)
            box.setEnabled(not each)
            box.setToolTip(("by boom height: every boom this panel has" if one_fixed else
                            "by boom height: every boom both panels have") if each else "")
        for box in self.boom_mode:
            box.setVisible(self.by_height())
        self.z_map.setEnabled(self.colors_by_z())
        self.z_map.model().item(1).setEnabled(not self.log_z.isChecked())
        self.view3d_button.setEnabled(self.has_z() or self.shows_3d())
        self.mid_method.setEnabled(self.mid.isChecked())
        mid_by_width = self.mid_by.currentData() == "width"
        self.mid_by.setEnabled(self.mid.isChecked())
        self.mid_bins.setEnabled(self.mid.isChecked())
        self.mid_bins.setVisible(not mid_by_width)
        self.mid_width.setEnabled(self.mid.isChecked())
        self.mid_width.setVisible(mid_by_width)
        self.mid_each.setEnabled(self.mid.isChecked() and self.by_height())
        over = self.mid_over.currentData()
        self.mid_limits.setVisible(self.mid.isChecked())
        self.mid_to.setVisible(over != "all")
        for box in self.mid_pct:
            box.setVisible(over == "percentiles")
        for edit in self.mid_lim:
            edit.setVisible(over == "values")
        for axis, box, values in (("x", self.log_x, self.x), ("y", self.log_y, self.y), ("z", self.log_z, self.z)):
            box.setEnabled(bool((np.isfinite(values) & (values != 0)).any()) or box.isChecked())
            box.setToolTip("no nonzero values to show on a log axis" if not box.isEnabled()
                           else "a log axis, of the side of 0 chosen beside it")
            side = self.sides[axis]
            side.model().item(0).setEnabled(not box.isChecked())  # a log axis shows one side
            for i, has in enumerate((bool((values > 0).any()), bool((values < 0).any())), start=1):
                side.model().item(i).setEnabled(has or side.currentIndex() == i)
        own = not self.fit_shown_bins.isChecked()
        by_width = self.fit_bin_by.currentData() == "width"
        binned = (by_width or self.fit_bins.value() > 0) if own else self.mid.isChecked()
        self.fit_bin_by.setEnabled(own)
        self.fit_bins.setEnabled(own)
        self.fit_bins.setVisible(not by_width)
        self.fit_bin_width.setEnabled(own)
        self.fit_bin_width.setVisible(by_width)
        self.fit_bin_method.setEnabled(own and binned)
        self.fit_min_count.setEnabled(binned)
        self.fit_bin_log.setEnabled(own and binned and not by_width and bool((self.x > 0).any()))
        name = self.fit_name.currentData()
        own = name in curvefits.IN_LN_Y or name in curvefits.IN_Y
        self.fit_errors.setEnabled(not own)
        self.fit_errors.setToolTip(
            f"{name} is always fitted in {curvefits.errors_in(name)}" if own else
            "least squares in y, or in ln y: relative errors, so each decade of y weighs alike (in y the "
            "largest y, often at the largest x, decide the fit); only positive y")
        per_boom = self.fit_per_boom.isChecked()
        self.fit_per_boom.setEnabled(self.by_height() or per_boom)
        self.fit_boom_curves.setEnabled(per_boom)
        self.copy_booms.setEnabled(self._boom_frame is not None)
        curves = self.fit_name.currentData() is not None or any(e.spec.name for e in self.fits)
        self.fit_button.setEnabled(curves and self.x.size > 1 and not self._fitting)
        self.overlay.from_fit.setEnabled(self.fit_result is not None and not isinstance(self.fit_result, PerBoomFit))
        chosen = self.selection.size > 0
        for i in (1, 2):
            self.fit_subset.model().item(i).setEnabled(chosen or self.fit_subset.currentIndex() == i)
        if hasattr(self, "fold"):
            self.fold.refresh()

    def redraw(self) -> None:
        self._redraw()
        if self.shows_3d():
            self.window3d.refresh()

    def _redraw(self) -> None:
        self._enable_controls()
        self.drawn_lines, self.drawn_groups, self.drawn_vlines, self.drawn_z = [], [], [], None
        self._binning = None
        if not self.auto_axes.isChecked():
            self.plot.getPlotItem().getViewBox().disableAutoRange()  # what's drawn doesn't move the view
        self.plot.clear()
        self.legend.clear()
        self.zbar.hide()
        dx, dy = self._data(0), self._data(1)
        for side, box in (("bottom", self.log_x), ("left", self.log_y)):
            self.axes[side].set_log10(box.isChecked())
        if dx is not None and dy is not None:
            log = {True: " (log scale)", False: ""}
            for side, axis, box in (("bottom", 0, self.log_x), ("left", 1, self.log_y)):
                self.plot.setLabel(side, html.escape(self.axis_title(axis) + log[box.isChecked()]))  # labels are HTML
        if self.x.size == 0:
            self.stats.setText(self.empty_reason or "no slots with both values in range")
            return
        keep = self._keep()
        slots, x, y = self._shown()
        self._drawn_slots = slots
        self._drawn_members = self.point_member[keep] if self.point_member is not None else None
        if slots.size == 0:
            where = " in the class shown" if self.class_shown() is not None else ""
            self.stats.setText({"selected": "no brushed slots with both values in range",
                                "unselected": "no slots outside the selection to show on these axes"}.get(
                                    self.shown_subset(), "no points to show on these axes") + where)
            return
        vx, vy = self._to_view(x, y)
        mode = self.display.currentData()
        if mode.startswith("density"):
            self._density(vx, vy, log=mode.endswith("(log)"))
        elif self.colors_by_z():
            self._points_by_z(vx, vy)
        elif self.shows_data():
            self._points(slots, vx, vy)
        self._highlight(slots, vx, vy)
        lo, hi = (np.percentile(x, [0.5, 99.5]) if x.size > 1 else (x.min(), x.max()))
        grid = np.geomspace(max(lo, 1e-12), hi, 200) if self.log_x.isChecked() else np.linspace(lo, hi, 200)
        stats = curvefits.correlation(x, y)
        parts = [f"N {stats['N']}"] + [f"{k} {stats[k]:.4f}" if np.isfinite(stats[k]) else f"{k} —"
                                       for k in ("r", "ρ", "κ")]
        if self.trend.isChecked():
            try:
                res = curvefits.fit("linear", x, y)
                self._line(*self._fit_curve(res, float(lo), float(hi)), "#ff7f0e", f"trend {res.label}")
            except ValueError:
                pass
        bins = None
        if self.mid.isChecked():
            try:
                bins = self._draw_binned(x, y, float(lo), float(hi))
            except ValueError as exc:  # no usable width
                parts.append(f"binned: {exc}")
        if self.unit.isChecked():
            self._line(grid, grid, "#555555", "y = x", dash=True)
        several = len(self.fits) > 1
        for i, entry in enumerate(self.fits):
            entry.scores = None
            if entry.result is None:
                continue
            if isinstance(entry.result, PerBoomFit):
                self._draw_per_boom(i, entry, x, y, several)
                continue
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                entry.scores = self._scores(entry.result.func(x), y, bins,
                                            entry.result.func(bins[0]) if bins is not None else None)
                if not entry.shown:
                    continue
                gx, gy = self._fit_curve(entry.result, float(lo), float(hi))
            stale = entry.inputs != self._inputs_for(entry.spec)
            label = (f"{i + 1}. {self._describe(entry)}" if several else entry.inputs[0]) + (" (earlier)" if stale else "")
            self._line(gx, gy, entry.color, label, width=2.8 if several and i == self.current else 2.2, dash=stale)
        if self.overlay_on.isChecked():
            self._draw_overlay(x, y, bins)
        if self.pct_show.isChecked():
            pct = [self.pct[0].value(), self.pct[1].value()]
            for p, at in zip(pct, np.percentile(x, pct)):
                self._vline(float(at), f"{p:g} %")
        if self.lim_show.isChecked():
            for at in _x_limits([edit.text() for edit in self.fit_lim]) or ():
                if np.isfinite(at) and (at > 0 or not self.log_x.isChecked()):
                    self._vline(at, f"{at:g}")
        self._show_stats()
        if self.class_shown() is not None:
            parts.insert(0, f"{self.class_shown()} only")
        self.stats.setText(" · ".join(parts))
        self.stats.setToolTip("r: Pearson; ρ: Spearman; κ: Cohen's kappa on the signs of x and y "
                              "(— where both never change sign)")
        self._frame(vx, vy)

    def _frame(self, vx, vy) -> None:
        """Fit the axes to the points; without auto-resize, only an axis that now shows something else."""
        shows = [(self._data(a).quantity.key, self._log_box(n).isChecked(), self.sign(n)) for a, n in ((0, "x"), (1, "y"))]
        new = [self.auto_axes.isChecked() or now != was for now, was in zip(shows, self._framed)]
        self._framed = shows
        # like the paper's plots: frame the 1st-99th percentiles, so a few outliers don't squash the rest
        (x0, x1), (y0, y1) = (np.percentile(v, [1, 99]) for v in (vx, vy))
        pad_x, pad_y = 0.05 * (x1 - x0 or 1.0), 0.05 * (y1 - y0 or 1.0)
        if any(new):
            self.plot.setRange(xRange=(x0 - pad_x, x1 + pad_x) if new[0] else None,
                               yRange=(y0 - pad_y, y1 + pad_y) if new[1] else None, padding=0)

    def mid_split(self) -> bool:
        """Whether each boom has a binned line of its own."""
        return self.mid_each.isChecked() and self.by_height()

    def _bin_limits(self, x, lo: float, hi: float) -> tuple[float, float]:
        """Where the binned line's bins lie: [lo, hi], or between its limits. Limits that can't be read or
        are out of order give a reversed span, which binning refuses, saying why.
        """
        over = self.mid_over.currentData()
        if over == "percentiles":
            lo, hi = np.percentile(x, [box.value() for box in self.mid_pct])
        elif over == "values":
            try:
                lo, hi = (float(edit.text()) if edit.text().strip() else end
                          for edit, end in zip(self.mid_lim, (lo, hi)))
            except ValueError:
                lo = hi = np.nan
        else:
            return lo, hi
        if self.log_x.isChecked() and lo <= 0:
            lo = x.min()  # only positive x is shown
        return (float(lo), float(hi)) if np.isfinite([lo, hi]).all() and lo < hi else (np.inf, -np.inf)

    def _draw_binned(self, x, y, lo: float, hi: float):
        """The binned line, or each boom's (all with the same edges); the bins over every point shown."""
        method = self.mid_method.currentText()
        if self.mid_by.currentData() == "width":
            count, log, width = 0, False, _bin_width(self.mid_width.text())
            what = f"bins {width:g} wide"
        else:  # equal bins in what's shown: log bins on a log x axis
            count, log, width = self.mid_bins.value(), self.log_x.isChecked(), None
            what = f"{count}{' log' if log else ''} bins"
        self._binning = (count, method, log, self._bin_limits(x, lo, hi), width, self.mid_over.currentData() != "all")
        bins = self._binned(x, y)
        if not (self.mid_split() and self._drawn_members is not None):
            self._line(*bins, "#d62728", f"{method}, {what}", width=2, drawn=self.mid_style.currentData())
            return bins
        for b in sorted(set(self._drawn_members.tolist()), key=HEIGHTS.get):
            mine = self._drawn_members == b
            self._line(*self._binned(x[mine], y[mine]), style.boom_color(b), f"{style.member_label(b)} {method}, {what}",
                       width=2, drawn=self.mid_style.currentData())
        return bins

    def _binned(self, x, y):
        """(centres, values) of these points in the binned line's bins."""
        count, method, log, span, width, whole = self._binning
        return curvefits.bin_average(x, y, count, method, bin_range=span, log=log, width=width, whole=whole)

    def _sample(self, func, lo: float, hi: float, edges=()) -> np.ndarray:
        """x over [lo, hi] to draw `func` through: finer where it bends (on screen), so a corner is drawn
        where it is however long the span, and at the `edges` within it exactly.
        """
        log_x, log_y = self.log_x.isChecked(), self.log_y.isChecked()
        grid = np.geomspace(max(lo, 1e-12), hi, 600) if log_x else np.linspace(lo, hi, 600)
        grid = np.unique(np.concatenate([grid, [e for e in edges if grid[0] < e < grid[-1]]]))
        with np.errstate(all="ignore"):
            to_x = (lambda u: 10.0 ** u) if log_x else (lambda u: u)
            on_screen = (lambda y: np.log10(np.where(y > 0, y, np.nan))) if log_y else (lambda y: y)
            u, _ = expression.refine(lambda u: on_screen(func(to_x(u))), np.log10(grid) if log_x else grid)
            return np.unique(np.concatenate([grid, to_x(u)])) if log_x else u  # the edges kept exact

    def _fit_curve(self, res, lo: float, hi: float):
        """(x, y) of a fit's curve over [lo, hi], its break (if it has one) among them."""
        grid = self._sample(res.func, lo, hi, [res.params[k] for k in ("VT", "x_b") if k in res.params])
        return grid, res.func(grid)

    def _draw_per_boom(self, i: int, entry: "FitEntry", x, y, several: bool) -> None:
        """A per-boom fit: each boom's curve over its own points' x span, in its boom's color
        (every boom, or the booms picked in the table), and its scores at each point's own boom.
        """
        members = self._drawn_members
        at = np.full(x.size, np.nan)
        entry.boom_scores = {}
        stale = entry.inputs != self._inputs_for(entry.spec)
        picked = None if entry.spec.boom_curves else (self.boom_pick if entry is self.current_entry else set())
        label = (f"{i + 1}. {self._describe(entry)}" if several else f"{entry.inputs[0]}, per boom") + \
            (" (earlier)" if stale else "")
        width = 2.8 if several and i == self.current else 2.2
        for b, res in entry.result.fitted.items():
            mine = members == b if members is not None else np.zeros(x.size, dtype=bool)
            if not mine.any():
                continue
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                at[mine] = res.func(x[mine])
                rmse, n = curvefits.rmse(at[mine], y[mine])
                corr = curvefits.correlation(x[mine], y[mine])
                entry.boom_scores[b] = {"RMSE": rmse, "NRMSE_IQR": curvefits.nrmse_iqr(at[mine], y[mine]),
                                        "r": corr["r"], "ρ": corr["ρ"], "N shown": n}
                if not entry.shown or (picked is not None and b not in picked):
                    continue
                lo, hi = np.percentile(x[mine], [0.5, 99.5]) if mine.sum() > 1 else (x[mine].min(), x[mine].max())
                gx, gy = self._fit_curve(res, float(lo), float(hi))
            self._line(gx, gy, style.boom_color(b), label, width=width, dash=stale)
            label = None  # one legend entry for every boom's curve
        entry.scores = self._scores(at, y, None, None)

    def class_groups(self, slots) -> list:
        """[(class name, mask, color)] for these slots' stability classes; one group without them."""
        if self.stability is None:
            return [("", np.ones(slots.size, dtype=bool), pg.mkColor(_POINT))]
        curve, names = self.stability
        codes = pd.Series(curve.y, index=curve.slots).reindex(slots).to_numpy()
        groups = [(n, codes == i, style.stability_color(n, i)) for i, n in enumerate(names)]
        groups.append(("unclassified", ~np.isin(codes, range(len(names))), pg.mkColor(_NO_Z)))
        return groups

    def _points(self, slots, vx, vy) -> None:
        if self.color_by.currentData() == "stability":
            groups = self.class_groups(slots)
        else:
            groups = [("", np.ones(slots.size, dtype=bool), pg.mkColor(_POINT))]
        self.drawn_groups = [(name, mask, pg.mkColor(color).name()) for name, mask, color in groups]
        for name, mask, color in groups:
            if not mask.any():
                continue
            color = pg.mkColor(color)
            color.setAlpha(150)
            self._scatter_item(vx, vy, mask, pg.mkBrush(color), name)

    def _scatter_item(self, vx, vy, mask, brush, name="") -> None:
        """Points data: their index among those shown (see `_on_click`)."""
        size = 3 if vx.size > 5000 else 5
        item = pg.ScatterPlotItem(vx[mask], vy[mask], data=np.flatnonzero(mask), size=size, pen=None, brush=brush,
                                  name=name or None)
        item.sigClicked.connect(self._on_click)
        self.plot.addItem(item)

    def _points_by_z(self, vx, vy) -> None:
        """Colored by z, over its 2nd-98th percentiles; points without z in grey."""
        v = self._z_view(self.shown_z())
        have = np.isfinite(v)
        name = self.z_colormap()
        lo, hi = z_levels(v[have], name == Z_MAPS["diverging"])
        self.drawn_z = (lo, hi, name)
        self.drawn_groups = [("no z", ~have, _NO_Z), ("", have, None)]
        if (~have).any():
            grey = pg.mkColor(_NO_Z)
            grey.setAlpha(150)
            self._scatter_item(vx, vy, ~have, pg.mkBrush(grey), "no z")
        cmap = pg.colormap.getFromMatplotlib(name)
        colors = cmap.getLookupTable(0.0, 1.0, 256, mode="qcolor")
        for c in colors:
            c.setAlpha(170)
        brushes = np.array([pg.mkBrush(c) for c in colors], dtype=object)
        index = np.round(z_fractions(v[have], lo, hi) * 255).astype(int)
        self._scatter_item(vx, vy, have, list(brushes[index]))
        bar = self.zbar.getPlotItem()
        self.zbar_image.setLookupTable(cmap.getLookupTable(0.0, 1.0, 256))
        self.zbar_image.setRect(0.0, lo, 1.0, hi - lo)
        bar.setXRange(0.0, 1.0, padding=0)
        bar.setYRange(lo, hi, padding=0)
        self.zbar_axis.set_log10(self.log_z.isChecked())
        bar.setLabel("right", html.escape(self.axis_title(2) + (" (log scale)" if self.log_z.isChecked() else "")))
        self.zbar.show()

    def _vline(self, x: float, label: str) -> None:
        self.drawn_vlines.append({"x": x, "label": label})
        at = np.log10(x) if self.log_x.isChecked() else x
        line = pg.InfiniteLine(at, angle=90, pen=pg.mkPen(_PCT, width=1.2, style=Qt.PenStyle.DashLine), label=label,
                               labelOpts={"position": 0.96, "color": _PCT})
        self.plot.addItem(line)

    def _density(self, vx, vy, log: bool) -> None:
        counts, ex, ey = np.histogram2d(vx, vy, bins=80, range=[np.percentile(vx, [0.5, 99.5]),
                                                                  np.percentile(vy, [0.5, 99.5])])
        img = np.log10(counts, where=counts > 0, out=np.full(counts.shape, np.nan)) if log else counts
        img = np.where(counts > 0, img, np.nan)
        item = pg.ImageItem(img, axisOrder="col-major")
        item.setColorMap(pg.colormap.get("viridis"))
        item.setRect(ex[0], ey[0], ex[-1] - ex[0], ey[-1] - ey[0])
        self.plot.addItem(item)

    def _line(self, x, y, color, label, width: float = 1.8, dash: bool = False, gaps: bool = False,
              drawn: str = "line") -> None:
        """`gaps`: break the line at NaN (else the finite points are joined). `drawn`: as a "line", "points"
        or "line + points".
        """
        joined_up, marked = drawn != "points", drawn != "line"
        self.drawn_lines.append({"label": label, "color": pg.mkColor(color).name(), "x": np.asarray(x, dtype=float),
                                 "y": np.asarray(y, dtype=float), "dashed": dash, "joined": joined_up, "marked": marked})
        vx, vy = self._to_view(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        ok = np.isfinite(vx) & np.isfinite(vy)
        pen = pg.mkPen(color, width=width, style=Qt.PenStyle.DashLine if dash else Qt.PenStyle.SolidLine)
        if gaps:
            self.plot.plot(np.where(ok, vx, np.nan), np.where(ok, vy, np.nan), pen=pen, name=label, connect="finite")
        else:
            marks = {"symbol": "o", "symbolSize": 8, "symbolBrush": pg.mkBrush(color),
                     "symbolPen": pg.mkPen("w", width=1)} if marked else {}
            self.plot.plot(vx[ok], vy[ok], pen=pen if joined_up else None, name=label, **marks)

    def overlay_heights(self) -> dict:
        """zA, zB: the heights of the booms shown from panel A and panel B (x's if both axes use one
        panel; NaN where none is a single boom).
        """
        out = dict.fromkeys(HEIGHT_VARIABLES, np.nan)
        for axis in (1, 0):
            source, member = self.source[axis].currentData(), self.member[axis].currentData()
            if source in (0, 1) and isinstance(member, (int, np.integer)):
                out["zA" if source == 0 else "zB"] = HEIGHTS[int(member)]
        return out

    def _height_values(self, heights) -> dict:
        """zA, zB by boom height: the points' boom's `heights`, but a fixed axis's own boom's
        for its panel (x's where both axes use one panel; NaN where it's no single boom).
        """
        out = dict.fromkeys(HEIGHT_VARIABLES, heights)
        for axis in (1, 0):
            name = "zA" if self.source[axis].currentData() == 0 else "zB"
            member = self.member[axis].currentData()
            if not self.boom_fixed(axis):
                out[name] = heights
            else:
                out[name] = HEIGHTS[int(member)] if isinstance(member, (int, np.integer)) else np.nan
        return out

    def _overlay_curve(self, func, ranges, lo: float, hi: float, values: dict):
        """The function over [lo, hi], sampled finer where it bends (on screen), a NaN between pieces so
        they aren't joined."""
        edges = [b for r in ranges for b in r if lo < b < hi]
        grid = self._sample(lambda x: func(x, **values), lo, hi,
                            [*edges, *np.nextafter(edges, -np.inf)])  # each piece to its edge
        gy = func(grid, **values)
        breaks = np.flatnonzero(np.diff(expression.piece_of(grid, ranges)) != 0) + 1
        return np.insert(grid, breaks, np.nan), np.insert(gy, breaks, np.nan)

    def _draw_overlay(self, x, y, bins=None) -> None:
        """The typed function over the shown points' x span (by boom height, a curve per boom at its own
        height), and how far the points and the displayed `bins` lie from it.
        """
        made = self.overlay.function()
        if made is None:
            return
        func, ranges = made
        unread = bool(self.overlay.status.text())  # pieces that couldn't be read: drawn without them
        if self.by_height() and self._drawn_members is not None:
            heights = np.array([HEIGHTS[int(b)] for b in self._drawn_members], dtype=float)
            at = func(x, **self._height_values(heights))  # each point at its own boom's height
            for i, b in enumerate(sorted(set(int(b) for b in self._drawn_members), key=HEIGHTS.get)):
                mine = self._drawn_members == b
                gx, gy = self._overlay_curve(func, ranges, float(x[mine].min()), float(x[mine].max()),
                                             self._height_values(HEIGHTS[b]))
                self._line(gx, gy, style.boom_color(b), "overlay, each boom" if i == 0 else None, width=2.0,
                           gaps=True)
        else:
            values = self.overlay_heights()
            missing = [n for n in sorted(func.names) if not np.isfinite(values[n])]
            if missing:
                panels = " and ".join(f"panel {n[1]}" for n in missing)
                note = f"{', '.join(missing)}: Scatter shows no single boom from {panels}"
                errors = self.overlay.status.text()
                self.overlay.status.setText(errors.replace("</span>", f"; {note}</span>") if errors
                                            else f"<span style='color:#b00'>{note}</span>")
                return
            gx, gy = self._overlay_curve(func, ranges, float(x.min()), float(x.max()), values)
            self._line(gx, gy, _OVERLAY, "overlay", width=2.2, gaps=True)
            at = func(x, **values)
        if unread:
            return  # the status says what couldn't be read
        at_bins = None
        if bins is not None and self.by_height() and self._drawn_members is not None:
            # each point's height differs: the function's own bin values, over the points where it's defined
            ok = np.isfinite(at)
            bins, at_bins = self._binned(x[ok], y[ok]), self._binned(x[ok], at[ok])[1]
        elif bins is not None:
            with np.errstate(all="ignore"):
                at_bins = func(bins[0], **values)
        scores = self._scores(at, y, bins, at_bins)
        self.overlay.scores = scores
        self.overlay.status.setText(self._rmse_text(scores) if scores["points"][1]
                                    else "not defined at any point shown")

    def _overlay_from_fit(self) -> None:
        if self.fit_result is None or isinstance(self.fit_result, PerBoomFit):
            return
        name, settings = self.fit_inputs[0], dict(self.fit_inputs[-1] or ())
        self.overlay.set_pieces(curvefits.fit_formula(name, self.fit_result.params, settings))
        self.overlay_on.setChecked(True)
        self.lower_tabs.setCurrentIndex(1)

    # --- fitting, on request: several fits, each its own curve and options --------------------------

    @property
    def current_entry(self) -> "FitEntry":
        return self.fits[self.current]

    @property
    def fit_result(self):
        """The fit being edited's result (None until fitted)."""
        return self.current_entry.result

    @property
    def fit_inputs(self):
        return self.current_entry.inputs

    @property
    def _fitting(self) -> bool:
        return bool(self._pending)

    def _spec_from_form(self) -> "FitSpec":
        return FitSpec(self.fit_name.currentData(), (self.pct[0].value(), self.pct[1].value()), self.fit_bins.value(),
                       self.fit_bin_method.currentText(), self.fit_bin_log.isChecked(), self.fit_min_count.value(),
                       {arg: edit.text() for arg, edit in self.fit_settings.items()},
                       self.fit_subset.currentData() or "all", self.fit_shown_bins.isChecked(),
                       self.fit_errors.currentData() or "y", self.fit_per_boom.isChecked(),
                       self.fit_boom_curves.isChecked(), self.fit_bin_by.currentData() or "count",
                       self.fit_bin_width.text(), tuple(edit.text() for edit in self.fit_lim))

    def _form_from_spec(self, spec: "FitSpec") -> None:
        """Show a fit's options in the form (which then edits that fit)."""
        self._loading_form = True
        widgets = (self.fit_name, *self.pct, self.fit_bins, self.fit_bin_method, self.fit_bin_log, self.fit_min_count,
                   self.fit_subset, self.fit_shown_bins, self.fit_errors, self.fit_per_boom, self.fit_boom_curves,
                   self.fit_bin_by, self.fit_bin_width, *self.fit_lim)
        for w in widgets:
            w.blockSignals(True)
        self.fit_per_boom.setChecked(spec.per_boom)
        self.fit_boom_curves.setChecked(spec.boom_curves)
        self.fit_name.setCurrentIndex(max(self.fit_name.findData(spec.name), 0))
        self.pct[0].setValue(spec.pct[0])
        self.pct[1].setValue(spec.pct[1])
        for edit, text in zip(self.fit_lim, spec.lim):
            edit.setText(text)
        self.fit_bin_by.setCurrentIndex(max(self.fit_bin_by.findData(spec.bin_by), 0))
        self.fit_bins.setValue(spec.bins)
        self.fit_bin_width.setText(spec.bin_width)
        self.fit_bin_method.setCurrentText(spec.bin_method)
        self.fit_bin_log.setChecked(spec.bin_log)
        self.fit_min_count.setValue(spec.min_count)
        self.fit_subset.setCurrentIndex(max(self.fit_subset.findData(spec.subset), 0))
        self.fit_shown_bins.setChecked(spec.shown_bins)
        self.fit_errors.setCurrentIndex(max(self.fit_errors.findData(spec.errors), 0))
        for w in widgets:
            w.blockSignals(False)
        self._build_fit_settings(spec.settings)
        self._loading_form = False

    def _options_for(self, spec: "FitSpec") -> curvefits.FitOptions:
        whole = False
        if spec.shown_bins:
            count, method, log, span, width, whole = self._binning or (0, spec.bin_method, False, None, None, False)
        elif spec.bin_by == "width":
            count, method, log, span, width = 0, spec.bin_method, False, None, _bin_width(spec.bin_width)
        else:
            count, method, log, span, width = spec.bins, spec.bin_method, spec.bin_log, None, None
        return curvefits.FitOptions(lim_x=_x_limits(spec.lim), pct_x=spec.pct if tuple(spec.pct) != (0.0, 100.0) else None,
                                    bin_count=count or None, bin_width=width, bin_whole=whole, bin_method=method,
                                    bin_min_count=spec.min_count,
                                    bin_log=log and count > 0 and bool((self.x > 0).any()),
                                    bin_range=span if count or width is not None else None,
                                    errors=curvefits.errors_in(spec.name, spec.errors))

    @staticmethod
    def _scores(at, y, bins, at_bins) -> dict:
        """RMSE and N over the points shown, and over the displayed bins (None while there are none),
        where the curve is defined: alike for every fit and the overlay. Also in ln y ("ln points",
        "ln bins"), where every y scored is positive. "nrmse <key>": that RMSE over the IQR of the
        same y (of ln y for the ln keys), or NaN.
        """
        def ln_of(f, v):
            f, v = np.asarray(f, dtype=float), np.asarray(v, dtype=float)
            ok = np.isfinite(f) & np.isfinite(v)
            if not ok.any() or (v[ok] <= 0).any():
                return None
            with np.errstate(all="ignore"):
                return np.log(f[ok]), np.log(v[ok])

        def score(key, f, v):
            out[key], out[f"nrmse {key}"] = curvefits.rmse(f, v), curvefits.nrmse_iqr(f, v)
            logs = ln_of(f, v)
            out[f"ln {key}"] = curvefits.rmse(*logs) if logs else None
            out[f"nrmse ln {key}"] = curvefits.nrmse_iqr(*logs) if logs else np.nan

        out = {"bins": None, "ln bins": None, "nrmse bins": np.nan, "nrmse ln bins": np.nan}
        score("points", at, y)
        if bins is not None and at_bins is not None:
            score("bins", at_bins, bins[1])
        return out

    @staticmethod
    def _rmse_text(scores: dict | None, short: bool = False) -> str:
        if scores is None:
            return "RMSE —"
        (r, n), b = scores["points"], scores["bins"]
        lp, lb = scores.get("ln points"), scores.get("ln bins")

        def nrmse(prefix, with_bins):
            keys = [f"nrmse {prefix}points"] + ([f"nrmse {prefix}bins"] if with_bins else [])
            values = [scores.get(k, np.nan) for k in keys]
            return "NRMSE_IQR " + ", ".join(f"{v:.3g}" if np.isfinite(v) else "—" for v in values)

        if short:
            text = f"RMSE {r:.3g} points" + (f", {b[0]:.3g} bins" if b is not None else "")
            text += f"; {nrmse('', b is not None)}"
            if lp is not None:
                text += f"; ln y {lp[0]:.3g}" + (f", {lb[0]:.3g}" if lb is not None else "")
                text += f"; {nrmse('ln ', lb is not None)}"
            return text
        text = f"RMSE {r:.3g} over the {n} points shown where it's defined"
        if b is not None:
            text += f"; {b[0]:.3g} over the {b[1]} displayed bins" if b[1] else "; not defined in any displayed bin"
        text += f"; {nrmse('', b is not None)}"
        if lp is not None:
            text += f". In ln y: {lp[0]:.3g} over {lp[1]} points"
            if lb is not None:
                text += f", {lb[0]:.3g} over {lb[1]} bins"
            text += f"; {nrmse('ln ', lb is not None)}"
        return text

    def _options(self) -> curvefits.FitOptions:
        return self._options_for(self._spec_from_form())

    def _build_fit_settings(self, values: dict | None = None) -> None:
        while self.fit_settings_row.count():
            item = self.fit_settings_row.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()
        self.fit_settings = {}
        for arg, (label, default) in curvefits.FIT_SETTINGS.get(self.fit_name.currentData(), {}).items():
            edit = QLineEdit((values or {}).get(arg, "" if default is None else f"{default:g}"))
            edit.setMaximumWidth(70)
            edit.setPlaceholderText("fitted")
            edit.setToolTip(f"{label}: a number to hold it there, or blank to fit it")
            edit.textChanged.connect(lambda *_: self._show_stats())
            self.fit_settings[arg] = edit
            self.fit_settings_row.addWidget(QLabel(label))
            self.fit_settings_row.addWidget(edit)
        self.fit_settings_row.addStretch(1)
        if not self._loading_form:
            self._show_stats()

    @staticmethod
    def _settings_for(spec: "FitSpec") -> tuple:
        """A fit's own settings as (argument, value) pairs (ValueError if unreadable)."""
        out = []
        for arg, text in spec.settings.items():
            if not text.strip() and spec.name in curvefits.BLANK_FITTED:
                out.append((arg, None))  # blank: fitted
                continue
            try:
                out.append((arg, float(text)))
            except ValueError:
                raise ValueError(f"{arg}: not a number") from None
        return tuple(out)

    def _settings(self) -> tuple:
        return self._settings_for(self._spec_from_form())

    def _inputs_for(self, spec: "FitSpec") -> tuple:
        """What a fit depends on: the curve, its options, the axes and the points (and the selection,
        where it fits to or without it).
        """
        span = (int(self.slots[0]), int(self.slots[-1])) if self.slots.size else None
        try:
            settings = self._settings_for(spec)
        except ValueError:
            settings = None
        quantities = tuple((d.quantity.key, d.variant, d.quantity.extra) if d is not None else None
                           for d in (self._data(0), self._data(1)))  # the same slots can hold another quantity
        shown = self.shown_subset()
        chosen = ((int(self.selection.size), hash(self.selection.tobytes())) if spec.subset != "all"
                  or shown != "all" else None)
        return (spec.name or "", self._options_for(spec), quantities, self.source[0].currentData(),
                self.member[0].currentData(), self.source[1].currentData(), self.member[1].currentData(),
                self.by_height(), self.boom_fixed(0), self.boom_fixed(1), self.class_shown(), int(self.slots.size),
                span, self.log_x.isChecked(), self.log_y.isChecked(), spec.subset, spec.per_boom, chosen,
                self.side("x"), self.side("y"),
                # settings last: a fit reads them as inputs[-1]
                shown, settings)

    def _inputs(self) -> tuple:
        return self._inputs_for(self._spec_from_form())

    def _fit_points(self, spec: "FitSpec"):
        """(x, y, booms) of the points shown, or only (or all but) the selected ones; booms
        None unless by boom height.
        """
        slots, x, y = self._shown()
        members = self.point_member[self._keep()] if self.point_member is not None else None
        if spec.subset == "all":
            return x, y, members
        chosen = np.isin(slots, self.selection)
        keep = chosen if spec.subset == "selected" else ~chosen
        return x[keep], y[keep], members[keep] if members is not None else None

    def _on_fit_choice(self, *_) -> None:
        entry = self.current_entry
        if self.fit_name.currentData() is None and entry.result is not None:  # "none" takes the fit away
            entry.result = entry.inputs = None
            self.redraw()

    def run_fit(self, only_stale: bool = False) -> None:
        """Fit the fit being edited (unless `only_stale`) and every other fit whose inputs changed."""
        if not self._loading_form:
            self.current_entry.spec = self._spec_from_form()
        cleared = False
        for entry in list(self.fits):
            if entry.spec.name is None:
                if entry.result is not None:
                    entry.result = entry.inputs = None
                    cleared = True
                continue
            now = self._inputs_for(entry.spec)
            if entry is self.current_entry and not only_stale:
                self._fit_entry(entry, now)
            elif now not in (entry.inputs, entry.failed):
                self._fit_entry(entry, now)
        if cleared or not self._pending:
            self.redraw()
        else:
            self._enable_controls()
            self._show_stats()

    def _fit_entry(self, entry: "FitEntry", inputs: tuple) -> None:
        name = entry.spec.name
        if inputs[-1] is None:
            self._fit_failed(entry, inputs, ValueError("a fit setting isn't a number"))
            return
        if entry.spec.subset != "all" and self.selection.size == 0:
            self._fit_failed(entry, inputs, ValueError("nothing is selected (lasso some points first)"))
            return
        x, y, members = self._fit_points(entry.spec)
        if entry.spec.per_boom and members is None:
            self._fit_failed(entry, inputs, ValueError("fitting each boom needs z = boom height"))
            return
        job, args = (_fit_per_boom_job, (name, x, y, members)) if entry.spec.per_boom else (_fit_job, (name, x, y))
        self._pending.add(entry.id)
        if self.runner is None:
            try:
                self._fitted(entry, inputs, job(*args, inputs[1], inputs[-1]))
            except (ValueError, RuntimeError, TypeError) as exc:
                self._fit_failed(entry, inputs, exc)
            return
        self.runner.submit(job, *args, inputs[1], inputs[-1], key=f"scatterfit-{id(self)}-{entry.id}",
                           label=f"fitting {name}",
                           on_done=lambda res, e=entry, i=inputs: self._fitted(e, i, res),
                           on_error=lambda exc, tb, e=entry, i=inputs: self._fit_failed(e, i, exc))

    def _fitted(self, entry: "FitEntry", inputs, result) -> None:
        if not shiboken6.isValid(self):
            return
        if isinstance(result, dict):
            result = PerBoomFit(result)
            if not result.fitted:
                first = next(iter(result.fits.values()), "no booms to fit")
                self._fit_failed(entry, inputs, ValueError(f"failed at every boom ({first})"))
                return
        self._pending.discard(entry.id)
        entry.result, entry.inputs, entry.failed, entry.error = result, inputs, None, ""
        if entry in self.fits:
            self.redraw()

    def _fit_failed(self, entry: "FitEntry", inputs, exc) -> None:
        if not shiboken6.isValid(self):
            return
        self._pending.discard(entry.id)
        entry.failed, entry.error = inputs, f"{entry.spec.name} fit failed: {exc}"
        self._enable_controls()
        self._show_stats()

    def _stale(self) -> list:
        return [e for e in self.fits if e.spec.name is not None
                and self._inputs_for(e.spec) not in (e.inputs, e.failed)]

    def _maybe_autofit(self) -> None:
        if self.fit_auto.isChecked() and self.x.size > 1 and self._stale():
            self._auto_timer.start()

    def _autofit(self) -> None:
        if not shiboken6.isValid(self) or not self.fit_auto.isChecked():
            return
        if self._fitting:  # once they're done, their redraw looks again
            return
        if self._stale():
            self.run_fit(only_stale=True)

    def _describe(self, entry: "FitEntry") -> str:
        spec = entry.spec
        parts = [spec.name or "none"]
        if tuple(spec.pct) != (0.0, 100.0):
            parts.append(f"x {spec.pct[0]:g}–{spec.pct[1]:g} %")
        lo, hi = (text.strip() for text in spec.lim)
        if lo or hi:
            parts.append(f"x {lo}–{hi}" if lo and hi else f"x ≥ {lo}" if lo else f"x ≤ {hi}")
        opts = self._options_for(spec)
        displayed = "" if not spec.shown_bins else (" as displayed, booms together" if self.mid_split() and not spec.per_boom
                                                    else " as displayed")
        if opts.bin_width is not None:
            parts.append(f"{opts.bin_method} in bins {opts.bin_width:g} wide{displayed}" if opts.bin_width > 0
                         else "no bin width")
        elif opts.bin_count:
            parts.append(f"{opts.bin_count} {opts.bin_method}{' log' if opts.bin_log else ''} bins{displayed}")
        if spec.subset != "all":
            parts.append("selected only" if spec.subset == "selected" else "without the selection")
        if spec.per_boom:
            parts.append("per boom")
        if spec.errors == "ln y" and spec.name not in curvefits.IN_LN_Y | curvefits.IN_Y:
            parts.append("errors in ln y")
        labels = {k: label for k, (label, _) in curvefits.FIT_SETTINGS.get(spec.name, {}).items()}
        parts += [f"{labels.get(k, k)} {v}" for k, v in spec.settings.items() if v.strip()]
        return ", ".join(parts)

    def _fill_fit_list(self) -> None:
        self.fit_list.blockSignals(True)
        self.fit_list.clear()
        for i, entry in enumerate(self.fits):
            text = f"{i + 1}. {self._describe(entry)}"
            if entry.result is not None:
                stale = entry.inputs != self._inputs_for(entry.spec)
                text += f": {self._rmse_text(entry.scores, short=True)}" + (" (earlier)" if stale else "")
            elif entry.error:
                text += ": failed"
            item = QListWidgetItem(text)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if entry.shown else Qt.CheckState.Unchecked)
            item.setForeground(pg.mkColor(entry.color))
            item.setToolTip(entry.result.label if entry.result is not None else entry.error or "not fitted yet")
            self.fit_list.addItem(item)
        self.fit_list.setCurrentRow(self.current)
        self.fit_list.blockSignals(False)
        rows = min(len(self.fits), 4)  # as tall as its rows, up to four, then it scrolls
        height = sum(self.fit_list.sizeHintForRow(i) for i in range(rows)) + 2 * self.fit_list.frameWidth() + 2
        if height != self.fit_list.height():  # a new height moves the plot: only when it changes
            self.fit_list.setFixedHeight(height)
        self.remove_fit.setEnabled(len(self.fits) > 1)

    def _on_fit_row(self, row: int) -> None:
        if row < 0 or row == self.current or row >= len(self.fits):
            return
        self.current_entry.spec = self._spec_from_form()
        self.current = row
        self._form_from_spec(self.current_entry.spec)
        self._enable_controls()
        self.redraw()

    def _on_fit_checked(self, item) -> None:
        row = self.fit_list.row(item)
        if 0 <= row < len(self.fits):
            self.fits[row].shown = item.checkState() == Qt.CheckState.Checked
            self.redraw()

    def add_fit(self) -> None:
        """Another fit, starting as a copy of the one being edited."""
        self.current_entry.spec = self._spec_from_form()
        spec = replace(self.current_entry.spec, settings=dict(self.current_entry.spec.settings))
        used = {e.color for e in self.fits}
        color = next((c for c in _FIT_COLORS if c not in used), _FIT_COLORS[len(self.fits) % len(_FIT_COLORS)])
        self.fits.append(FitEntry(spec, color))
        self.current = len(self.fits) - 1
        self._enable_controls()
        self.redraw()

    def remove_current_fit(self) -> None:
        if len(self.fits) < 2:
            return
        self._pending.discard(self.current_entry.id)
        del self.fits[self.current]
        self.current = max(self.current - 1, 0)
        self._form_from_spec(self.current_entry.spec)
        self._enable_controls()
        self.redraw()

    def set_fits(self, specs, current: int = 0, shown=None) -> None:
        """Replace the fits (e.g. from a saved view); none of them fitted yet."""
        specs = list(specs) or [FitSpec()]
        self.fits = [FitEntry(spec, _FIT_COLORS[i % len(_FIT_COLORS)]) for i, spec in enumerate(specs)]
        for entry, on in zip(self.fits, shown or []):
            entry.shown = on
        self._pending.clear()
        self.current = min(max(current, 0), len(self.fits) - 1)
        self._form_from_spec(self.current_entry.spec)
        self._enable_controls()
        self.redraw()

    def _show_stats(self) -> None:
        if not self._loading_form:
            self.current_entry.spec = self._spec_from_form()
        self._maybe_autofit()
        self._fill_fit_list()
        entry = self.current_entry
        res = entry.result
        self._fill_boom_table(entry)
        now = self._inputs_for(entry.spec)
        if entry.id in self._pending:
            self.fit_status.setText(f"fitting {entry.spec.name}…")
            return
        failed_now = entry.error and entry.failed == now
        if res is None:
            if failed_now:
                self.fit_status.setText(f"<span style='color:#b00'>{entry.error}</span>")
            else:
                self.fit_status.setText("choose a curve and press Fit" if entry.spec.name else "")
            return
        opts = entry.inputs[1]
        fitted_to = "bins" if opts.binned else "points"
        if isinstance(res, PerBoomFit):
            text = (f"<b>{entry.inputs[0]}, per boom</b>: fitted at {len(res.fitted)} of {len(res.fits)} booms "
                    f"(to each one's {fitted_to}; the table below)")
            failed = [f"{style.member_label(b)}: {r}" for b, r in res.fits.items() if isinstance(r, str)]
            if failed:
                text += f" — <span style='color:#b00'>failed at {html.escape('; '.join(failed), quote=False)}</span>"
            if entry.scores is not None:
                text += f" — {self._rmse_text(entry.scores)}, each at its own boom's curve"
        else:
            params = ", ".join(f"{k} {v:.4g}" for k, v in res.params.items())
            text = f"<b>{res.label}</b> ({params}; fitted to {res.n} {fitted_to})"
            if entry.scores is not None:
                text += f" — {self._rmse_text(entry.scores)}"
                if opts.binned and not entry.spec.shown_bins:
                    own = f"{res.nrmse_iqr:.3g}" if np.isfinite(res.nrmse_iqr) else "—"
                    text += f"; {res.rmse:.3g} over its own {res.n} bins (NRMSE_IQR {own})"
            if res.notes:
                text += " — " + "; ".join(res.notes)
        if entry.inputs != now:
            if failed_now:
                text += (f" — <span style='color:#b00'>{entry.error}; the curve is the earlier one</span>"
                         if not self.fit_auto.isChecked() else
                         " — <span style='color:#b00'>this fit failed on what's shown now; the curve is the earlier "
                         "one</span>")
            elif not self.fit_auto.isChecked():
                text += " — <span style='color:#a60'>fitted to earlier data or settings; press Fit to refit</span>"
            else:
                text += " — <span style='color:#a60'>refitting…</span>"
        self.fit_status.setText(text)

    # --- per-boom fits' table ----------------------------------------------------------------------

    def boom_frame(self, entry: "FitEntry") -> pd.DataFrame | None:
        """A per-boom fit's results, a row per boom (by height); None for any other fit."""
        if not isinstance(entry.result, PerBoomFit):
            return None
        rows = []
        for b, r in sorted(entry.result.fits.items(), key=lambda kv: HEIGHTS[kv[0]]):
            row = {"boom": style.member_label(b), "height [m]": HEIGHTS[b]}
            if isinstance(r, str):
                row["note"] = r
            else:
                scores = entry.boom_scores.get(b) or {"N shown": 0}
                row |= dict(r.params) | {"N fitted": r.n} | scores | {"note": "; ".join(r.notes)}
            rows.append(row)
        frame = pd.DataFrame(rows)
        tail = ["N fitted", "RMSE", "NRMSE_IQR", "r", "ρ", "N shown", "note"]
        order = ["boom", "height [m]"] + [c for c in frame.columns if c not in ("boom", "height [m]", *tail)]
        return frame.reindex(columns=order + tail)

    def _fill_boom_table(self, entry: "FitEntry") -> None:
        frame = self.boom_frame(entry)
        self._boom_frame = frame
        self.boom_table.setVisible(frame is not None)
        self.copy_booms.setEnabled(frame is not None)
        if frame is None:
            self._boom_rows = []
            return
        self._boom_rows = sorted(entry.result.fits, key=HEIGHTS.get)
        self.boom_table.blockSignals(True)
        tables.fill(self.boom_table, frame, fmt=lambda col, v: "" if col == "note" and v != v else None)
        chosen = self.boom_table.selectionModel()
        flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
        for row, b in enumerate(self._boom_rows):
            if b in self.boom_pick:  # picks survive a refill
                chosen.select(self.boom_table.model().index(row, 0), flags)
        self.boom_table.blockSignals(False)
        tables.fit_rows(self.boom_table, max_rows=10)

    def _on_boom_pick(self) -> None:
        rows = {i.row() for i in self.boom_table.selectionModel().selectedRows()}
        self.boom_pick = {b for row, b in enumerate(self._boom_rows) if row in rows}
        if not self.current_entry.spec.boom_curves:
            self.redraw()

    def _on_boom_curves(self) -> None:
        self.current_entry.spec = self._spec_from_form()
        self.redraw()

    def copy_boom_table(self) -> None:
        if self._boom_frame is not None:
            QApplication.clipboard().setText(self._boom_frame.to_csv(sep="\t", index=False))

    def figure_spec(self) -> tuple[str, dict] | None:
        """What's drawn, for a matplotlib figure (in data units; log axes stay log)."""
        if self.x.size == 0:
            return None
        slots, x, y = self._shown()
        groups = self.drawn_groups or ([("", np.ones(slots.size, dtype=bool), _POINT)] if self.shows_data() else [])
        ringed = self.selection.size and self.ring.isChecked() and self.shows_data()
        chosen = np.isin(slots, self.selection) if ringed else np.zeros(slots.size, dtype=bool)
        (x0, x1), (y0, y1) = self.plot.getPlotItem().getViewBox().viewRange()
        unview = (lambda v: 10 ** np.asarray(v)) if self.log_x.isChecked() else np.asarray
        unview_y = (lambda v: 10 ** np.asarray(v)) if self.log_y.isChecked() else np.asarray
        z = self.shown_z()
        spec = {
            "xlabel": self.axis_title(0), "ylabel": self.axis_title(1),
            "groups": [{"label": n, "color": c, "x": x[m], "y": y[m]} | ({"c": z[m]} if c is None else {})
                       for n, m, c in groups if m.any()],
            "lines": self.drawn_lines, "vlines": self.drawn_vlines,
            "selected": {"x": x[chosen], "y": y[chosen]} if chosen.any() else None,
            "note": self.stats.text(), "log_x": self.log_x.isChecked(), "log_y": self.log_y.isChecked(),
            "xlim": tuple(unview([x0, x1])), "ylim": tuple(unview_y([y0, y1]))}
        if self.drawn_z is not None:
            lo, hi, name = self.drawn_z
            log = self.log_z.isChecked()
            spec["z"] = {"label": self.axis_title(2), "cmap": name, "log": log,
                         "lim": (10 ** lo, 10 ** hi) if log else (lo, hi)}
        return "scatter", spec

    # --- brushing ----------------------------------------------------------------------------------

    def _on_lasso(self, px, py, mode: str) -> None:
        if not self.shows_data():
            return  # nothing to see being picked
        slots, x, y = self._shown()
        vx, vy = self._to_view(x, y)
        self.brushed.emit(slots[brush.in_polygon(vx, vy, px, py)], mode)

    def set_selection(self, slots: np.ndarray) -> None:
        self.selection = slots
        self.redraw()

    def _highlight(self, slots, vx, vy) -> None:
        """Ring the brushed slots' points (unless that's switched off)."""
        if self.selection.size == 0 or not self.ring.isChecked() or not self.shows_data():
            return
        on = np.isin(slots, self.selection)
        if on.any():
            pen = pg.mkPen(style.SELECTED_COLOR, width=1.5)
            item = pg.ScatterPlotItem(vx[on], vy[on], size=10, brush=None, pen=pen,
                                      name=f"selected ({int(on.sum())})")
            item.setZValue(10)
            self.plot.addItem(item)

    def _on_click(self, _item, points, _ev) -> None:
        if len(points):
            i = int(points[0].data())
            member = (int(self._drawn_members[i]) if self._drawn_members is not None
                      else self.member[0].currentData())
            self.pointClicked.emit(int(self._drawn_slots[i]), member)

    # --- the 3D view -------------------------------------------------------------------------------

    def open_3d(self) -> None:
        if self.window3d is None:
            try:
                from ttu_tower.viewer.ui.scatter3d import Scatter3DWindow
            except ImportError as exc:  # PyOpenGL missing
                self.stats.setText(f"the 3D view needs PyOpenGL ({exc})")
                return
            self.window3d = Scatter3DWindow(self)
        self.window3d.show()
        self.window3d.raise_()
        self.window3d.activateWindow()
        self.window3d.refresh()

    def shows_3d(self) -> bool:
        return self.window3d is not None and shiboken6.isValid(self.window3d) and self.window3d.isVisible()

    def points3d(self):
        """(slots, x, y, z) of the shown points that have z, as plotted (log10 on a log axis)."""
        slots, x, y = self._shown()
        z = self.shown_z()
        have = np.isfinite(z)
        vx, vy = self._to_view(x[have], y[have])
        return slots[have], vx, vy, self._z_view(z[have])
