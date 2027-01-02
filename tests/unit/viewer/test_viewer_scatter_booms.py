"""Scatter by boom height: one axis's boom fixed, and fits per boom; built from small in-memory data."""
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
import pytest

pytest.importorskip("pytestqt")
pytest.importorskip("PySide6")

from PySide6.QtCore import QItemSelectionModel  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from ttu_tower.constants import HEIGHTS  # noqa: E402
from ttu_tower.viewer import figures  # noqa: E402
from ttu_tower.viewer.timeline import Curve  # noqa: E402
from ttu_tower.viewer.ui import style, view_state  # noqa: E402
from ttu_tower.viewer.ui.scatter import HEIGHT, PerBoomFit, ScatterView  # noqa: E402

SLOTS = np.arange(6, dtype=np.int64)


def _data(key, booms, scale, kind="boom", skip=()):
    curves = {}
    for b in booms:
        slots = np.array([s for s in SLOTS if (b, s) not in skip], dtype=np.int64)
        curves[b] = Curve(slots, scale * (b or 0) + slots.astype(float))
    quantity = SimpleNamespace(key=key, title=key, kind=kind, categorical=False, extra=None)
    return SimpleNamespace(quantity=quantity, variant="none", curves=curves)


@pytest.fixture
def scatter(qtbot):
    view = ScatterView()
    qtbot.addWidget(view)
    # x on booms 1-3 (boom 2 lacks slot 4), y on booms 1-5
    view.set_sources([_data("a", (1, 2, 3), 10.0, skip={(2, 4)}), _data("b", (1, 2, 3, 4, 5), 100.0)], None)
    view.source[2].setCurrentIndex(view.source[2].findData(HEIGHT))
    return view


def _fix(view, axis, boom):
    view.member[axis].setCurrentIndex(view.member[axis].findData(boom))
    view.boom_mode[axis].setCurrentIndex(view.boom_mode[axis].findData("fixed"))


def test_by_default_both_booms_vary_over_the_booms_both_have(scatter):
    assert scatter.boom_mode[0].currentData() == scatter.boom_mode[1].currentData() == "each"
    assert set(scatter.point_member.tolist()) == {1, 2, 3}
    assert np.array_equal(scatter.x % 10, scatter.y % 100)  # same slot
    assert np.array_equal(scatter.x // 10, scatter.point_member)  # same boom
    assert not scatter.member[0].isEnabled() and not scatter.member[1].isEnabled()
    assert scatter.axis_title(2) == "height [m]"


def test_a_fixed_x_pairs_its_boom_with_every_boom_of_y_by_slot(scatter):
    _fix(scatter, 0, 2)
    assert set(scatter.point_member.tolist()) == {1, 2, 3, 4, 5}  # all of y's booms, not only x's
    assert np.all(scatter.x // 10 == 2)  # x always at boom 2
    assert np.array_equal(scatter.y // 100, scatter.point_member)  # y at the point's boom
    assert np.array_equal(scatter.x % 10, scatter.y % 100)  # paired by slot
    assert 4 not in scatter.slots  # x's boom 2 has no slot 4: no pair there
    assert scatter.x.size == 5 * (SLOTS.size - 1)
    assert np.array_equal(scatter.z, [HEIGHTS[int(b)] for b in scatter.point_member])  # z follows y's boom
    assert scatter.member[0].isEnabled() and not scatter.member[1].isEnabled()
    assert "b2" in scatter.axis_title(0) and "each boom" in scatter.axis_title(1)
    assert scatter.axis_title(2) == "height of y's boom [m]"


def test_a_fixed_y_varies_x_instead(scatter):
    _fix(scatter, 1, 5)
    assert set(scatter.point_member.tolist()) == {1, 2, 3}
    assert np.all(scatter.y // 100 == 5) and np.array_equal(scatter.x // 10, scatter.point_member)
    assert scatter.axis_title(2) == "height of x's boom [m]"
    heights = np.array([HEIGHTS[int(b)] for b in scatter.point_member])
    values = scatter._height_values(heights)  # panel A varies with the points; panel B fixed at boom 5
    assert np.array_equal(values["zA"], heights) and values["zB"] == HEIGHTS[5]


def test_both_fixed_shows_nothing_and_says_why(scatter):
    _fix(scatter, 0, 2)
    _fix(scatter, 1, 3)
    assert scatter.x.size == 0 and "both are fixed" in scatter.empty_reason


def test_the_varying_axis_must_be_per_boom(qtbot):
    view = ScatterView()
    qtbot.addWidget(view)
    view.set_sources([_data("a", (1, 2, 3), 10.0), _data("b", (None,), 0.0, kind="slot")], None)
    view.source[2].setCurrentIndex(view.source[2].findData(HEIGHT))
    assert set(view.point_member.tolist()) == {1, 2, 3}  # a slot quantity at every boom, as before
    _fix(view, 0, 2)
    assert view.x.size == 0 and "needs a quantity per boom" in view.empty_reason


def test_the_choice_shows_only_by_boom_height_and_is_saved_and_swapped(scatter):
    _fix(scatter, 0, 2)
    state = view_state.save(scatter, scatter.STATE_FIELDS)
    scatter._swap()
    assert scatter.boom_mode[1].currentData() == "fixed" and scatter.boom_mode[0].currentData() == "each"
    assert scatter.member[1].currentData() == 2 and np.all(scatter.y // 10 == 2)
    assert not {"boom_mode.0", "boom_mode.1"} & set(view_state.restore(scatter, state, scatter.STATE_FIELDS))
    assert scatter.boom_fixed(0) and not scatter.boom_fixed(1) and np.all(scatter.x // 10 == 2)
    scatter.source[2].setCurrentIndex(0)
    assert scatter.boom_mode[0].isHidden() and not scatter.boom_fixed(0)
    assert scatter.point_member is None and scatter.member[0].isEnabled()


# --- fits per boom ---------------------------------------------------------------------------------

EXPONENTS = {1: 0.4, 2: 0.6, 3: 0.8, 4: 1.1}


def _power_law_data(lonely=None):
    """x = 1..40 at every boom, y = (b + 1) x^k_b; `lonely`: a boom with a single point."""
    x = np.arange(1.0, 41.0)
    slots = np.arange(x.size, dtype=np.int64)
    xs, ys = {}, {}
    for b, k in EXPONENTS.items():
        xs[b], ys[b] = Curve(slots, x), Curve(slots, (b + 1) * x ** k)
    if lonely is not None:
        xs[lonely], ys[lonely] = Curve(slots[:1], x[:1]), Curve(slots[:1], x[:1])

    def data(key, curves):
        quantity = SimpleNamespace(key=key, title=key, kind="boom", categorical=False, extra=None)
        return SimpleNamespace(quantity=quantity, variant="none", curves=curves)
    return [data("L", xs), data("ILS", ys)]


@pytest.fixture
def per_boom(qtbot):
    view = ScatterView()
    qtbot.addWidget(view)
    view.set_sources(_power_law_data(lonely=5), None)
    view.source[2].setCurrentIndex(view.source[2].findData(HEIGHT))
    view.fit_name.setCurrentIndex(view.fit_name.findData("power law"))
    view.fit_per_boom.setChecked(True)
    view.run_fit()
    return view


def _curves(view):
    return [line for line in view.drawn_lines if line["color"] in {style.boom_color(b).name() for b in range(1, 11)}]


def test_a_per_boom_fit_finds_each_booms_own_exponent(per_boom):
    result = per_boom.fit_result
    assert isinstance(result, PerBoomFit) and set(result.fits) == {1, 2, 3, 4, 5}
    for b, k in EXPONENTS.items():
        assert result.fits[b].params["b"] == pytest.approx(k, rel=1e-6)
        assert result.fits[b].params["a"] == pytest.approx(b + 1, rel=1e-6)
    assert isinstance(result.fits[5], str)  # one point: fails there only
    assert "fitted at 4 of 5 booms" in per_boom.fit_status.text() and "failed at b5" in per_boom.fit_status.text()
    assert len(_curves(per_boom)) == 4 and sum(line["label"] is not None for line in _curves(per_boom)) == 1
    assert not per_boom.overlay.from_fit.isEnabled()  # no single formula to overlay


def test_the_table_lists_every_boom_and_copies(per_boom):
    table = per_boom.boom_table
    assert not table.isHidden() and table.rowCount() == 5
    frame = per_boom.boom_frame(per_boom.current_entry)
    assert list(frame["boom"]) == [style.member_label(b) for b in (1, 2, 3, 4, 5)]
    assert list(frame.columns[:4]) == ["boom", "height [m]", "a", "b"]
    assert frame["b"].iloc[:4].to_numpy() == pytest.approx(list(EXPONENTS.values()), rel=1e-6)
    assert frame["RMSE"].iloc[:4].to_numpy() == pytest.approx(0.0, abs=1e-6)
    assert frame["NRMSE_IQR"].iloc[:4].to_numpy() == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(frame["NRMSE_IQR"].iloc[4])  # its fit failed
    x = np.arange(1.0, 41.0)  # r and ρ: x vs y over each boom's points
    assert frame["r"].iloc[:4].to_numpy() == pytest.approx(
        [np.corrcoef(x, (b + 1) * x ** k)[0, 1] for b, k in EXPONENTS.items()])
    assert frame["ρ"].iloc[:4].to_numpy() == pytest.approx(1.0) and np.isnan(frame["r"].iloc[4])
    assert list(frame.columns[-7:]) == ["N fitted", "RMSE", "NRMSE_IQR", "r", "ρ", "N shown", "note"]
    assert frame["N shown"].iloc[:4].tolist() == [40] * 4 and "fewer than two" in frame["note"].iloc[4]
    per_boom.copy_boom_table()
    copied = QApplication.clipboard().text().splitlines()
    assert copied[0].split("\t")[:4] == ["boom", "height [m]", "a", "b"] and len(copied) == 6


def test_without_every_curve_only_the_picked_booms_are_drawn(per_boom):
    per_boom.fit_boom_curves.setChecked(False)
    assert _curves(per_boom) == []
    model, flags = per_boom.boom_table.selectionModel(), QItemSelectionModel.SelectionFlag
    for row in (0, 2):
        model.select(per_boom.boom_table.model().index(row, 0), flags.Select | flags.Rows)
    assert per_boom.boom_pick == {1, 3}
    assert {line["color"] for line in _curves(per_boom)} == {style.boom_color(b).name() for b in (1, 3)}
    per_boom.redraw()  # the table is refilled: the picks stay
    assert per_boom.boom_pick == {1, 3} and len(per_boom.boom_table.selectionModel().selectedRows()) == 2
    per_boom.fit_boom_curves.setChecked(True)
    assert len(_curves(per_boom)) == 4


def test_a_per_boom_fit_is_saved_and_needs_boom_height(per_boom):
    saved = per_boom.fits_state.get_state()
    assert saved["fits"][0]["per_boom"] is True and saved["fits"][0]["boom_curves"] is True
    per_boom.fits_state.put_state(saved)
    assert per_boom.fit_per_boom.isChecked() and per_boom.fit_result is None  # not fitted yet
    per_boom.source[2].setCurrentIndex(0)
    assert per_boom.fit_per_boom.isEnabled() and per_boom.fit_per_boom.isChecked()  # untickable while ticked
    per_boom.run_fit()
    assert per_boom.fit_result is None and "needs z = boom height" in per_boom.fit_status.text()
    assert per_boom.boom_table.isHidden()
    per_boom.fit_per_boom.setChecked(False)
    assert not per_boom.fit_per_boom.isEnabled()
    per_boom.run_fit()
    assert per_boom.fit_result is not None and not isinstance(per_boom.fit_result, PerBoomFit)


def test_scores_carry_nrmse_iqr_alongside_the_rmse_in_y_and_in_ln_y():
    y = np.arange(1.0, 11.0)
    at = y * 1.1
    bins = (np.arange(5.0), np.full(5, 3.0))  # constant y: IQR 0
    scores = ScatterView._scores(at, y, bins, bins[1] + 0.5)
    iqr = np.subtract(*np.percentile(y, [75, 25]))
    assert scores["nrmse points"] == pytest.approx(scores["points"][0] / iqr)
    ln_iqr = np.subtract(*np.percentile(np.log(y), [75, 25]))  # ln y: the ln RMSE over the IQR of ln y
    assert scores["nrmse ln points"] == pytest.approx(scores["ln points"][0] / ln_iqr)
    assert np.isnan(scores["nrmse bins"]) and np.isnan(scores["nrmse ln bins"])
    text = ScatterView._rmse_text(scores)
    assert f"NRMSE_IQR {scores['nrmse points']:.3g}, —" in text
    assert f"NRMSE_IQR {scores['nrmse ln points']:.3g}, —" in text
    assert "NRMSE_IQR" in ScatterView._rmse_text(scores, short=True)
    assert np.isnan(ScatterView._scores(at[:3], y[:3], None, None)["nrmse points"])  # too few points


def test_switching_per_boom_marks_a_fit_stale(per_boom):
    fitted = per_boom.current_entry.inputs
    per_boom.fit_per_boom.setChecked(False)
    assert per_boom._inputs() != fitted and "press Fit to refit" in per_boom.fit_status.text()


@pytest.mark.parametrize("axis", [0, 1])
def test_a_boom_with_no_values_at_all_is_left_out_of_per_boom_fits_and_bins(qtbot, axis):
    """As Ri_bs at boom 1: NaN in every slot, on x or on y."""
    data = _power_law_data()
    first = min(EXPONENTS)
    curve = data[axis].curves[first]
    data[axis].curves[first] = Curve(curve.slots, np.full(curve.slots.size, np.nan))
    view = ScatterView()
    qtbot.addWidget(view)
    view.set_sources(data, None)
    view.source[2].setCurrentIndex(view.source[2].findData(HEIGHT))
    view.mid.setChecked(True)
    view.mid_each.setChecked(True)
    view.fit_name.setCurrentIndex(view.fit_name.findData("power law"))
    view.fit_per_boom.setChecked(True)
    view.run_fit()
    rest = {b: k for b, k in EXPONENTS.items() if b != first}
    assert set(view.fit_result.fits) == set(rest)
    for b, k in rest.items():
        assert view.fit_result.fits[b].params["b"] == pytest.approx(k, rel=0.02)  # of the displayed bins
    assert style.boom_color(first).name() not in {line["color"] for line in _curves(view)}
    view.fit_per_boom.setChecked(False)
    view.run_fit()
    assert np.isfinite(view.fit_result.params["b"])


@pytest.mark.parametrize("log_x", [False, True])
@pytest.mark.parametrize("per_boom", [False, True])
@pytest.mark.parametrize("name, at", [("hockey-stick", "VT"), ("power-law hockey-stick", "x_b")])
def test_a_drawn_hockey_stick_turns_at_its_fitted_break_however_long_the_x_span(qtbot, name, at, per_boom, log_x):
    """x with a long tail: evenly spaced points over its span would straddle the break."""
    x = np.concatenate([np.linspace(1.0, 200.0, 900), np.linspace(300.0, 50_000.0, 100)])
    y = np.where(x <= 42.0, 3.0 - 0.05 * x if at == "VT" else 0.9 * (x / 42.0) ** -0.5, 0.9)
    slots = np.arange(x.size, dtype=np.int64)

    def data(key, v):
        quantity = SimpleNamespace(key=key, title=key, kind="boom", categorical=False, extra=None)
        return SimpleNamespace(quantity=quantity, variant="none", curves={2: Curve(slots, v), 3: Curve(slots, v)})
    view = ScatterView()
    qtbot.addWidget(view)
    view.set_sources([data("a", x), data("b", y)], None)
    view.source[2].setCurrentIndex(view.source[2].findData(HEIGHT))
    view.log_x.setChecked(log_x)
    view.fit_name.setCurrentIndex(view.fit_name.findData(name))
    view.fit_per_boom.setChecked(per_boom)
    view.run_fit()
    results = list(view.fit_result.fits.values()) if per_boom else [view.fit_result]
    curves = [line for line in view.drawn_lines if line["x"].size > 100]
    assert len(curves) == len(results) == (2 if per_boom else 1)
    for res, line in zip(results, curves):
        assert res.params[at] == pytest.approx(42.0, rel=1e-3)
        near = np.linspace(10.0, 100.0, 50)
        assert np.interp(near, line["x"], line["y"]) == pytest.approx(res.func(near), abs=0.02)


@pytest.fixture
def binned(qtbot):
    """x = 0..100 at one boom, y = x, with a binned line."""
    x = np.linspace(0.0, 100.0, 1001)
    slots = np.arange(x.size, dtype=np.int64)
    view = ScatterView()
    qtbot.addWidget(view)

    def data(key, v):
        quantity = SimpleNamespace(key=key, title=key, kind="boom", categorical=False, extra=None)
        return SimpleNamespace(quantity=quantity, variant="none", curves={2: Curve(slots, v)})
    view.set_sources([data("a", x), data("b", x + 1.0)], None)
    view.mid.setChecked(True)
    return view


def _over(view, by, lo, hi):
    view.mid_over.setCurrentIndex(view.mid_over.findData(by))
    for w, v in zip(view.mid_lim if by == "values" else view.mid_pct, (lo, hi)):
        w.setText(v) if by == "values" else w.setValue(v)


def test_the_bins_are_split_over_the_limits_only(binned):
    binned.mid_bins.setValue(4)
    for by, lo, hi in (("values", "20", "60"), ("percentiles", 20.0, 60.0)):
        _over(binned, by, lo, hi)
        line, = binned.drawn_lines
        assert line["x"] == pytest.approx([25.0, 35.0, 45.0, 55.0]) and line["y"] == pytest.approx(line["x"] + 1, abs=0.11)
    _over(binned, "values", "20", "")  # open above: where all x ends
    assert binned._binning[3] == pytest.approx((20.0, 99.5))
    binned.log_x.setChecked(True)
    _over(binned, "values", "1", "100")
    line, = binned.drawn_lines
    assert line["x"] == pytest.approx(10 ** np.array([0.25, 0.75, 1.25, 1.75]))


def test_bins_of_a_width_lie_whole_within_the_limits_and_fits_follow(binned):
    binned.mid_by.setCurrentIndex(binned.mid_by.findData("width"))
    binned.mid_width.setText("10")
    _over(binned, "values", "20", "60")
    line, = binned.drawn_lines
    assert line["x"] == pytest.approx([25.0, 35.0, 45.0, 55.0])
    _over(binned, "values", "12", "58")
    assert binned.drawn_lines[0]["x"] == pytest.approx([25.0, 35.0, 45.0])
    binned.fit_name.setCurrentIndex(binned.fit_name.findData("linear"))
    binned.run_fit()
    assert binned.fit_result.n == 3
    state = view_state.save(binned, binned.STATE_FIELDS)
    binned.mid_over.setCurrentIndex(0)
    assert binned.drawn_lines[0]["x"].size > 4
    view_state.restore(binned, state, binned.STATE_FIELDS)
    assert binned._binning[3] == (12.0, 58.0)


@pytest.mark.parametrize("lo, hi, why", [("60", "20", "limits"), ("x", "20", "limits"), ("21", "29", "no whole bin")])
def test_limits_that_leave_no_bins_say_so_and_are_not_ignored_by_a_fit(binned, lo, hi, why):
    binned.mid_by.setCurrentIndex(binned.mid_by.findData("width"))
    binned.mid_width.setText("10")
    _over(binned, "values", lo, hi)
    assert not binned.drawn_lines and why in binned.stats.text()
    binned.fit_name.setCurrentIndex(binned.fit_name.findData("linear"))
    binned.run_fit()
    assert binned.fit_result is None and why in binned.fit_status.text()


def _view(view):
    return np.array(view.plot.getPlotItem().getViewBox().viewRange())


def test_without_auto_resize_the_zoom_stays_until_an_axis_shows_something_else(binned):
    framed = _view(binned)
    binned.auto_axes.setChecked(False)
    binned.plot.setRange(xRange=(10.0, 20.0), yRange=(11.0, 30.0), padding=0)
    zoomed = _view(binned)
    binned.mid_bins.setValue(7)
    binned.fit_name.setCurrentIndex(binned.fit_name.findData("linear"))
    binned.run_fit()
    _over(binned, "values", "20", "60")
    assert binned.fit_result is not None and _view(binned) == pytest.approx(zoomed)
    binned.plot.getPlotItem().getViewBox().enableAutoRange()  # pyqtgraph's own "A" button
    binned.plot.setRange(xRange=(10.0, 20.0), yRange=(11.0, 30.0), padding=0)
    binned.trend.setChecked(True)
    assert _view(binned) == pytest.approx(zoomed)

    binned.log_x.setChecked(True)  # x alone is framed anew
    after = _view(binned)
    assert after[0][1] < 2.5 and after[1] == pytest.approx(zoomed[1])
    binned.log_x.setChecked(False)
    binned.auto_axes.setChecked(True)
    assert _view(binned) == pytest.approx(framed, rel=0.05, abs=0.5)


def test_lines_only_hides_the_data_but_not_what_is_computed_from_it(binned, tmp_path):
    def scatters():
        return [i for i in binned.plot.getPlotItem().items if isinstance(i, pg.ScatterPlotItem)]
    binned.set_selection(np.arange(5))
    before, stats = binned.drawn_lines[0], binned.stats.text()
    assert len(scatters()) == 2 and binned.figure_spec()[1]["groups"]  # the points and the rings
    binned.display.setCurrentIndex(binned.display.findData("lines only"))
    assert not scatters() and binned.stats.text() == stats and not binned.ring.isEnabled()
    assert np.array_equal(binned.drawn_lines[0]["y"], before["y"])
    picked = []
    binned.brushed.connect(lambda *a: picked.append(a))
    binned._on_lasso(np.array([0, 100, 100, 0.0]), np.array([0, 0, 200, 200.0]), "replace")
    assert not picked
    kind, spec = binned.figure_spec()
    assert spec["groups"] == [] and spec["selected"] is None and len(spec["lines"]) == 1
    figures.save(figures.render(kind, spec, (6, 4)), tmp_path / "scatter.png", dpi=60)
    binned.display.setCurrentIndex(0)
    assert len(scatters()) == 2


def test_a_fit_takes_x_limits_beside_its_percentiles(binned):
    binned.mid.setChecked(False)
    binned.fit_name.setCurrentIndex(binned.fit_name.findData("linear"))

    def fitted(lo, hi):
        for edit, text in zip(binned.fit_lim, (lo, hi)):
            edit.setText(text)
        binned.run_fit()
        return binned.fit_result.n
    assert fitted("", "") == 1001 and fitted("20", "60") == 401 and fitted("90", "") == 101
    assert "x ≥ 90" in binned.fit_list.item(0).text()
    fitted("20", "60")
    binned.pct[1].setValue(50.0)  # of all the points shown: up to 50
    binned.run_fit()
    assert binned.fit_result.n == 301
    binned.lim_show.setChecked(True)
    assert [v["x"] for v in binned.drawn_vlines] == [20.0, 60.0]
    binned.fit_lim[0].setText("30")
    assert [v["x"] for v in binned.drawn_vlines] == [30.0, 60.0] and "earlier" in binned.fit_status.text()

    binned.add_fit()  # each fit has its own
    binned.fit_lim[1].setText("40")
    binned.fit_list.setCurrentRow(0)
    assert [edit.text() for edit in binned.fit_lim] == ["30", "60"]
    state = view_state.save(binned, binned.STATE_FIELDS)
    binned.set_fits([])
    assert [edit.text() for edit in binned.fit_lim] == ["", ""]
    view_state.restore(binned, state, binned.STATE_FIELDS)
    assert [e.spec.lim for e in binned.fits] == [("30", "60"), ("30", "40")]


@pytest.mark.parametrize("lo, hi", [("60", "20"), ("x", "")])
def test_unusable_x_limits_fail_the_fit_and_say_why(binned, lo, hi):
    binned.fit_name.setCurrentIndex(binned.fit_name.findData("linear"))
    binned.fit_lim[0].setText(lo)
    binned.fit_lim[1].setText(hi)
    binned.run_fit()
    assert binned.fit_result is None and "x limits must be numbers" in binned.fit_status.text()


def test_the_bins_can_be_drawn_as_points(binned, tmp_path):
    def bins():
        item, = [i for i in binned.plot.getPlotItem().items if isinstance(i, pg.PlotDataItem)]
        return item.opts["pen"] is not None, item.opts["symbol"] is not None, item.getData()[0]
    line = bins()
    assert line[:2] == (True, False)
    for style_name, want in (("points", (False, True)), ("line + points", (True, True))):
        binned.mid_style.setCurrentIndex(binned.mid_style.findData(style_name))
        got = bins()
        assert got[:2] == want and np.array_equal(got[2], line[2])
        kind, spec = binned.figure_spec()
        ax = figures.render(kind, spec, (6, 4)).axes[0]
        assert (ax.lines[0].get_linestyle() != "None", ax.lines[0].get_marker() == "o") == want
    state = view_state.save(binned, binned.STATE_FIELDS)
    binned.mid_style.setCurrentIndex(0)
    view_state.restore(binned, state, binned.STATE_FIELDS)
    assert binned.mid_style.currentData() == "line + points"


def test_all_but_the_selection_leaves_it_out_of_the_bins_and_fits(binned):
    def show(what):
        binned.points_shown.setCurrentIndex(binned.points_shown.findData(what))
    show("unselected")
    assert binned._shown()[0].size == 1001  # nothing brushed: every slot
    binned.mid_bins.setValue(4)
    binned.y[:400] += 500.0  # outliers below x = 40, then brushed away
    binned.set_selection(np.arange(400))
    slots, x, y = binned._shown()
    assert slots.min() == 400 and slots.size == 601
    line, = binned.drawn_lines
    assert line["x"].min() > 40.0 and line["y"] == pytest.approx(line["x"] + 1, abs=0.11)
    assert binned.stats.text().startswith("N 601")

    binned.fit_name.setCurrentIndex(binned.fit_name.findData("linear"))
    binned.fit_shown_bins.setChecked(False)
    binned.run_fit()
    assert binned.fit_result.n == 601 and "earlier" not in binned.fit_status.text()
    binned.set_selection(np.arange(1, 401))  # as many slots, but others
    assert "earlier" in binned.fit_status.text()
    show("selected")
    assert np.array_equal(binned._shown()[0], np.arange(1, 401))
    show("unselected")
    binned.set_selection(np.arange(1001))
    assert "outside the selection" in binned.stats.text()
