import numpy as np
import pandas as pd
import pytest

from ttu_tower.io.store import read_table
from ttu_tower.physics.turbulence import _classify_anisotropy_state
from ttu_tower.viewer import anisotropy, curvefits, distfits, slotdata, windrose
from ttu_tower.viewer.fragments import FragmentIndex
from ttu_tower.viewer.run import RunHandle
from ttu_tower.viewer.timeline import Curve, joined

from viewer_fixtures import FULL_BOOMS


def test_map_classes_match_the_pipelines_classifier():
    rng = np.random.default_rng(3)
    for _ in range(400):
        l3 = rng.uniform(-1 / 3, 0)
        l2 = rng.uniform(l3, (1 - 3 * l3) / 2 - 1e-9) if rng.random() < 0.9 else l3
        l1 = -l2 - l3
        evals = np.array(sorted([l1, l2, l3], reverse=True))
        x, y = anisotropy.barycentric_xy(evals[1], evals[2])
        assert anisotropy.classify(x, y)[0] == _classify_anisotropy_state(evals, anisotropy.EDGE_K)


def test_map_corners():
    assert anisotropy.barycentric_xy(-1 / 3, -1 / 3) == pytest.approx((0.0, 0.0))  # one component
    assert anisotropy.barycentric_xy(1 / 6, -1 / 3) == pytest.approx((1.0, 0.0))  # two
    assert anisotropy.barycentric_xy(0.0, 0.0) == pytest.approx((0.5, np.sqrt(3) / 2))  # isotropic


@pytest.mark.parametrize("name, truth, make", [
    ("linear", {"a": 1.5, "b": -0.7}, lambda x, p: p["a"] + p["b"] * x),
    ("constrained linear", {"a": 0.0, "b": 2.0}, lambda x, p: p["b"] * x),
    ("power law", {"a": 3.0, "b": 0.25}, lambda x, p: p["a"] * x ** p["b"]),
    ("logarithmic", {"a": 2.0, "b": 0.5}, lambda x, p: p["a"] + p["b"] * np.log(x)),
    ("exponential", {"A": 2.0, "B": 1.3}, lambda x, p: p["A"] * p["B"] ** x),
    ("double linear", {"A": 2.0, "B": 0.5, "C": 1.0, "D": 0.3},
     lambda x, p: curvefits._double_linear_model(x, p["A"], p["B"], p["C"], p["D"])),
])
def test_curve_fits_recover_exact_parameters(name, truth, make):
    x = np.linspace(0.5, 6.0, 80)
    result = curvefits.fit(name, x, make(x, truth))
    for key, value in truth.items():
        assert result.params[key] == pytest.approx(value, rel=1e-4), key
    assert result.rmse < 1e-6 and result.n == x.size


def test_fit_options_limit_and_bin_before_fitting():
    x = np.linspace(0, 10, 1001)
    y = 2 * x + np.where(x > 9, 100.0, 0.0)  # outliers above the 90th percentile of x
    clean = curvefits.fit("linear", x, y, curvefits.FitOptions(pct_x=(0, 89)))
    assert clean.params["b"] == pytest.approx(2.0)
    binned = curvefits.fit("linear", x, y, curvefits.FitOptions(lim_x=(0, 8), bin_count=10, bin_method="median"))
    assert binned.n == 10 and binned.params["b"] == pytest.approx(2.0, rel=1e-3)


def test_bins_take_quartiles_and_a_fixed_width():
    x = np.repeat([0.1, 0.3, 0.6, 1.0], 101)
    y = np.tile(np.arange(101.0), 4)
    for method, value in (("25th percentile", 25.0), ("median", 50.0), ("75th percentile", 75.0)):
        bx, by = curvefits.bin_average(x, y, None, method, width=0.25)
        assert bx == pytest.approx([0.125, 0.375, 0.625, 1.125])  # edges at multiples of 0.25, the empty bin dropped
        assert by == pytest.approx([value] * 4)
        assert curvefits.bin_average(x, y, 4, method)[1] == pytest.approx([value] * curvefits.bin_average(x, y, 4)[0].size)
    assert curvefits.bin_average([-0.3, -0.1, 0.1], [1.0, 2.0, 3.0], None, width=0.25)[0] == pytest.approx(
        [-0.375, -0.125, 0.125])
    res = curvefits.fit("linear", x, 2 * x, curvefits.FitOptions(bin_width=0.25, bin_method="75th percentile"))
    assert res.n == 4
    for width in (0.0, -1.0, 1e-9):
        with pytest.raises(ValueError, match="bin"):
            curvefits.fit("linear", x, y, curvefits.FitOptions(bin_width=width))


@pytest.mark.parametrize("truth", [(0.2, 0.05, 0.4, 5.3), (3.0, -0.5, 0.1, 2.1), (-1.0, 0.3, 0.3001, 9.0)])
def test_the_hockey_stick_finds_its_break(truth):
    x = np.random.default_rng(5).permutation(np.linspace(0.5, 12.0, 60))
    res = curvefits.fit("hockey-stick", x, curvefits._hockey_stick_model(x, *truth))
    assert [res.params[k] for k in ("a1", "b1", "b2", "VT")] == pytest.approx(truth, rel=1e-3)


def test_the_hockey_stick_fits_as_well_as_the_best_of_many_starts():
    from scipy.optimize import curve_fit
    rng = np.random.default_rng(6)
    x = rng.weibull(2.0, 400) * 6
    y = curvefits._hockey_stick_model(x, 0.1, 0.03, 0.12, 5.0) + rng.normal(0.0, 0.1, x.size)
    res = curvefits.fit("hockey-stick", x, y)
    best = np.inf
    for vt in np.percentile(x, np.arange(5, 100, 5)):
        p, *_ = curve_fit(curvefits._hockey_stick_model, x, y, p0=[0.0, 0.1, 0.1, vt], maxfev=5000)
        best = min(best, np.sqrt(np.mean((y - curvefits._hockey_stick_model(x, *p)) ** 2)))
    assert res.rmse <= best * (1 + 1e-6) and res.params["VT"] == pytest.approx(5.0, abs=1.0)
    with pytest.raises(ValueError, match="four"):
        curvefits.fit("hockey-stick", [1.0, 2.0, 3.0], [1.0, 2.0, 5.0])


@pytest.mark.parametrize("truth", [(2.0, -0.6, 0.1, 42.0), (1e-3, 0.0, 1.5, 0.3)])
def test_the_power_law_hockey_stick_is_a_hockey_stick_in_log_log_space(truth):
    a, b1, b2, xb = truth
    x = np.random.default_rng(5).permutation(np.geomspace(xb / 100, xb * 1000, 80))
    y = a * np.where(x <= xb, (x / xb) ** b1, (x / xb) ** b2)
    res = curvefits.fit("power-law hockey-stick", np.r_[x, -1.0, 5.0], np.r_[y, 1.0, -1.0])  # x or y below 0: left out
    assert [res.params[k] for k in ("a", "b1", "b2", "x_b")] == pytest.approx(truth, rel=1e-3, abs=1e-4)
    assert res.func(x) == pytest.approx(y, rel=1e-3) and np.isnan(res.func(np.array([-1.0, 0.0]))).all()
    noisy = y * np.exp(np.random.default_rng(6).normal(0.0, 0.1, x.size))
    logs = curvefits.fit("hockey-stick", np.log(x), np.log(noisy)).params
    res = curvefits.fit("power-law hockey-stick", x, noisy)
    assert (res.params["b1"], res.params["b2"]) == pytest.approx((logs["b1"], logs["b2"]))
    assert np.log(res.params["x_b"]) == pytest.approx(logs["VT"])
    with pytest.raises(ValueError, match="four"):
        curvefits.fit("power-law hockey-stick", [-1.0, 1.0, 2.0, 3.0], [1.0, 1.0, 2.0, 5.0])


@pytest.mark.parametrize("errors", ["y", "ln y"])
def test_the_smooth_hockey_stick_recovers_its_bend(errors):
    x = np.linspace(0.5, 12.0, 200)
    opts, keys = curvefits.FitOptions(errors=errors), ("a1", "b1", "b2", "VT", "delta")
    truth = (0.2, 0.05, 0.4, 5.3, 0.8)
    z = (x - 5.3) / 0.8
    y = 0.2 + 0.05 * x + 0.35 * 0.8 * np.log(1 + np.exp(z))
    soft = curvefits.fit("smooth hockey-stick", x, y, opts)
    assert [soft.params[k] for k in keys] == pytest.approx(truth, rel=1e-3) and soft.rmse < 1e-5


def test_a_smooth_hockey_stick_does_no_worse_than_the_sharp_one_on_noisy_points():
    rng = np.random.default_rng(6)
    x = rng.weibull(2.0, 2000) * 6
    y = curvefits._softplus_model(x, 0.1, 0.03, 0.12, 5.0, 0.7) + rng.normal(0.0, 0.05, x.size)
    sharp, smooth = (curvefits.fit(n, x, y) for n in ("hockey-stick", "smooth hockey-stick"))
    assert smooth.rmse <= sharp.rmse and smooth.params["VT"] == pytest.approx(5.0, abs=0.7)


def test_correlation_and_sign_agreement():
    rng = np.random.default_rng(1)
    x = rng.normal(size=500)
    stats = curvefits.correlation(x, 3 * x + 1e-3 * rng.normal(size=500))
    assert stats["N"] == 500 and stats["r"] > 0.999 and stats["ρ"] > 0.999 and stats["κ"] > 0.99
    assert curvefits.cohens_kappa(x, 3 * x) == pytest.approx(1.0) and curvefits.cohens_kappa(x, -x) == pytest.approx(-1.0, abs=1e-3)


def test_distribution_fits_recover_their_parameters():
    rng = np.random.default_rng(2)
    normal = distfits.fit("normal", rng.normal(5.0, 2.0, 20_000))
    assert normal.params["μ"] == pytest.approx(5.0, abs=0.05) and normal.params["σ"] == pytest.approx(2.0, abs=0.05)
    weibull = distfits.fit("Weibull", 8.0 * rng.weibull(2.2, 20_000))
    assert weibull.params["k"] == pytest.approx(2.2, rel=0.03) and weibull.params["λ"] == pytest.approx(8.0, rel=0.02)
    assert weibull.ks < 0.02
    wd = np.degrees(rng.vonmises(np.radians(250.0), 4.0, 20_000)) % 360
    vm = distfits.fit(distfits.CIRCULAR, wd)
    assert vm.params["μ"] == pytest.approx(250.0, abs=1.0) and vm.params["κ"] == pytest.approx(4.0, rel=0.05)
    grid = np.linspace(0, 360, 3601)
    assert np.trapezoid(vm.pdf(grid), grid) == pytest.approx(1.0, abs=1e-3)
    assert distfits.available(np.array([-1.0, 2.0]), False) == [
        "normal", "skew-normal", "Gumbel (GEV I)", "Fréchet (GEV II)", "reversed Weibull (GEV III)", "uniform"]
    assert distfits.fit("gamma", np.array([1.0, 2.0])) is None


def test_rayleigh_exponential_and_beta_fits_recover_their_parameters():
    rng = np.random.default_rng(3)
    samples = {"Rayleigh": rng.rayleigh(3.0, 20_000), "exponential": rng.exponential(1.5, 20_000),
               "beta": rng.beta(2.0, 5.0, 20_000)}
    fits = {name: distfits.fit(name, v) for name, v in samples.items()}
    assert set(fits["Rayleigh"].params) == {"σ"} and fits["Rayleigh"].params["σ"] == pytest.approx(3.0, rel=0.02)
    assert set(fits["exponential"].params) == {"β"}
    assert fits["exponential"].params["β"] == pytest.approx(1.5, rel=0.03)
    beta = fits["beta"]
    assert set(beta.params) == {"α", "β"}
    assert beta.params["α"] == pytest.approx(2.0, rel=0.05) and beta.params["β"] == pytest.approx(5.0, rel=0.05)
    assert all(f.ks < 0.02 for f in fits.values())
    grid = np.linspace(1e-6, 1 - 1e-6, 10_001)
    assert np.trapezoid(beta.pdf(grid), grid) == pytest.approx(1.0, abs=1e-3)
    for (name, f), k in zip(fits.items(), (1, 1, 2)):  # free parameters
        assert f.aic == pytest.approx(2 * k - 2 * np.sum(np.log(f.pdf(samples[name]))), rel=1e-9)
    assert "beta" in distfits.available(np.array([0.2, 0.7]), False)
    assert "beta" not in distfits.available(np.array([0.2, 1.0]), False)
    assert distfits.fit("beta", np.array([0.1, 0.2, 0.3, 0.4, 1.5])) is None
    assert {"Rayleigh", "exponential", "beta"} <= set(distfits.names(False))
    assert distfits.needs("beta") == "every value between 0 and 1" and distfits.needs("normal") == ""


def test_chi_family_and_uniform_fits_recover_their_parameters():
    rng = np.random.default_rng(4)
    chi = distfits.fit("chi", 2.0 * np.sqrt(rng.chisquare(3, 20_000)))
    assert chi.params["k"] == pytest.approx(3.0, rel=0.05) and chi.params["σ"] == pytest.approx(2.0, rel=0.03)
    chi2 = distfits.fit("chi-squared", 0.5 * rng.chisquare(4, 20_000))
    assert chi2.params["k"] == pytest.approx(4.0, rel=0.05) and chi2.params["σ²"] == pytest.approx(0.5, rel=0.05)
    v = 0.5 * rng.noncentral_chisquare(3, 6.0, 60_000)
    ncx2 = distfits.fit("noncentral chi-squared", v)
    assert set(ncx2.params) == {"k", "λ", "σ²"} and ncx2.params["λ"] == pytest.approx(6.0, rel=0.25)
    # estimated from 10k values, but scored on the same 50k as any other fit, so the AICs compare
    gamma = distfits.fit("gamma", v)
    assert ncx2.n == gamma.n == 50_000 and ncx2.aic < gamma.aic and ncx2.ks < 0.02
    uniform = distfits.fit("uniform", rng.uniform(-2.0, 3.0, 20_000))
    assert uniform.params["a"] == pytest.approx(-2.0, abs=0.01) and uniform.params["b"] == pytest.approx(3.0, abs=0.01)
    assert distfits.about("noncentral chi-squared", "λ") == "noncentrality" and distfits.about("uniform", "a")


@pytest.mark.parametrize("alpha, xi, omega", [(4.0, -1.0, 2.0), (-3.0, 300.0, 5.0), (5.0, 0.0, 1e-5)])
def test_the_skew_normal_fit_recovers_its_parameters(alpha, xi, omega):
    from math import erf
    from scipy import stats
    v = stats.skewnorm(alpha, xi, omega).rvs(20_000, random_state=8)
    f = distfits.fit("skew-normal", v)
    p = f.params
    assert list(p) == ["ξ", "ω", "α"] and p["α"] == pytest.approx(alpha, rel=0.1) and f.ks < 0.02
    assert p["ξ"] == pytest.approx(xi, abs=0.05 * omega) and p["ω"] == pytest.approx(omega, rel=0.03)
    assert f.aic < distfits.fit("normal", v).aic
    z = 0.7  # the formula is the fitted PDF
    assert np.exp(-z ** 2 / 2) * (1 + erf(p["α"] * z / 2 ** 0.5)) / (p["ω"] * np.sqrt(2 * np.pi)) == pytest.approx(
        f.pdf(p["ξ"] + z * p["ω"]), rel=1e-9)
    assert distfits.filled(f).startswith("f(x) = ")


def test_extreme_value_fits_recover_their_parameters():
    rng = np.random.default_rng(7)
    one, two, three = "Gumbel (GEV I)", "Fréchet (GEV II)", "reversed Weibull (GEV III)"
    samples = {one: rng.gumbel(-3.0, 2.0, 20_000), two: 1.0 + 6.0 * rng.weibull(4.0, 20_000) ** -1.0,
               three: 12.0 - 8.0 * rng.weibull(3.0, 20_000)}
    truth = {one: {"μ": -3.0, "β": 2.0}, two: {"α": 4.0, "m": 1.0, "s": 6.0}, three: {"α": 3.0, "m": 12.0, "s": 8.0}}
    for name, v in samples.items():
        f = distfits.fit(name, v)
        assert f.params == pytest.approx(truth[name], rel=0.1, abs=0.3) and f.ks < 0.02
        assert f.aic == pytest.approx(2 * len(f.params) - 2 * np.sum(np.log(f.pdf(v))), rel=1e-9)
        assert all(distfits.about(name, p) for p in f.params)
    # the formulas are the fitted PDFs
    p = distfits.fit(two, samples[two]).params
    z = (9.0 - p["m"]) / p["s"]
    assert p["α"] / p["s"] * z ** (-p["α"] - 1) * np.exp(-z ** -p["α"]) == pytest.approx(
        distfits.fit(two, samples[two]).pdf(9.0), rel=1e-9)
    p = distfits.fit(three, samples[three]).params
    z = (p["m"] - 5.0) / p["s"]
    assert p["α"] / p["s"] * z ** (p["α"] - 1) * np.exp(-z ** p["α"]) == pytest.approx(
        distfits.fit(three, samples[three]).pdf(5.0), rel=1e-9)
    # each of II and III has no fit to the other's values
    assert distfits.fit(two, samples[three]) is None and distfits.fit(three, samples[two]) is None
    assert distfits.unfitted(two) and distfits.unfitted(three) and distfits.unfitted(one) == ""


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e5])
def test_extreme_value_fits_hold_at_any_scale_and_for_very_heavy_tails(scale):
    from scipy import stats
    v = stats.genextreme(-1.5, 2.0 * scale, scale).rvs(5_000, random_state=1)
    f = distfits.fit("Fréchet (GEV II)", v)
    assert f.params["α"] == pytest.approx(1 / 1.5, rel=0.06) and f.params["s"] == pytest.approx(scale / 1.5, rel=0.08)
    assert distfits.fit("Fréchet (GEV II)", np.full(50, scale)) is None


def test_fit_cdfs_run_from_zero_to_one():
    rng = np.random.default_rng(5)
    weibull = distfits.fit("Weibull", 8.0 * rng.weibull(2.2, 5_000))
    assert weibull.cdf(np.array([0.0, 1e3])) == pytest.approx([0.0, 1.0])
    wd = np.degrees(rng.vonmises(np.radians(250.0), 4.0, 5_000)) % 360
    vm = distfits.fit(distfits.CIRCULAR, wd)
    assert vm.cdf(np.array([0.0, 360.0])) == pytest.approx([0.0, 1.0], abs=1e-9)
    assert vm.cdf(np.array([250.0]))[0] == pytest.approx(np.mean(wd <= 250.0), abs=0.02)
    assert np.all(np.diff(vm.cdf(np.linspace(0, 360, 721))) >= 0)


def test_formulas_name_the_tables_parameters_and_fill_in_their_values():
    rng = np.random.default_rng(6)
    for name in distfits.names(False) + distfits.names(True):
        assert distfits.formula(name).startswith("f(")
    assert "B(α, β)" in distfits.formula("beta") and "α: shape" in distfits.formula("beta")
    expon = distfits.fit("exponential", rng.exponential(1.5, 5_000))
    b = expon.params["β"]
    assert distfits.filled(expon) == f"f(x) = {1 / b:.4g} e<sup>−x/{b:.4g}</sup>"
    normal = distfits.fit("normal", rng.normal(-3.0, 2.0, 5_000))
    assert f"(x + {-normal.params['μ']:.4g})²" in distfits.filled(normal)  # x − μ for a negative μ
    lognormal = distfits.fit("log-normal", rng.lognormal(0.5, 0.4, 20_000))
    assert lognormal.params["μ"] == pytest.approx(0.5, abs=0.02) and lognormal.params["σ"] == pytest.approx(0.4, rel=0.03)
    gamma = distfits.fit("gamma", rng.gamma(2.5, 1.5, 5_000))
    k, theta = gamma.params["k"], gamma.params["θ"]
    c = float(distfits.filled(gamma).split(" = ")[1].split(" ")[0])
    assert c * 3.0 ** (k - 1) * np.exp(-3.0 / theta) == pytest.approx(gamma.pdf(3.0), rel=2e-3)
    wd = np.degrees(rng.vonmises(np.radians(250.0), 40.0, 5_000)) % 360
    vm = distfits.fit(distfits.CIRCULAR, wd)
    c = float(distfits.filled(vm).split(" = ")[1].split(" ")[0].replace("−", "-"))  # tiny, for a large κ
    assert c * np.exp(vm.params["κ"] * np.cos(np.radians(250.0 - vm.params["μ"]))) == pytest.approx(
        vm.pdf(250.0), rel=2e-3)


def test_joined_keeps_the_common_slots():
    a = Curve(slots=np.array([1, 2, 3, 5]), y=np.array([10.0, 20.0, 30.0, 50.0]))
    b = Curve(slots=np.array([2, 3, 4, 5]), y=np.array([0.2, 0.3, 0.4, 0.5]))
    slots, ya, yb = joined(a, b)
    assert list(slots) == [2, 3, 5] and list(ya) == [20.0, 30.0, 50.0] and list(yb) == [0.2, 0.3, 0.5]


@pytest.mark.slow
def test_slot_states_and_the_band_agree_with_the_stored_classes(full_run):
    run = RunHandle.from_dir(full_run.run_dir)
    index = FragmentIndex(run.run_dir)
    labels = read_table(run.run_dir / "secondary" / "data" / "boom_labels")
    labels = labels[(labels["variant"].astype(str) == "mrd") & (labels["label"].astype(str) == "aniso_class")]
    checked = 0
    for k in sorted(set(labels["slot"]))[::4]:
        states = anisotropy.slot_states(slotdata.load_across(index, k, FULL_BOOMS), "mrd").set_index("boom")
        for r in labels[labels["slot"] == k].itertuples(index=False):
            if pd.isna(r.value):
                continue
            assert states.loc[r.boom, "state"] == r.value, (k, r.boom)
            checked += 1
    assert checked > 5
    slots, image = anisotropy.class_image(run, index, "mrd", FULL_BOOMS)
    final = read_table(run.run_dir / "tertiary" / "data" / "boom_labels_final")
    final = final[(final["variant"].astype(str) == "mrd") & final["value"].notna()]
    for r in final.itertuples(index=False):
        assert anisotropy.CASES[image[FULL_BOOMS.index(r.boom), r.slot - slots[0]]] == r.value
    assert (image >= 0).sum() == len(final)


def test_rose_bins_by_where_the_wind_comes_from_and_its_speed():
    ws = np.array([1.0, 3.0, 5.0, 20.0, 1.0])
    wd = np.array([350.0, 10.0, 90.0, 180.0, 359.9])
    table = windrose.rose(ws, wd, sectors=4)
    assert table.shape == (4, len(windrose.SPEED_EDGES) - 1)
    assert table.sum() == pytest.approx(100.0)
    assert table[0, 0] == pytest.approx(40.0) and table[0, 1] == pytest.approx(20.0)  # north, both sides of 0
    assert table[1, 2] == pytest.approx(20.0) and table[2, -1] == pytest.approx(20.0)  # east; the open top bin


@pytest.mark.slow
def test_unfiltered_tower_wind_is_the_first_layer_means(full_run):
    from viewer_fixtures import SPIKY_BOOM, SPIKY_SLOT
    run = RunHandle.from_dir(full_run.run_dir)
    index = FragmentIndex(run.run_dir)
    final = windrose.tower_wind(run, index, SPIKY_BOOM, filtered=True)
    every = windrose.tower_wind(run, index, SPIKY_BOOM, filtered=False)
    assert SPIKY_SLOT not in final.slots and SPIKY_SLOT in every.slots
    assert set(final.slots) < set(every.slots)
    l1 = read_table(run.run_dir / "primary" / "data" / "slot_qc")
    l1 = l1[(l1["boom"] == SPIKY_BOOM) & (l1["stat"].astype(str) == "mean_l1")]
    for var, got in (("ws", every.ws), ("wd", every.wd)):
        rows = l1[l1["variable"].astype(str) == var].set_index("slot")["value"]
        np.testing.assert_array_equal(got, rows.reindex(every.slots).to_numpy())
    assert windrose.mesonet_wind(run, index) is None
    assert windrose.parse_bearings("105, 170; 400") == [105.0, 170.0, 40.0]
    with pytest.raises(ValueError):
        windrose.parse_bearings("north")


def test_alpha_ri_fit_recovers_its_branches_and_honours_its_settings():
    alpha0, (a_s, b_s), (a_u, b_u), ri_c = 0.15, (5.0, 0.6), (-2.0, -0.3), 0.25
    x = np.concatenate([np.zeros(5), np.linspace(0.06, 0.24, 60), np.linspace(-2.0, -0.06, 60), np.linspace(0.3, 1, 10)])
    crit = alpha0 * (1 + a_s * ri_c) ** b_s
    y = np.where(x >= ri_c, crit, np.where(x > 0, alpha0 * (1 + a_s * x) ** b_s, alpha0 * (1 + a_u * x) ** b_u))
    y[x == 0] = alpha0
    result = curvefits.fit(curvefits.ALPHA_RI, x, y)
    for key, value in (("alpha0", alpha0), ("a_stable", a_s), ("b_stable", b_s), ("a_unstable", a_u),
                       ("b_unstable", b_u), ("alpha_critical", crit)):
        assert result.params[key] == pytest.approx(value, rel=1e-4), key
    assert result.params["mean_high_ri"] == pytest.approx(crit)
    shifted = curvefits.fit(curvefits.ALPHA_RI, x, y, ri_critical=0.2)
    assert shifted.func(np.array([0.22]))[0] == pytest.approx(shifted.params["alpha_critical"])  # held above Ri_c
    with pytest.raises(ValueError, match="stable"):
        curvefits.fit(curvefits.ALPHA_RI, x[x <= 0], y[x <= 0])


def test_a_power_law_of_fixed_exponent_fits_only_its_constant():
    rng = np.random.default_rng(1)
    x = np.r_[rng.uniform(0.5, 20.0, 400), -1.0, 0.0]  # x <= 0 is left out
    y = np.r_[3.0 * np.sqrt(x[:400]) + rng.normal(0.0, 0.05, 400), 99.0, 99.0]
    res = curvefits.fit("power law, fixed exponent", x, y, b=0.5)
    assert res.params["b"] == 0.5 and res.params["a"] == pytest.approx(3.0, rel=1e-2)
    assert res.func(np.array([4.0]))[0] == pytest.approx(2 * res.params["a"])
    line = curvefits.fit("power law, fixed exponent", x[:400], y[:400], b=1.0)
    origin = curvefits.fit("constrained linear", x[:400], y[:400])
    assert line.params["a"] == pytest.approx(origin.params["b"])  # exponent 1: the fit through the origin


def test_a_double_power_law_finds_both_exponents_and_the_break():
    rng = np.random.default_rng(2)
    x = np.geomspace(0.05, 200.0, 600)
    y = 2.0 * x ** 0.5 * (1 + (x / 4.0) ** (1 / 0.2)) ** ((1.5 - 0.5) * 0.2) * np.exp(rng.normal(0.0, 0.05, x.size))
    x, y = np.r_[x, -1.0, 2.0], np.r_[y, 5.0, -3.0]  # non-positive x or y is left out
    res = curvefits.fit("double power law", x, y)
    assert res.params["b1"] == pytest.approx(0.5, abs=0.05) and res.params["b2"] == pytest.approx(1.5, abs=0.05)
    assert res.params["x_b"] == pytest.approx(4.0, rel=0.25) and res.n == 602
    assert np.isnan(res.func(np.array([-1.0]))[0])
    far = np.array([0.1, 100.0])  # the asymptotes' slopes
    assert np.log(res.func(far * 2) / res.func(far)) / np.log(2) == pytest.approx([0.5, 1.5], abs=0.08)


def test_a_constrained_linear_fit_keeps_the_intercept_given():
    x = np.linspace(-3.0, 6.0, 90)
    y = 1.0 + 2.0 * x
    res = curvefits.fit("constrained linear", x, y, a=1.0)
    assert res.params["a"] == 1.0 and res.params["b"] == pytest.approx(2.0) and res.rmse < 1e-9
    off = curvefits.fit("constrained linear", x, y, a=4.0)
    assert off.params["a"] == 4.0 and off.func(np.array([0.0]))[0] == pytest.approx(4.0)
    assert "intercept fixed" in off.label and "intercept" not in curvefits.fit("constrained linear", x, 2 * x).label
    assert curvefits.FIT_SETTINGS["constrained linear"] == {"a": ("intercept", 0.0), "b": ("slope", None)}


def test_a_constrained_linear_fit_may_hold_the_slope_instead():
    x = np.linspace(0.0, 6.0, 61)
    y = 1.0 + 2.0 * x + np.where(np.arange(x.size) % 2, 0.1, -0.1)
    res = curvefits.fit("constrained linear", x, y, a=None, b=2.0)
    assert res.params["b"] == 2.0 and res.params["a"] == pytest.approx(np.mean(y - 2.0 * x)) and "slope fixed" in res.label
    rel = curvefits.fit("constrained linear", x[1:], y[1:], curvefits.FitOptions(errors="ln y"), a=None, b=2.0)
    assert rel.params["b"] == 2.0 and rel.params["a"] != pytest.approx(res.params["a"], abs=1e-6)
    free = curvefits.fit("constrained linear", x, y, a=None, b=None)  # neither: the linear fit
    assert free.params == pytest.approx(curvefits.fit("linear", x, y).params)
    with pytest.raises(ValueError, match="not both"):
        curvefits.fit("constrained linear", x, y, a=0.0, b=2.0)


@pytest.mark.parametrize("given", [{"A": 2.0, "D": None}, {"B": 0.5, "D": None}, {"A": 2.0, "B": 0.5, "D": None},
                                   {"A": 2.0, "D": 1.5}, {"B": 0.5, "D": 1.5}, {"D": None}])  # D held at 0 unless given
def test_a_constrained_double_linear_fit_holds_up_to_two_of_its_slopes_and_intercept(given):
    x = np.linspace(0.0, 8.0, 200)
    truth = curvefits._double_linear_model(x, 2.0, 0.5, 1.0, 1.5)
    res = curvefits.fit("constrained double linear", x, truth, **given)
    for k, v in given.items():
        assert res.params[k] == (v if v is not None else pytest.approx(1.5, abs=1e-3))
    assert res.params == pytest.approx({"A": 2.0, "B": 0.5, "C": 1.0, "D": 1.5}, abs=1e-3) and res.rmse < 1e-6
    assert ("fixed" in res.label) == any(v is not None for v in given.values())


def test_a_constrained_double_linear_fit_leaves_at_least_one_to_fit():
    x = np.linspace(0.0, 8.0, 50)
    with pytest.raises(ValueError, match="at most two"):
        curvefits.fit("constrained double linear", x, x, A=1.0, B=1.0, D=0.0)
    assert curvefits.FIT_SETTINGS["constrained double linear"]["A"][1] is None


def test_relative_errors_weigh_each_decade_alike():
    x, y = np.array([1.0, 10.0, 100.0]), np.array([2.0, 20.0, 260.0])
    in_y = curvefits.fit("constrained linear", x, y)
    assert in_y.params["b"] == pytest.approx(np.sum(x * y) / np.sum(x * x))  # the top point decides
    rel = curvefits.fit("constrained linear", x, y, curvefits.FitOptions(errors="ln y"))
    assert rel.params["b"] == pytest.approx((2.0 * 2.0 * 2.6) ** (1 / 3), rel=1e-6)  # ln b = mean ln(y/x)
    power = curvefits.fit("power law", x, y, curvefits.FitOptions(errors="ln y"))
    slope, ln_a = np.polyfit(np.log(x), np.log(y), 1)
    assert power.params["b"] == pytest.approx(slope) and power.params["a"] == pytest.approx(np.exp(ln_a))
    fixed = curvefits.fit("power law, fixed exponent", x, y, curvefits.FitOptions(errors="ln y"), b=1.0)
    assert fixed.params["a"] == pytest.approx(rel.params["b"], rel=1e-6)


@pytest.mark.parametrize("name, settings", [("linear", {}), ("logarithmic", {}), ("double linear", {}),
                                            ("constrained double linear", {"D": 1.0}),
                                            ("hockey-stick", {}),
                                            ("smooth hockey-stick", {}),
                                            ("neutral log law (x = height)", {})])
def test_a_fit_in_ln_y_lowers_the_rmse_in_ln_y(name, settings):
    rng = np.random.default_rng(3)
    x = np.geomspace(2.0, 200.0, 80)
    y = (1.0 + 0.4 * np.log(x)) * np.exp(rng.normal(0.0, 0.2, x.size)) * (1 + 3 * (x > 100))
    def ln(r):  # undefined (inf) where the curve dips to 0 or below
        f = r.func(x)
        return np.sqrt(np.mean((np.log(y) - np.log(f)) ** 2)) if (f > 0).all() else np.inf

    in_y = curvefits.fit(name, x, y, **settings)
    rel = curvefits.fit(name, x, y, curvefits.FitOptions(errors="ln y"), **settings)
    assert np.isfinite(ln(rel)) and ln(rel) < ln(in_y) and rel.rmse > in_y.rmse * (1 - 1e-6)


def test_some_curves_keep_their_own_errors_and_y_at_or_below_0_is_left_out():
    assert curvefits.errors_in("exponential", "y") == "ln y" and curvefits.errors_in("double power law") == "ln y"
    assert curvefits.errors_in(curvefits.ALPHA_RI, "ln y") == "y" and curvefits.errors_in("linear", "ln y") == "ln y"
    x = np.linspace(-2.0, 2.0, 41)
    y = 0.8 * x
    ri = [curvefits.fit("ζ(Ri) (stability parameter)", x, y, curvefits.FitOptions(errors=e)).params for e in ("y", "ln y")]
    assert ri[0] == ri[1]
    x, y = np.arange(1.0, 11.0), np.array([-1.0, 0.0] + [3.0 * v for v in range(3, 11)])
    res = curvefits.fit("constrained linear", x, y, curvefits.FitOptions(errors="ln y"))
    assert res.params["b"] == pytest.approx(3.0) and res.notes == ["2 points with y ≤ 0 left out (ln y)"]


def test_a_constrained_double_linear_fit_keeps_its_intercept_and_bins_take_a_fixed_span():
    x = np.linspace(0.0, 8.0, 200)
    truth = curvefits._double_linear_model(x, 2.0, 0.5, 1.0, 1.5)
    res = curvefits.fit("constrained double linear", x, truth, D=1.5)
    assert res.params["D"] == 1.5 and res.params["A"] == pytest.approx(2.0, rel=1e-3) and res.rmse < 1e-6
    assert curvefits.RENAMED["double linear through origin"] == ("constrained double linear", {"D": "0"})
    opts = curvefits.FitOptions(bin_count=4, bin_range=(0.0, 16.0))  # bins 4 wide: only two hold points
    bx, _ = curvefits.prepare(x[:-1], truth[:-1], opts)  # x < 8
    assert bx == pytest.approx([2.0, 6.0])
    assert curvefits.rmse([1.0, np.nan, 3.0], [2.0, 5.0, 3.0]) == (pytest.approx(np.sqrt(0.5)), 2)


def test_nrmse_iqr_is_the_rmse_over_the_iqr_of_the_same_y():
    y = np.arange(1.0, 11.0)  # Q1 3.25, Q3 7.75
    f = np.r_[y[:-1] + 1.0, np.nan]  # the last point undefined: dropped from both the RMSE and the IQR
    rmse, n = curvefits.rmse(f, y)
    q1, q3 = np.percentile(y[:-1], [25, 75])
    assert n == 9 and curvefits.nrmse_iqr(f, y) == pytest.approx(rmse / (q3 - q1))
    assert np.isnan(curvefits.nrmse_iqr(y[:3] + 1.0, y[:3]))  # too few points
    assert np.isnan(curvefits.nrmse_iqr(np.ones(6), np.r_[0.0, np.full(4, 2.0), 9.0]))  # IQR 0
    res = curvefits.fit("linear", y, 2.0 * y + np.sin(y))
    assert res.nrmse_iqr == pytest.approx(res.rmse / np.subtract(*np.percentile(2.0 * y + np.sin(y), [75, 25])))
