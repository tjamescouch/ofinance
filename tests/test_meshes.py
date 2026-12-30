"""Calibrated volatility meshes: local volatility, and the leverage that carries Heston onto the quotes. QuantLib's own local-volatility
engines make the quotes of a known surface, and price the fitted ones back."""
import functools
import math

import numpy as np
import pytest
import QuantLib as ql
from scipy.interpolate import RegularGridInterpolator

import js
import ofinance as f
from oracle import DC, TODAY, bsm, curve, quote

GBM = ".model gbm S0=100 r=0.02 q=0.01 sigma=0.2"
HESTON = ".model heston S0=100 r=0.02 q=0.01 v0=0.04 kappa=1.5 theta=0.05 xi=0.3 rho=-0.3"    # not the model below that makes the quotes
TIMES = [d / 365 for d in (91, 182, 365, 730)]    # whole days, so that QuantLib means the same times
SHEET = [(T, K) for T in TIMES for K in (80, 90, 100, 110, 120)]
DENSE = [(d / 365, round(100 * math.exp(z * 0.22 * math.sqrt(d / 365)), 1)) for d in (30, 91, 182, 365, 730, 1095) for z in np.linspace(-2.2, 1.8, 11)]
SPARSE = [(T, K) for T in (TIMES[0], TIMES[2]) for K in (85, 100, 115)]


def deck(quotes, kind, model=None):
    return "\n".join([model or (HESTON if kind.startswith("slv") else GBM), *(".quote " + " ".join(repr(float(v)) for v in q) for q in quotes), f".calibrate {kind}"])


@functools.cache
def smile(T, K):
    return float(f.heston_iv((0.05, 2.0, 0.06, 0.6, -0.6), 100.0, K, T, 0.02, 0.01)[0])


def market(places):
    return [(T, K, smile(T, K)) for T, K in places]


def both(text):
    return f.calibrate(f.parse(text)), js.run({"x": {"do": "calibrate", "deck": text}})["x"]


def quantlib(vol, places, heston=None):
    """Implied volatilities under dS/S = vol(t, S) dW, or under Heston with leverage vol(t, S), from QuantLib's finite differences."""
    end = max(T for T, _ in places)
    ts = np.unique(np.r_[np.linspace(0, 1, 250) ** 2 * (end + 0.02), [T for T, _ in places]])
    Ks = 100 * np.exp(np.linspace(-2.5, 2.5, 1601))
    values = vol(ts, Ks)
    grid = ql.Matrix(len(Ks), len(ts))
    for i in range(len(Ks)):
        for j in range(len(ts)):
            grid[i][j] = float(values[j, i])
    local = ql.FixedLocalVolSurface(TODAY, ts.tolist(), Ks.tolist(), grid, DC)
    local.enableExtrapolation()
    out = []
    for T, K in places:
        side = 1.0 if K >= 100 * math.exp(0.01 * T) else -1.0
        option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call if side > 0 else ql.Option.Put, K), ql.EuropeanExercise(TODAY + round(T * 365)))
        if heston:
            process = ql.HestonProcess(curve(0.02), curve(0.01), quote(100.0), *(heston[n] for n in ("v0", "kappa", "theta", "xi", "rho")))
            engine = ql.FdHestonVanillaEngine(ql.HestonModel(process), max(100, int(100 * T)), 250, 50, 2, ql.FdmSchemeDesc.ModifiedCraigSneyd(), local)
        else:
            process = ql.GeneralizedBlackScholesProcess(quote(100.0), curve(0.01), curve(0.02), bsm(100.0, 0.02, 0.01, 0.2).blackVolatility(), ql.LocalVolTermStructureHandle(local))
            engine = ql.FdBlackScholesVanillaEngine(process, 200, 1500, 4, ql.FdmSchemeDesc.CrankNicolson(), True)
        option.setPricingEngine(engine)
        out.append(float(f.implied_vol(option.NPV(), 100.0, K, T, 0.02, 0.01, side)))
    return np.array(out)


def between(mesh, name):
    """The fitted mesh as a function: bilinear in t and ln S for its logarithm, flat past its edges."""
    t, x = np.array(mesh["t"]), np.log(mesh["S"])
    read = RegularGridInterpolator((t, x), np.log(mesh[name]))
    return lambda ts, Ks: np.exp(read(np.stack(np.meshgrid(np.clip(ts, t[0], t[-1]), np.clip(np.log(Ks), x[0], x[-1]), indexing="ij"), -1)))


def known(t, S):    # a skew that fades with time, over a level that rises
    return 0.17 + 0.05 * t / (0.5 + t) - 0.07 * np.exp(-0.6 * t) * np.tanh(4 * np.log(S / 100))


def bps(rows):
    return 1e4 * np.array([r[3] - r[2] for r in rows])


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


@pytest.mark.parametrize("kind", ["localvol", "slv"])
def test_the_adjoint_gradient_is_the_derivative_of_the_objective(kind):
    m = f.parse(HESTON + "\nA 1 call K=100 T=1")["model"]
    s = f.Sheet(m, [(T, K, iv, 1.0) for T, K, iv in market(SPARSE)], 1.0, 10)
    model = f.Line(s) if kind == "localvol" else f.Plane(s, m, 120, 24, 40, 12)
    rng = np.random.default_rng(1)
    u = (s.level if kind == "localvol" else 0 * s.level) + 0.1 * rng.standard_normal(s.level.shape)
    value = lambda v: s.misfit(model.sweep(v)[0])[0]
    prices, pull = model.sweep(u)
    gradient = pull(s.misfit(prices)[1])
    for h, most in ((1e-3, 1e-5), (1e-4, 1e-7)):    # the error of the difference falls as h^2, so the gradient itself is exact
        for _ in range(4):
            d = rng.standard_normal(u.shape)
            slope = (value(u + h * d) - value(u - h * d)) / (2 * h)
            assert abs(np.sum(gradient * d) - slope) < most * np.linalg.norm(gradient) * np.linalg.norm(d)
    F, g = s.rough(u)
    d = rng.standard_normal(u.shape)
    assert float(np.sum(g * d)) == pytest.approx((s.rough(u + 1e-3 * d)[0] - s.rough(u - 1e-3 * d)[0]) / 2e-3, rel=1e-8)


@pytest.mark.parametrize("places", [SHEET, DENSE, SPARSE], ids=["sheet", "dense", "sparse"])
@pytest.mark.parametrize("kind", ["localvol", "slv"])
def test_a_mesh_recovers_the_quotes_and_the_engines_agree(kind, places):
    a, b = both(deck(market(places), kind))
    assert a["rms_bps"] < 0.5 and np.abs(bps(a["rows"])).max() < 2 and not a["warnings"] and not b["warnings"]
    assert a["steps"] == b["steps"] and np.abs(bps(a["rows"]) - bps(b["rows"])).max() < 1e-6
    for name in ("vol", "leverage")[:1 + (kind == "slv")]:
        assert np.allclose(a["mesh"][name], b["mesh"][name], rtol=1e-8)
    for s in b["slices"]:
        kk, w, g = a["slices"][s["T"]]
        assert np.allclose(s["k"], kk, atol=1e-12) and np.allclose(s["w"], w, rtol=1e-8) and np.allclose(s["g"], g, atol=1e-6)


@pytest.mark.parametrize("places", [SHEET, DENSE], ids=["sheet", "dense"])
def test_a_known_local_volatility_is_recovered(places):
    truth = quantlib(lambda ts, Ks: known(ts[:, None], Ks[None]), places)
    out = f.calibrate(f.parse(deck([(T, K, iv) for (T, K), iv in zip(places, truth)], "localvol")))
    assert out["rms_bps"] < 2 and not out["warnings"]
    S, t = np.array(out["mesh"]["S"]), np.array(out["mesh"]["t"])
    near = [(i, j) for i in range(1, len(t)) for j in range(len(S)) if abs(math.log(S[j] / 100)) < 0.2 * math.sqrt(t[i])]
    assert rms([out["mesh"]["vol"][i][j] - known(t[i], S[j]) for i, j in near]) < 0.005    # half a volatility point, within one standard deviation


@pytest.mark.parametrize("places", [SHEET, DENSE], ids=["sheet", "dense"])
@pytest.mark.parametrize("kind", ["localvol", "slv"])
def test_quantlib_prices_the_fitted_mesh_alike(kind, places):
    text = deck(market(places), kind)
    out = f.calibrate(f.parse(text))
    theirs = quantlib(between(out["mesh"], "leverage" if kind == "slv" else "vol"), places, f.parse(text)["model"] if kind == "slv" else None)
    gap = 1e4 * (theirs - [r[3] for r in out["rows"]])
    assert rms(gap) < 2 and np.abs(gap).max() < 5
    assert rms(1e4 * (theirs - [r[2] for r in out["rows"]])) < 2    # and so the whole round trip


@pytest.mark.parametrize("kind", ["localvol", "slv"])
def test_noise_is_smoothed_and_not_followed(kind):
    clean, rng = market(DENSE), np.random.default_rng(3)
    noisy = [(T, K, iv + 5e-4 * z) for (T, K, iv), z in zip(clean, rng.standard_normal(len(clean)))]
    truth = np.array([q[2] for q in clean])
    off = lambda out: rms(1e4 * (np.array([r[3] for r in out["rows"]]) - truth))
    told, not_told = (f.calibrate(f.parse(deck(noisy, f"{kind} noise={n}"))) for n in (5, 1))
    assert told["rms_bps"] < 5 and off(told) < 4.5 and off(told) < off(not_told)
    assert not [w for w in told["warnings"] if not w.startswith("the quotes hold")]    # the surface has no arbitrage, whatever the noise put in the quotes


def test_arbitrage_in_the_quotes_is_named_and_not_hidden():
    base = market(SHEET)
    fly = [(T, K, iv + (0.03 if (T, K) == (TIMES[2], 100) else 0)) for T, K, iv in base]
    cal = [(T, K, iv - (0.07 if T == TIMES[2] else 0)) for T, K, iv in base]
    for quotes, said in ((fly, "the quotes hold butterfly arbitrage at T=1, strikes 90, 100, 110"), (cal, "the quotes hold calendar arbitrage between T=0.4986")):
        a, b = both(deck(quotes, "localvol"))
        assert a["warnings"][0] == b["warnings"][0] and len(a["warnings"]) == len(b["warnings"])
        assert a["warnings"][0].startswith(said) and a["rms_bps"] > 5    # no surface fits them, and the error says so
        assert b["rms_bps"] == pytest.approx(a["rms_bps"], rel=1e-6)


CORNERS = {"xi": dict(xi=1.5, kappa=1, rho=-0.8), "still": dict(xi=0.02), "low": dict(v0=0.005, theta=0.005)}


def heston(**other):
    return ".model heston S0=100 r=0.02 q=0.01 " + " ".join(f"{n}={v}" for n, v in {**dict(v0=0.04, kappa=1.5, theta=0.05, xi=0.3, rho=-0.3), **other}.items())


@pytest.mark.parametrize("name", ["localvol", *CORNERS])
def test_the_gradient_holds_a_day_from_expiry_under_uneven_weights_and_wild_variance(name):
    rng = np.random.default_rng(1)
    places = [(1 / 365, K) for K in (98, 100, 102)] + [(7 / 365, K) for K in (95, 100, 105)] + [(3, K) for K in (60, 100, 170)]
    quotes = [(T, K, 0.2 + 0.1 * rng.random(), 10 ** rng.uniform(-2, 2)) for T, K in places]
    d = f.parse(deck(quotes, "localvol" if name == "localvol" else "slv", heston(**CORNERS.get(name, {}))))
    s = f.Sheet(d["model"], sorted(d["quotes"]), 1, 24)
    model = f.Line(s) if name == "localvol" else f.Plane(s, d["model"])
    u = 0.1 * rng.standard_normal(s.level.shape) + (s.level if name == "localvol" else 0)
    prices, pull = model.sweep(u)
    g = pull(s.misfit(prices)[1])
    value = lambda x: s.misfit(model.sweep(x)[0])[0]
    for _ in range(2):
        e = rng.standard_normal(u.shape)
        assert abs((value(u + 1e-4 * e) - value(u - 1e-4 * e)) / 2e-4 - np.sum(g * e)) < 1e-7 * np.linalg.norm(g) * np.linalg.norm(e)


@pytest.mark.parametrize("xi, kappa, rho, rough", [(0.3, 1.5, -0.3, False), (0.6, 1.5, -0.6, False), (1, 1, -0.7, True), (1.5, 1, -0.8, True)])
def test_a_fit_says_how_far_its_own_grid_can_be_trusted(xi, kappa, rho, rough):
    a, b = both(deck(market(SHEET), "slv", heston(xi=xi, kappa=kappa, rho=rho)))
    card = dict(v0=0.04, theta=0.05, xi=xi, kappa=kappa, rho=rho)
    off = rms(1e4 * (quantlib(between(a["mesh"], "leverage"), [x[:2] for x in a["rows"]], card) - np.array([x[3] for x in a["rows"]])))
    assert a["rms_bps"] < 0.5 and off < a["grid_bps"] + 0.6    # QuantLib's own grid is the 0.6
    assert any("the grid itself" in w for w in a["warnings"]) == rough == (a["grid_bps"] > 2)
    assert b["grid_bps"] == pytest.approx(a["grid_bps"], rel=1e-6) and b["warnings"] == a["warnings"]


@pytest.mark.parametrize("days", [(1, 7, 1095), (7, 30, 1825), (1, 365)])
@pytest.mark.parametrize("xi, rho", [(0.3, -0.3), (0.6, -0.95), (1.5, -0.8), (0.6, 0.98)])
def test_the_density_stays_whole_when_expiries_are_far_apart(days, xi, rho):
    quotes = [(d / 365, 100 * math.exp(0.22 * z * math.sqrt(d / 365)), 0.2) for d in days for z in (-1.5, -0.7, 0, 0.7, 1.5)]
    d = f.parse(deck(quotes, "slv", heston(xi=xi, rho=rho)))
    s = f.Sheet(d["model"], sorted(d["quotes"]), 1, 24)
    model = f.Plane(s, d["model"])
    corner = (0.2 * np.random.default_rng(2).standard_normal(s.level.size))[model.cells]
    p, total = model.start(), []
    for L, dt, th in zip(f.k.lv_vol(*corner, model.fx, model.ft)[0], model.dt, model.th):
        p, _ = model.step(p, L, dt, th)
        total.append(np.abs(p).sum())
    assert max(total) < 1.3 and total[-1] < 1.05


def test_a_day_next_to_three_years_is_fitted():
    a, b = both(deck(market([(d / 365, round(100 * math.exp(0.22 * z * math.sqrt(d / 365)), 1)) for d in (1, 7, 1095) for z in (-1.5, 0, 1.5)]), "slv"))
    assert a["rms_bps"] < 0.5 and b["rms_bps"] == pytest.approx(a["rms_bps"], abs=1e-5) and b["grid_bps"] == pytest.approx(a["grid_bps"], rel=1e-5) and b["warnings"] == a["warnings"]


def test_a_fit_that_stops_short_says_so():
    quotes = [(T, K, 0.3 if T < 0.3 else 0.15) for T, K in SHEET]    # variance that falls between expiries: no surface fits, and the search runs out of steps
    a, b = both(deck(quotes, "localvol"))
    assert a["left"] > 0.05 and any("short of its best" in w for w in a["warnings"]) and any("short of its best" in w for w in b["warnings"])


BASE = [(T, K, 0.2) for T in (0.5, 1) for K in (90, 100, 110)]
REFUSED = {
    "one expiry": (BASE[:3], "localvol", None, "the surface has 1 expiry and needs 2"),
    "two strikes": (BASE[:5], "localvol", None, "has 2 quotes and needs 3"),
    "a quote twice": ([*BASE, (1, 100, 0.21)], "localvol", None, "two quotes for T=1"),
    "no weight": ([*BASE[:5], (1, 110, 0.2, 0)], "localvol", None, "must be positive"),
    "percent for decimals": ([*BASE[:5], (1, 110, 20)], "localvol", None, "outside 0.01 to 3"),
    "a far strike": ([*BASE[:5], (1, 400, 0.2)], "localvol", None, "over 5 standard deviations from the forward"),
    "slv under gbm": (BASE, "slv", GBM, ".calibrate slv needs .model heston for the variance, not gbm"),
    "an unknown option": (BASE, "localvol beta=0.5", None, "unknown option 'beta'"),
    "noise out of range": (BASE, "slv noise=0", None, "noise must be from 0.01 to 1000 (bps), nodes from 8 to 60"),
    "too many nodes": (BASE, "localvol nodes=100", None, "nodes from 8 to 60"),
    "an unknown target": (BASE, "dupire", None, "calibrates heston, sabr, svi, localvol or slv"),
}


def test_both_engines_refuse_bad_quotes_by_name():
    texts = {name: deck(q, kind, model) for name, (q, kind, model, _) in REFUSED.items()}
    theirs = js.run({n: {"do": "calibrate", "deck": t} for n, t in texts.items()})
    for name, text in texts.items():
        with pytest.raises(f.Refused) as e:
            f.calibrate(f.parse(text))
        assert REFUSED[name][3] in str(e.value) and theirs[name]["refused"], name
        assert theirs[name]["error"] == str(e.value), name


def test_the_leveraged_density_keeps_its_mass_and_its_forward():
    """The operators of the forward equation are the transposes of the generator's, so what the generator annihilates is conserved."""
    text = deck(market(SHEET), "slv")
    d, out = f.parse(text), f.calibrate(f.parse(text))
    s = f.Sheet(d["model"], sorted(d["quotes"]), 1.0, 24)
    plane = f.Plane(s, d["model"])
    corner = np.log(out["mesh"]["leverage"]).ravel()[plane.cells]
    leverage = f.k.lv_vol(*corner, plane.fx, plane.ft)[0]
    p, least = plane.start(), 0.0
    for i, (dt, th) in enumerate(zip(plane.dt, plane.th)):
        p, _ = plane.step(p, leverage[i], dt, th)
        assert p.sum() == pytest.approx(1, abs=1e-10) and p.sum(1) @ plane.k == pytest.approx(1, abs=1e-10)
        if i + 1 in plane.ends:
            least = min(least, float(p.sum(1).min()))
    assert least > -1e-6    # over v, at every expiry
