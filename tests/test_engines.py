"""What must hold between the engines: closed form, PDE, Monte Carlo, Fokker-Planck, hedging and calibration."""
import math

import numpy as np
import pytest
from scipy import special, stats

import js
import oracle
import ofinance as f

GBM = ".model gbm S0=100 r=0.05 q=0.02 sigma=0.2\n"
MODELS = {"gbm": GBM, "cev": ".model cev S0=100 r=0.03 q=0.01 sigma=0.2 beta=0.5\n",
          "heston": ".model heston S0=100 r=0.03 q=0.01 v0=0.04 kappa=1.5 theta=0.05 xi=0.5 rho=-0.7\n",
          "sabr": ".model sabr S0=100 r=0.02 q=0 alpha=0.2 beta=1 rho=-0.3 nu=0.4\n",
          "merton": ".model merton S0=100 r=0.05 q=0.02 sigma=0.2 lambda=0.5 muJ=-0.1 sigmaJ=0.15\n",
          "kou": ".model kou S0=100 r=0.05 q=0.02 sigma=0.2 lambda=0.5 p=0.4 eta1=10 eta2=5\n"}
PRIMARY = ("PV", "Delta", "Gamma", "Vega", "Theta", "Rho")


def book(text):
    return f.price(f.parse(text))


@pytest.mark.parametrize("model", MODELS)
def test_the_discounted_asset_is_a_martingale(model):
    drift, se = f.monte_carlo(f.parse(MODELS[model] + "A 1 call K=100 T=1"))["martingale"]
    assert abs(drift) < 3 * se


@pytest.mark.parametrize("model", ["gbm", "heston", "merton", "kou", "sabr"])
def test_put_call_parity_of_closed_forms(model):
    legs = book(MODELS[model] + "C 1 call K=95 T=1\nP 1 put K=95 T=1\n.mc paths=1024 steps=8")["legs"]
    m = f.parse(MODELS[model] + "C 1 call K=95 T=1")["model"]
    want = f.closed(f.parse(GBM + "C 1 call K=95 T=1")["model"] | {"r": m["r"], "q": m["q"], "S0": m["S0"]}, {"kind": "forward", "K": 95.0, "T": 1.0, "ex": "european"})
    for name in PRIMARY:
        assert legs["C"]["closed"][name] - legs["P"]["closed"][name] == pytest.approx(want[name], abs=1e-10), name


@pytest.mark.parametrize("model", ["gbm", "cev", "heston", "merton", "kou"])
def test_put_call_parity_of_the_pde(model):
    text = MODELS[model] + "C 1 call K=95 T=1\nP 1 put K=95 T=1\n.mc paths=1024 steps=8"
    m = f.parse(text)["model"]
    S, D, DK = m["S0"], math.exp(-m["q"]), 95 * math.exp(-m["r"])
    want = {"PV": S * D - DK, "Delta": D, "Gamma": 0, "Vega": 0, "Theta": m["q"] * S * D - m["r"] * DK, "Rho": DK}
    for legs in (book(text)["legs"], js.run({"x": {"do": "price", "deck": text}})["x"]["legs"]):
        for name in want:
            assert legs["C"]["pde"][name] - legs["P"]["pde"][name] == pytest.approx(want[name], abs=1e-10), name


# PV and Theta by `two_grids(pde2d, 1760, 160, 600)`, Theta from its PV at T +- 0.005: too slow to solve here
HESTON_FINE = [
    ("put K=100 T=1 ex=american", 6.83376, -3.1572),
    ("put K=100 T=1 barrier=down-in B=85", 6.26647, -3.2989),
    ("digital-call K=100 T=1", 0.58272, 0.0211),
    ("call K=100 T=1 barrier=up-out B=130 rebate=2", 6.36360, 0.4675),
    ("call K=100 T=1 barrier=up-out B=115", 1.41757, 1.6964),    # PV from QuantLib, as below
    ("call K=100 T=2 barrier=up-out B=150", 9.73561, 0.7509),
]


KNOCK_OUTS = [(0.7, "call K=80 T=1 barrier=down-out B=90", 15.5183), (0.95, "call K=80 T=1 barrier=down-out B=90", 15.3641),
              (0.95, "call K=100 T=1 barrier=down-out B=90 rebate=10", 13.1827), (0.7, "put K=100 T=1 barrier=down-in B=85", 4.5053)]


@pytest.mark.parametrize("leg, pv, theta", HESTON_FINE)
def test_heston_pde_against_a_much_finer_grid(leg, pv, theta):
    text = MODELS["heston"] + "A 1 " + leg
    deck = f.parse(text)
    for got in (f.pde(deck["model"], deck["legs"][0]), js.run({"x": {"do": "price", "deck": text + "\n.mc paths=512 steps=4"}})["x"]["legs"]["A"]["pde"]):
        assert got["PV"] == pytest.approx(pv, abs=1e-3)
        assert got["Theta"] == pytest.approx(theta, abs=5e-3)


# PV by QuantLib's FdHestonBarrierEngine on 200, 400 and 800 steps (t and S; 0.4 times as many in v), extrapolated: its error is of first and second order
@pytest.mark.parametrize("rho, leg, pv", KNOCK_OUTS)
def test_heston_barriers_where_the_value_jumps_against_quantlib(rho, leg, pv):
    text = MODELS["heston"].replace("rho=-0.7", f"rho={rho}") + "A 1 " + leg
    deck = f.parse(text)
    for got in (f.pde(deck["model"], deck["legs"][0]), js.run({"x": {"do": "price", "deck": text + "\n.mc paths=512 steps=4"}})["x"]["legs"]["A"]["pde"]):
        assert got["PV"] == pytest.approx(pv, abs=1e-3)


HARD = ".model heston S0=100 r=0.03 q=0.01 v0=0.02 kappa=1 theta=0.03 xi=0.9 rho=-0.7\n"


# The errors, from grids up to four times as fine as the shipped one, extrapolated: 2.4e-3, 5.1e-3, 2.5e-3; then 3.0e-4, 9e-5 and none that is known
@pytest.mark.parametrize("text, about", [
    (HARD + "A 1 call K=100 T=1 barrier=up-out B=115", "0.003"), (HARD + "A 1 call K=100 T=3 barrier=up-out B=130", "0.008"),
    (HARD.replace("-0.7", "0.7") + "A 1 call K=80 T=1 barrier=down-out B=90", "0.003"),
    (MODELS["heston"] + "A 1 call K=100 T=1 barrier=up-out B=115", None), (MODELS["heston"].replace("xi=0.5", "xi=0.9") + "A 1 call K=100 T=1 barrier=up-out B=115", None),
    (GBM + "A 1 call K=100 T=1 barrier=up-out B=115", None)])
def test_a_heston_barrier_price_beyond_its_limit_is_a_notice(text, about):
    text += "\n.mc paths=512 steps=4"
    for said in (book(text)["notices"], js.run({"x": {"do": "price", "deck": text}})["x"]["notices"]):
        said = [n for n in said if "Feller" not in n]
        assert len(said) == (about is not None)
        assert about is None or f"A: the PDE price may be off by about {about}," in said[0]


FAT = ".model heston S0=100 r=0.03 q=0.01 v0=0.02 kappa=0.5 theta=0.03 xi=1.2 rho=0.6\n"    # log S has a fat upper tail


# From this scheme on 1760 even steps to the old range and as many more as reach 3 times as far, 360 in v and 450 in time; a sparse-LU
# solver of the reviewer's gives 1.8242, 27.2882 and 3.4804. On a range of so many standard moves they were 2.8e-2, 5.4e-3 and 2.8e-3 off
@pytest.mark.parametrize("text, pv", [
    (FAT + "A 1 call K=75 T=3 barrier=down-in B=85", 1.82639), (FAT + "A 1 call K=75 T=3 barrier=down-out B=85", 27.28596),
    (".model heston S0=100 r=0.05 q=0 v0=0.03 kappa=1.2 theta=0.03 xi=1 rho=0.6\nA 1 call K=75 T=2 barrier=down-in B=85 rebate=2", 3.48091)])
def test_the_heston_grid_reaches_as_far_as_its_fat_tail(text, pv):
    text += "\n.mc paths=512 steps=4"
    here, there = book(text), js.run({"x": {"do": "price", "deck": text}})["x"]
    for r in (here, there):
        assert r["legs"]["A"]["pde"]["PV"] == pytest.approx(pv, abs=1e-3)
        assert not [n for n in r["notices"] if "Feller" not in n]
    assert there["legs"]["A"]["pde"]["PV"] == pytest.approx(here["legs"]["A"]["pde"]["PV"], abs=1e-11)


def test_the_notice_sees_a_heston_grid_that_ends_too_soon(monkeypatch):
    """With a price from a grid that ends five standard moves out, the check must speak, by at least most of the error."""
    deck = f.parse(FAT + "A 1 call K=75 T=3 barrier=down-out B=85")
    m, g = deck["model"], deck["legs"][0]
    monkeypatch.setattr(f, "MISS", 0.3)
    pv = f.heston_pde(m, g)["PV"]
    assert abs(pv - 27.28596) > 5e-3
    said = f.doubt(m, g, pv)
    assert said and float(said.split("off by about ")[1].split(",")[0]) > 0.8 * abs(pv - 27.28596)


@pytest.mark.parametrize("rho, T", [(-0.7, 1.0), (0.6, 3.0)])
def test_heston_moments_against_the_fourier_transform(rho, T):
    """E[S^p] at p = 0 and 1 is known; between them it is an integral of option prices over strikes, and past an explosion there is none."""
    m = f.parse(MODELS["heston"].replace("rho=-0.7", f"rho={rho}") + "A 1 call K=100 T=1")["model"]
    assert f.log_moment(m, T, 0) == pytest.approx(0, abs=1e-14) and f.log_moment(m, T, 1) == pytest.approx((m["r"] - m["q"]) * T, abs=1e-14)
    x = np.linspace(-12, 12, 1201)    # log K/S0. E[S^2] = 2 int C dK and E[S^p] = F^p + p (p - 1) int K^(p-2) (the option out of the money) dK
    F = m["S0"] * math.exp((m["r"] - m["q"]) * T)
    for p in (0.5, 1.5):
        K = F * np.exp(x)
        out = [max(f.closed(m, {"kind": "call" if z > 0 else "put", "K": float(a), "T": T, "ex": "european"})["PV"], 0) * math.exp(m["r"] * T) for z, a in zip(x, K)]
        want = F ** p + p * (p - 1) * np.trapezoid(np.array(out) * K ** (p - 1), x)
        assert m["S0"] ** p * math.exp(f.log_moment(m, T, p)) == pytest.approx(want, rel=1e-4)
    assert f.log_moment(m, 50.0, 40.0) == math.inf


@pytest.mark.parametrize("dates", [12, 25, 50])
def test_heston_bermudan_against_quantlib(dates):
    text = f".model heston S0=100 r=0.08 q=0.01 v0=0.04 kappa=1.5 theta=0.05 xi=0.5 rho=-0.7\nA 1 put K=100 T=1 ex=bermudan dates={dates}\n.mc paths=512 steps=4"
    deck = f.parse(text)
    want = oracle.heston_bermudan(deck["model"], 100, dates)
    for got in (f.pde(deck["model"], deck["legs"][0]), js.run({"x": {"do": "price", "deck": text}})["x"]["legs"]["A"]["pde"]):
        assert got["PV"] == pytest.approx(want, abs=1e-3)


# Finite differences of QuantLib's AnalyticHestonEngine; that engine gives NPV only. Theta per year, Rho per 1.00 of rate.
HESTON_QL = [
    ({"kind": "heston", "S0": 100.0, "r": 0.03, "q": 0.01, "v0": 0.04, "kappa": 1.5, "theta": 0.05, "xi": 0.5, "rho": -0.7}, "call", 100.0, 365),
    ({"kind": "heston", "S0": 100.0, "r": 0.03, "q": 0.01, "v0": 0.04, "kappa": 1.5, "theta": 0.05, "xi": 0.5, "rho": -0.7}, "put", 100.0, 365),
    ({"kind": "heston", "S0": 100.0, "r": 0.03, "q": 0.01, "v0": 0.04, "kappa": 1.5, "theta": 0.05, "xi": 0.5, "rho": -0.7}, "put", 120.0, 730),
    ({"kind": "heston", "S0": 100.0, "r": 0.03, "q": 0.01, "v0": 0.04, "kappa": 1.5, "theta": 0.05, "xi": 0.5, "rho": -0.7}, "call", 110.0, 90),
    ({"kind": "heston", "S0": 100.0, "r": 0.05, "q": 0.00, "v0": 0.09, "kappa": 2.0, "theta": 0.04, "xi": 0.3, "rho": -0.5}, "call", 90.0, 180),
    ({"kind": "heston", "S0": 80.0, "r": 0.01, "q": 0.02, "v0": 0.02, "kappa": 1.0, "theta": 0.06, "xi": 0.4, "rho": -0.8}, "put", 85.0, 500),
]


@pytest.mark.parametrize("m, side, K, days", HESTON_QL)
def test_heston_theta_and_rho_against_quantlib(m, side, K, days):
    """Signs follow QuantLib: a call's Rho is positive, a put's negative, and Theta of these European options is negative."""
    want = oracle.heston_theta_rho(m, side, K, days)
    leg = {"kind": side, "K": K, "T": days / 365, "ex": "european", "name": "A"}
    closed, pde = f.closed(m, leg), f.pde(m, leg)
    text = (f".model heston S0={m['S0']} r={m['r']} q={m['q']} v0={m['v0']} kappa={m['kappa']} theta={m['theta']} xi={m['xi']} rho={m['rho']}\n"
            f"A 1 {side} K={K} T={days / 365}\n.mc paths=512 steps=4\n")
    browser = js.run({"x": {"do": "price", "deck": text}})["x"]["legs"]["A"]
    for got, theirs, tol in ((closed, browser["closed"], {"PV": 1e-7, "Theta": 1e-6, "Rho": 1e-6}),
                             (pde, browser["pde"], {"PV": 1e-3, "Theta": 1e-3, "Rho": 1e-2})):
        for name, w, t in zip(("PV", "Theta", "Rho"), want, (tol["PV"], tol["Theta"], tol["Rho"])):
            assert abs(got[name] - w) < t, (name, got[name], w)
            assert theirs[name] == pytest.approx(got[name], rel=1e-7, abs=1e-8), name
        assert got["Theta"] < 0 and (got["Rho"] > 0) == (side == "call")


@pytest.mark.parametrize("leg", [*(leg for leg, *_ in HESTON_FINE[:4]), "put K=100 T=1 ex=bermudan dates=4"])
def test_heston_rho_is_what_revaluing_gives(leg):
    text = MODELS["heston"] + "A 1 " + leg
    deck = f.parse(text)
    m, g = deck["model"], deck["legs"][0]
    up, dn = (f.pde(m | {"r": m["r"] + e}, g)["PV"] for e in (1e-3, -1e-3))
    ours, theirs = f.pde(m, g), js.run({"x": {"do": "price", "deck": text + "\n.mc paths=512 steps=4"}})["x"]["legs"]["A"]["pde"]
    assert ours["Rho"] == pytest.approx((up - dn) / 2e-3, rel=3e-3)
    for n in PRIMARY:
        assert theirs[n] == pytest.approx(ours[n], rel=1e-7, abs=1e-8), n


@pytest.mark.parametrize("model", ["gbm", "cev", "heston", "merton", "kou"])
def test_pde_and_monte_carlo_agree(model):
    legs = "A 1 call K=105 T=1\nB 1 put K=95 T=1\nC 1 call K=100 T=1 barrier=up-out B=130\nD 1 put K=100 T=1 barrier=down-in B=85\n"
    for name, r in book(MODELS[model] + legs)["legs"].items():
        assert abs(r["pde"]["PV"] - r["mc"]["PV"]) < max(3 * r["mc"]["se"], 5e-4 * 100), (name, r)


def test_monte_carlo_greeks_against_closed_forms():
    text = GBM + """A 1 call K=105 T=1
B 1 digital-put K=95 T=1
C 1 call K=100 T=1 barrier=down-out B=88
D 1 asian-call K=100 T=1 obs=12 avg=geom
"""
    z = []
    for name, r in book(text)["legs"].items():
        for g in ("Delta", "Gamma", "Vega", "Theta", "Rho", "Vanna", "Volga"):
            if g in r["mc"]:
                z.append(abs(r["mc"][g] - r["closed"][g]) / r["mc"][g + "_se"])
                assert z[-1] < 5, (name, g, z[-1], r["closed"][g], r["mc"][g])
    assert len(z) > 20 and np.mean(np.array(z) > 3) < 0.1


SABR_LEGS = """UO 1 call K=100 T=1 barrier=up-out B=125
DI 1 put K=100 T=1 barrier=down-in B=80
DO 1 put K=100 T=1 barrier=down-out B=75
LP 1 lookback-put K=100 T=1
LC 1 lookback-call T=1
"""


def sabr_deck(beta, vol, nu, rho, r=0.03, q=0.03, legs=SABR_LEGS, mc="paths=65536 steps=64"):
    return f".model sabr S0=100 r={r} q={q} alpha={vol * 100 ** (1 - beta)!r} beta={beta} rho={rho} nu={nu}\n{legs}.mc {mc}\n"


@pytest.mark.parametrize("beta, vol", [(0.3, 0.45), (0.5, 0.25), (1.0, 0.25)])
def test_sabr_barriers_without_vol_of_vol(beta, vol):
    """With nu at almost nothing SABR is CEV, whose PDE gives barriers, or Black-Scholes, which gives lookbacks too."""
    q = 0.01 if beta == 1 else 0.03    # below beta = 1, CEV of the spot and of the forward are the same only when r = q
    deck, cev = f.parse(sabr_deck(beta, vol, 1e-6, 0, q=q)), {"kind": "cev", "S0": 100.0, "r": 0.03, "q": q, "sigma": vol, "beta": beta}
    got = f.monte_carlo(deck)
    assert abs(got["martingale"][0]) < 3 * got["martingale"][1]
    for g in deck["legs"]:
        if beta == 1:
            want = f.closed({"kind": "gbm", "S0": 100.0, "r": 0.03, "q": q, "sigma": vol}, g)["PV"]
        elif "B" in g:
            want = f.pde1d(cev, g, 1000, 1000)["PV"]
        else:
            continue
        r = got["legs"][g["name"]]
        assert abs(r["PV"] - want) < max(3 * r["se"], 5e-4 * 100), (g["name"], r, want)


def test_sabr_barriers_with_an_independent_volatility():
    """At beta = 1 and rho = 0 the price is the mean of Black-Scholes prices over each path's own variance, if r = q."""
    deck, nu = f.parse(sabr_deck(1, 0.25, 0.8, 0, legs="".join(SABR_LEGS.splitlines(True)[:3]))), 0.8
    t = np.linspace(0, 1, 257)
    W = np.vstack([np.zeros(4096), np.cumsum(f.brownian(f.Draws(4096, 5), t, 1)[0] / 16, axis=0)])
    a2 = (0.25 * np.exp(nu * W - nu * nu * t[:, None] / 2)) ** 2
    vols = np.sqrt(((a2[1:] + a2[:-1]) / 2).mean(axis=0))
    for g, r in zip(deck["legs"], f.monte_carlo(deck)["legs"].values()):
        each = [f.closed({"kind": "gbm", "S0": 100.0, "r": 0.03, "q": 0.03, "sigma": float(s)}, g)["PV"] for s in vols]
        assert abs(r["PV"] - np.mean(each)) < max(3 * r["se"], 5e-4 * 100), (g["name"], r, np.mean(each))


@pytest.mark.parametrize("beta", [0.5, 1.0])
def test_sabr_barriers_settle_as_the_steps_grow(beta):
    """Strongly correlated: the volatility's own noise has to reach the forward within each step."""
    coarse, fine = (f.monte_carlo(f.parse(sabr_deck(beta, 0.25, 0.8, -0.6, r=0.05, q=0.01, mc=f"paths=32768 steps={n}")))["legs"] for n in (32, 192))
    for name in coarse:
        a, b = coarse[name], fine[name]
        assert abs(a["PV"] - b["PV"]) < 3 * math.hypot(a["se"], b["se"]) + 1e-2 * b["PV"], (name, a, b)


@pytest.mark.parametrize("beta", [0.0, 0.3, 1.0])
def test_sabr_barriers_and_lookbacks_in_both_engines(beta):
    text = sabr_deck(beta, 0.4, 0.8, -0.6, q=0.0, mc="paths=4096 steps=24")
    ours, theirs = f.price(f.parse(text))["legs"], js.run({"x": {"do": "price", "deck": text}})["x"]["legs"]
    for name, leg in ours.items():
        assert not leg["closed"] and not leg["pde"] and set(leg["mc"]) == {"PV", "se"} and leg["mc"]["PV"] > 0, name
        for n in ("PV", "se"):
            assert theirs[name]["mc"][n] == pytest.approx(leg["mc"][n], rel=1e-7), (name, n)


def test_heston_sensitivities_against_fourier():
    deck = f.parse(MODELS["heston"] + "A 1 call K=100 T=1\n.mc steps=128")
    m, g, got = deck["model"], deck["legs"][0], f.monte_carlo(deck)["legs"]["A"]
    for name in ("v0", "xi", "rho", "kappa", "theta"):
        h = 1e-4
        want = (f.closed(m | {name: m[name] + h}, g)["PV"] - f.closed(m | {name: m[name] - h}, g)["PV"]) / (2 * h)
        assert abs(got["d_" + name] - want) < max(4 * got[f"d_{name}_se"], 0.03 * abs(want)), (name, got["d_" + name], want)


def test_pathwise_greeks_match_common_random_numbers_path_by_path():
    deck = f.parse(GBM + "A 1 call K=100 T=1")
    m, g = deck["model"], deck["legs"][0]
    t = f.grid(m, [g], 16)
    pay = lambda **kw: f.value(m | kw, g, f.simulate(m | kw, t, f.Draws(4096, 1)), f.Draws(4096, 1))["y"]
    dr = f.Draws(4096, 1)
    sim = f.simulate(m, t, dr)
    adj = f.adjoint(m, g, sim, f.value(m, g, sim, dr))
    for name, h in (("S0", 1e-3), ("sigma", 1e-5)):
        bump = (pay(**{name: m[name] + h}) - pay(**{name: m[name] - h})) / (2 * h)
        gap = np.abs(bump - adj[name])
        assert np.mean(gap < 1e-6 * max(1, np.abs(adj[name]).max())) > 0.998, name    # all but paths that cross the strike inside the bump
        other = f.value(m | {name: m[name] - h}, g, f.simulate(m | {name: m[name] - h}, t, f.Draws(4096, 2)), f.Draws(4096, 2))["y"]
        assert adj[name].var() < ((pay(**{name: m[name] + h}) - other) / (2 * h)).var() / 100


def test_short_dated_low_vol_fourier_matches_black_scholes():
    """The Lewis integrand dies slowly when sigma^2 T is tiny; the quadrature has to follow it."""
    text = ".model merton S0=100 r=0 q=0 sigma=0.01 lambda=0 muJ=0 sigmaJ=0.1\nC 1 call K=100 T=1e-6\n.mc paths=64 steps=4\n"
    ours, theirs = book(text)["legs"]["C"], js.run({"x": {"do": "price", "deck": text}})["x"]["legs"]["C"]
    want = f.closed({"kind": "gbm", "S0": 100.0, "r": 0.0, "q": 0.0, "sigma": 0.01}, {"kind": "call", "K": 100.0, "T": 1e-6, "ex": "european"})
    assert ours["closed"]["PV"] == pytest.approx(want["PV"], rel=1e-7)
    assert theirs["closed"]["PV"] == pytest.approx(want["PV"], rel=1e-7)


@pytest.mark.parametrize("eta1, tol", [(1.01, 0.05), (1.05, 5e-4), (1.5, 5e-4)])
def test_kou_pde_stays_with_fourier_when_the_up_tail_is_heavy(eta1, tol):
    text = f".model kou S0=100 r=0.01 q=0 sigma=0.2 lambda=0.2 p=0.3 eta1={eta1} eta2=5\nC 1 call K=100 T=1\n.mc paths=64 steps=4\n"
    ours, theirs = book(text)["legs"]["C"], js.run({"x": {"do": "price", "deck": text}})["x"]["legs"]["C"]
    assert abs(ours["pde"]["PV"] - ours["closed"]["PV"]) < tol
    assert theirs["pde"]["PV"] == pytest.approx(ours["pde"]["PV"], rel=1e-6, abs=1e-6)
    if eta1 <= 2:
        assert any("eta1" in n and "Monte Carlo" in n for n in f.parse(text)["notices"])


@pytest.mark.parametrize("T", [0.02, 0.25, 1])
@pytest.mark.parametrize("model", ["merton", "kou"])
def test_the_jump_pde_against_fourier(model, T):
    """Short expiries matter: there the grid is narrower than a jump."""
    got = book(MODELS[model] + f"C 1 call K=98 T={T}\nP 1 put K=98 T={T}\nD 1 digital-call K=98 T={T}\n.mc paths=512 steps=4")["legs"]
    for leg, r in got.items():
        for name, want in r["closed"].items():
            if name in r["pde"]:
                assert r["pde"][name] == pytest.approx(want, rel=0 if name == "PV" else 5e-4, abs=5e-4), (leg, name)


@pytest.mark.parametrize("model", ["merton", "kou"])
def test_early_exercise_and_barriers_under_jumps(model):
    text = MODELS[model].replace("q=0.02", "q=0") + """E 1 put K=100 T=1
A 1 put K=100 T=1 ex=american
O 1 put K=100 T=1 ex=american barrier=up-out B=115
F 1 put K=100 T=1 ex=american barrier=up-out B=5000
C 1 call K=100 T=1
N 1 call K=100 T=1 ex=american
.mc paths=512 steps=4"""
    here, there = book(text)["legs"], js.run({"x": {"do": "price", "deck": text}})["x"]["legs"]
    pv = {n: r["pde"]["PV"] for n, r in here.items()}
    assert pv["E"] + 0.1 < pv["A"] and pv["O"] + 0.1 < pv["A"] and pv["F"] == pytest.approx(pv["A"], rel=5e-4)
    assert pv["N"] == pytest.approx(pv["C"], rel=5e-4)    # without a dividend a call is never exercised early
    for n, r in here.items():
        for name in PRIMARY:
            assert there[n]["pde"][name] == pytest.approx(r["pde"][name], rel=1e-7, abs=1e-7), (n, name)


@pytest.mark.parametrize("card", ["vasicek r0=0.03 kappa=0.4 theta=0.045 sigma=0.012", "cir r0=0.03 kappa=0.4 theta=0.045 sigma=0.08", "hullwhite r0=0.03 kappa=0.1 sigma=0.01"])
def test_the_short_rate_pde_and_its_greeks(card):
    legs = "Z 1 zcb T=4\nC 1 bond-call K=0.87 T=1 tau=3\nP 1 bond-put K=0.87 T=1 tau=3\n.mc paths=65536 steps=64"
    text = f".model {card}\n{legs}"
    for r in book(text)["legs"].values():
        for name, want in (r["closed"] or {}).items():
            if name in r["pde"]:
                assert r["pde"][name] == pytest.approx(want, rel=5e-4, abs=1e-5), name
        assert abs(r["pde"]["PV"] - r["mc"]["PV"]) < 3 * r["mc"]["se"] + 1e-5
    if card.startswith("cir"):
        drawn = js.run({"x": {"do": "book", "deck": text, "points": 121}})["x"]["legs"]["C"]["Gamma"]
        assert abs(drawn[0] - drawn[1]) < 0.02 * max(drawn)    # no spike beside r = 0
    if card.startswith("cir"):    # no closed form, so its Greeks are held against differences of the price
        deck = f.parse(text)
        m, g = deck["model"], deck["legs"][1]
        for key, name, h in (("r0", "Rho", 1e-4), ("sigma", "Vega", 1e-4)):
            up, dn = (f.pde({**m, key: m[key] + s * h}, g)["PV"] for s in (1, -1))
            assert f.pde(m, g)[name] == pytest.approx((up - dn) / (2 * h), rel=2e-3), name


def test_early_exercise_is_worth_something_and_nothing_where_it_should_not_be():
    r = book(GBM.replace("q=0.02", "q=0") + "A 1 put K=100 T=1 ex=american\nB 1 put K=100 T=1 ex=bermudan dates=4\nC 1 put K=100 T=1\nD 1 call K=100 T=1 ex=american\nE 1 call K=100 T=1")["legs"]
    assert r["A"]["pde"]["PV"] > r["B"]["pde"]["PV"] + 1e-3 > r["C"]["pde"]["PV"] + 2e-3
    assert r["D"]["pde"]["PV"] == pytest.approx(r["E"]["pde"]["PV"], abs=1e-9)
    t, s = np.array(r["A"]["pde"]["boundary"]).T
    assert (np.diff(s) >= -1e-9).all() and s[-1] < 100 and r["A"]["pde"]["PV"] >= 0


@pytest.mark.parametrize("leg", ["digital-call K=100 T=0.5", "call K=100 T=0.5 barrier=down-out B=95"])
def test_gamma_does_not_oscillate(leg):
    deck = f.parse(GBM + "A 1 " + leg)
    r = f.pde1d(deck["model"], deck["legs"][0], 400, 50, surface=True)
    x, V = r["x"], r["V"][-1]
    S = np.exp(x)
    gamma = np.gradient(np.gradient(V, S), S)[4:-4]
    gamma = gamma[np.abs(gamma) > 1e-6 * np.abs(gamma).max()]
    assert np.sum(np.diff(np.sign(np.diff(gamma))) != 0) <= 4    # a few smooth humps, not a sawtooth


@pytest.mark.parametrize("model", ["gbm", "cev", "heston", "vasicek", "cir"])
def test_the_forward_density_keeps_its_mass_and_its_sign(model):
    card = MODELS.get(model) or f".model {model} r0=0.03 kappa=0.5 theta=0.05 sigma={0.01 if model == 'vasicek' else 0.08}\n"
    text = card + ("A 1 call K=100 T=1" if model in MODELS else "A 1 zcb T=1")
    r = f.fokker_planck(f.parse(text)["model"], 1.0)
    b = js.run({"x": {"do": "forward", "deck": text, "T": 1}})["x"]
    for mass, low in ((r["mass_error"], r["lowest"]), (b["mass_error"], b["lowest"])):
        assert mass < 1e-6 and low >= -1e-12
    assert np.allclose(b["p"], r["p"], atol=1e-9 * r["p"].max())


@pytest.mark.parametrize("model", ["gbm", "cev", "heston"])
def test_paths_and_the_forward_equation_have_one_distribution(model):
    m = f.parse(MODELS[model] + "A 1 call K=100 T=1")["model"]
    x = np.sort(np.log(f.simulate(m, np.linspace(0, 1, 65), f.Draws(65536, 1))["S"][-1]))
    r = f.fokker_planck(m, 1.0)
    cdf = np.interp(x, np.r_[r["x"] - r["h"] / 2, r["x"][-1] + r["h"] / 2], np.r_[0, np.cumsum(r["p"]) * r["h"]])
    n = len(x)
    assert max(np.max(np.arange(1, n + 1) / n - cdf), np.max(cdf - np.arange(n) / n)) < 1e-2


def test_hedging_error_shrinks_with_every_refinement():
    text = GBM + "A 1 call K=100 T=1\n.hedge n=12,52,252,1008 cost=0"
    runs = f.hedge(f.parse(text))["runs"]
    sd = [r["sd"] for r in runs]
    assert all(b < a for a, b in zip(sd, sd[1:]))
    assert sd[0] / sd[-1] == pytest.approx(math.sqrt(1008 / 12), rel=0.15)    # it falls as 1/sqrt(n)
    assert all(abs(r["mean"]) < 4 * r["sd"] / math.sqrt(len(r["pnl"])) + 0.01 for r in runs)
    assert np.allclose([r["sd"] for r in js.run({"x": {"do": "hedge", "deck": text}})["x"]], sd, rtol=1e-9)
    dear = f.hedge(f.parse(text.replace("cost=0", "cost=0.002")))["runs"]
    assert dear[-1]["mean"] < dear[0]["mean"] < 0    # costs eat more the more often one trades


def quotes(vol, kind):
    lines = [f".quote {T} {K} {vol(K, T)!r}" for T in (0.25, 0.5, 1.0, 2.0) for K in (80, 90, 100, 110, 120)]
    return ".model gbm S0=100 r=0.02 q=0.01 sigma=0.2\n" + "\n".join(lines) + f"\n.calibrate {kind}"


@pytest.mark.parametrize("kind", ["heston", "sabr"])
def test_calibration_recovers_a_noise_free_surface(kind):
    truth = (0.05, 2.0, 0.06, 0.6, -0.6)
    if kind == "heston":
        text = quotes(lambda K, T: float(f.heston_iv(truth, 100.0, K, T, 0.02, 0.01)[0]), kind)
    else:
        text = quotes(lambda K, T: float(f.k.hagan(K, 100 * math.exp(0.01 * T), T, 2.0, 0.5, -0.3, 0.6)[0]), kind + " beta=0.5")
    for r in (f.calibrate(f.parse(text)), js.run({"x": {"do": "calibrate", "deck": text}})["x"]):
        assert r["rms_bps"] < 2 and not r["warnings"]
    if kind == "heston":
        assert np.allclose(f.calibrate(f.parse(text))["params"][None], truth, rtol=1e-3)


def test_arbitrage_is_named():
    text = (js.ROOT / "examples" / "files" / "calibrate_svi" / "calibrate_svi.deck").read_text()
    for r in (f.calibrate(f.parse(text)), js.run({"x": {"do": "calibrate", "deck": text}})["x"]):
        assert any("calendar arbitrage between T=0.5 and T=1" in w for w in r["warnings"])
    spike = quotes(lambda K, T: {80: 0.6, 90: 0.2, 100: 0.2, 110: 0.2, 120: 0.6}[K], "svi")
    assert any("butterfly arbitrage" in w for w in f.calibrate(f.parse(spike))["warnings"])


def test_implied_volatility_round_trip():
    args, vols = [], []
    for K in (40, 70, 95, 100, 130, 250):
        for T in (0.02, 0.5, 5.0):
            for s in (0.05, 0.2, 0.9):
                for phi in (1.0, -1.0):
                    p = float(f.k.bs(100.0, K, T, 0.03, 0.01, s, phi)[0])
                    F, D = 100 * math.exp(0.02 * T), math.exp(-0.03 * T)
                    if p - max(phi * D * (F - K), 0) > 1e-4:    # below that, rounding in the price itself moves the volatility
                        args.append([p, 100.0, K, T, 0.03, 0.01, phi])
                        vols.append(s)
    assert len(vols) > 50
    for got in ([f.implied_vol(*a) for a in args], js.run({"x": {"do": "iv", "args": args}})["x"]):
        again = np.array([float(f.k.bs(a[1], a[2], a[3], a[4], a[5], s, a[6])[0]) for a, s in zip(args, got)])
        assert np.abs(again - np.array([a[0] for a in args])).max() < 1e-12
        assert np.abs(np.array(got) - vols).max() < 1e-10
    with pytest.raises(f.Refused, match="no implied volatility"):
        f.implied_vol(120.0, 100.0, 100.0, 1.0, 0.03, 0.01, 1.0)


def test_dupire_gives_back_the_volatility_that_made_the_surface():
    quiet = f.parse(MODELS["merton"].replace("lambda=0.5", "lambda=0") + "A 1 call K=100 T=1")["model"]
    assert f.local_vol(quiet, 110.0, 1.0) == pytest.approx(0.2, abs=1e-8)
    # Under Heston it is the variance expected at that spot, so near T = 0 it is v0 at the money.
    h = f.parse(MODELS["heston"] + "A 1 call K=100 T=1")["model"]
    assert f.local_vol(h, 100.0, 0.02) == pytest.approx(0.2, abs=0.01)
    assert f.local_vol(h, 80.0, 0.5) > f.local_vol(h, 100.0, 0.5) > f.local_vol(h, 115.0, 0.5)


def test_paths_reweighted_to_two_given_marginals():
    m = f.parse(GBM + "A 1 call K=100 T=1")["model"]
    S = f.simulate(m, np.array([0.0, 0.5, 1.0]), f.Draws(65536, 1))["S"]
    cdfs = [lambda s, t=t: stats.norm.cdf((math.log(s / 100) - (0.03 - 0.5 * 0.25**2) * t) / (0.25 * math.sqrt(t))) for t in (0.5, 1.0)]    # the same drift, a higher volatility
    w = f.reweight([S[1], S[2]], cdfs)
    assert w.min() > 0 and w.sum() == pytest.approx(1, abs=1e-12)
    for t, s in ((0.5, S[1]), (1.0, S[2])):
        want = float(f.k.bs(100.0, 105.0, t, 0.05, 0.02, 0.25, 1.0)[0])
        assert math.exp(-0.05 * t) * float(w @ np.maximum(s - 105, 0)) == pytest.approx(want, rel=0.02)


def without_paths(m, g):
    """Every Greek as a central difference: of Fourier prices under Heston, of the PDE's own Greeks under CEV."""
    if m["kind"] == "cev":
        e, s = 2e-3, m["sigma"]
        lo, mid, hi = (f.pde1d({**m, "sigma": s + d}, g, 1600, 800) for d in (-e, 0, e))
        return {**mid, "Vanna": (hi["Delta"] - lo["Delta"]) / (2 * e), "Volga": (hi["Vega"] - lo["Vega"]) / (2 * e)}
    S, s = m["S0"], math.sqrt(m["v0"])
    a, b = 2e-3 * S, 1e-2 * s
    V = {(i, j): f.closed({**m, "S0": S + i * a, "v0": (s + j * b) ** 2}, g)["PV"] for i in (-1, 0, 1) for j in (-1, 0, 1)}
    return {"Delta": (V[1, 0] - V[-1, 0]) / (2 * a), "Gamma": (V[1, 0] - 2 * V[0, 0] + V[-1, 0]) / a**2, "Vega": (V[0, 1] - V[0, -1]) / (2 * b),
            "Vanna": (V[1, 1] - V[1, -1] - V[-1, 1] + V[-1, -1]) / (4 * a * b), "Volga": (V[0, 1] - 2 * V[0, 0] + V[0, -1]) / b**2}


@pytest.mark.parametrize("model", ["cev", "heston"])
def test_simulated_second_order_greeks_beyond_gbm(model):
    text = MODELS[model] + "A 1 call K=100 T=1\nB 1 put K=90 T=0.5\nC 1 digital-call K=110 T=1\nD 1 digital-put K=95 T=0.5\n.mc paths=65536 steps=64"
    deck = f.parse(text)
    ours, theirs = f.monte_carlo(deck)["legs"], js.run({"x": {"do": "price", "deck": text}})["x"]["legs"]
    for g in deck["legs"]:
        got, want = ours[g["name"]], without_paths(deck["model"], g)
        size = {"Vanna": abs(want["Delta"]) + abs(want["Vanna"]), "Volga": abs(want["Vega"]) + abs(want["Volga"])}
        for n in ("Delta", "Gamma", "Vega", "Vanna", "Volga"):
            assert abs(got[n] - want[n]) < 3 * got[n + "_se"] + 5e-3 * size.get(n, abs(want[n])), (g["name"], n)
            assert theirs[g["name"]]["mc"][n] == pytest.approx(got[n], rel=1e-7, abs=1e-9)


@pytest.mark.parametrize("card, K", [(".model gbm S0=100 r=0.05 q=0.02 sigma=0.2", 90), (".model cev S0=100 r=0.05 q=0 sigma=0.25 beta=0.5", 90),
                                     (".model heston S0=100 r=0.05 q=0.01 v0=0.04 kappa=1.5 theta=0.05 xi=0.5 rho=-0.7", 100),
                                     (".model merton S0=100 r=0.05 q=0.02 sigma=0.2 lambda=0.5 muJ=-0.1 sigmaJ=0.15", 100), (".model kou S0=100 r=0.05 q=0.02 sigma=0.2 lambda=0.5 p=0.4 eta1=10 eta2=5", 100)])
def test_the_fitted_exercise_rule_is_nearly_the_best_one_and_never_better(card, K):
    deck = f.parse(f"{card}\nA 1 put K={K} T=1 ex=bermudan dates=50")
    m, g = deck["model"], deck["legs"][0]
    best = (f.pde2d(m, g, nt=200) if m["kind"] == "heston" else f.pde1d(m, g))["PV"]
    got = np.array([f.lsm(m, g, 64, 65536, seed)["PV"] for seed in range(1, 7)])
    se = got.std(ddof=1) / math.sqrt(len(got))
    assert -1e-3 * best < got.mean() - best < 3 * se + 1e-4 * best
    ours = js.run({"x": {"do": "price", "deck": f"{card}\nA 1 put K={K} T=1 ex=bermudan dates=50\n.mc paths=65536 steps=64 seed=1"}})["x"]["legs"]["A"]["mc"]["PV"]
    assert ours == pytest.approx(got[0], rel=2e-4)    # the regressions are solved by different routines


@pytest.mark.parametrize("model", ["gbm", "cev", "heston", "merton"])
def test_a_reweighted_book_is_black_scholes_where_only_the_end_matters(model):
    text = MODELS[model] + "C 1 call K=105 T=1\nP 1 put K=95 T=0.5\nG 1 asian-call K=100 T=1 obs=4\n"
    deck, vol, t = f.parse(text), 0.18, [i / 16 for i in range(17)]
    m, dr = deck["model"], f.Draws(65536, 1)
    got = f.reweighted(deck, f.simulate(m, np.array(t), dr), dr, vol)
    assert abs(got["drift"]) < 5e-4 and 0.5 * 65536 < got["effective"] < 65536
    bs = f.parse(f".model gbm S0=100 r={m['r']} q={m['q']} sigma={vol}\nA 1 call K=100 T=1")["model"]
    for g in deck["legs"][:2]:
        assert got["legs"][g["name"]]["PV"] == pytest.approx(f.closed(bs, g)["PV"], abs=5e-4 * 100), g["name"]
    theirs = js.run({"x": {"do": "reweighted", "deck": text, "t": t, "vol": vol, "n": 65536}})["x"]
    for name, leg in got["legs"].items():
        assert theirs["legs"][name]["PV"] == pytest.approx(leg["PV"], rel=1e-9) and theirs["legs"][name]["before"] == pytest.approx(leg["before"], rel=1e-9)
    assert theirs["effective"] == pytest.approx(got["effective"], rel=1e-9)


def test_value_at_risk_of_a_short_put():
    r = book(GBM + "A -1 put K=100 T=1\n.mc paths=262144 steps=4")    # the loss is counted from today's value of the book
    ST = 100 * math.exp((0.03 - 0.02) + 0.2 * stats.norm.ppf(0.01))
    assert r["mc"]["VaR99"] == pytest.approx(math.exp(-0.05) * (100 - ST) - r["legs"]["A"]["closed"]["PV"], rel=5e-3)
    assert r["mc"]["CVaR99"] > r["mc"]["VaR99"]


# beta, sigma, T: from hardly any path at zero to more than half of them.
AT_ZERO = [(0.05, 0.4, 2), (0.1, 0.8, 2), (0.3, 0.25, 1), (0.3, 0.8, 2), (0.5, 0.8, 5), (0.7, 0.8, 5)]


def cev_law(m, T):
    """CEV with zero absorbing: P(S_T = 0), and the prices of a leg from the noncentral chi-square distribution."""
    nu, e = 0.5 / (1 - m["beta"]), 2 * (m["r"] - m["q"]) * (m["beta"] - 1)
    lam, F = 2 * nu * nu / (m["sigma"] ** 2 * (math.expm1(e * T) / e if e else T)), m["S0"] * math.exp((m["r"] - m["q"]) * T)

    def price(kind, K):
        y = lam * (K / F) ** (1 / nu)
        above, share = stats.ncx2.cdf(2 * lam, 2 * nu, 2 * y), stats.ncx2.sf(2 * y, 2 * nu + 2, 2 * lam)
        return math.exp(-m["r"] * T) * {"call": F * share - K * above, "put": K * (1 - above) - F * (1 - share), "digital-put": 1 - above}[kind]
    return special.gammaincc(nu, lam), price


@pytest.mark.parametrize("beta, sigma, T", AT_ZERO)
def test_cev_is_right_when_paths_reach_zero(beta, sigma, T):
    text = f".model cev S0=100 r=0.05 q=0.02 sigma={sigma} beta={beta}\nC 1 call K=100 T={T}\nL 1 put K=60 T={T}\nH 1 call K=140 T={T}\nD 1 digital-put K=60 T={T}\n"
    deck = f.parse(text)
    m, (gone, price) = deck["model"], cev_law(deck["model"], T)
    drift, se = f.monte_carlo(deck)["martingale"]
    assert abs(drift) < 4 * se < 0.01
    ends = f.simulate(m, np.linspace(0, T, 65), f.Draws(65536, 1))["S"][-1]
    assert np.mean(ends < 1e-6 * 100) == pytest.approx(gone, abs=5e-3)
    out, fp = f.price(deck), f.fokker_planck(m, T)
    theirs = js.run({"x": {"do": "price", "deck": text}, "fp": {"do": "forward", "deck": text, "T": T}})
    assert fp["zero"] == pytest.approx(gone, abs=3e-3) and fp["mass_error"] < 1e-6 and fp["lowest"] >= -1e-12
    assert theirs["fp"]["zero"] == pytest.approx(fp["zero"], abs=1e-9)
    for g in deck["legs"]:
        want, r, size = price(g["kind"], g["K"]), out["legs"][g["name"]], 1 if g["kind"].startswith("digital") else 100
        assert abs(r["pde"]["PV"] - want) < 5e-4, g["name"]
        assert abs(r["mc"]["PV"] - want) < 3 * r["mc"]["se"] + 1.5e-3 * size, g["name"]
        for name, v in r["mc"].items():
            assert theirs["x"]["legs"][g["name"]]["mc"][name] == pytest.approx(v, rel=1e-7, abs=1e-9), (g["name"], name)


@pytest.mark.parametrize("beta, sigma, T", AT_ZERO)
def test_cev_greeks_when_paths_reach_zero(beta, sigma, T):
    text = f".model cev S0=100 r=0.05 q=0.02 sigma={sigma} beta={beta}\nC 1 call K=100 T={T}\nP 1 put K=80 T={T}\n"
    deck = f.parse(text)
    m, got = deck["model"], f.monte_carlo(deck)["legs"]
    for g in deck["legs"]:
        # S0 moves with the noise of dS held still, so sigma, which is quoted at S0, moves with it.
        V = lambda x, y: cev_law({**m, "S0": x, "sigma": y * (x / 100) ** (beta - 1)}, T)[1](g["kind"], g["K"])
        a, b = 0.5, 0.005 * sigma
        want = {"Delta": (V(100 + a, sigma) - V(100 - a, sigma)) / (2 * a), "Gamma": (V(100 + a, sigma) - 2 * V(100, sigma) + V(100 - a, sigma)) / a**2, "Vega": (V(100, sigma + b) - V(100, sigma - b)) / (2 * b)}
        for name, v in want.items():
            r = got[g["name"]]
            assert r[name + "_se"] < {"Delta": 0.01, "Gamma": 0.12, "Vega": 0.01}[name] * abs(v), (g["name"], name, r[name + "_se"], v)
            assert abs(r[name] - v) < 4 * r[name + "_se"] + 0.01 * abs(v) + {"Delta": 2e-3, "Gamma": 2e-5, "Vega": 0.1}[name], (g["name"], name, r[name], v)


def test_a_formula_for_the_price_alone_leaves_the_greeks_to_the_pde():
    text = ".model heston S0=100 r=0.03 q=0.01 v0=0.04 kappa=1.5 theta=0.05 xi=0.5 rho=-0.7\nD 2 digital-call K=100 T=1\n.mc paths=512 steps=4"
    for out in (book(text), js.run({"x": {"do": "price", "deck": text}})["x"]):
        leg = out["legs"]["D"]
        assert leg["best"]["PV"] == leg["closed"]["PV"]
        for n in ("Delta", "Gamma", "Vega", "Theta", "Rho"):
            assert leg["best"][n] == leg["pde"][n] and out["total"][n] == pytest.approx(2 * leg["pde"][n])
    frame = js.run({"x": {"do": "frames", "decks": [text]}})["x"][0]    # and so while a leg is dragged, in the table and in the diagram
    x, curves = np.array(frame["book"]["x"]), frame["book"]["legs"]["D"]
    for n in ("Delta", "Gamma", "Vega", "Theta", "Rho"):    # from a much coarser grid
        assert frame["legs"]["D"][n] == pytest.approx(leg["pde"][n], rel=0.04), n
        assert np.interp(100, x, np.array(curves[n], float)) == pytest.approx(leg["pde"][n], rel=0.04), n


def test_a_finer_grid_does_not_spoil_cev_prices_at_zero():
    """The variance of log S has no bound at zero: rounding there once put this price 0.48 out on 3,200 nodes."""
    text = ".model cev S0=100 r=0.05 q=0.02 sigma=0.8 beta=0.1\nP 1 put K=60 T=2\n.pde nx=3200 nt=400\n.mc paths=512 steps=4"
    want = cev_law(f.parse(text)["model"], 2)[1]("put", 60)
    for legs in (book(text)["legs"], js.run({"x": {"do": "price", "deck": text}})["x"]["legs"]):
        assert legs["P"]["pde"]["PV"] == pytest.approx(want, abs=5e-4)


@pytest.mark.parametrize("beta, sigma, T", [*AT_ZERO, (0.8, 0.3, 1)])
def test_cev_vanna_and_volga_by_pde_match_the_exact_law(beta, sigma, T):
    text = f".model cev S0=100 r=0.05 q=0.02 sigma={sigma} beta={beta}\nC 1 call K=100 T={T}\nP 1 put K=80 T={T}\nI 1 put K=100 B=60 barrier=down-in T={T}\nO 1 put K=100 B=60 barrier=down-out T={T}\nV 1 put K=100 T={T}\n.mc paths=512 steps=4"
    deck, theirs = f.parse(text), js.run({"x": {"do": "price", "deck": text}})["x"]["legs"]
    m, got = deck["model"], {g["name"]: f.price(deck)["legs"][g["name"]] for g in deck["legs"]}
    for g in deck["legs"][:2]:
        V = lambda x, y: cev_law({**m, "S0": x, "sigma": y * (x / 100) ** (beta - 1)}, T)[1](g["kind"], g["K"])
        r = got[g["name"]]

        def fd(a, b):
            return ((V(100 + a, sigma + b) - V(100 + a, sigma - b) - V(100 - a, sigma + b) + V(100 - a, sigma - b)) / (4 * a * b),
                    (V(100, sigma + b) - 2 * V(100, sigma) + V(100, sigma - b)) / b**2)
        coarse, fine = fd(0.05, 0.001 * sigma), fd(0.025, 0.0005 * sigma)
        want = {"Vanna": (4 * fine[0] - coarse[0]) / 3, "Volga": (4 * fine[1] - coarse[1]) / 3}
        assert abs(r["best"]["Vanna"] - want["Vanna"]) < 1e-5, (g["name"], r["best"]["Vanna"], want["Vanna"])
        assert abs(r["best"]["Volga"] - want["Volga"]) < 2e-3, (g["name"], r["best"]["Volga"], want["Volga"])
    for name in ("Vanna", "Volga"):
        assert got["I"]["pde"][name] + got["O"]["pde"][name] == pytest.approx(got["V"]["pde"][name], rel=1e-9)
        for leg in got:
            assert theirs[leg]["pde"][name] == pytest.approx(got[leg]["pde"][name], rel=1e-7, abs=1e-7), (leg, name)


def test_vanna_and_volga_of_cev_barriers_and_early_exercise_are_what_revaluing_gives():
    deck = f.parse(MODELS["cev"] + "O 1 call K=100 T=1 barrier=up-out B=130 rebate=2\nA 1 put K=105 T=1 ex=american\nB 1 put K=105 T=1 ex=bermudan dates=4\n")
    m, e = deck["model"], 2e-3
    for g in deck["legs"]:
        mid, (up, dn) = f.pde(m, g), (f.pde(m | {"sigma": m["sigma"] + s}, g) for s in (e, -e))
        assert mid["Vanna"] == pytest.approx((up["Delta"] - dn["Delta"]) / (2 * e), rel=2e-2 if g["ex"] == "bermudan" else 5e-3), g["name"]    # exercise dates fall between nodes
        if g["ex"] == "european":
            assert mid["Volga"] == pytest.approx((up["Vega"] - dn["Vega"]) / (2 * e), rel=5e-3), g["name"]
        else:
            assert "Volga" not in mid


def test_cev_vanna_and_volga_against_quantlib():
    """QuantLib's CEV engine gives NPV only, and only for r = q. Vanna and Volga are finite differences of that price."""
    ql = pytest.importorskip("QuantLib")
    for beta, sigma, T in [(0.1, 0.4, 1), (0.3, 0.6, 1), (0.5, 0.8, 2), (0.5, 0.2, 1)]:
        days, m = int(round(T * 365)), {"kind": "cev", "S0": 100.0, "r": 0.03, "q": 0.03, "sigma": sigma, "beta": beta}
        T = days / 365
        for side, K in (("call", 100.0), ("put", 70.0)):
            def price(S, sig):    # sig is quoted at 100, so the CEV coefficient stays put when S moves
                engine = ql.AnalyticCEVEngine(S, sig * 100 ** (1 - beta), beta, oracle.curve(0.03))
                return oracle.priced(ql.VanillaOption(ql.PlainVanillaPayoff(oracle.SIDE[side], K), oracle.european(days)), engine)["PV"]
            a, b = 0.05, 0.001 * sigma
            vanna = (price(100 + a, sigma + b) - price(100 + a, sigma - b) - price(100 - a, sigma + b) + price(100 - a, sigma - b)) / (4 * a * b)
            volga = (price(100, sigma + b) - 2 * price(100, sigma) + price(100, sigma - b)) / b**2
            got = f.pde(m, {"kind": side, "K": K, "T": T, "ex": "european", "name": "A"})
            assert abs(got["Vanna"] - vanna) < 1e-5 and abs(got["Volga"] - volga) < 1e-3, (beta, side, got["Vanna"], vanna, got["Volga"], volga)


def test_quantlib_agrees_about_cev_at_zero():
    ql = pytest.importorskip("QuantLib")
    import oracle
    for beta, sigma, T in [(0.1, 0.4, 1), (0.3, 0.6, 1), (0.5, 0.8, 2)]:    # r = q: QuantLib's formula has no drift
        text = f".model cev S0=100 r=0.03 q=0.03 sigma={sigma} beta={beta}\nC 1 call K=100 T={T}\nP 1 put K=70 T={T}\n"
        engine = ql.AnalyticCEVEngine(100, sigma * 100 ** (1 - beta), beta, oracle.curve(0.03))
        for g, r in zip(f.parse(text)["legs"], book(text)["legs"].values()):
            want = oracle.priced(ql.VanillaOption(ql.PlainVanillaPayoff(oracle.SIDE[g["kind"]], g["K"]), oracle.european(365 * T)), engine)["PV"]
            assert abs(r["pde"]["PV"] - want) < 0.05 and abs(r["mc"]["PV"] - want) < 3 * r["mc"]["se"] + 0.15, (beta, g["name"])


@pytest.mark.parametrize("beta, sigma, T", AT_ZERO[:4])
def test_cev_barriers_and_early_exercise_when_paths_reach_zero(beta, sigma, T):
    text = f".model cev S0=100 r=0.05 q=0.02 sigma={sigma} beta={beta}\n" + f"I 1 put K=100 B=60 barrier=down-in T={T}\nO 1 put K=100 B=130 barrier=up-out T={T}\nA 1 put K=100 T={T} ex=bermudan dates=50\n"
    for name, r in book(text)["legs"].items():
        low = 5e-3 * r["pde"]["PV"] if name == "A" else 0    # the exercise rule is a slightly low estimate
        assert -low - 3 * r["mc"]["se"] - 0.1 < r["mc"]["PV"] - r["pde"]["PV"] < 3 * r["mc"]["se"] + 0.1, (name, r)
