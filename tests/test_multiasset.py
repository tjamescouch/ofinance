"""Early exercise and cross-Greeks on several assets, against QuantLib, quadrature, closed forms, the other engine and WebGPU."""
import math
import os

import numpy as np
import pytest
import QuantLib as ql

import chrome
import js
import lattice
import ofinance as f
import oracle

S, Q, V = (100, 95, 105), (0.02, 0.0, 0.03), (0.2, 0.3, 0.25)
CORR = np.array([[1, 0.5, 0.2], [0.5, 1, -0.1], [0.2, -0.1, 1]])
BERM = {"T": 1, "ex": "bermudan", "dates": 4}
LEGS = {    # what the claim is, how many assets, and the widest gap between its bounds, as a share of its value
    "best_call": ({"kind": "bestof-call", "K": 105, **BERM}, 3, 0.012), "worst_put": ({"kind": "worstof-put", "K": 100, **BERM}, 3, 0.02),
    "worst_call": ({"kind": "worstof-call", "K": 90, **BERM}, 3, 0.08), "basket_put": ({"kind": "basket-put", "K": 300, **BERM}, 3, 0.02),
    "geometric_put": ({"kind": "basket-put", "avg": "geom", "K": 100, **BERM}, 3, 0.004),
    "range": ({"kind": "range-accrual", "T": 1, "obs": 8, "dates": 4, "lo": 70, "hi": 140, "coupon": 0.12, "ex": "bermudan"}, 3, 0.001),
    "autocall": ({"kind": "autocall", "T": 2, "dates": 4, "K": 100, "trigger": 105, "protect": 60, "coupon": 0.12, "ex": "bermudan"}, 2, 0.001),
    "plain_autocall": ({"kind": "autocall", "T": 2, "dates": 4, "K": 100, "trigger": 100, "protect": 60, "coupon": 0.12}, 2, None),
    "european_best_put": ({"kind": "bestof-put", "K": 110, "T": 1}, 3, None), "european_basket_call": ({"kind": "basket-call", "K": 300, "T": 1}, 3, None),
    "european_worst_call": ({"kind": "worstof-call", "K": 90, "T": 1}, 3, None)}


def card(S, q, s, corr, r=0.05, w=None, paths=65536):
    n, d = "ABCDEFGH", len(S)
    return f".model basket r={r}\n.mc paths={paths}\n" + "".join(f".asset {n[i]} S0={S[i]!r} q={q[i]!r} sigma={s[i]!r} w={(w or [1] * d)[i]!r}\n" for i in range(d)) \
        + "".join(f".corr {n[i]} {n[j]} {float(corr[i][j])!r}\n" for i in range(d) for j in range(i) if corr[i][j])


def line(leg):
    return f"X 1 {leg['kind']} " + " ".join(f"{k}={v}" for k, v in leg.items() if k != "kind")


def solve(text):
    return f.monte_carlo(f.parse(text))["legs"]["X"]


def close(got, want, share):
    """Every Greek within four standard errors and a share of the largest of its kind."""
    for name, part in share.items():
        a, b, se = np.array(got["cross"][name]), np.array(want[name]), np.array(got["cross"][name + "_se"])
        assert (np.abs(a - b) <= 4 * se + part * np.abs(b).max()).all(), (name, a, b, se)


@pytest.mark.parametrize("name", LEGS)
def test_prices_bounds_and_cross_greeks_against_quadrature(name):
    leg, d, gap = LEGS[name]
    at = (S[:d], Q[:d], V[:d], CORR[:d, :d])
    got, want = solve(card(*at) + line(leg)), lattice.greeks(*at, 0.05, leg, **({"n": 400, "shifts": 2} if d == 2 else {"n": 70, "shifts": 2}))
    slack = 4 * got["se"] + 1e-4 * want["PV"]    # the last is the grid's own error
    if gap is None:
        assert got["PV"] == pytest.approx(want["PV"], abs=slack) and "upper" not in got
    else:
        assert got["lower"] - slack <= want["PV"] <= got["upper"] + slack
        assert 0 <= got["upper"] - got["lower"] <= gap * want["PV"]
        assert got["PV"] == got["lower" if leg["kind"] not in f.NOTES else "upper"]    # what the fitted rule earns its owner, or costs its issuer
    close(got, want, {"Delta": 0.01, "Vega": 0.02, "Gamma": 0.03, "Corr": 0.02})


@pytest.mark.parametrize("kind,K", [("bestof-call", 90), ("bestof-call", 100), ("bestof-call", 110), ("worstof-put", 100), ("basket-put", 200)])
def test_two_assets_against_quantlib(kind, K):
    r, q, s, days = 0.05, 0.1, 0.2, 1095    # Broadie and Glasserman's options on the best of several, nine dates over three years
    legs = [oracle.bsm(100.0, r, q, s) for _ in range(2)]
    plain = ql.PlainVanillaPayoff(ql.Option.Call if kind.endswith("call") else ql.Option.Put, float(K))
    pay = {"best": ql.MaxBasketPayoff, "wors": ql.MinBasketPayoff}.get(kind[:4])
    pay = pay(plain) if pay else ql.AverageBasketPayoff(plain, ql.Array(2, 1.0))
    dates = [oracle.TODAY + round(days * i / 9) for i in range(1, 10)]
    option = ql.BasketOption(pay, ql.BermudanExercise(dates))
    option.setPricingEngine(ql.Fd2dBlackScholesVanillaEngine(*legs, 0.0, 200, 200, 90))
    got, want = solve(card((100, 100), (q, q), (s, s), np.eye(2), r) + f"X 1 {kind} K={K} T=3 ex=bermudan dates=9"), option.NPV()
    slack = 3 * got["se"] + 1e-3 * want    # QuantLib's grid, and its whole days
    assert got["lower"] - slack <= want <= got["upper"] + slack and got["upper"] - got["lower"] < 0.03 * want
    assert got["lower"] == pytest.approx(want, rel=5e-3)


@pytest.mark.parametrize("d", [5, 8])
def test_many_assets_against_the_one_that_a_geometric_basket_is(d):
    g = np.random.default_rng(d)
    s0, q, s = g.uniform(80, 120, d).round(1), g.uniform(0, 0.04, d).round(3), g.uniform(0.15, 0.35, d).round(3)
    A = g.normal(size=(d, 3))
    C = A @ A.T + 2 * np.eye(d)
    C = (C / np.sqrt(np.outer(np.diag(C), np.diag(C)))).round(3)
    leg = {"kind": "basket-put", "avg": "geom", "K": 100, **BERM}

    def one(S, q, s, corr, r, leg, **grid):    # the geometric mean is lognormal
        v = float(s @ corr @ s) / d**2
        return lattice.value((math.exp(np.log(S).mean()),), (r - v / 2 - float(np.mean(r - q - s * s / 2)),), (math.sqrt(v),), [[1.0]], r, leg, **grid)
    got = solve(card(s0.tolist(), q.tolist(), s.tolist(), C) + line(leg))
    want = lattice.greeks(s0, q, s, C, 0.05, leg, value=one, n=500, shifts=2)
    assert got["lower"] - 4 * got["se"] <= want["PV"] <= got["upper"] + 4 * got["se"]
    assert got["upper"] - got["lower"] < 0.01 * want["PV"] and got["lower"] == pytest.approx(want["PV"], rel=2e-3)
    close(got, want, {"Delta": 0.01, "Vega": 0.02, "Gamma": 0.02, "Corr": 0.02})


EIGHT = card([100] * 8, [0.0, 0.01, 0.02, 0.03] * 2, [0.15, 0.2, 0.25, 0.3, 0.35, 0.2, 0.25, 0.3], 0.3 + 0.7 * np.eye(8))


@pytest.mark.parametrize("leg,gap", [("bestof-call K=120 T=3 ex=bermudan dates=9", 0.02), ("worstof-put K=90 T=1 ex=bermudan dates=9", 0.02), ("basket-put K=800 T=1 ex=bermudan dates=9", 0.05),
                                     ("range-accrual T=2 obs=48 dates=8 lo=60 hi=170 coupon=0.09 ex=bermudan", 0.01), ("autocall T=3 dates=6 K=100 trigger=100 protect=60 coupon=0.1 ex=bermudan", 0.001)])
def test_the_bounds_stay_close_with_eight_assets(leg, gap):
    r = solve(EIGHT + "X 1 " + leg)
    assert -3 * r["se"] <= r["upper"] - r["lower"] <= gap * r["PV"]
    G, C = np.array(r["cross"]["Gamma"]), np.array(r["cross"]["Corr"])
    assert G.shape == C.shape == (8, 8) and (G == G.T).all() and (C == C.T).all() and np.isfinite(G).all() and np.isfinite(C).all()


def test_the_exchange_option_has_margrabes_greeks():
    at = ((100, 95), (0.02, 0.0), (0.2, 0.3), CORR[:2, :2])
    value = lambda S, q, s, corr, r, leg: f.closed({"kind": "basket", "r": r}, leg, [{"S0": S[i], "q": q[i], "sigma": s[i], "w": 1.0} for i in range(2)], corr)["PV"]
    leg = f.parse(card(*at) + "X 1 exchange T=1")["legs"][0]
    close(solve(card(*at) + "X 1 exchange T=1"), lattice.greeks(*at, 0.05, leg, h=1e-3, value=value), {"Delta": 0.01, "Vega": 0.01, "Gamma": 0.02, "Corr": 0.01})


def test_identical_assets_are_one_asset_and_have_no_cross_greeks():
    r = solve(card((100,) * 3, (0.0,) * 3, (0.2,) * 3, np.ones((3, 3))) + "X 1 worstof-put K=100 T=1 ex=bermudan dates=12")
    one = f.price(f.parse(".model gbm S0=100 r=0.05 sigma=0.2\nX 1 put K=100 T=1 ex=bermudan dates=12"))["legs"]["X"]["pde"]["PV"]
    assert "cross" not in r and r["lower"] - 4 * r["se"] <= one <= r["upper"] + 4 * r["se"] and r["lower"] == pytest.approx(one, rel=3e-3)


SMALL = card(S, Q, V, CORR, paths=4096)


def test_both_engines_give_the_same_numbers():
    jobs = {k: {"do": "price", "deck": SMALL + line(leg)} for k, (leg, _, _) in LEGS.items()}
    for name, r in js.run(jobs).items():
        mine, theirs = solve(jobs[name]["deck"]), r["legs"]["X"]["mc"]
        for key in ("PV", "se", "lower", "upper", "Delta1", "Delta3"):
            assert (key in mine) == (key in theirs)
            if key in mine:
                assert mine[key] == pytest.approx(theirs[key], rel=1e-8, abs=1e-10), (name, key)
        for key, v in mine["cross"].items():
            np.testing.assert_allclose(v, theirs["cross"][key], rtol=1e-7, atol=1e-8, err_msg=f"{name} {key}")


LOST = "w[e] = y; } }"    # where a shader stores each asset's motion; Metal's compiler once lost asset 0's on the last date
FAULTS = {"a lost store": (LOST, "if (!(e == 0u && i == N)) { w[e] = y; } } }"), "a wrong path": ("(1.0 - w) * W[a + o.y] + w", "(1.0 - w) * W[a + o.y] + 0.9 * w"), "a poor rule": ("rhs[i - 1u] = v / G", "rhs[i - 1u] = 0.9 * v / G"),
          "a wrong Gamma": ("select(y[3], y[2], e == j)", "select(y[3], 1.1 * y[2], e == j)"), "a wrong bound": ("U = max(U, SIGN * (flows + o.z - M))", "U = max(U, SIGN * (flows + o.z))")}
ONLY_TWELVE = (LOST, "if (!(e == 0u && i == N && N == 12u)) { w[e] = y; } } }")    # a fault that the startup deck, of other dates, cannot meet


def gpu(jobs, **how):
    out = chrome.run(jobs, **how)
    if not out["adapter"]:
        assert not os.environ.get("OFINANCE_REQUIRE_GPU"), "no WebGPU adapter"
        pytest.skip("no WebGPU adapter")
    return out["results"]


@pytest.mark.skipif(not chrome.find(), reason="needs Chrome")
def test_the_startup_check_passes_a_sound_gpu_and_catches_a_faulty_one():
    zero = {m: {"deck": f".model {m} r0=0 kappa=0.5 {more}sigma=0.03\n.mc paths=8192\nA 1 zcb T=5"} for m, more in {"vasicek": "theta=0.036 ", "hullwhite": ""}.items()}    # rates near zero, where a relative error says little
    out = gpu({"sound": {"fault": ["", ""]}, **zero, **{k: {"fault": v} for k, v in FAULTS.items()}})
    assert all("error" not in out[m] for m in zero), out
    assert out["sound"]["said"] == "", out["sound"]
    for name in FAULTS:
        assert out[name].get("hit") and "float64" in out[name]["said"], (name, out[name])


@pytest.mark.skipif(not chrome.find(), reason="needs Chrome")
@pytest.mark.parametrize("fault,said", [(FAULTS["a lost store"], "WebGPU is off, because it failed its check against float64"), (ONLY_TWELVE, "of 512 paths replayed in float64 came out different")])
def test_the_page_drops_a_faulty_gpu_and_says_so(fault, said):
    decks = {k: SMALL + "X 1 " + leg for k, leg in {"twelve": "worstof-put K=100 T=1 ex=bermudan dates=12", "four": "worstof-put K=100 T=1 ex=bermudan dates=4"}.items()}
    out = gpu({k: {"deck": t} for k, t in decks.items()}, page="fault.html", faults={"viewer/gpu_multiasset.mjs": fault})
    everywhere = fault is not ONLY_TWELVE
    for name, r in out.items():
        assert f"{solve(decks[name])['PV']:.6g}"[:6] in r["table"]    # float64's price, or WebGPU's where that is sound
        if everywhere or name == "twelve":
            assert said in r["notices"] and "priced in float64 on the CPU" in r["notices"] and "several assets: float64 CPU" in r["ledger"], (name, r)
            assert ("paths were drawn in float64" in r["notices"]) == everywhere
        else:
            assert "WebGPU" not in r["notices"] and "several assets: WebGPU" in r["ledger"], (name, r)


@pytest.mark.skipif(not chrome.find(), reason="needs Chrome")
def test_webgpu_gives_float64s_prices_bounds_and_greeks():
    decks = {k: SMALL + line(leg) for k, (leg, _, _) in LEGS.items() if k not in ("european_basket_call", "worst_call")}
    decks["eight"] = EIGHT.replace("65536", "8192") + "X 1 basket-put K=800 T=1 ex=bermudan dates=4\nR 1 range-accrual T=1 obs=16 dates=4 lo=60 hi=170 coupon=0.09 ex=bermudan"    # 16 dates and 8 assets: the longest array of motions a shader keeps
    for name, r in gpu({k: {"deck": t, "several": True} for k, t in decks.items()}).items():
        assert "error" not in r, (name, r)
        for leg in r["legs"].values():
            a, b = leg["gpu"], leg["cpu"]
            for key in ("PV", "lower", "upper"):
                assert (key in a) == (key in b) and (key not in a or a[key] == pytest.approx(b[key], rel=5e-5)), (name, key)
            for key in ("Delta", "Vega", "Gamma", "Corr"):
                x, y, se = (np.array(v) for v in (a["cross"][key], b["cross"][key], b["cross"][key + "_se"]))
                assert (np.abs(x - y) <= 0.05 * se + 1e-3 * np.abs(y).max()).all(), (name, key, x, y)
