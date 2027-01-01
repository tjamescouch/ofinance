"""The corpus: seeded random decks, each with QuantLib's own price for every leg. Only tests import QuantLib."""
from __future__ import annotations

import math

import numpy as np
import QuantLib as ql

TODAY = ql.Date(15, 1, 2025)
ql.Settings.instance().evaluationDate = TODAY
DC = ql.Actual365Fixed()
SIDE = {"call": ql.Option.Call, "put": ql.Option.Put}


def curve(r: float):
    return ql.YieldTermStructureHandle(ql.FlatForward(TODAY, r, DC))


def heston_theta_rho(m: dict, side: str, K: float, days: int) -> tuple[float, float, float]:
    """PV, calendar Theta and Rho of a European Heston option, from QuantLib's analytic engine. That engine gives NPV only:
    Theta is a fourth-order difference over one day, Rho a central difference over 1e-5 of the rate."""
    def pv(d, r):
        model = ql.HestonModel(ql.HestonProcess(curve(r), curve(m["q"]), quote(m["S0"]), m["v0"], m["kappa"], m["theta"], m["xi"], m["rho"]))
        return priced(ql.VanillaOption(ql.PlainVanillaPayoff(SIDE[side], K), european(d)), ql.AnalyticHestonEngine(model, 1e-12, 200000))["PV"]
    r, h, e = m["r"], 1, 1e-5
    theta = -(-pv(days + 2, r) + 8 * pv(days + 1, r) - 8 * pv(days - 1, r) + pv(days - 2, r)) / (12 * h / 365)
    return pv(days, r), theta, (pv(days, r + e) - pv(days, r - e)) / (2 * e)


def heston_bermudan(m: dict, K: float, dates: int) -> float:
    """A put over one year of 300 days, so that 12, 25 and 50 dates fall on whole ones: every rate is scaled to QuantLib's year.
    Its finite differences on two grids, combined to cancel their leading error."""
    y = 365 / 300
    model = ql.HestonModel(ql.HestonProcess(curve(m["r"] * y), curve(m["q"] * y), quote(m["S0"]), m["v0"] * y, m["kappa"] * y, m["theta"] * y, m["xi"] * y, m["rho"]))
    option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Put, K), ql.BermudanExercise([TODAY + 300 // dates * (i + 1) for i in range(dates)]))
    coarse, fine = (priced(option, ql.FdHestonVanillaEngine(model, 100 * n, 100 * n, 40 * n, 0, ql.FdmSchemeDesc.ModifiedCraigSneyd()))["PV"] for n in (1, 2))
    return (4 * fine - coarse) / 3


def quote(x: float):
    return ql.QuoteHandle(ql.SimpleQuote(x))


def bsm(S, r, q, s):
    return ql.BlackScholesMertonProcess(quote(S), curve(q), curve(r), ql.BlackVolTermStructureHandle(ql.BlackConstantVol(TODAY, ql.NullCalendar(), s, DC)))


def priced(option, engine, greeks=False) -> dict:
    option.setPricingEngine(engine)
    out = {"PV": option.NPV()}
    if greeks:
        out.update(Delta=option.delta(), Gamma=option.gamma(), Vega=option.vega(), Theta=option.theta(), Rho=option.rho())
    return out


def european(days):
    return ql.EuropeanExercise(TODAY + days)


# Each family returns (the .model lines, {leg line: QuantLib's numbers}, which engine of ofinance answers for it).
# T is a whole number of days, so that both sides mean the same time.

def gbm_model(g):
    S, r, q, s = round(g.uniform(50, 150), 2), round(g.uniform(0, 0.09), 4), round(g.uniform(0, 0.05), 4), round(g.uniform(0.12, 0.45), 3)
    return (S, r, q, s), f".model gbm S0={S} r={r} q={q} sigma={s}"


def near(g, S, s, T):
    return round(S * math.exp(g.uniform(-1, 1) * s * math.sqrt(T)), 2)


def vanilla(g):
    (S, r, q, s), card = gbm_model(g)
    p, legs = bsm(S, r, q, s), {}
    for side in ("call", "put", "digital-call", "digital-put"):
        d = int(g.integers(30, 900))
        K = near(g, S, s, d / 365)
        way = SIDE[side.split("-")[-1]]
        pay = ql.CashOrNothingPayoff(way, K, 1.0) if "-" in side else ql.PlainVanillaPayoff(way, K)
        legs[f"1 {side} K={K} T={d / 365!r}"] = priced(ql.VanillaOption(pay, european(d)), ql.AnalyticEuropeanEngine(p), True)
    return card, legs


def barrier(g):
    (S, r, q, s), card = gbm_model(g)
    p, legs = bsm(S, r, q, s), {}
    kinds = {"up-out": ql.Barrier.UpOut, "up-in": ql.Barrier.UpIn, "down-out": ql.Barrier.DownOut, "down-in": ql.Barrier.DownIn}
    for name in g.permutation(list(kinds))[:3]:
        side, d = ("call", "put")[g.integers(2)], int(g.integers(60, 700))
        T = d / 365
        K = near(g, S, s, T)
        B = round(S * math.exp((1 if name[0] == "u" else -1) * g.uniform(0.35, 1.5) * s * math.sqrt(T)), 2)
        R = float(g.choice([0, 0, round(g.uniform(0.5, 4), 1)]))
        opt = ql.BarrierOption(kinds[name], B, R, ql.PlainVanillaPayoff(SIDE[side], K), european(d))
        legs[f"1 {side} K={K} T={T!r} barrier={name} B={B}" + (f" rebate={R}" if R else "")] = priced(opt, ql.AnalyticBarrierEngine(p))
    return card, legs


def american(g):
    (S, r, q, s), card = gbm_model(g)
    p, legs = bsm(S, r, q, s), {}
    for side in ("put", "call"):
        d = int(g.integers(60, 500))
        K = near(g, S, s, d / 365)
        opt = ql.VanillaOption(ql.PlainVanillaPayoff(SIDE[side], K), ql.AmericanExercise(TODAY, TODAY + d))
        legs[f"1 {side} K={K} T={d / 365!r} ex=american"] = priced(opt, ql.QdFpAmericanEngine(p, ql.QdFpAmericanEngine.highPrecisionScheme()))    # good to 3e-5; a finite-difference engine on 1600 x 1600 is out by up to 1.3e-3
    return card, legs


def average(g):
    (S, r, q, s), card = gbm_model(g)
    p, legs = bsm(S, r, q, s), {}
    for avg, side in (("geom", "call"), ("arith", ("call", "put")[g.integers(2)])):
        M, gap = int(g.choice([4, 6, 12])), int(g.integers(20, 45))
        d = M * gap
        K = near(g, S, s, d / 365 / 3)
        dates = [TODAY + gap * (i + 1) for i in range(M)]
        style = ql.Average.Geometric if avg == "geom" else ql.Average.Arithmetic
        opt = ql.DiscreteAveragingAsianOption(style, dates, ql.PlainVanillaPayoff(SIDE[side], K), european(d))
        # QuantLib has no formula for the arithmetic average, so its own Monte Carlo answers, with its standard error.
        engine = ql.AnalyticDiscreteGeometricAveragePriceAsianEngine(p) if avg == "geom" else ql.MCPRDiscreteArithmeticAPEngine(p, controlVariate=True, requiredSamples=60000, seed=5)
        legs[f"1 asian-{side} K={K} T={d / 365!r} obs={M} avg={avg}"] = {**priced(opt, engine), **({"se": opt.errorEstimate()} if avg == "arith" else {})}
    return card, legs


def lookback(g):
    (S, r, q, s), card = gbm_model(g)
    if abs(r - q) < 0.004:
        q = round(r + 0.01, 4)
        card = f".model gbm S0={S} r={r} q={q} sigma={s}"
    p, legs = bsm(S, r, q, s), {}
    for side in ("call", "put"):
        d = int(g.integers(60, 500))
        K = near(g, S, s, d / 365)
        fixed = ql.ContinuousFixedLookbackOption(S, ql.PlainVanillaPayoff(SIDE[side], K), european(d))
        floating = ql.ContinuousFloatingLookbackOption(S, ql.FloatingTypePayoff(SIDE[side]), european(d))
        legs[f"1 lookback-{side} K={K} T={d / 365!r}"] = priced(fixed, ql.AnalyticContinuousFixedLookbackEngine(p))
        legs[f"1 lookback-{side} T={d / 365!r}"] = priced(floating, ql.AnalyticContinuousFloatingLookbackEngine(p))
    return card, legs


def basket(g):
    S, q, s = [np.round(g.uniform(*b, 2), 4) for b in ((70, 130), (0, 0.04), (0.15, 0.4))]
    r, rho, d = round(g.uniform(0, 0.08), 4), round(g.uniform(-0.6, 0.85), 2), int(g.integers(90, 500))
    ps, T = [bsm(float(S[i]), r, float(q[i]), float(s[i])) for i in (0, 1)], d / 365
    K = round(float(S.min()) * g.uniform(0.85, 1.05), 2)
    card = f".model basket r={r}\n" + "".join(f".asset A{i} S0={S[i]} q={q[i]} sigma={s[i]}\n" for i in (0, 1)) + f".corr A0 A1 {rho}"
    pay = ql.PlainVanillaPayoff(ql.Option.Call, K)
    stulz = ql.StulzEngine(ps[0], ps[1], rho)
    KB = round(float(S.sum()) * g.uniform(0.9, 1.1), 2)
    both = ql.BasketOption(ql.AverageBasketPayoff(ql.PlainVanillaPayoff(ql.Option.Call, KB), ql.Array([1.0, 1.0])), european(d))
    return card, {
        f"1 exchange T={T!r}": priced(ql.MargrabeOption(1, 1, european(d)), ql.AnalyticEuropeanMargrabeEngine(ps[0], ps[1], rho)),
        f"1 worstof-call K={K} T={T!r}": priced(ql.BasketOption(ql.MinBasketPayoff(pay), european(d)), stulz),
        f"1 bestof-call K={K} T={T!r}": priced(ql.BasketOption(ql.MaxBasketPayoff(pay), european(d)), stulz),
        f"1 basket-call K={KB} T={T!r}": {**priced(both, ql.Fd2dBlackScholesVanillaEngine(ps[0], ps[1], rho, 200, 200, 60)), "se": 1e-3}}    # its grid is good to about that


def heston(g):
    S, r, q = round(g.uniform(60, 140), 2), round(g.uniform(0, 0.06), 4), round(g.uniform(0, 0.04), 4)
    v0, theta = np.round(g.uniform(0.02, 0.12, 2), 4)
    kappa, xi, rho = round(g.uniform(0.8, 4), 2), round(g.uniform(0.15, 0.7), 3), round(g.uniform(-0.85, 0.1), 2)
    model = ql.HestonModel(ql.HestonProcess(curve(r), curve(q), quote(S), float(v0), kappa, float(theta), xi, rho))
    legs = {}
    for side in ("call", "put"):
        d = int(g.integers(60, 700))
        K = near(g, S, math.sqrt(theta), d / 365)
        exact = priced(ql.VanillaOption(ql.PlainVanillaPayoff(SIDE[side], K), european(d)), ql.AnalyticHestonEngine(model, 1e-12, 200000))
        legs[f"1 {side} K={K} T={d / 365!r}"] = exact
    return f".model heston S0={S} r={r} q={q} v0={v0} kappa={kappa} theta={theta} xi={xi} rho={rho}", legs


def merton(g):
    S, r, q, s = round(g.uniform(60, 140), 2), round(g.uniform(0, 0.06), 4), round(g.uniform(0, 0.04), 4), round(g.uniform(0.12, 0.35), 3)
    lam, mu, sj = round(g.uniform(0.1, 1.5), 2), round(g.uniform(-0.2, 0.1), 3), round(g.uniform(0.05, 0.25), 3)
    comp, legs = math.exp(mu + sj * sj / 2) - 1, {}
    for side in ("call", "put"):
        d = int(g.integers(60, 700))
        T = d / 365
        K = near(g, S, s, T)
        pv, weight = 0.0, math.exp(-lam * T)
        for n in range(80):    # Merton's series, each term QuantLib's Black price
            F = S * math.exp((r - q - lam * comp) * T + n * (mu + sj * sj / 2))
            pv += weight * ql.blackFormula(SIDE[side], K, F, math.sqrt(s * s * T + n * sj * sj), math.exp(-r * T))
            weight *= lam * T / (n + 1)
        legs[f"1 {side} K={K} T={T!r}"] = {"PV": pv}
    return f".model merton S0={S} r={r} q={q} sigma={s} lambda={lam} muJ={mu} sigmaJ={sj}", legs


def cev(g):
    S, r = round(g.uniform(60, 140), 2), round(g.uniform(0.0, 0.06), 4)    # r = q: QuantLib's formula has no drift
    s, beta, legs = round(g.uniform(0.12, 0.35), 3), round(g.uniform(0.35, 0.95), 2), {}
    engine = ql.AnalyticCEVEngine(S, s * S ** (1 - beta), beta, curve(r))
    for side in ("call", "put"):
        d = int(g.integers(60, 500))
        K = near(g, S, s, d / 365)
        legs[f"1 {side} K={K} T={d / 365!r}"] = priced(ql.VanillaOption(ql.PlainVanillaPayoff(SIDE[side], K), european(d)), engine)
    return f".model cev S0={S} r={r} q={r} sigma={s} beta={beta}", legs


def sabr(g):
    S, r, q, beta = round(g.uniform(60, 140), 2), round(g.uniform(0, 0.06), 4), round(g.uniform(0, 0.04), 4), float(g.choice([0.3, 0.5, 0.7, 1.0]))
    alpha, rho, nu, d = round(g.uniform(0.12, 0.35) * S ** (1 - beta), 4), round(g.uniform(-0.6, 0.3), 2), round(g.uniform(0.1, 0.6), 2), int(g.integers(60, 500))
    T, legs = d / 365, {}
    F = S * math.exp((r - q) * T)
    for side in ("call", "put"):
        K = near(g, S, 0.2, T)
        vol = ql.sabrVolatility(K, F, T, alpha, beta, nu, rho)
        legs[f"1 {side} K={K} T={T!r}"] = {"PV": ql.blackFormula(SIDE[side], K, F, vol * math.sqrt(T), math.exp(-r * T))}
    return f".model sabr S0={S} r={r} q={q} alpha={alpha} beta={beta} rho={rho} nu={nu}", legs


def rates(g):
    kind = ("vasicek", "cir", "hullwhite")[g.integers(3)]
    r0, a, b = round(g.uniform(0.01, 0.07), 4), round(g.uniform(0.1, 1.2), 3), round(g.uniform(0.02, 0.07), 4)
    s = round(g.uniform(0.005, 0.02) if kind != "cir" else g.uniform(0.03, 0.12), 4)
    T, tau = round(g.uniform(0.5, 4), 2), round(g.uniform(1, 5), 2)
    if kind == "hullwhite":
        m = ql.HullWhite(ql.YieldTermStructureHandle(ql.FlatForward(TODAY, r0, DC)), a, s)
        P, card = lambda t: math.exp(-r0 * t), f".model hullwhite r0={r0} kappa={a} sigma={s}"
    else:
        m = ql.Vasicek(r0, a, b, s) if kind == "vasicek" else ql.CoxIngersollRoss(r0, b, a, s)
        P, card = lambda t: m.discountBond(0.0, t, r0), f".model {kind} r0={r0} kappa={a} theta={b} sigma={s}"
    K = round(P(T + tau) / P(T) * g.uniform(0.97, 1.03), 4)
    legs = {f"1 zcb T={T}": {"PV": P(T)}}
    for side in ("call", "put"):
        legs[f"1 bond-{side} K={K} T={T} tau={tau}"] = {"PV": m.discountBondOption(SIDE[side], K, T, T + tau)}
    return card, legs


FAMILIES = {"vanilla": (vanilla, 40), "barrier": (barrier, 40), "american": (american, 30), "average": (average, 25), "lookback": (lookback, 20), "basket": (basket, 25),
            "heston": (heston, 30), "merton": (merton, 25), "cev": (cev, 25), "sabr": (sabr, 15), "rates": (rates, 25)}


def decks(family: str, part: int = 0, parts: int = 1) -> dict:
    """{name: (deck text, {leg name: QuantLib's numbers})}"""
    make, count = FAMILIES[family]
    out = {}
    for i in range(part, count, parts):
        card, legs = make(np.random.default_rng([2025, i, len(family)]))
        text = card + "\n" + "\n".join(f"L{j} {line}" for j, line in enumerate(legs)) + "\n.mc paths=16384 steps=32"
        out[f"{family}-{i}"] = (text, {f"L{j}": want for j, want in enumerate(legs.values())})
    return out
