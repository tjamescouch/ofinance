"""Reference engine of ofinance: decks, closed forms, Fourier, PDEs, Monte Carlo and calibration in float64 NumPy.

viewer/finance.mjs is the same engine for the browser. Both take every drift, diffusion, price formula and derivative
from sel/stochastic.sel (as _stochastic_gen here), and both draw the same random numbers, so tests compare them path by path.
"""
from __future__ import annotations

import functools
import math
import re

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize
from scipy.special import erfc, erfcx, ndtri

import _stochastic_gen as k
from _tables_gen import SOBOL


class Refused(ValueError):
    """A deck this engine will not price; the message names the reason."""


# --- decks -----------------------------------------------------------------------------------------------------------

EQ = {"S0": 100.0, "r": 0.0, "q": 0.0}
MODELS = {
    "gbm": {**EQ, "sigma": None}, "gk": {"S0": 1.0, "rd": 0.0, "rf": 0.0, "sigma": None}, "cev": {**EQ, "sigma": None, "beta": None},
    "heston": {**EQ, "v0": None, "kappa": None, "theta": None, "xi": None, "rho": None},
    "sabr": {**EQ, "alpha": None, "beta": None, "rho": None, "nu": None},
    "merton": {**EQ, "sigma": None, "lambda": None, "muJ": None, "sigmaJ": None},
    "kou": {**EQ, "sigma": None, "lambda": None, "p": None, "eta1": None, "eta2": None},
    "vasicek": {"r0": None, "kappa": None, "theta": None, "sigma": None},
    "cir": {"r0": None, "kappa": None, "theta": None, "sigma": None},
    "hullwhite": {"r0": None, "kappa": None, "sigma": None},
    "basket": {"r": 0.0},
}
RATES = {"vasicek", "cir", "hullwhite"}
POSITIVE = {"S0", "sigma", "v0", "kappa", "theta", "xi", "alpha", "nu", "eta2", "T", "K", "B", "obs", "dates", "tau", "sigmaJ"}
VANILLA = {"call", "put", "digital-call", "digital-put", "forward"}
EQUITY_LEGS = VANILLA | {"asian-call", "asian-put", "lookback-call", "lookback-put"}
RATE_LEGS = {"zcb", "bond-call", "bond-put"}
BASKET_LEGS = {"basket-call", "basket-put", "bestof-call", "worstof-call", "exchange"}
LEG_KEYS = {"K", "T", "B", "barrier", "rebate", "ex", "dates", "obs", "avg", "tau"}
DEFAULTS = {".mc": {"paths": 65536, "steps": 64, "seed": 1}, ".pde": {"nx": 800, "nt": 400},
            ".hedge": {"n": [12, 52, 252], "cost": 0.0, "paths": 4096}}


def number(text: str, where: str) -> float:
    try:
        v = float(text)
    except ValueError:
        v = math.nan
    if not math.isfinite(v):
        raise Refused(f"{where}: '{text}' is not a number")
    return v


def parse(text: str) -> dict:
    deck = {"model": None, "assets": [], "corr": None, "legs": [], "quotes": [], "calibrate": None, "notices": [],
            **{k_[1:]: dict(v) for k_, v in DEFAULTS.items()}, "asked": set()}
    pairs = []
    for ln, raw in enumerate(text.splitlines(), 1):
        words = raw.split(";")[0].split()
        if not words or words[0][0] in "*#":
            continue
        head, args = words[0], words[1:]
        kv = dict(a.split("=", 1) for a in args if "=" in a)
        plain = [a for a in args if "=" not in a]
        at = f"line {ln}: {head}"
        if head == ".end":
            break
        if head == ".model":
            kind = plain[0] if plain else ""
            if kind not in MODELS:
                raise Refused(f"{at}: unknown model '{kind}' (known: {', '.join(MODELS)})")
            raw_m = fields(kv, MODELS[kind], f"{at} {kind}")
            if kind == "gk":
                deck["model"] = {"kind": "gbm", "fx": True, "S0": raw_m["S0"], "r": raw_m["rd"], "q": raw_m["rf"], "rd": raw_m["rd"], "rf": raw_m["rf"], "sigma": raw_m["sigma"]}
            else:
                deck["model"] = {"kind": kind, **raw_m}
        elif head == ".asset":
            if not plain:
                raise Refused(f"{at}: needs a name")
            deck["assets"].append({"name": plain[0], **fields(kv, {"S0": None, "q": 0.0, "sigma": None, "w": 1.0}, f"{at} {plain[0]}")})
        elif head == ".corr":
            if len(plain) != 3:
                raise Refused(f"{at}: needs two assets and a correlation")
            pairs.append((plain[0], plain[1], number(plain[2], at)))
        elif head == ".quote":
            if len(plain) not in (3, 4):
                raise Refused(f"{at}: needs T K iv [weight]")
            t, strike, iv, *w = [number(p, at) for p in plain]
            if min(t, strike, iv) <= 0:
                raise Refused(f"{at}: T, K and iv must be positive")
            deck["quotes"].append((t, strike, iv, w[0] if w else 1.0))
        elif head == ".calibrate":
            if not plain or plain[0] not in ("heston", "sabr", "svi"):
                raise Refused(f"{at}: calibrates heston, sabr or svi")
            deck["calibrate"] = {"kind": plain[0], "beta": number(kv.get("beta", "0.5"), at)}
        elif head in DEFAULTS:
            for key, v in kv.items():
                if key not in DEFAULTS[head]:
                    raise Refused(f"{at}: unknown option '{key}'")
                deck[head[1:]][key] = [int(number(x, at)) for x in v.split(",")] if key == "n" else number(v, at)
                if key != "cost" and np.min(deck[head[1:]][key]) < 1:
                    raise Refused(f"{at}: {key} must be positive")
            deck["asked"].add(head[1:])
        elif head[0] == ".":
            raise Refused(f"line {ln}: unknown card '{head}'")
        else:
            deck["legs"].append(leg_of(head, plain, kv, at))
    check(deck, pairs)
    return deck


def fields(kv: dict, known: dict, at: str) -> dict:
    out = dict(known)
    for key, v in kv.items():
        if key not in known:
            raise Refused(f"{at}: unknown parameter '{key}'")
        out[key] = number(v, f"{at} {key}")
    for key, v in out.items():
        if v is None:
            raise Refused(f"{at}: needs {key}")
        if key in POSITIVE and v <= 0:
            raise Refused(f"{at}: {key} must be positive, not {v:g}")
        if key == "rho" and abs(v) >= 1:
            raise Refused(f"{at}: rho must be inside (-1, 1), not {v:g}")
    return out


def leg_of(name: str, plain: list[str], kv: dict, at: str) -> dict:
    if len(plain) != 2:
        raise Refused(f"{at}: a leg is NAME QUANTITY KIND key=value ...")
    leg = {"name": name, "qty": number(plain[0], at), "kind": plain[1]}
    if leg["kind"] not in EQUITY_LEGS | RATE_LEGS | BASKET_LEGS:
        raise Refused(f"{at}: unsupported payoff '{leg['kind']}'")
    for key, v in kv.items():
        if key not in LEG_KEYS:
            raise Refused(f"{at}: unknown parameter '{key}'")
        leg[key] = v if key in ("barrier", "ex", "avg") else number(v, f"{at} {key}")
        if key in POSITIVE and leg[key] <= 0:
            raise Refused(f"{at}: {key} must be positive, not {v}")
    if "T" not in leg:
        raise Refused(f"{at}: needs T")
    if leg["kind"] not in ("zcb", "exchange", "lookback-call", "lookback-put") and "K" not in leg:
        raise Refused(f"{at}: needs K")
    if leg["kind"].startswith("asian"):
        leg.setdefault("obs", 12)
        leg.setdefault("avg", "arith")
        if leg["avg"] not in ("arith", "geom"):
            raise Refused(f"{at}: avg is arith or geom")
    if leg["kind"].startswith("bond"):
        if "tau" not in leg:
            raise Refused(f"{at}: needs tau, the bond's life after T")
    if "barrier" in leg:
        if leg["barrier"] not in ("up-out", "up-in", "down-out", "down-in"):
            raise Refused(f"{at}: barrier is up-out, up-in, down-out or down-in")
        if "B" not in leg:
            raise Refused(f"{at}: needs the barrier level B")
        if leg["kind"] not in ("call", "put"):
            raise Refused(f"{at}: barriers go on call and put")
        if leg.get("rebate", 0) < 0:
            raise Refused(f"{at}: rebate must not be negative")
    elif "B" in leg or "rebate" in leg:
        raise Refused(f"{at}: B and rebate need barrier=")
    leg.setdefault("ex", "european")
    if leg["ex"] not in ("european", "american", "bermudan"):
        raise Refused(f"{at}: ex is european, american or bermudan")
    if leg["ex"] != "european" and leg["kind"] not in ("call", "put"):
        raise Refused(f"{at}: early exercise goes on call and put")
    if leg["ex"] != "european" and leg.get("barrier", "").endswith("in"):
        raise Refused(f"{at}: early exercise of a knock-in is unsupported")
    if leg["ex"] == "bermudan":
        leg.setdefault("dates", 12)
    return leg


def check(deck: dict, pairs: list) -> None:
    m, legs = deck["model"], deck["legs"]
    if m is None:
        raise Refused("the deck has no .model card")
    kind = m["kind"]
    if len({g["name"] for g in legs}) < len(legs):
        raise Refused("two legs have the same name")
    if deck["calibrate"] and not deck["quotes"]:
        raise Refused(".calibrate needs .quote cards")
    if deck["calibrate"] and kind in RATES | {"basket"}:
        raise Refused(f".calibrate needs an equity model for S0, r and q, not {kind}")
    if not legs and not deck["calibrate"]:
        raise Refused("the deck has no legs")
    allowed = RATE_LEGS if kind in RATES else BASKET_LEGS if kind == "basket" else EQUITY_LEGS
    for g in legs:
        if g["kind"] not in allowed:
            raise Refused(f"{g['name']}: {g['kind']} is unsupported under {kind}")
        if "B" in g and ((g["barrier"][0] == "u") == (g["B"] <= m["S0"])):
            raise Refused(f"{g['name']}: B={g['B']:g} is on the wrong side of S0={m['S0']:g} for {g['barrier']}")
    if deck["mc"]["paths"] % 64 or deck["mc"]["paths"] > 2**20:
        raise Refused(".mc: paths must be a multiple of 64, up to 1048576")
    if deck["mc"]["steps"] > 2000 or deck["pde"]["nx"] > 5000 or deck["pde"]["nt"] > 5000 or deck["pde"]["nx"] < 20:
        raise Refused("grid too large or too small (.mc steps <= 2000, .pde nx 20..5000, nt <= 5000)")
    if kind == "cev" and m["beta"] > 1:
        raise Refused(".model cev: beta above 1 is unsupported, because Monte Carlo and the PDE do not agree there")
    if kind == "cev" and not m["beta"] > 0:
        raise Refused(f".model cev: beta must be in (0, 1], not {m['beta']:g}")
    if kind == "sabr":
        if not 0 <= m["beta"] <= 1:
            raise Refused(f".model sabr: beta must be in [0, 1], not {m['beta']:g}")
        if len({g["T"] for g in legs}) > 1:
            raise Refused(".model sabr: every leg must have the same T (each expiry has its own forward and smile)")
        for g in legs:
            if g["ex"] != "european":
                raise Refused(f"{g['name']}: early exercise is unsupported under sabr")
            if g.get("rebate"):
                raise Refused(f"{g['name']}: rebates are unsupported under sabr")
    if kind in ("merton", "kou"):
        for g in legs:
            if g.get("rebate"):
                raise Refused(f"{g['name']}: rebates are unsupported under {kind}")
    if kind in ("merton", "kou") and m["lambda"] < 0:
        raise Refused(f".model {kind}: lambda must not be negative")
    if kind == "kou" and (m["eta1"] <= 1 or not 0 <= m["p"] <= 1):
        raise Refused(".model kou: needs eta1 > 1 and p in [0, 1]")
    if kind == "heston" and 2 * m["kappa"] * m["theta"] < m["xi"] ** 2:
        deck["notices"].append(f"Feller condition violated: 2 kappa theta = {2 * m['kappa'] * m['theta']:.4g} < xi^2 = {m['xi'] ** 2:.4g}; "
                               "the variance touches zero, and is stepped by the quadratic-exponential scheme")
    if kind == "basket":
        n = [a["name"] for a in deck["assets"]]
        if len(n) < 2 or len(set(n)) < len(n):
            raise Refused(".model basket: needs two or more .asset cards with different names")
        if any(g["kind"] == "exchange" for g in legs) and len(n) != 2:
            raise Refused("exchange: needs exactly two assets")
        c = np.eye(len(n))
        for a, b, rho in pairs:
            if a not in n or b not in n or a == b:
                raise Refused(f".corr {a} {b}: not two different assets of the deck")
            if abs(rho) > 1:
                raise Refused(f".corr {a} {b}: {rho:g} is outside [-1, 1]")
            c[n.index(a), n.index(b)] = c[n.index(b), n.index(a)] = rho
        low = float(np.linalg.eigvalsh(c)[0])
        if low < -1e-12:
            raise Refused(f".corr: the correlation matrix is not positive semidefinite (eigenvalue {low:.4g})")
        deck["corr"] = c


# --- closed forms and Fourier -------------------------------------------------------------------------------------------

NAMES = ["PV", "Delta", "Gamma", "Vega", "Theta", "Rho", "Vanna", "Volga"]
NAMES_GK = ["PV", "Delta", "Gamma", "Vega", "Theta", "Rho", "Rho_f", "Vanna", "Volga"]


def garman_kohlhagen(S: float, K: float, T: float, rd: float, rf: float, sigma: float, phi: float = 1.0) -> dict:
    """Garman-Kohlhagen FX spot option price and exact symbolic first- and second-order Greeks from sel/stochastic.sel."""
    out = k.gk(S, K, T, rd, rf, sigma, phi)
    g = dict(zip(NAMES_GK, map(float, out[:9])))
    g["Theta"] = -g["Theta"]
    return g


def greeks(out) -> dict:
    g = dict(zip(NAMES, map(float, out)))
    g["Theta"] = -g["Theta"]    # the kernels give d/dT
    return g


def phi_of(leg: dict) -> float:
    return 1.0 if leg["kind"].endswith("call") else -1.0


# Reiner and Rubinstein's table: which of the terms A..F make each barrier, by (barrier, call?, K > B?).
RR = {("down-in", 1, 1): (1, "C E"), ("down-in", 1, 0): (1, "A -B D E"), ("up-in", 1, 1): (-1, "A E"), ("up-in", 1, 0): (-1, "B -C D E"),
      ("down-in", 0, 1): (1, "B -C D E"), ("down-in", 0, 0): (1, "A E"), ("up-in", 0, 1): (-1, "A -B D E"), ("up-in", 0, 0): (-1, "C E"),
      ("down-out", 1, 1): (1, "A -C F"), ("down-out", 1, 0): (1, "B -D F"), ("up-out", 1, 1): (-1, "F"), ("up-out", 1, 0): (-1, "A -B C -D F"),
      ("down-out", 0, 1): (1, "A -B C -D F"), ("down-out", 0, 0): (1, "F"), ("up-out", 0, 1): (-1, "B -D F"), ("up-out", 0, 0): (-1, "A -C F")}


def closed(m: dict, leg: dict, assets: list | None = None, corr=None) -> dict | None:
    """The exact price and Greeks, or None where there is no formula."""
    kind, what = m["kind"], leg["kind"]
    T, K = leg["T"], leg.get("K")
    if leg["ex"] != "european":
        return None
    if kind in RATES:
        return closed_rates(m, leg)
    if kind == "basket":
        if what != "exchange":
            return None
        a, b = assets
        o = k.margrabe(a["S0"] * a["w"], b["S0"] * b["w"], T, a["q"], b["q"], a["sigma"], b["sigma"], corr[0, 1])
        return {"PV": float(o[0]), "Delta": float(o[1] * a["w"]), "Delta2": float(o[2] * b["w"]), "Theta": -float(o[6])}
    S, r, q = m["S0"], m["r"], m["q"]
    if what == "forward":
        eq, er = math.exp(-q * T), math.exp(-r * T)
        return {"PV": S * eq - K * er, "Delta": eq, "Gamma": 0.0, "Vega": 0.0, "Theta": q * S * eq - r * K * er, "Rho": T * K * er, "Vanna": 0.0, "Volga": 0.0}
    phi = phi_of(leg)
    if kind == "gbm":
        s = m["sigma"]
        if "B" in leg:
            H = leg["B"]
            eta, terms = RR[leg["barrier"], int(phi > 0), int(K > H)]
            c = [0.0] * 6
            for t in terms.split():
                c["ABCDEF".index(t[-1])] = -1.0 if t[0] == "-" else 1.0
            return greeks(k.rr(S, K, T, r, q, s, H, leg.get("rebate", 0.0), phi, eta, *c))
        if what.startswith("digital"):
            return greeks(k.bs_digital(S, K, T, r, q, s, phi))
        if what.startswith("asian"):
            return greeks(k.geo_asian(S, K, T, r, q, s, phi, leg["obs"])) if leg["avg"] == "geom" else None
        if what.startswith("lookback"):
            if abs(r - q) < 1e-6:
                return None    # the formula divides by r - q
            return greeks(k.look_fixed(S, K, T, r, q, s, phi) if K else k.look_float(S, T, r, q, s, phi))
        if m.get("fx"):
            return garman_kohlhagen(S, K, T, m["rd"], m["rf"], s, phi)
        return greeks(k.bs(S, K, T, r, q, s, phi))
    if "B" in leg or what not in ("call", "put", "digital-call", "digital-put"):
        return None
    if kind == "sabr":
        return sabr_price(m, leg)
    return fourier(m, leg) if kind in ("heston", "merton", "kou") else None


def sabr_price(m: dict, leg: dict) -> dict:
    """Black's formula at Hagan's volatility, with the smile's own movement in every Greek."""
    S, r, q, K, T, phi = m["S0"], m["r"], m["q"], leg["K"], leg["T"], phi_of(leg)
    g = math.exp((r - q) * T)
    iv, _, _, _, vF, vK, vT, vFF = map(float, k.hagan(K, S * g, T, m["alpha"], m["beta"], m["rho"], m["nu"]))
    p, d, gm, ve, dT, rh, va, vo, dK, _ = map(float, k.bs(S, K, T, r, q, iv, phi))
    if leg["kind"].startswith("digital"):
        return {"PV": -phi * (dK + ve * vK), "IV": iv}
    s1, s2 = vF * g, vFF * g * g
    return {"PV": p, "Delta": d + ve * s1, "Gamma": gm + 2 * va * s1 + vo * s1 * s1 + ve * s2, "Vega": ve,
            "Theta": -(dT + ve * (vT + vF * S * g * (r - q))), "Rho": rh + ve * vF * S * g * T, "Vanna": va + vo * s1, "Volga": vo, "IV": iv}


GL_X, GL_W = np.polynomial.legendre.leggauss(16)


def quadrature(f, log_m: float) -> np.ndarray:
    """The integral over u in (0, inf) of every output of f, on doubling panels until the integrand has died out."""
    total, lo, hi, scale = 0.0, 0.0, 1.0, 0.0
    while hi <= 2**16:
        cuts = np.linspace(lo, hi, 2 + int((hi - lo) * abs(log_m) / 6))
        half = (cuts[1:] - cuts[:-1])[:, None] / 2
        u = ((cuts[1:] + cuts[:-1])[:, None] / 2 + half * GL_X).ravel()
        w = (half * GL_W).ravel()
        v = np.array([np.broadcast_to(x, u.shape) for x in f(u)])
        part = v @ w
        total = total + part
        scale = np.maximum(scale, np.abs(total))
        if hi > 4 and np.all(np.abs(v) @ w <= 1e-15 * scale + 1e-18):
            break
        lo, hi = hi, 2 * hi
    return total


def lewis_of(m: dict, S, K, T):
    r, q = m["r"], m["q"]
    if m["kind"] == "heston":
        return lambda u: k.heston_lewis(S, K, T, r, q, m["v0"], m["kappa"], m["theta"], m["xi"], m["rho"], u)
    if m["kind"] == "merton":
        return lambda u: k.merton_lewis(S, K, T, r, q, m["sigma"], m["lambda"], m["muJ"], m["sigmaJ"], u)
    return lambda u: k.kou_lewis(S, K, T, r, q, m["sigma"], m["lambda"], m["p"], m["eta1"], m["eta2"], u)


def fourier(m: dict, leg: dict) -> dict:
    """Heston, Merton and Kou by Lewis's integral, which prices exp(-rT) E[min(S_T, K)]."""
    S, r, q, K, T, phi = m["S0"], m["r"], m["q"], leg["K"], leg["T"], phi_of(leg)
    o = quadrature(lewis_of(m, S, K, T), math.log(S / K) + (r - q) * T)
    heston = m["kind"] == "heston"
    iK = float(o[12] if heston else o[8])
    eq, er = math.exp(-q * T), math.exp(-r * T)
    if leg["kind"].startswith("digital"):
        return {"PV": iK if phi > 0 else er - iK}
    o = -o
    if phi > 0:
        o[0] += S * eq; o[1] += eq; o[4] -= q * S * eq
    else:
        o[0] += K * er; o[4] -= r * K * er; o[5] -= T * K * er
    g = {**greeks(o[:8]), "PITM": (iK if phi > 0 else er - iK) / er}
    if heston:    # the volatility Greeks are for sqrt(v0)
        s = math.sqrt(m["v0"])
        g.update(Vega=2 * s * o[3], Vanna=2 * s * o[6], Volga=4 * m["v0"] * o[7] + 2 * o[3],
                 **{"d_v0": o[3], "d_kappa": o[8], "d_theta": o[9], "d_xi": o[10], "d_rho": o[11]})
    return {n: float(v) for n, v in g.items()}


def closed_rates(m: dict, leg: dict) -> dict | None:
    kind, r0, kap, sig, T = m["kind"], m["r0"], m["kappa"], m["sigma"], leg["T"]
    if kind == "hullwhite":    # fitted to a flat curve at r0
        zcb = lambda t: (math.exp(-r0 * t), -t * math.exp(-r0 * t), t * t * math.exp(-r0 * t), 0.0, -r0 * math.exp(-r0 * t))
    else:
        f = k.vasicek_zcb if kind == "vasicek" else k.cir_zcb
        zcb = lambda t: tuple(map(float, f(r0, kap, m["theta"], sig, t)))
    p = zcb(T)
    if leg["kind"] == "zcb":
        return {"PV": p[0], "Rho": p[1], "Gamma": p[2], "Vega": p[3], "Theta": -p[4]}
    if kind == "cir":
        return None
    u = zcb(T + leg["tau"])
    o = k.bond_option(p[0], u[0], leg["K"], kap, sig, T, leg["tau"], phi_of(leg))
    return {"PV": float(o[0]), "Rho": float(o[1] * p[1] + o[2] * u[1]), "Vega": float(o[1] * p[3] + o[2] * u[3] + o[3])}


# --- implied volatility ---------------------------------------------------------------------------------------------------

def _otm_tail_jet(F: float, K: float, T: float, D: float, s: float, side: float) -> tuple[float, float, float, float]:
    """Cancellation-free OTM Black-Scholes jet via erfcx when |d1| > 4 (where 1 + erf(-z) loses float64 digits)."""
    rt = math.sqrt(T)
    sv = s * rt
    lk = math.log(F / K)
    d1 = lk / sv + 0.5 * sv
    d2 = d1 - sv
    if d1 * d2 > 16.0:
        z_lo, z_hi = min(abs(d1), abs(d2)) / math.sqrt(2.0), max(abs(d1), abs(d2)) / math.sqrt(2.0)
        gauss = D * math.sqrt(F * K) * math.exp(-0.5 * lk * lk / (sv * sv) - 0.125 * sv * sv)
        p = 0.5 * gauss * float(erfcx(z_lo) - erfcx(z_hi))
    else:
        p = side * D * (F * 0.5 * float(erfc(-side * d1 / math.sqrt(2.0))) - K * 0.5 * float(erfc(-side * d2 / math.sqrt(2.0))))
        gauss = D * F * math.exp(-0.5 * d1 * d1)
    ve = gauss * rt / math.sqrt(2.0 * math.pi)
    vo = ve * d1 * d2 / s
    ul = ve * ((d1 * d2 - 1.0) * d1 * d2 - (d1 * d1 + d2 * d2)) / (s * s)
    return p, ve, vo, ul


def implied_vol(price: float, S: float, K: float, T: float, r: float, q: float, phi: float) -> float:
    """Fourth-order Householder iteration on log OTM price using symbolic .sel 3rd-order vol derivatives."""
    F, D = S * math.exp((r - q) * T), math.exp(-r * T)
    lo, hi = D * max(phi * (F - K), 0.0), D * (F if phi > 0 else K)
    if not lo < price < hi:
        raise Refused(f"no implied volatility: the price {price:g} is outside ({lo:g}, {hi:g})")
    side = 1.0 if K >= F else -1.0
    target = price - D * phi * (F - K) if side != phi else price
    lk = abs(math.log(F / K))
    s = max(math.sqrt(2.0 * lk / T), 2.5 * target / (D * math.sqrt(F * K * T)), 1e-6)
    a, b = 1e-8, 1e3
    for _ in range(80):
        sv = s * math.sqrt(T)
        if lk / max(sv, 1e-30) > 3.8:
            p, ve, vo, ul = _otm_tail_jet(F, K, T, D, s, side)
        else:
            p, ve, vo, ul = map(float, k.bs_iv_jet(S, K, T, r, q, s, side))
            if p <= 0.0 or ve <= 0.0:
                p, ve, vo, ul = _otm_tail_jet(F, K, T, D, s, side)
        if p > target:
            b = s
        else:
            a = s
        new = -1.0
        if p > 0.0 and ve > 0.0:
            f0 = math.log(p / target)
            f1 = ve / p
            f2 = vo / p - f1 * f1
            f3 = ul / p - 3.0 * f1 * f2 - f1 * f1 * f1
            step = f0 / f1
            r2, r3 = f2 / f1, f3 / f1
            num = 1.0 - 0.5 * step * r2
            den = 1.0 - step * r2 + (step * step / 6.0) * r3
            if den > 0.25 and num > 0.1:
                new = s - step * (num / den)
            else:
                new = s - step / max(0.5, 1.0 - 0.5 * step * r2)
        if abs(new - s) < 1e-14 * s:
            return new
        if not a < new < b:
            new = math.sqrt(a * b)
        s = new
    return s


# --- finite differences: one space dimension ---------------------------------------------------------------------------------

def tri_solve(lo, di, up, rhs):
    return solve_banded((1, 1), np.array([np.r_[0, up[:-1]], di, np.r_[lo[1:], 0]]), rhs)


def _lcp_residual(lo: np.ndarray, di: np.ndarray, up: np.ndarray, rhs: np.ndarray, obstacle: np.ndarray, v: np.ndarray) -> float:
    mv = di * v - rhs
    mv[1:] += lo[1:] * v[:-1]
    mv[:-1] += up[:-1] * v[1:]
    obs_violation = float(np.max(np.maximum(obstacle - v, 0.0)))
    dual_violation = float(np.max(np.maximum(-mv, 0.0)))
    comp_violation = float(np.max(np.abs(np.maximum(v - obstacle, 0.0) * np.maximum(mv, 0.0))))
    return max(obs_violation, dual_violation, comp_violation)


def brennan_schwartz_lcp(lo: np.ndarray, di: np.ndarray, up: np.ndarray, rhs: np.ndarray, obstacle: np.ndarray, phi: float = -1.0) -> np.ndarray:
    """Exact O(N) Brennan-Schwartz tridiagonal projection solver for 1D American put/call linear complementarity."""
    m = len(di)
    d_hat = np.empty(m, dtype=float)
    r_hat = np.empty(m, dtype=float)
    v = np.empty(m, dtype=float)
    if phi < 0.0:
        # Put early exercise is contiguous at low S (indices 0..i*): eliminate top-down, project bottom-up.
        d_hat[m - 1] = di[m - 1]
        r_hat[m - 1] = rhs[m - 1]
        for i in range(m - 2, -1, -1):
            w = up[i] / d_hat[i + 1]
            d_hat[i] = di[i] - w * lo[i + 1]
            r_hat[i] = rhs[i] - w * r_hat[i + 1]
        v[0] = max(obstacle[0], r_hat[0] / d_hat[0])
        for i in range(1, m):
            v[i] = max(obstacle[i], (r_hat[i] - lo[i] * v[i - 1]) / d_hat[i])
    else:
        # Call early exercise is contiguous at high S (indices i*..m-1): eliminate bottom-up, project top-down.
        d_hat[0] = di[0]
        r_hat[0] = rhs[0]
        for i in range(1, m):
            w = lo[i] / d_hat[i - 1]
            d_hat[i] = di[i] - w * up[i - 1]
            r_hat[i] = rhs[i] - w * r_hat[i - 1]
        v[m - 1] = max(obstacle[m - 1], r_hat[m - 1] / d_hat[m - 1])
        for i in range(m - 2, -1, -1):
            v[i] = max(obstacle[i], (r_hat[i] - up[i] * v[i + 1]) / d_hat[i])
    if _lcp_residual(lo, di, up, rhs, obstacle, v) > 1e-10:
        return psor_lcp(lo, di, up, rhs, obstacle, v0=v)
    return v


def psor_lcp(
    lo: np.ndarray,
    di: np.ndarray,
    up: np.ndarray,
    rhs: np.ndarray,
    obstacle: np.ndarray,
    v0: np.ndarray | None = None,
    omega: float | None = None,
    tol: float = 1e-11,
    max_iter: int = 4000,
) -> np.ndarray:
    """Projected Successive Over-Relaxation (PSOR) linear complementarity solver for M-matrix American PDE steps."""
    m = len(di)
    v = np.maximum(tri_solve(lo, di, up, rhs) if v0 is None else np.array(v0, dtype=float), obstacle)
    if omega is None:
        rho_j = float(np.max((np.abs(lo) + np.abs(up)) / np.maximum(di, 1e-30))) * math.cos(math.pi / (m + 1))
        omega = min(1.85, max(1.0, 2.0 / (1.0 + math.sqrt(max(1.0 - rho_j * rho_j, 1e-8)))))
    om1 = 1.0 - omega
    for it in range(max_iter):
        max_diff = 0.0
        old0 = v[0]
        gs0 = (rhs[0] - up[0] * v[1]) / di[0] if m > 1 else rhs[0] / di[0]
        nv0 = obstacle[0] if obstacle[0] > om1 * old0 + omega * gs0 else om1 * old0 + omega * gs0
        if abs(nv0 - old0) > max_diff:
            max_diff = abs(nv0 - old0)
        v[0] = nv0
        for i in range(1, m - 1):
            old = v[i]
            gs = (rhs[i] - lo[i] * v[i - 1] - up[i] * v[i + 1]) / di[i]
            cand = om1 * old + omega * gs
            nv = obstacle[i] if obstacle[i] > cand else cand
            diff = abs(nv - old)
            if diff > max_diff:
                max_diff = diff
            v[i] = nv
        if m > 1:
            oldm = v[m - 1]
            gsm = (rhs[m - 1] - lo[m - 1] * v[m - 2]) / di[m - 1]
            candm = om1 * oldm + omega * gsm
            nvm = obstacle[m - 1] if obstacle[m - 1] > candm else candm
            if abs(nvm - oldm) > max_diff:
                max_diff = abs(nvm - oldm)
            v[m - 1] = nvm
        if max_diff < tol and (it % 4 == 0 or max_diff < 0.1 * tol):
            if _lcp_residual(lo, di, up, rhs, obstacle, v) < 20.0 * tol:
                break
    return np.maximum(v, obstacle)


def coefs(m: dict, x: np.ndarray):
    """Drift and half-variance of log S on the grid, with their derivatives in sigma and r."""
    S = np.exp(x)
    o = k.logx_cev(S, m["r"], m["q"], m["sigma"], m["beta"], m["S0"]) if m["kind"] == "cev" else k.logx_gbm(S, m["r"], m["q"], m["sigma"])
    return [np.broadcast_to(v, x.shape).astype(float) for v in o]


def jump_law(m: dict, h: float, most: int) -> tuple:
    """The law of one log jump on a grid of step h: weights from -n to n steps, exact for a value linear between the nodes, and
    for the jumps past either end their probability and their mean of e^J."""
    if m["kind"] == "merton":
        sj = max(m["sigmaJ"], 1e-9)
        reach, under = abs(m["muJ"]) + 8 * sj, lambda y: k.merton_under(y, m["muJ"], sj)[0]
        beyond = lambda y, side: k.merton_beyond(y, m["muJ"], sj, side)[0]
    else:
        reach, under = 27 / min(m["eta1"], m["eta2"]), lambda y: k.kou_under(y, m["p"], m["eta1"], m["eta2"])[0]
        beyond = lambda y, side: k.kou_beyond(y, m["eta1"], m["eta2"], side)[0]
    n = min(math.ceil(reach / h) + 1, most)
    cdf = np.diff(under(h * np.arange(-n - 1, n + 2))) / h    # averaged over each step
    above, below = max(1 - float(cdf[-1]), 0.0), max(float(cdf[0]), 0.0)
    y = (n + 0.5) * h
    # a probability this small is mostly rounding, and so would be a mean divided by it: such jumps go to the edge itself
    mean = lambda prob, side: float(beyond(side * y, side)) if prob > 1e-10 else math.exp(side * y)
    return np.diff(cdf), (above, mean(above, 1.0)), (below, mean(below, -1.0))


def mean_payoff(leg: dict, x: np.ndarray, h: float) -> np.ndarray:
    """The payoff averaged over each grid cell, which keeps the scheme second order at a kink or a jump."""
    phi, lk = phi_of(leg), math.log(leg["K"])
    lo, hi = x - h / 2, x + h / 2
    a, b = (np.clip(lo, lk, None), np.clip(hi, lk, None)) if phi > 0 else (np.clip(lo, None, lk), np.clip(hi, None, lk))
    if leg["kind"].startswith("digital"):
        return (b - a) / h
    if leg["kind"] == "forward":
        return (np.exp(hi) - np.exp(lo)) / h - leg["K"]
    return phi * ((np.exp(b) - np.exp(a)) - leg["K"] * (b - a)) / h


def near_zero(m: dict, T: float) -> float:
    """log S/S0 so low that CEV gets back up from it within T once in a thousand times: the lower edge of the grids in log S."""
    nu = 0.5 / (1 - m["beta"])
    return min(0.0, math.lgamma(nu + 1) + nu * math.log(m["sigma"] ** 2 * T / (2 * nu * nu))) - math.log(1e3)


def upper(m: dict, x: float, wide: float) -> float:
    """log S/S0 after wide standard moves up from x = log S/S0, in the coordinate where CEV's noise does not depend on S."""
    c = 1 - m["beta"]
    return math.log(math.exp(c * x) + c * wide) / c


def level_differences(mu: np.ndarray, a: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """The rates down and up a grid of log S, for differences taken in S itself. They are exact for a value linear in S: near zero
    CEV is so fast that anything less would move the forward."""
    g = math.exp(h)
    two, one = 2 * a / (g - 1 / g), (mu + a) / (g - 1 / g)
    return two / (1 - 1 / g) - one, two / (g - 1) + one


def pde1d(m: dict, leg: dict, nx: int = 800, nt: int = 400, surface: bool = False, lcp: str = "policy") -> dict:
    """Crank-Nicolson for the Feynman-Kac equation in log S, after Rannacher's four damping half-steps.

    Vega and Rho are the derivative of the scheme itself, carried along with the price. An American option solves each
    step's complementarity problem exactly, by policy iteration."""
    leg = dict(leg)
    r, S0, T, K = m["r"], m["S0"], leg["T"], leg["K"]
    if leg.get("barrier", "").endswith("in"):    # in = vanilla - out, and the rebate is paid at T if it never knocks in
        plain = {a: v for a, v in leg.items() if a not in ("B", "barrier", "rebate")}
        out = pde1d(m, {**leg, "barrier": leg["barrier"].replace("in", "out"), "rebate": 0.0, "less": leg.get("rebate", 0.0)}, nx, nt, lcp=lcp)
        van = pde1d(m, plain, nx, nt, lcp=lcp)
        return {n: van[n] - out[n] for n in van if n in out}
    wide = 6.5 * m["sigma"] * math.sqrt(T) + abs(m["r"] - m["q"]) * T
    if m["kind"] == "cev":
        wide *= 1.6
    jumpy = m["kind"] in ("merton", "kou")
    if jumpy:
        wide *= guide(m, 0, 0, T) / m["sigma"]
    x0 = math.log(S0)
    lo, hi = min(x0, math.log(K)) - wide, max(x0, math.log(K)) + wide
    if reaches_zero(m):    # zero is absorbing: the price is linear in S well before it, and the upper tail is thinner than a lognormal one
        lo, hi = max(lo, min(x0 + near_zero(m, T), math.log(K / 1e3))), min(hi, x0 + upper(m, max(x0, math.log(K)) - x0, wide))
    n = int(nx)
    up_b = down_b = False
    if "B" in leg:
        up_b, down_b = leg["barrier"][0] == "u", leg["barrier"][0] == "d"
        lo, hi = (lo, math.log(leg["B"])) if up_b else (math.log(leg["B"]), hi)
    h = (hi - lo) / n
    if not up_b and not down_b:    # put S0 on a node
        lo += x0 - (lo + round((x0 - lo) / h) * h)
        hi = lo + n * h
    x = lo + h * np.arange(n + 1)
    S = np.exp(x)
    mu, mus, mur, a, as_ = coefs(m, x)
    if jumpy:    # the compensator of the weights themselves, so that the grid prices a forward exactly
        law, above, below = jump_law(m, h, n)
        far = len(law) // 2
        mu = mu - m["lambda"] * (law @ np.exp(h * np.arange(-far, far + 1)) + above[0] * above[1] + below[0] * below[1] - 1)
    g = math.exp(h)

    def differences(mu, a, r):
        if reaches_zero(m):
            down, up = level_differences(mu, a, h)
            return down, -down - up - r, up
        return a / h**2 - mu / (2 * h), -2 * a / h**2 - r, a / h**2 + mu / (2 * h)
    sub, dia, sup = differences(mu, a, r)
    d_ops = [differences(mus, as_, 0.0), differences(mur, 0.0 * a, np.ones(n + 1))]
    rebate = leg.get("rebate", 0.0)

    def close(op, value_up, value_dn):
        """Folds the two end nodes into their neighbours: V linear in S outside, or V given at a barrier."""
        l, d, u = (v[1:n].copy() for v in op)
        rhs = np.zeros(n - 1)
        if up_b:
            rhs[-1] = u[-1] * value_up
        else:
            d[-1] += u[-1] * (1 + g); l[-1] -= u[-1] * g
        if down_b:
            rhs[0] = l[0] * value_dn
        else:
            d[0] += l[0] * (1 + 1 / g); u[0] -= l[0] / g
        l[0] = u[-1] = 0
        return l, d, u, rhs

    def times(op, v):
        l, d, u, b = op
        out = d * v + b
        out[1:] += l[1:] * v[:-1]
        out[:-1] += u[:-1] * v[1:]
        return out

    def jumped(v, up, dn):
        """lambda (E[V(x + J)] - V), with V continued past the ends as `close` does."""
        past_up = lambda s: up + 0 * s if up_b else v[-1] + (v[-1] - v[-2]) * (s / S[n - 1] - 1) / (1 - 1 / g)
        past_dn = lambda s: dn + 0 * s if down_b else v[0] + (v[1] - v[0]) * (s / S[1] - 1) / (g - 1)
        out = np.arange(1, far + 1) * h
        near = np.convolve(np.r_[past_dn(S[1] * np.exp(-out[::-1])), v, past_up(S[n - 1] * np.exp(out))], law[::-1], "valid")
        return m["lambda"] * (near + above[0] * past_up(S[1:n] * above[1]) + below[0] * past_dn(S[1:n] * below[1]) - v)

    A = close((sub, dia, sup), rebate, rebate)
    dA = [close(o, rebate, rebate) for o in d_ops]
    phi = phi_of(leg)
    intr = phi * (S - K) if leg["kind"] in ("call", "put") else None
    pay = mean_payoff(leg, x, h) - leg.get("less", 0.0)
    V, tang = pay[1:n].copy(), [np.zeros(n - 1), np.zeros(n - 1)]
    # times: the damping half-steps after maturity and after every exercise date, Crank-Nicolson elsewhere
    ex = leg["ex"]
    stops = [T] if ex != "bermudan" else [T * (i + 1) / int(leg["dates"]) for i in range(int(leg["dates"]))]
    steps, last = [], 0.0    # in time to maturity
    for s in sorted({T - v for v in stops} - {0.0} | {T}):
        j = max(4, round(nt * (s - last) / T))
        dt = (s - last) / j
        steps += [(dt / 2, 1.0, False)] * 4 + [(dt, 0.5, False)] * (j - 2)
        steps[-1] = (*steps[-1][:2], s < T - 1e-12)
        last = s
    keep, bound, tau = [(0.0, V.copy())], [], 0.0
    obstacle = intr[1:n] if ex == "american" else None
    before, since, push = None, 0.0, [0.0, 0.0, 0.0]
    for dt, th, exercise in steps:
        old, old_t = V, tang
        if jumpy:    # the integral is explicit, at the middle of the step by extrapolation, so each step stays tridiagonal
            now = [V, *tang]
            mid = now if before is None or th == 1 else [v + dt / 2 / since * (v - b) for v, b in zip(now, before)]
            push = [dt * jumped(v, e, e) for v, e in zip(mid, (rebate, 0.0, 0.0))]
            before, since = None if exercise else now, dt
        rhs = V + (dt * (1 - th) * times(A, V) if th < 1 else 0) + dt * th * A[3] + push[0]
        l, d, u = -dt * th * A[0], 1 - dt * th * A[1], -dt * th * A[2]
        act = None
        if obstacle is None:
            V = tri_solve(l, d, u, rhs)
        elif lcp == "brennan-schwartz":
            V = brennan_schwartz_lcp(l, d, u, rhs, obstacle, phi)
            act = V <= obstacle + 1e-12
        elif lcp == "psor":
            V = psor_lcp(l, d, u, rhs, obstacle, v0=V)
            act = V <= obstacle + 1e-11
        else:
            act = V <= obstacle
            for _ in range(60):
                V = tri_solve(np.where(act, 0, l), np.where(act, 1, d), np.where(act, 0, u), np.where(act, obstacle, rhs))
                res = d * V - rhs
                res[1:] += l[1:] * V[:-1]
                res[:-1] += u[:-1] * V[1:]
                new = np.where(act, res >= -1e-12, V < obstacle - 1e-13)
                if np.array_equal(new, act):
                    break
                act = new
            V = np.maximum(V, obstacle)
        tang = []
        for D, t, more in zip(dA, old_t, push[1:]):
            tr = t + more + dt * th * times(D, V) + (dt * (1 - th) * (times((A[0], A[1], A[2], 0), t) + times(D, old)) if th < 1 else 0)
            tang.append(tri_solve(l, d, u, tr) if act is None else
                        tri_solve(np.where(act, 0, l), np.where(act, 1, d), np.where(act, 0, u), np.where(act, 0, tr)))
        tau += dt
        if exercise:
            hit = intr[1:n] > V
            V = np.where(hit, intr[1:n], V)
            tang = [np.where(hit, 0, t) for t in tang]
        if act is not None and act.any():
            idx = np.nonzero(act)[0]
            bound.append((T - tau, float(S[1:n][idx[-1] if phi < 0 else idx[0]])))
        if surface:
            keep.append((tau, V.copy()))
    full = lambda v, up, dn: np.r_[dn if down_b else v[0] * (1 + 1 / g) - v[1] / g, v, up if up_b else v[-1] * (1 + g) - v[-2] * g]
    V = full(V, rebate, rebate)
    vs, vr = (full(t, 0.0, 0.0) for t in tang)
    p, px, pxx = (at(x, V, x0, h, d) for d in (0, 1, 2))
    muS, aS = np.interp(x0, x, mu), np.interp(x0, x, a)
    out = {"PV": p, "Delta": px / S0, "Gamma": (pxx - px) / S0**2, "Vega": at(x, vs, x0, h, 0), "Rho": at(x, vr, x0, h, 0),
           "Theta": -float(aS * pxx + muS * px - r * p) - (at(x[1:n], jumped(V[1:n], rebate, rebate), x0, h, 0) if jumpy else 0.0)}
    if ex == "american" and phi * (S0 - K) >= p - 1e-10:
        out["Theta"] = 0.0
    if surface:
        out.update(x=x, t=[T - s for s, _ in keep], V=np.array([full(v, rebate, rebate) for _, v in keep]))
    if bound:
        out["boundary"] = bound[::-1]
    return out


def at(x, v, x0, h, d):
    """The value (d = 0) or a derivative of the cubic through the four nodes around x0."""
    i = min(max(int((x0 - x[0]) / h + 1e-9) - 1, 0), len(x) - 4)
    s = (x0 - x[i]) / h
    c = np.polynomial.polynomial.polyfit([0, 1, 2, 3], v[i:i + 4], 3)
    if d == 2 and 1 <= i and abs(s - round(s)) < 1e-6:    # on a node, the scheme's own second difference
        j = i + round(s)
        if 0 < j < len(x) - 1:
            return float((v[j + 1] - 2 * v[j] + v[j - 1]) / h**2)
    return float(np.polynomial.polynomial.polyval(s, np.polynomial.polynomial.polyder(c, d) if d else c) / h**d)


# --- finite differences: Heston ------------------------------------------------------------------------------------------------

def thomas(l, d, u, b):
    """Tridiagonal systems along axis 0, one for each column."""
    n = len(b)
    c, x = np.empty_like(b), np.empty_like(b)
    w = d[0]
    x[0] = b[0] / w
    for i in range(1, n):
        c[i - 1] = u[i - 1] / w
        w = d[i] - l[i] * c[i - 1]
        x[i] = (b[i] - l[i] * x[i - 1]) / w
    for i in range(n - 2, -1, -1):
        x[i] -= c[i] * x[i + 1]
    return x


def pde2d(m: dict, leg: dict, nx: int = 440, nv: int = 80, nt: int = 100) -> dict:
    """Heston on (log S, v) by Hundsdorfer-Verwer splitting, damped at the start by fully implicit half-steps."""
    if leg.get("barrier", "").endswith("in"):
        plain = {a: v for a, v in leg.items() if a not in ("B", "barrier", "rebate")}
        van = pde2d(m, plain, nx, nv, nt)
        out = pde2d(m, {**leg, "barrier": leg["barrier"].replace("in", "out"), "rebate": 0.0, "less": leg.get("rebate", 0.0)}, nx, nv, nt)
        return {n: van[n] - out[n] for n in van}
    r, q, S0, v0, T, K = m["r"], m["q"], m["S0"], m["v0"], leg["T"], leg["K"]
    kap, the, xi, rho = m["kappa"], m["theta"], m["xi"], m["rho"]
    x0, vbar = math.log(S0), max(v0, the)
    wide = 5 * math.sqrt(vbar * T) + 1.5 * xi * T * math.sqrt(vbar) + 0.1
    lo, hi = min(x0, math.log(K)) - wide, max(x0, math.log(K)) + wide
    up_b = down_b = False
    if "B" in leg:
        up_b, down_b = leg["barrier"][0] == "u", leg["barrier"][0] == "d"
        lo, hi = (lo, math.log(leg["B"])) if up_b else (math.log(leg["B"]), hi)
    h = (hi - lo) / nx
    if not (up_b or down_b):
        lo += x0 - (lo + round((x0 - lo) / h) * h)
    x = lo + h * np.arange(nx + 1)
    vmax = vbar + 9 * xi * math.sqrt(vbar * min(T, 1 / kap)) + 4 * xi * xi * min(T, 1 / kap)
    c = v0 / 2
    z = np.linspace(0, math.asinh(vmax / c), nv + 1)
    j0 = round(math.asinh(v0 / c) / z[1])
    v = c * np.sinh(z * math.asinh(v0 / c) / z[j0])    # v0 on a node
    S, g, reb = np.exp(x), math.exp(h), leg.get("rebate", 0.0)
    # x direction: every v has its own coefficients
    o = k.logx_gbm(1.0, r, q, np.sqrt(np.maximum(v, 1e-14)))
    mu, a = o[0], o[3]
    ones = np.ones((nx - 1, 1))
    l1, d1, u1 = (a / h**2 - mu / (2 * h)) * ones, (-2 * a / h**2 - r / 2) * ones, (a / h**2 + mu / (2 * h)) * ones
    b1 = np.zeros((nx - 1, nv + 1))
    if up_b:
        b1[-1] = u1[-1] * reb
    else:
        d1[-1] += u1[-1] * (1 + g); l1[-1] -= u1[-1] * g
    if down_b:
        b1[0] = l1[0] * reb
    else:
        d1[0] += l1[0] * (1 + 1 / g); u1[0] -= l1[0] / g
    l1[0] = u1[-1] = 0
    # v direction
    mv, av = (np.broadcast_to(w, v.shape) for w in k.var_gen(v, kap, the, xi))
    hm, hp = np.diff(v, prepend=np.nan), np.diff(v, append=np.nan)
    dl, dd, du = -hp / (hm * (hm + hp)), (hp - hm) / (hm * hp), hm / (hp * (hm + hp))
    l2 = 2 * av / (hm * (hm + hp)) + mv * dl
    d2 = -2 * av / (hm * hp) + mv * dd - r / 2
    u2 = 2 * av / (hp * (hm + hp)) + mv * du
    back = np.nonzero((l2 < 0) & (v > the))[0]    # upwind where the drift outruns the noise
    l2[back] = 2 * av[back] / (hm[back] * (hm[back] + hp[back])) - mv[back] / hm[back]
    d2[back] = -2 * av[back] / (hm[back] * hp[back]) + mv[back] / hm[back] - r / 2
    u2[back] = 2 * av[back] / (hp[back] * (hm[back] + hp[back]))
    l2[0], d2[0], u2[0] = 0, -mv[0] / hp[0] - r / 2, mv[0] / hp[0]
    l2[-1], d2[-1], u2[-1] = -mv[-1] / hm[-1], mv[-1] / hm[-1] - r / 2, 0
    l2, d2, u2 = (w[:, None] for w in (l2, d2, u2))
    cr = rho * xi * v[1:-1]

    def full(V):
        top = np.full((1, nv + 1), reb) if up_b else V[-1:] * (1 + g) - V[-2:-1] * g
        bot = np.full((1, nv + 1), reb) if down_b else V[:1] * (1 + 1 / g) - V[1:2] / g
        return np.vstack([bot, V, top])

    def F0(V):
        W = full(V)
        Vx = (W[2:] - W[:-2]) / (2 * h)
        out = np.zeros_like(V)
        out[:, 1:-1] = cr * (dl[1:-1] * Vx[:, :-2] + dd[1:-1] * Vx[:, 1:-1] + du[1:-1] * Vx[:, 2:])
        return out

    def F1(V):
        out = d1 * V + b1
        out[1:] += l1[1:] * V[:-1]
        out[:-1] += u1[:-1] * V[1:]
        return out

    def F2(V):
        W = V.T
        out = d2 * W
        out[1:] += l2[1:] * W[:-1]
        out[:-1] += u2[:-1] * W[1:]
        return out.T

    solve1 = lambda R, w: thomas(-w * l1, 1 - w * d1, -w * u1, R + w * b1)
    solve2 = lambda R, w: thomas(-w * l2, 1 - w * d2, -w * u2, R.T).T
    pay = (mean_payoff(leg, x, h) - leg.get("less", 0.0))[1:nx, None] * np.ones(nv + 1)
    intr = (phi_of(leg) * (S - K))[1:nx, None] if leg["kind"] in ("call", "put") else None
    ex, nd = leg["ex"], int(leg.get("dates", 1))
    V, dt = pay.copy(), T / nt
    if ex == "bermudan":
        nt = math.ceil(nt / nd) * nd
        dt = T / nt
    theta = 0.5 + math.sqrt(3) / 6
    for i in range(nt):
        if i < 2:
            for _ in range(2):
                V = solve2(solve1(V + dt / 2 * F0(V), dt / 2), dt / 2)
        else:
            w = theta * dt
            f0, f1, f2 = F0(V), F1(V), F2(V)
            y0 = V + dt * (f0 + f1 + f2)
            y2 = solve2(solve1(y0 - w * f1, w) - w * f2, w)
            g1, g2 = F1(y2), F2(y2)
            z0 = y0 + dt / 2 * (F0(y2) + g1 + g2 - f0 - f1 - f2)
            V = solve2(solve1(z0 - w * g1, w) - w * g2, w)
        if ex == "american" or (ex == "bermudan" and (i + 1) % (nt // nd) == 0 and i + 1 < nt):
            V = np.maximum(V, intr)
    W = full(V)
    row = lambda j, d: at(x, W[:, j], x0, h, d)
    dv = dl[j0] * row(j0 - 1, 0) + dd[j0] * row(j0, 0) + du[j0] * row(j0 + 1, 0)
    p, px, pxx = row(j0, 0), row(j0, 1), row(j0, 2)
    return {"PV": p, "Delta": px / S0, "Gamma": (pxx - px) / S0**2, "Vega": 2 * math.sqrt(v0) * dv}


# --- finite differences: short rates -----------------------------------------------------------------------------------------------------

def pde_rates(m: dict, leg: dict, nx: int = 800, nt: int = 400) -> dict:
    """Backwards from 1 at the bond's maturity, through the option's payoff at T, to today. It uses no bond formula.

    Hull-White is solved in x = r - shift(t). The derivatives in sigma and in a parallel shift of the rate are carried along."""
    kind, r0, kap, sig, T = m["kind"], m["r0"], m["kappa"], m["sigma"], leg["T"]
    hw, tau = kind == "hullwhite", leg.get("tau", 0.0) if leg["kind"] != "zcb" else 0.0
    x0, the = (0.0, 0.0) if hw else (r0, m["theta"])
    spread = (1 - math.exp(-2 * kap * (T + tau))) / (2 * kap)
    if kind == "cir":
        top = max(x0, the)
        lo, hi = 0.0, top + 8 * sig * math.sqrt(top * spread) + 15 * sig**2 * spread
    else:
        sd = sig * math.sqrt(spread)
        lo, hi = min(x0, the) - 7 * sd, max(x0, the) + 7 * sd
    n, h = int(nx), (hi - lo) / int(nx)
    x = lo + h * np.arange(n + 1)
    mu, a, as_ = (np.broadcast_to(v, x.shape).astype(float) for v in (k.cir_gen if kind == "cir" else k.ou_gen)(x, kap, the, sig))
    l, d, u = a / h**2 - mu / (2 * h), -2 * a / h**2 - x, a / h**2 + mu / (2 * h)
    ls, ds = as_ / h**2, -2 * as_ / h**2
    # no curvature at the ends; at r = 0 the CIR equation has none anyway
    l[0], d[0], u[0] = 0, -mu[0] / h - x[0], mu[0] / h
    l[-1], d[-1], u[-1] = -mu[-1] / h, mu[-1] / h - x[-1], 0
    ls[[0, -1]] = ds[[0, -1]] = 0

    def times(lo_, di, up, v):
        out = di * v
        out[1:] += lo_[1:] * v[:-1]
        out[:-1] += up[:-1] * v[1:]
        return out

    def back(V, tang, start, end, steps):
        dt = (start - end) / steps
        t = start
        for w, th in [(dt / 2, 1.0)] * 4 + [(dt, 0.5)] * (steps - 2):
            s, s_sig = (float(v) for v in k.hw_shift(t - w / 2, r0, kap, sig)) if hw else (0.0, 0.0)
            old, D = V, d - s
            e = w * (1 - th)
            A = (-w * th * l, 1 - w * th * D, -w * th * u)
            V = tri_solve(*A, V + e * times(l, D, u, V))
            half = w * th * V + e * old
            more = (times(ls, ds - s_sig, ls, half), -half)
            tang = [tri_solve(*A, g + e * times(l, D, u, g) + p) for g, p in zip(tang, more)]
            t -= w
        return V, tang

    V, tang = np.ones(n + 1), [np.zeros(n + 1), np.zeros(n + 1)]
    if tau:
        B, dB = back(V, tang, T + tau, T, max(20, int(nt) // 2))
        phi, slope = phi_of(leg), np.maximum(np.abs(np.gradient(B)) / 2, 1e-300)
        c = phi * (B - leg["K"])    # the payoff averaged over each cell, across which B is all but straight
        part = np.clip((c + slope) / (2 * slope), 0, 1)
        V = np.where(part < 1, part * part * slope, c)
        tang = [phi * part * g for g in dB]
    V, tang = back(V, tang, T, 0.0, int(nt))
    out = {"PV": at(x, V, x0, h, 0), "Vega": at(x, tang[0], x0, h, 0), "Rho": at(x, tang[1], x0, h, 0)}
    if not hw:    # r0 is the state itself, and the law does not change with time
        # the one-sided difference at r = 0 is first order, which shows in the curvature of the few nodes beside it
        p1, p2 = at(x, V, x0, h, 1), at(x, V, max(x0, x[5]), h, 2)
        mu0, a0 = np.interp(x0, x, mu), np.interp(x0, x, a)
        out.update(Rho=p1, Gamma=p2, Theta=-float(a0 * p2 + mu0 * p1 - x0 * out["PV"]))
    return out


def pde(deck_or_model: dict, leg: dict, opts: dict | None = None) -> dict | None:
    m, o = deck_or_model, opts or DEFAULTS[".pde"]
    if m["kind"] in RATES:
        return pde_rates(m, leg, int(o["nx"]), int(o["nt"]))
    if leg["kind"] not in VANILLA:
        return None
    if m["kind"] in ("gbm", "cev", "merton", "kou"):
        return pde1d(m, leg, int(o["nx"]), int(o["nt"]))
    if m["kind"] == "heston" and leg["kind"] != "forward":
        return pde2d(m, leg)
    return None


# --- the forward equation --------------------------------------------------------------------------------------------------------

def chang_cooper(mu_half, a_half, a, h, hw):
    """d/dx of the flux mu p - d(a p)/dx, exponentially fitted (Chang and Cooper; Scharfetter and Gummel) in u = a p.

    No off-diagonal is ever negative: mass is conserved and densities stay positive."""
    pe = np.clip(mu_half * h / np.maximum(a_half, 1e-300), -500, 500)
    bern = lambda y: np.where(np.abs(y) < 1e-8, 1 - y / 2, y / np.where(y == 0, 1, np.expm1(y)))
    right, left = a[:-1] / h * bern(-pe), a[1:] / h * bern(pe)    # flux = right p_i - left p_{i+1}
    lo, di, up = np.zeros_like(hw), np.zeros_like(hw), np.zeros_like(hw)
    di[:-1] -= right / hw[:-1]; up[:-1] += left / hw[:-1]
    di[1:] -= left / hw[1:]; lo[1:] += right / hw[1:]
    return lo, di, up


def fokker_planck(m: dict, T: float, nx: int = 400, nt: int = 0) -> dict:
    """Density of log S from a point at S0 (GBM, CEV), or of the short rate (Vasicek, CIR)."""
    if m["kind"] == "heston":
        return fokker_planck_heston(m, T)
    if m["kind"] in ("vasicek", "cir"):
        s = m["sigma"] * (math.sqrt(max(m["r0"], m["theta"])) if m["kind"] == "cir" else 1)
        sd = s * math.sqrt((1 - math.exp(-2 * m["kappa"] * T)) / (2 * m["kappa"]))
        lo, hi, x0 = min(m["r0"], m["theta"]) - 8 * sd, max(m["r0"], m["theta"]) + 8 * sd, m["r0"]
        if m["kind"] == "cir":
            lo, hi = 0.0, hi + 4 * sd
        gen = lambda y: (k.var_gen(y, m["kappa"], m["theta"], m["sigma"])[0],
                         k.var_gen(y, m["kappa"], m["theta"], m["sigma"])[1] if m["kind"] == "cir" else np.full_like(y, 0.5 * m["sigma"] ** 2))
    elif m["kind"] in ("gbm", "cev"):
        sd, x0 = m["sigma"] * math.sqrt(T), math.log(m["S0"])
        lo, hi = x0 - 8 * sd - abs(m["r"] - m["q"]) * T, x0 + 8 * sd + abs(m["r"] - m["q"]) * T
        lo -= 6 * sd if m["kind"] == "cev" else 0
        if reaches_zero(m):    # above beta = 1/2 the density piles up at zero, so the grid goes further down
            lo, hi = max(lo, x0 + near_zero(m, T) - math.log(1e3) * min(1, max(0, 0.5 / (1 - m["beta"]) - 1))), x0 + upper(m, 0, 8 * sd) + abs(m["r"] - m["q"]) * T
        gen = lambda y: (lambda o: (o[0], o[3]))(coefs(m, y))
    else:
        raise Refused(f"no forward equation for {m['kind']}")
    h = (hi - lo) / nx
    if m["kind"] != "cir":
        lo += x0 - (lo + round((x0 - lo) / h) * h)
        x = lo + h * np.arange(nx + 1)
    else:
        x = lo + h * (np.arange(nx + 1) + 0.5)
    mu, a = gen((x[1:] + x[:-1]) / 2)
    lo_, di, up = chang_cooper(np.broadcast_to(mu, nx), np.broadcast_to(a, nx), np.broadcast_to(gen(x)[1], nx + 1), h, np.full(nx + 1, h))
    if reaches_zero(m):    # the transpose of the PDE's own differences; what leaves by the lower edge has reached zero, and stays there
        down, rise = level_differences(*gen(x), h)
        rise[-1] = 0
        lo_, di, up = np.r_[0, rise[:-1]], -down - rise, np.r_[down[1:], 0]
    p = np.zeros(nx + 1)
    i = min(int((x0 - x[0]) / h + 1e-9), nx - 1)
    f = (x0 - x[i]) / h
    p[i], p[i + 1] = (1 - f) / h, f / h
    # Crank-Nicolson keeps p >= 0 while dt max|A_ii| <= 2; a few implicit steps first spread the point.
    # Near zero CEV moves so fast that this would take millions of steps: there a cell is solved implicitly as far as p >= 0 needs.
    nt = max(int(nt), math.ceil(T * float(np.max(-di)) / 2), 100)
    nt = min(nt, 2000) if reaches_zero(m) else nt
    dt, mass, low, rows, every, zero = T / nt, 0.0, 0.0, [], max(1, nt // 64), 0.0
    now = np.minimum(0.5, 1 / np.maximum(-di * dt, 1e-300))    # the explicit share of each cell's step
    leak = -(di + np.r_[lo_[1:], 0] + np.r_[0, up[:-1]])[0]    # the rate at which the lowest cell empties into zero
    for s in range(nt):
        if s < 2:
            for _ in range(2):
                p = tri_solve(-dt / 2 * lo_, 1 - dt / 2 * di, -dt / 2 * up, p)
                zero += dt / 2 * h * leak * p[0]
        else:
            part = now * p
            rhs = p + dt * di * part
            rhs[1:] += dt * lo_[1:] * part[:-1]
            rhs[:-1] += dt * up[:-1] * part[1:]
            then = dt * (1 - now)
            p = tri_solve(-np.r_[0, then[:-1]] * lo_, 1 - then * di, -np.r_[then[1:], 0] * up, rhs)
            zero += h * leak * (dt * part[0] + then[0] * p[0])
        mass, low = max(mass, abs(p.sum() * h + zero - 1)), min(low, float(p.min()))
        if s % every == every - 1 or s == nt - 1:
            rows.append(((s + 1) * dt, p.copy()))
    return {"x": x, "p": p, "h": h, "log": m["kind"] in ("gbm", "cev"), "mass_error": mass, "lowest": low, "rows": rows, "zero": zero}


def fokker_planck_heston(m: dict, T: float, ny: int = 300, nv: int = 160, nt: int = 600) -> dict:
    """Density of (y, v), y = log(S/F) - (rho/xi) v, then of log S. No cross term, so implicit splitting stays positive."""
    kap, the, xi, rho, v0 = m["kappa"], m["theta"], m["xi"], m["rho"], m["v0"]
    vbar = max(v0, the)
    vmax = vbar + 8 * xi * math.sqrt(vbar * min(T, 1 / kap)) + 3 * xi * xi * min(T, 1 / kap)
    edges = vmax * np.linspace(0, 1, nv + 1) ** 3
    v, hw = (edges[1:] + edges[:-1]) / 2, np.diff(edges)
    y0 = -rho / xi * v0
    wide = 7 * math.sqrt(vbar * T) + 1.2 * xi * T * math.sqrt(vbar) + 0.05
    ymid = y0 - 0.5 * the * T - rho / xi * (the - v0) * (1 - math.exp(-kap * T))
    lo, hi = min(y0, ymid) - wide - abs(rho) / xi * vbar, max(y0, ymid) + wide + abs(rho) / xi * vbar
    h = (hi - lo) / ny
    y = lo + h * (np.arange(ny) + 0.5)
    mv, av = k.var_gen(edges[1:-1], kap, the, xi)
    L2 = [w[:, None] for w in chang_cooper(mv, av, k.var_gen(v, kap, the, xi)[1], np.diff(v), hw)]
    my, ay = k.fp_heston(v, kap, the, xi, rho)
    L1 = [np.array(w) for w in zip(*(chang_cooper(np.full(ny - 1, my[j]), np.full(ny - 1, ay[j]), np.full(ny, ay[j]), h, np.full(ny, h)) for j in range(nv)))]
    P = np.zeros((nv, ny))
    j, i = np.searchsorted(v, v0) - 1, int((y0 - y[0]) / h)
    fj, fi = (v0 - v[j]) / (v[j + 1] - v[j]), (y0 - y[i]) / h
    for jj, wj in ((j, 1 - fj), (j + 1, fj)):
        for ii, wi in ((i, 1 - fi), (i + 1, fi)):
            P[jj, ii] = wj * wi / (hw[jj] * h)
    dt, mass, low = T / nt, 0.0, 0.0
    in_v = lambda P, w: thomas(-w * L2[0], 1 - w * L2[1], -w * L2[2], P)
    in_y = lambda P, w: thomas(-w * L1[0].T, 1 - w * L1[1].T, -w * L1[2].T, P.T).T
    for _ in range(nt):
        P = in_v(in_y(in_v(P, dt / 2), dt), dt / 2)
        mass, low = max(mass, abs((P * hw[:, None]).sum() * h - 1)), min(low, float(P.min()))
    # log(S/F) = y + (rho/xi) v: each row lands shifted, and is shared between the two nearest cells
    x = lo - abs(rho) / xi * vmax + h * np.arange(ny + int(2 * abs(rho) / xi * vmax / h) + 3)
    p = np.zeros(len(x))
    for jj in range(nv):
        s = (y + rho / xi * v[jj] - x[0]) / h
        i0 = np.floor(s).astype(int)
        f = s - i0
        np.add.at(p, i0, P[jj] * hw[jj] * (1 - f))
        np.add.at(p, i0 + 1, P[jj] * hw[jj] * f)
    return {"x": x + math.log(m["S0"]) + (m["r"] - m["q"]) * T, "p": p, "h": h, "log": True, "mass_error": mass, "lowest": low, "rows": []}


# --- random numbers -----------------------------------------------------------------------------------------------------------------

REPS = 32    # independently scrambled Sobol sets; their spread is the standard error
U32 = 0xFFFFFFFF


def mix(h):
    h = np.asarray(h, dtype=np.uint64) & U32
    h = ((h ^ (h >> np.uint64(16))) * np.uint64(0x85EBCA6B)) & U32
    h = ((h ^ (h >> np.uint64(13))) * np.uint64(0xC2B2AE35)) & U32
    return h ^ (h >> np.uint64(16))


def hash3(a, b, c):
    u = np.uint64
    return mix(mix(mix(np.asarray(a, u) + u(0x9E3779B9)) ^ np.asarray(b, u)) * u(5) + u(0xE6546B64) ^ np.asarray(c, u))


def reverse(x):
    for s, mask in ((1, 0x55555555), (2, 0x33333333), (4, 0x0F0F0F0F), (8, 0x00FF00FF), (16, 0x0000FFFF)):
        x = ((x >> np.uint64(s)) & np.uint64(mask)) | ((x & np.uint64(mask)) << np.uint64(s))
    return x


def owen(x, seed):
    """Nested uniform scrambling by Laine and Karras's hash."""
    x = (reverse(x) + seed) & U32
    for c in (0x6C50B47C, 0xB82F1E52, 0xC7AFE638, 0x8D22F6E6):
        x = x ^ ((x * np.uint64(c)) & U32)
    return reverse(x)


class Draws:
    """Path i belongs to replicate i // n; its second half mirrors the first (antithetic). Dimensions past 64 are hashed."""

    def __init__(self, paths: int, seed: int):
        self.N, self.half, self.seed = paths, paths // (2 * REPS), int(seed)
        i = np.arange(paths)
        self.rep = (i // (2 * self.half)).astype(np.uint64)
        self.j = (i % self.half).astype(np.uint64)
        self.sign = np.where(i % (2 * self.half) < self.half, 1.0, -1.0)

    def uniform(self, dim: int) -> np.ndarray:
        key = hash3(self.seed, self.rep, dim)
        if dim < 64:
            x = np.zeros(self.N, dtype=np.uint64)
            for b in range(32):
                if self.half >> b == 0:
                    break
                x ^= np.where((self.j >> np.uint64(b)) & np.uint64(1), np.uint64(SOBOL[dim][b]), np.uint64(0))
            bits = owen(x, key)
        else:
            bits = hash3(key, self.j, dim)
        u = (bits.astype(float) + 0.5) / 2**32
        return np.where(self.sign > 0, u, 1 - u)

    def normal(self, dim: int) -> np.ndarray:
        return ndtri(self.uniform(dim))


def bridge(t: np.ndarray):
    """The order in which a Brownian path is filled in: the end first, then midpoints. (index, left, right) each."""
    out, queue = [(len(t) - 1, 0, None)], [(0, len(t) - 1)]
    while queue:
        a, b = queue.pop(0)
        if b - a > 1:
            c = (a + b) // 2
            out.append((c, a, b))
            queue += [(a, c), (c, b)]
    return out


def brownian(dr: Draws, t: np.ndarray, factors: int) -> np.ndarray:
    """z[f, i, path]: standard normal increments, with the first Sobol dimensions spent on the coarsest moves."""
    n = len(t) - 1
    z = np.empty((factors, n, dr.N))
    for f in range(factors):
        W = np.zeros((n + 1, dr.N))
        for lev, (c, a, b) in enumerate(bridge(t)):
            g = dr.normal(lev * factors + f)
            if b is None:
                W[c] = math.sqrt(t[c] - t[a]) * g
            else:
                w = (t[c] - t[a]) / (t[b] - t[a])
                W[c] = (1 - w) * W[a] + w * W[b] + math.sqrt((t[c] - t[a]) * (1 - w)) * g
        z[f] = np.diff(W, axis=0) / np.sqrt(np.diff(t))[:, None]
    return z


# --- Monte Carlo -----------------------------------------------------------------------------------------------------------------------

def grid(m: dict, legs: list, steps: int, fine: bool = False) -> np.ndarray:
    """Every date a leg looks at; and, for a law without an exact step, enough points between."""
    T = max(g["T"] for g in legs)
    t = {0.0}
    for g in legs:
        t.add(g["T"])
        if g["kind"].startswith("asian"):
            t |= {g["T"] * (i + 1) / int(g["obs"]) for i in range(int(g["obs"]))}
        if m["kind"] in ("merton", "kou") and ("B" in g or g["kind"].startswith("lookback")):
            fine = True
    if fine or m["kind"] in ("cev", "heston", "sabr", "cir"):
        t |= {T * (i + 1) / int(steps) for i in range(int(steps))}
    t = np.array(sorted(t))
    return t[np.r_[True, np.diff(t) > 1e-9 * T]]


def index(t: np.ndarray, when: float) -> int:
    return int(np.argmin(np.abs(t - when)))


def jumps(m: dict, dr: Draws, dt: float, dim: int) -> np.ndarray:
    """The sum of the log jumps in one step, from uniforms numbered from dim."""
    lam = m["lambda"] * dt
    u, p, c, n = dr.uniform(dim), math.exp(-lam), math.exp(-lam), np.zeros(dr.N)
    for j in range(1, 200):
        more = u > c
        if not more.any():
            break
        n += more
        p *= lam / j
        c += p
    if m["kind"] == "merton":
        return k.merton_J(n, m["muJ"], m["sigmaJ"], dr.normal(dim + 1))[0]
    J = np.zeros(dr.N)
    for j in range(int(n.max())):
        w = dr.uniform(100000 + dim * 64 + j)
        up = w < m["p"]
        e = -np.log(np.where(up, w / max(m["p"], 1e-300), (1 - w) / max(1 - m["p"], 1e-300)))
        J += (n > j) * np.where(up, e / m["eta1"], -e / m["eta2"])
    return J


def reaches_zero(m: dict) -> bool:
    """Whether S can get to zero and be absorbed there. Above beta = 0.99 it is out of reach, and Milstein's step does."""
    return m["kind"] == "cev" and m["beta"] < 0.99


def cut_moment(n: float, z0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log E[(Z - z0)^n; Z > z0] for a standard normal Z, and its slope in z0: the trapezium rule over log(Z - z0)."""
    top = (np.sqrt(z0 * z0 + 4 * (n + 1)) - z0) / 2
    top = np.where(z0 > 0, (n + 1) / (top + z0), top)    # the same number, without the cancellation
    step = 0.35 / np.sqrt(top * top + n + 1)
    y = np.exp(np.log(top) + step * np.arange(-120, 41)[:, None])
    e = (n + 1) * np.log(y) - (y + z0) ** 2 / 2
    most = e.max(axis=0)
    p = np.exp(e - most)
    total = p.sum(axis=0)
    return most + np.log(total * step) - 0.5 * math.log(2 * math.pi), -(p * (y + z0)).sum(axis=0) / total


def cev_moment(nu: float, lam: float) -> float:
    """log E[S'^2] / S^2 of driftless CEV over a step, with nu = 1/(2(1 - beta)) and lam = 2 nu^2 / w: exact, zero absorbing."""
    if lam > 40:    # the large-lam series, up to its smallest term
        over, term = 0.0, 1.0
        for j in range(1, 400):
            nxt = term * (j - 1 - nu) * (j - 1 - 2 * nu) / (j * lam)
            if abs(nxt) < 1e-17 * over or (j > 2 * nu and abs(nxt) > abs(term)):
                break
            term = nxt
            over += term
        return math.log1p(over)
    total = term = 1.0
    for j in range(2000):
        term *= (1 + 2 * nu + j) / (1 + nu + j) * lam / (j + 1)
        total += term
        if term < 1e-17 * total:
            break
    return math.lgamma(1 + 2 * nu) - math.lgamma(1 + nu) - nu * math.log(lam) - lam + math.log(total)


def small_step(n: float, w: float) -> tuple[float, float]:
    """(a, b) where nothing is cut off, a sum of the normal's own moments: the quadrature would lose six digits of a - 1 here."""
    def over(m, e):    # E[(1 + sqrt(e) Z)^m] - 1 and its slope in log e
        total, slope, term = 0.0, 0.0, 1.0
        for j in range(1, 400):
            nxt = term * (m - 2 * j + 2) * (m - 2 * j + 1) / (2 * j) * e
            if abs(nxt) < 1e-17 * abs(total) or (2 * j > m and abs(nxt) > abs(term)):
                break
            term = nxt
            total += term
            slope += j * term
        return total, slope
    want, e = cev_moment(n / 2, n * n / 2 / w), w / n**2
    for _ in range(30):
        (two, dtwo), (one, done) = over(2 * n, e), over(n, e)
        move = (math.log1p(two) - 2 * math.log1p(one) - want) / (dtwo / (1 + two) - 2 * done / (1 + one))
        e *= math.exp(-move)
        if abs(move) < 1e-15:
            break
    a = math.sqrt(w / n**2 / e)
    return a, n * math.log(a) + math.log1p(over(n, e)[0])


ZERO_SHARE = 1e-4    # with more of the paths than this at zero, CEV's Greeks are taken by differences
CEV_NODES, CEV_LO = 160, math.log(1e-4)


def cev_nodes(beta: float, logw: np.ndarray) -> np.ndarray:
    """(a - 1)/w and b/w of the step in sel/stochastic.sel at each log w: the cut-off normal with the step's exact mean and variance."""
    n, w = 1 / (1 - beta), np.exp(logw)
    want, scale = np.array([cev_moment(n / 2, n * n / 2 / v) for v in w]), np.sqrt(w) / n
    lo, hi = -1.5 / scale - 5, np.full(len(w), 40.0)
    z = np.clip(-1 / scale, lo, hi)
    for _ in range(60):    # Newton, kept inside the bracket
        (two, dtwo), (one, done) = cut_moment(2 * n, z), cut_moment(n, z)
        off = two - 2 * one - want
        lo, hi = np.where(off < 0, z, lo), np.where(off < 0, hi, z)
        new = z - off / (dtwo - 2 * done)
        new = np.where((new > lo) & (new < hi), new, (lo + hi) / 2)
        if np.all(np.abs(new - z) < 1e-13 * (1 + np.abs(z))):
            break
        z = new
    a, b = -z * scale, cut_moment(n, z)[0] + n * np.log(scale)
    for i in np.flatnonzero(scale < 0.1):    # zero is ten standard moves away
        a[i], b[i] = small_step(n, float(w[i]))
    return np.array([(a - 1) / w, b / w])


@functools.lru_cache(maxsize=16)
def cev_table(beta: float) -> tuple[float, np.ndarray]:
    """The spacing of the nodes in log w, and for each cell the cubics of a and b through the four nodes around it with their slopes in beta."""
    top = math.log(2e5 * (0.5 / (1 - beta)) ** 2)
    h = (top - CEV_LO) / (CEV_NODES - 1)
    at = CEV_LO + h * np.arange(-1, CEV_NODES + 1)
    y = cev_nodes(beta, at)
    e = 5e-3 * min(beta, 1 - beta)
    slope = (cev_nodes(beta + e, at) - cev_nodes(beta - e, at)) / (2 * e)
    y0, y1, y2, y3 = (y[:, i:len(at) - 3 + i] for i in range(4))
    cubic = [y1, y2 - y0 / 3 - y1 / 2 - y3 / 6, (y0 + y2) / 2 - y1, (y3 - y0) / 6 + (y1 - y2) / 2]
    return h, np.array([*(c[0] for c in cubic), *(c[1] for c in cubic), *((slope[:, 1:-2] + slope[:, 2:-1]) / 2)])


def cev_step(m: dict, S: np.ndarray, dt: float, z: np.ndarray, which: str = "") -> tuple:
    """One step of CEV: S and, for "_d" and "_tan", its first and second derivatives."""
    p = (S, m["r"], m["q"], m["sigma"], m["beta"], m["S0"], dt)
    if not reaches_zero(m):
        return (k.cev_tan if which == "_tan" else k.cev_step)(*p, z)
    h, cells = cev_table(m["beta"])
    y = (np.log(k.cev_w(*p)[0]) - CEV_LO) / h
    i = np.clip(y, 0, cells.shape[1] - 1).astype(int)
    o = getattr(k, "cev_zero" + which)(*p, z, CEV_LO, CEV_LO + h * i, h, m["beta"], *cells[:, i])
    gone = y > cells.shape[1]    # so close to zero that the step all but surely ends there
    return tuple(np.where(gone, 1e-8 * m["S0"] if j == 0 else 0.0, v) for j, v in enumerate(o)) if gone.any() else o


def simulate(m: dict, t: np.ndarray, dr: Draws, scheme: str = "", start: float = 0.0, z: np.ndarray | None = None) -> dict:
    """Paths of S on the grid t: S[i, path]; var[i] is the log variance of step i, J[i] its jump. z: the normals, if drawn already."""
    n, dts, kind = len(t) - 1, np.diff(t), m["kind"]
    two = kind in ("heston", "sabr")
    z = brownian(dr, t, 2 if two else 1) if z is None else z
    r, q = m["r"], m["q"]
    S = np.empty((n + 1, dr.N))
    S[0] = start or m["S0"]
    out = {"t": t, "S": S, "z": z, "J": None}
    if kind == "gbm":
        for i in range(n):
            S[i + 1] = (k.gbm_mil_step if scheme == "milstein" else k.gbm_step)(S[i], r, q, m["sigma"], dts[i], z[0, i])[0]
        out["var"] = m["sigma"] ** 2 * dts[:, None]
    elif kind == "cev":
        for i in range(n):
            S[i + 1] = cev_step(m, S[i], dts[i], z[0, i])[0]
        out["var"] = m["sigma"] ** 2 * dts[:, None] if reaches_zero(m) else m["sigma"] ** 2 * (S[:-1] / m["S0"]) ** (2 * m["beta"] - 2) * dts[:, None]
    elif kind == "heston":
        p = (m["kappa"], m["theta"], m["xi"])
        v = np.empty((n + 1, dr.N))
        v[0] = m["v0"]
        for i in range(n):
            if scheme == "truncation":
                o = k.heston_step(S[i], v[i], r, q, *p, m["rho"], dts[i], z[0, i], z[1, i])
                S[i + 1], v[i + 1] = o[0], o[6]
            else:    # here z[0] drives the variance, so its Sobol dimensions come first
                v[i + 1] = k.qe_step(v[i], *p, dts[i], z[0, i])[0]
                S[i + 1] = S[i] * np.exp(k.qe_logS(v[i], v[i + 1], r, q, *p, m["rho"], dts[i], z[1, i])[0])
        out["v"], out["var"] = v, (np.maximum(v[:-1], 0) + np.maximum(v[1:], 0)) / 2 * dts[:, None]
    elif kind == "sabr":    # the forward to the deck's one expiry
        S[0] *= math.exp((r - q) * t[-1])
        a, rho, var = np.full(dr.N, m["alpha"]), m["rho"], np.empty((n, dr.N))
        for i in range(n):
            o = k.sabr_step(S[i], a, m["beta"], m["nu"], rho, dts[i], z[1, i], z[0, i])
            var[i] = k.sabr_tv(a, o[1], m["S0"] * math.exp((r - q) * (t[-1] - (t[i] + t[i + 1]) / 2)), m["beta"], dts[i])[0]
            S[i + 1], a = o[0], o[1]
        S *= np.exp(-(r - q) * (t[-1] - t))[:, None]
        out["var"] = var
    else:
        comp = (k.merton_comp(m["lambda"], m["muJ"], m["sigmaJ"]) if kind == "merton" else k.kou_comp(m["lambda"], m["p"], m["eta1"], m["eta2"]))[0]
        J = np.empty((n, dr.N))
        for i in range(n):
            J[i] = jumps(m, dr, dts[i], n + 2 * i)
            S[i + 1] = k.jump_step(S[i], r, q, m["sigma"], comp, dts[i], z[0, i], J[i])[0]
        out.update(J=J, comp=comp, var=m["sigma"] ** 2 * dts[:, None])
    return out


def estimate(y: np.ndarray, controls: list) -> tuple[float, float]:
    """Mean and standard error over the replicates, after regressing out controls whose mean is zero."""
    if controls:
        C = np.array(controls)
        C = C[C.std(axis=1) > 1e-12 * (1 + np.abs(C).max(axis=1))]
        if len(C):
            D = C - C.mean(axis=1, keepdims=True)
            y = y - np.linalg.lstsq(D @ D.T, D @ (y - y.mean()), rcond=1e-12)[0] @ C
    rep = y.reshape(REPS, -1).mean(axis=1)
    return float(rep.mean()), float(rep.std(ddof=1) / math.sqrt(REPS))


def value(m: dict, leg: dict, sim: dict, dr: Draws) -> dict:
    """The discounted payoff on every path, and what its pathwise Greeks need: d/dS at each date, d/dvar at each step."""
    t, S, what = sim["t"], sim["S"], leg["kind"]
    j, D = index(t, leg["T"]), math.exp(-m["r"] * leg["T"])
    ST, dS, dvar, phi = S[j], {}, {}, phi_of(leg)
    if what == "forward":
        return {"y": D * (ST - leg["K"]), "dS": {j: np.full(dr.N, D)}, "dvar": {}}
    if what.startswith("digital"):
        return {"y": D * (phi * (ST - leg["K"]) > 0), "dS": None, "dvar": None}
    if what.startswith("asian"):
        M = int(leg["obs"])
        ids = [index(t, leg["T"] * (i + 1) / M) for i in range(M)]
        A = S[ids].mean(axis=0) if leg["avg"] == "arith" else np.exp(np.log(S[ids]).mean(axis=0))
        on = D * phi * (phi * (A - leg["K"]) > 0)
        return {"y": on * (A - leg["K"]), "dS": {i: on / M * (1 if leg["avg"] == "arith" else A / S[i]) for i in ids}, "dvar": {}}
    var, bent = sim["var"], m["kind"] == "sabr" or reaches_zero(m)
    if bent:    # the bridges run where the noise does not depend on S, whose exponential stands in for S; no pathwise Greeks come from it
        on_line = lambda s: np.exp(k.sabr_x(s, m["S0"], m["beta"])[0])
        S = on_line(S) if "B" in leg or what.startswith("lookback") else S
    if what.startswith("lookback"):
        if var is None:
            raise Refused(f"{leg['name']}: lookbacks are unsupported under {m['kind']}")
        side = phi if leg.get("K") else -phi
        best, where = S[0].copy(), np.full(dr.N, -1)
        parts = []
        for i in range(j):
            u = dr.uniform(50000 + i)
            end = S[i + 1] if sim["J"] is None else S[i + 1] * np.exp(-sim["J"][i])
            o = k.bridge_ext(S[i], end, side, np.broadcast_to(var[i], dr.N), u)
            e = o[0] if sim["J"] is None else side * np.maximum(side * o[0], side * S[i + 1])
            better = side * e > side * best
            best, where = np.where(better, e, best), np.where(better, i, where)
            parts.append(o)
        if bent:
            best = k.sabr_S(np.log(best), m["S0"], m["beta"])[0]
        if leg.get("K"):
            on = D * phi * (phi * (best - leg["K"]) > 0)
            y = on * (best - leg["K"])
        else:
            on, y = np.full(dr.N, -phi * D), D * phi * (ST - best)
            dS[j] = np.full(dr.N, phi * D)
        dS[0] = np.where(where < 0, on, 0)
        for i, o in enumerate(parts):
            w = np.where(where == i, on, 0)
            dS[i] = dS.get(i, 0) + w * o[1]
            dS[i + 1] = dS.get(i + 1, 0) + w * o[2]
            dvar[i] = w * o[3]
        return {"y": y, "dS": None if bent else dS, "dvar": dvar}
    on = D * phi * (phi * (ST - leg["K"]) > 0)
    y = on * (ST - leg["K"])
    if "B" not in leg:
        return {"y": y, "dS": {j: on}, "dvar": {}}
    if leg.get("rebate"):
        raise Refused(f"{leg['name']}: Monte Carlo has no rebates (the closed form and the PDE do)")
    if var is None:
        raise Refused(f"{leg['name']}: barriers are unsupported under {m['kind']}")
    side, alive, parts, B = 1.0 if leg["barrier"][0] == "u" else -1.0, np.ones(dr.N), [], on_line(leg["B"]) if bent else leg["B"]
    for i in range(j):
        end = S[i + 1] if sim["J"] is None else S[i + 1] * np.exp(-sim["J"][i])
        o = k.bridge_surv(S[i], end, B, side, np.maximum(np.broadcast_to(var[i], dr.N), 1e-30))
        alive = alive * o[0] * (1 if sim["J"] is None else side * (B - S[i + 1]) > 0)
        parts.append(o)
    knocked_in = leg["barrier"].endswith("in")
    w, sign = (1 - alive, -1.0) if knocked_in else (alive, 1.0)
    dS[j] = on * w
    for i, o in enumerate(parts):
        rest = sign * y * np.divide(alive, o[0], out=np.zeros(dr.N), where=o[0] > 1e-14)
        dS[i] = dS.get(i, 0) + rest * o[1]
        dS[i + 1] = dS.get(i + 1, 0) + rest * o[2]
        dvar[i] = rest * o[3]
    return {"y": y * w, "dS": None if bent else dS, "dvar": dvar, "alive": alive, "plain": y}


def adjoint(m: dict, leg: dict, sim: dict, val: dict) -> dict:
    """One reverse sweep: the derivative of each path's payoff in S0, r, T and every model parameter."""
    t, S, z, kind = sim["t"], sim["S"], sim["z"], m["kind"]
    j, dts = index(t, leg["T"]), np.diff(t)
    r, q, N, T = m["r"], m["q"], S.shape[1], leg["T"]
    g = {"r": -T * val["y"], "T": -r * val["y"]}
    lam, lv = np.zeros(N) + val["dS"].get(j, 0), np.zeros(N)
    add = lambda name, v: g.__setitem__(name, g.get(name, 0) + v)
    for i in range(j - 1, -1, -1):
        dt, w = dts[i], dts[i] / T
        if kind == "gbm":
            _, dS, dr_, _, ds, dd = k.gbm_step(S[i], r, q, m["sigma"], dt, z[0, i])
            add("sigma", lam * ds)
        elif kind == "cev":
            _, dS, dr_, _, ds, db, dd = cev_step(m, S[i], dt, z[0, i], "_d" if reaches_zero(m) else "")
            add("sigma", lam * ds); add("beta", lam * db)
        elif kind == "heston":
            v = sim["v"][i]
            _, dS, dSv, dr_, _, dd, _, vv, vk, vt, vx, vr, vd = k.heston_step(S[i], v, r, q, m["kappa"], m["theta"], m["xi"], m["rho"], dt, z[0, i], z[1, i])
            for name, d in (("kappa", vk), ("theta", vt), ("xi", vx), ("rho", vr)):
                add(name, lv * d)
            add("T", lv * vd * w)
            lv = lam * dSv + lv * vv
        else:
            _, dS, dr_, _, ds, _, dd, _ = k.jump_step(S[i], r, q, m["sigma"], sim["comp"], dt, z[0, i], sim["J"][i])
            add("sigma", lam * ds)
        add("r", lam * dr_); add("T", lam * dd * w)
        if i in val["dvar"] and kind == "gbm":
            add("sigma", val["dvar"][i] * 2 * m["sigma"] * dt); add("T", val["dvar"][i] * m["sigma"] ** 2 * w)
        lam = lam * dS + val["dS"].get(i, 0)
    g["S0"] = lam
    if kind == "heston":
        g["v0"] = lv
    if kind in ("merton", "kou"):
        del g["T"]    # the number of jumps moves with T too, and a path does not show that
    return g


def second_order(m: dict, leg: dict, sim: dict, val: dict) -> dict:
    """GBM only. Smooth payoffs: pathwise once, likelihood ratio once. Digitals and barriers: likelihood ratio throughout."""
    t, S = sim["t"], sim["S"]
    j, dts = index(t, leg["T"]), np.diff(t)
    p = (m["r"], m["q"], m["sigma"])
    if leg["kind"] in ("digital-call", "digital-put") or "B" in leg:
        def ratio(y, B, side):
            keep = y != 0
            tot = np.zeros((5, S.shape[1]))
            for i in range(j):
                a, b = np.where(keep, S[i], m["S0"]), np.where(keep, S[i + 1], m["S0"])
                o = k.lr_logp(a, b, *p, dts[i], B, side)
                if i == 0:
                    first = o
                tot += np.array([o[3], o[4], o[6], o[7] * dts[i] / leg["T"], 0 * a])
            ls, lss, lsv = first[1], first[2], first[5]
            return {"S0": y * ls, "SS": y * (ls * ls + lss), "sigma": y * tot[0], "ss": y * (tot[0] ** 2 + tot[1]), "Ss": y * (ls * tot[0] + lsv),
                    "r": y * (tot[2] - leg["T"]), "T": y * (tot[3] - m["r"])}
        if "B" not in leg:
            return ratio(val["y"], 2 * m["S0"], 0.0)
        out = ratio(val["plain"] * val["alive"], leg["B"], 1.0)
        if leg["barrier"].endswith("in"):
            van = ratio(val["plain"], 2 * m["S0"], 0.0)
            out = {n: van[n] - out[n] for n in out}
        return out
    first = k.lr_logp(S[0], S[1], *p, dts[0], 2 * m["S0"], 0.0)[1]
    ls = sum(k.lr_logp(S[i], S[i + 1], *p, dts[i], 2 * m["S0"], 0.0)[3] for i in range(j))
    gam = van = vol = 0.0
    for i, w in val["dS"].items():
        a, aS, _, b, bS, bs_ = k.gbm_tan(S[i], m["S0"], *p, t[i])
        gam = gam + w * (a * first + aS)
        van = van + w * (b * first + bS)
        vol = vol + w * (b * ls + bs_)
    return {"SS": gam, "Ss": van, "ss": vol}


def given_variance(m: dict, t: np.ndarray, z: np.ndarray, whens: list, h: float = 0.05) -> dict:
    """Heston paths of the variance only, from sqrt(v0) and from h of it either side. Given that path, log S is normal, so
    each expiry needs just a factor on S0 and the variance left over."""
    p, out = (m["kappa"], m["theta"], m["xi"]), {j: [] for j in whens}
    for up in (0, h, -h):
        v = np.full(z.shape[1], m["v0"] * (1 + up) ** 2)
        a, w = np.zeros(len(v)), np.zeros(len(v))
        for i, dt in enumerate(np.diff(t)[:max(whens)]):
            vn = k.qe_step(v, *p, dt, z[i])[0]
            mean, var = k.qe_given_v(v, vn, m["r"], m["q"], *p, m["rho"], dt)
            a, w, v = a + mean, w + var, vn
            if i + 1 in out:
                T = t[i + 1]
                out[i + 1].append((np.exp(a + w / 2 - (m["r"] - m["q"]) * T), np.sqrt(np.maximum(w, 1e-14) / T)))
    return out


def ends_only(leg: dict) -> bool:
    """Whether the payoff has a strike and depends on nothing but S at expiry."""
    return leg["kind"] in ("call", "put", "digital-call", "digital-put") and "B" not in leg


def smoothed(m: dict, leg: dict, sim: dict, mixed: dict | None) -> dict:
    """First and second order for a payoff of S at expiry under Heston or CEV. The expectation over the last source of noise is
    taken exactly, which rounds off the kink or the jump, and what is left can be differentiated path by path."""
    t, S0, K, r, q, phi = sim["t"], m["S0"], leg["K"], m["r"], m["q"], phi_of(leg)
    j, digital = index(t, leg["T"]), leg["kind"].startswith("digital")
    if m["kind"] == "heston":    # Black-Scholes given the variance path; central differences in sqrt(v0) on the same draws
        s, h, got = math.sqrt(m["v0"]), 0.05 * math.sqrt(m["v0"]), []
        for factor, vol in mixed[j]:
            o = (k.bs_digital if digital else k.bs)(S0 * factor, K, leg["T"], r, q, vol, phi)
            got.append((o[0], o[1] * factor, o[2] * factor**2))
        mid, up, dn = got
        return {"S0": mid[1], "SS": mid[2], "v0": (up[0] - dn[0]) / (2 * h) / (2 * s), "Ss": (up[1] - dn[1]) / (2 * h), "ss": (up[0] - 2 * mid[0] + dn[0]) / h**2}
    p, x = (r, q, m["sigma"], m["beta"], S0), sim["S"]
    a, b, aa, ab, bb = 1.0, 0.0, 0.0, 0.0, 0.0    # dS/dS0, dS/dsigma and the second derivatives, step by step
    for i in range(j):
        dt = t[i + 1] - t[i]
        if i < j - 1:
            f, fS, fs, fSS, fSs, fss = cev_step(m, x[i], dt, sim["z"][0, i], "_tan")
        else:
            f, fS, fs, fSS, fSs, fss = (k.cev_last_digital if digital else k.cev_last)(x[i], K, dt, *p, phi)
        aa, ab, bb = fSS * a * a + fS * aa, (fSS * b + fSs) * a + fS * ab, fSS * b * b + 2 * fSs * b + fss + fS * bb
        a, b = fS * a, fS * b + fs
    D = math.exp(-r * t[j - 1])
    return {"S0": D * a, "SS": D * aa, "sigma": D * b, "Ss": D * ab, "ss": D * bb}


def bumped(m: dict, leg: dict, sim: dict, dr: Draws, near: dict) -> dict:
    """The Greeks of a CEV leg when paths reach zero, by central differences on the same draws. The derivative of a path dies with
    it at zero, and what the survivors carry instead sits in a few huge ones, so an average of derivatives does not settle.

    A path from S0 e^x at volatility sigma e^y is e^(y/c) times the one from S0 e^(x - y/c) at sigma, c = 1 - beta. So the paths
    from S0 e^h and S0 e^-h give both orders in S0 and sigma; r, T and beta take a pair of their own each. near keeps them all.

    h is wide because two such paths may part at zero for good, which costs a second difference a variance of order h^-3."""
    t, S0, sigma, c = sim["t"], m["S0"], m["sigma"], 1 - m["beta"]
    h = 0.2 * min(1.0, sigma * math.sqrt(leg["T"]))

    def paths(name, side):
        key = (name, side, h if name == "S0" else 0)
        if key not in near:
            if name == "S0":
                near[key] = (m, simulate(m, t, dr, start=S0 * math.exp(side * h), z=sim["z"]))
            else:
                size = {"r": 0.01, "beta": 0.1 * min(m["beta"], c), "T": 0.05}[name]
                there = m if name == "T" else {**m, name: m[name] + side * size}
                near[key] = (there, simulate(there, t * (1 + side * size) if name == "T" else t, dr, z=sim["z"]))
        return near[key]

    def at(s, grow):
        got = sim if s == 0 else paths("S0", s)[1]
        return value(m, leg, {**got, "S": got["S"] * math.exp(grow * h)}, dr)["y"]
    mid, up, dn, wide, slim, out, back = at(0, 0), at(1, 0), at(-1, 0), at(-1, 1), at(1, -1), at(0, 1), at(0, -1)

    def slopes(hi, lo, x, e):    # both derivatives at x, from its values at x e^e, x and x e^-e
        a, b = x * math.expm1(e), -x * math.expm1(-e)
        return (b * b * (hi - mid) + a * a * (mid - lo)) / (a * b * (a + b)), 2 * (b * (hi - mid) - a * (mid - lo)) / (a * b * (a + b))
    got = {**dict(zip(("S0", "SS"), slopes(up, dn, S0, h))), **dict(zip(("sigma", "ss"), slopes(wide, slim, sigma, c * h))),
           "Ss": (out + back - up - dn - wide - slim + 2 * mid) / (2 * h * c * h) / (S0 * sigma)}
    for name in ("r", "T", "beta"):
        (a, hi), (b, lo) = paths(name, 1), paths(name, -1)
        T = (leg["T"] * hi["t"][-1] / t[-1], leg["T"] * lo["t"][-1] / t[-1])
        width = T[0] - T[1] if name == "T" else a[name] - b[name]
        got[name] = (value(a, {**leg, "T": T[0]}, hi, dr)["y"] - value(b, {**leg, "T": T[1]}, lo, dr)["y"]) / width
    return got


def monte_carlo(deck: dict) -> dict:
    """Every leg on one set of paths, with control variates; pathwise Greeks; the portfolio's VaR and CVaR."""
    m, legs, o = deck["model"], deck["legs"], deck["mc"]
    dr = Draws(int(o["paths"]), int(o["seed"]))
    if m["kind"] == "basket":
        return mc_basket(deck, dr)
    if m["kind"] in RATES:
        return mc_rates(deck, dr)
    steps, r, q, S0 = int(o["steps"]), m["r"], m["q"], m["S0"]
    straight = [g for g in legs if g["ex"] == "european"]
    out, total = {"legs": {}, "paths": dr.N}, np.zeros(dr.N)
    if straight:
        t = grid(m, straight, steps)
        sim = simulate(m, t, dr)
        smooth = simulate(m, t, dr, "truncation") if m["kind"] == "heston" else sim
        ends = {index(t, g["T"]) for g in straight if ends_only(g)}
        mixed = given_variance(m, t, sim["z"][0], sorted(ends)) if m["kind"] == "heston" and ends else None
        jT = len(t) - 1
        z, near = sim["S"][jT] * math.exp(-(r - q) * t[jT]) / S0 - 1, {}
        out["martingale"] = estimate(z, [])
    for g in legs:
        if g["ex"] != "european":
            res = lsm(m, g, steps, dr.N, int(o["seed"]))
            total += g["qty"] * res.pop("paths")
            out["legs"][g["name"]] = res
            continue
        try:
            val = value(m, g, sim, dr)
        except Refused as e:
            out["legs"][g["name"]] = {"refused": str(e)}
            total = total + np.nan
            continue
        total = total + g["qty"] * val["y"]
        ST = sim["S"][index(t, g["T"])]
        ctl = [ST * math.exp(-r * g["T"]) - S0 * math.exp(-q * g["T"])]
        ctl += extra_controls(m, g, sim, dr, ST)
        pv, se = estimate(val["y"], ctl)
        res = {"PV": pv, "se": se}
        zero = reaches_zero(m) and float(np.mean(sim["S"][index(t, g["T"])] < 1e-6 * S0)) > ZERO_SHARE
        if zero and ("B" not in g and not g["kind"].startswith("lookback")):
            adj = bumped(m, g, sim, dr, near)
        elif m["kind"] in ("gbm", "cev", "heston", "merton", "kou") and val["dS"] is not None and (m["kind"] == "gbm" or not val["dvar"]):
            pw = val if smooth is sim else value(m, g, smooth, dr)
            adj = adjoint(m, g, smooth, pw)
            if m["kind"] == "gbm" and not g["kind"].startswith("lookback"):
                adj.update({n: v for n, v in second_order(m, g, sim, val).items() if n in ("SS", "Ss", "ss")})
        elif m["kind"] == "gbm" and val["dS"] is None:
            adj = second_order(m, g, sim, val)
        else:
            adj = {}
        if m["kind"] in ("cev", "heston") and ends_only(g) and not zero:
            adj = {**adj, **smoothed(m, g, sim, mixed)}    # and better than the pathwise first order, which steps the variance more crudely
        for n, name in (("S0", "Delta"), ("SS", "Gamma"), ("sigma", "Vega"), ("r", "Rho"), ("T", "Theta"), ("Ss", "Vanna"), ("ss", "Volga"),
                        ("v0", "d_v0"), ("kappa", "d_kappa"), ("theta", "d_theta"), ("xi", "d_xi"), ("rho", "d_rho"), ("beta", "d_beta")):
            if n in adj:
                a, b = estimate(adj[n], ctl[:1])
                res[name], res[name + "_se"] = (-a if n == "T" else a), b
        if "d_v0" in res:
            res["Vega"], res["Vega_se"] = 2 * math.sqrt(m["v0"]) * res["d_v0"], 2 * math.sqrt(m["v0"]) * res["d_v0_se"]
        out["legs"][g["name"]] = res
    out.update(tail(total))
    return out


def extra_controls(m: dict, g: dict, sim: dict, dr: Draws, ST: np.ndarray) -> list:
    r, T, K = m["r"], g["T"], g.get("K")
    if K is None or g["kind"] == "forward":
        return []
    D, phi = math.exp(-r * T), phi_of(g)
    if m["kind"] == "gbm":
        if g["kind"].startswith("asian") and g["avg"] == "arith":
            geo = {**g, "avg": "geom"}
            return [value(m, geo, sim, dr)["y"] - closed(m, geo)["PV"]]
        if "B" in g or g["kind"].startswith(("asian", "lookback", "digital")):
            return [D * np.maximum(phi * (ST - K), 0) - float(k.bs(m["S0"], K, T, r, m["q"], m["sigma"], phi)[0])]
        return []
    if m["kind"] in ("cev", "heston"):    # a Black-Scholes path driven by the same noise
        j = index(sim["t"], T)
        dt = np.sqrt(np.diff(sim["t"])[:j])[:, None]
        if m["kind"] == "cev":
            W, s = (sim["z"][0, :j] * dt).sum(axis=0), m["sigma"]
        else:
            W = ((m["rho"] * sim["z"][0, :j] + math.sqrt(1 - m["rho"] ** 2) * sim["z"][1, :j]) * dt).sum(axis=0)
            s = math.sqrt(m["theta"] + (m["v0"] - m["theta"]) * (1 - math.exp(-m["kappa"] * T)) / (m["kappa"] * T))
        G = m["S0"] * np.exp((r - m["q"] - s * s / 2) * T + s * W)
        return [D * np.maximum(phi * (G - K), 0) - float(k.bs(m["S0"], K, T, r, m["q"], s, phi)[0])]
    return []


def tail(total: np.ndarray, q: float = 0.99) -> dict:
    """99% value at risk and expected shortfall of holding the book to its payoffs, against its mean, in today's money."""
    if not np.isfinite(total).all():
        return {}
    loss = np.sort(total.mean() - total)
    i = math.ceil(q * len(loss)) - 1
    return {"PV": float(total.mean()), "VaR99": float(loss[i]), "CVaR99": float(loss[i:].mean()), "sd": float(total.std())}


def laguerre(s: np.ndarray, d: int = 4) -> list:
    out = [np.ones_like(s), 1 - s]
    for n in range(1, d):
        out.append(((2 * n + 1 - s) * out[n] - n * out[n - 1]) / (n + 1))
    return out


def guide(m: dict, s, v, tau: float):
    """A volatility for Black-Scholes that roughly prices the rest of the option's life. It only has to give the regression a good
    shape to scale: under GBM it is exact, elsewhere the fitted rule makes up the difference."""
    kind = m["kind"]
    if kind == "heston":    # the mean variance still to come
        kt = max(m["kappa"] * tau, 1e-12)
        return np.sqrt(np.maximum(m["theta"] + (v - m["theta"]) * (-math.expm1(-kt) / kt), 1e-8))
    if kind == "cev":
        return m["sigma"] * (s / m["S0"]) ** (m["beta"] - 1)
    if kind == "merton":
        return math.sqrt(m["sigma"] ** 2 + m["lambda"] * (m["muJ"] ** 2 + m["sigmaJ"] ** 2))
    if kind == "kou":
        return math.sqrt(m["sigma"] ** 2 + 2 * m["lambda"] * (m["p"] / m["eta1"] ** 2 + (1 - m["p"]) / m["eta2"] ** 2))
    return m["sigma"]


def lsm(m: dict, leg: dict, steps: int, N: int, seed: int) -> dict:
    """Longstaff-Schwartz: the exercise rule is fitted on one set of paths and valued on another, so the price is biased low, never high.

    The regression also carries S at the exercise date, discounted, less S now. That is a martingale difference: it averages
    zero whatever is known now, so it takes noise out of the fit and leaves the continuation value alone."""
    if m["kind"] == "sabr" or "B" in leg:
        return {"refused": f"{leg['name']}: least-squares Monte Carlo is unsupported here", "paths": np.full(N, np.nan)}
    T, K, r, phi = leg["T"], leg["K"], m["r"], phi_of(leg)
    M = int(leg["dates"]) if leg["ex"] == "bermudan" else 50
    dates = T * np.arange(1, M + 1) / M
    sub = max(1, math.ceil(steps / M)) if m["kind"] in ("cev", "heston") else 1
    t = np.r_[0.0, (T * np.arange(1, M * sub + 1) / (M * sub))]
    rules, back = [None] * M, math.exp(-(r - m["q"]) * T / M)
    for run in (0, 1):
        sim = simulate(m, t, Draws(N, seed + 7919 * (1 - run)))
        S = sim["S"][::sub]
        cash, held = np.maximum(phi * (S[M] - K), 0), S[M].copy()    # held: S at the exercise date, discounted
        ex_at = np.full(N, M)
        for j in range(M - 1, 0, -1):
            cash, held = cash * math.exp(-r * T / M), held * back
            pay = phi * (S[j] - K)
            itm = np.nonzero(pay > 0)[0]
            if not len(itm):
                continue
            s, v = S[j][itm], sim["v"][::sub][j][itm] if m["kind"] == "heston" else None
            tau = T * (M - j) / M
            eu = k.bs_pd(s, K, tau, r, m["q"], guide(m, s, v, tau), phi)[0]
            basis = laguerre(s / K) + [eu / K]
            if m["kind"] == "heston":
                v = v / m["theta"]
                basis += [v, v * v, v * basis[1], v * basis[2], v * basis[5], basis[1] * basis[5]]
            if run == 0 and len(itm) > 200:
                noise = (held[itm] - s) / K
                rules[j] = np.linalg.lstsq(np.array(basis + [noise * basis[i] for i in (0, 1, 2, 5)]).T, cash[itm], rcond=1e-10)[0][:len(basis)]
            if rules[j] is not None:
                wait = rules[j] @ np.array(basis)
                if m["kind"] == "gbm":    # waiting is worth the European price at least
                    wait = np.maximum(wait, eu)
                go = itm[pay[itm] > wait]
                cash[go], held[go], ex_at[go] = pay[go], S[j][go], j
        y = cash * math.exp(-r * T / M)
    ctl = [S[M] * math.exp(-r * T) - m["S0"] * math.exp(-m["q"] * T)]
    plain = {**leg, "ex": "european"}
    eu = closed(m, plain) or pde(m, plain)    # CEV has no closed price; the control also takes out most of its time-stepping error
    if eu:
        ctl.append(math.exp(-r * T) * np.maximum(phi * (S[M] - K), 0) - eu["PV"])
    # stopped at the exercise date, the discounted price is still a martingale: the best control there is
    at_ex = np.take_along_axis(S, ex_at[None], axis=0)[0]
    ctl.append(at_ex * np.exp(-(r - m["q"]) * ex_at * T / M) - m["S0"])
    pv, se = estimate(y, ctl)
    res = {"PV": pv, "se": se, "dates": M, "paths": y}
    if m["kind"] in ("gbm", "merton", "kou"):    # S_t is S0 times a factor, so the payoff's derivative is phi S/S0 at exercise
        d = np.where(y > 0, phi * at_ex / m["S0"] * np.exp(-r * ex_at * T / M), 0)
        res["Delta"], res["Delta_se"] = estimate(d, ctl[:1])
    if phi * (m["S0"] - K) > res["PV"]:
        res["PV"] = phi * (m["S0"] - K)
    return res


def mc_basket(deck: dict, dr: Draws) -> dict:
    m, A = deck["model"], deck["assets"]
    r, d = m["r"], len(A)
    w_, V = np.linalg.eigh(deck["corr"])
    L = np.linalg.qr((V * np.sqrt(np.maximum(w_, 0))).T)[1].T    # a Cholesky factor that a singular matrix has too
    L = L * np.where(np.diag(L) < 0, -1, 1)
    t = np.array(sorted({0.0} | {g["T"] for g in deck["legs"]}))
    z = brownian(dr, t, d)
    S = np.empty((d, len(t), dr.N))
    for a in range(d):
        S[a, 0] = A[a]["S0"]
        for i in range(len(t) - 1):
            S[a, i + 1] = k.gbm_step(S[a, i], r, A[a]["q"], A[a]["sigma"], t[i + 1] - t[i], np.tensordot(L[a], z[:, i], 1))[0]
    out, total = {"legs": {}, "paths": dr.N}, np.zeros(dr.N)
    for g in deck["legs"]:
        j, D = index(t, g["T"]), math.exp(-r * g["T"])
        X = np.array([A[a]["w"] * S[a, j] for a in range(d)])
        if g["kind"].startswith("basket"):
            phi = phi_of(g)
            on = phi * (phi * (X.sum(axis=0) - g["K"]) > 0)
            y, dX = on * (X.sum(axis=0) - g["K"]), np.array([on] * d)
        elif g["kind"] == "exchange":
            on = X[0] > X[1]
            y, dX = on * (X[0] - X[1]), np.array([on, -1.0 * on])
        else:
            pick = X.argmax(axis=0) if g["kind"] == "bestof-call" else X.argmin(axis=0)
            top = np.take_along_axis(X, pick[None], axis=0)[0]
            y, dX = np.maximum(top - g["K"], 0), np.array([(pick == a) & (top > g["K"]) for a in range(d)])
        ctl = [D * X[a] - A[a]["w"] * A[a]["S0"] * math.exp(-A[a]["q"] * g["T"]) for a in range(d)]
        pv, se = estimate(D * y, ctl)
        res = {"PV": pv, "se": se}
        for a in range(d):
            res["Delta" + str(a + 1)], res[f"Delta{a + 1}_se"] = estimate(D * dX[a] * X[a] / A[a]["S0"], ctl)
        out["legs"][g["name"]] = res
        total = total + g["qty"] * D * y
    out.update(tail(total))
    return out


def mc_rates(deck: dict, dr: Draws) -> dict:
    """The short rate and its integral: jointly exact for Vasicek and Hull-White, quadratic-exponential for CIR."""
    m, legs = deck["model"], deck["legs"]
    kind, r0, kap, sig = m["kind"], m["r0"], m["kappa"], m["sigma"]
    t = grid(m, legs, int(deck["mc"]["steps"]))
    n, dts = len(t) - 1, np.diff(t)
    z = brownian(dr, t, 1 if kind == "cir" else 2)
    x, I = np.empty((n + 1, dr.N)), np.zeros((n + 1, dr.N))
    x[0] = 0.0 if kind == "hullwhite" else r0
    the = 0.0 if kind == "hullwhite" else m["theta"]
    for i in range(n):
        if kind == "cir":
            x[i + 1] = k.qe_step(x[i], kap, the, sig, dts[i], z[0, i])[0]
            I[i + 1] = I[i] + (x[i] + x[i + 1]) / 2 * dts[i]
        else:
            mean, sd, Im, Iv, cov = k.ou_step(x[i], kap, the, sig, dts[i])
            x[i + 1] = mean + sd * z[0, i]
            I[i + 1] = I[i] + Im + cov / sd * z[0, i] + math.sqrt(max(float(Iv - (cov / sd) ** 2), 0)) * z[1, i]
    if kind == "hullwhite":    # the deterministic part that fits the flat curve, and its integral
        b = (1 - np.exp(-kap * t)) / kap
        I += (r0 * t + sig**2 / (2 * kap**2) * (t - 2 * b + (1 - np.exp(-2 * kap * t)) / (2 * kap)))[:, None]
    out, total = {"legs": {}, "paths": dr.N}, np.zeros(dr.N)
    for g in legs:
        j = index(t, g["T"])
        D = np.exp(-I[j])
        zero = closed_rates(m, {**g, "kind": "zcb"})["PV"]
        if g["kind"] == "zcb":
            y, ctl = D, []
        else:
            tau, phi = g["tau"], phi_of(g)
            if kind == "hullwhite":
                b = (1 - math.exp(-kap * tau)) / kap
                P = math.exp(-r0 * tau) * np.exp(-b * x[j] - 0.5 * b * b * sig**2 * (1 - math.exp(-2 * kap * g["T"])) / (2 * kap)
                                                 - b * float(k.hw_shift(g["T"], r0, kap, sig)[0] - r0))
            else:
                P = (k.vasicek_zcb if kind == "vasicek" else k.cir_zcb)(x[j], kap, the, sig, tau)[0]
            y = D * np.maximum(phi * (P - g["K"]), 0)
            ctl = [D - zero, D * P - closed_rates(m, {**g, "kind": "zcb", "T": g["T"] + tau})["PV"]]
        pv, se = estimate(y, ctl)
        out["legs"][g["name"]] = {"PV": pv, "se": se}
        total = total + g["qty"] * y
    out.update(tail(total))
    return out


def price(deck: dict) -> dict:
    """Every engine that applies to every leg, and the book's total by the best of them."""
    m, out = deck["model"], {"legs": {}, "notices": list(deck["notices"])}
    if not deck["legs"]:
        return out
    mc = monte_carlo(deck)
    for g in deck["legs"]:
        res = {"closed": closed(m, g, deck["assets"], deck["corr"]), "pde": pde(m, g, deck["pde"]), "mc": mc["legs"][g["name"]]}
        res["best"] = res["closed"] or res["pde"] or res["mc"]
        out["legs"][g["name"]] = res
    out["mc"] = {n: v for n, v in mc.items() if n != "legs"}
    out["total"] = {n: sum(g["qty"] * out["legs"][g["name"]]["best"].get(n, math.nan) for g in deck["legs"]) for n in NAMES}
    return out


# --- hedging ---------------------------------------------------------------------------------------------------------------------------

def hedge(deck: dict) -> dict:
    """Sell each vanilla of a GBM deck, hold its delta, rebalance n times: the spread of what is left over."""
    m, o = deck["model"], deck["hedge"]
    legs = [g for g in deck["legs"] if g["kind"] in ("call", "put") and "B" not in g and g["ex"] == "european"]
    if m["kind"] != "gbm" or not legs or len(legs) < len(deck["legs"]):
        raise Refused(".hedge: replicates European calls and puts under gbm")
    T = min(g["T"] for g in legs)
    if any(abs(g["T"] - T) > 1e-12 for g in legs):
        raise Refused(".hedge: every leg must have the same T")
    r, q, s, out = m["r"], m["q"], m["sigma"], []
    N = int(o["paths"])
    dr = Draws(max(64, N - N % 64), int(deck["mc"]["seed"]) + 101)
    book = lambda S, tau: np.sum([[g["qty"] * v for v in k.bs_pd(S, g["K"], tau, r, q, s, phi_of(g))] for g in legs], axis=0)
    for n in o["n"]:
        dt = T / n
        z = brownian(dr, np.linspace(0, T, n + 1), 1)[0]
        S = np.full(dr.N, m["S0"])
        v, d = book(S, T)
        paid = o["cost"] * np.abs(d) * S
        cash = v - d * S - paid
        for i in range(n):
            S = k.gbm_step(S, r, q, s, dt, z[i])[0]
            cash = cash * math.exp(r * dt) + d * (S / math.exp(-q * dt) - S)
            if i < n - 1:
                new = book(S, T - (i + 1) * dt)[1]
                cash = cash - (new - d) * S - o["cost"] * np.abs(new - d) * S
                d = new
        pay = np.sum([g["qty"] * np.maximum(phi_of(g) * (S - g["K"]), 0) for g in legs], axis=0)
        pnl = (cash + d * S - o["cost"] * np.abs(d) * S - pay) * math.exp(-r * T)
        out.append({"n": n, "mean": float(pnl.mean()), "sd": float(pnl.std()), "pnl": pnl})
    return {"runs": out}


# --- calibration ---------------------------------------------------------------------------------------------------------------------------

BOUNDS = {"heston": [(1e-4, 1.0), (0.05, 15.0), (1e-4, 1.0), (0.02, 3.0), (-0.98, 0.98)], "sabr": [(1e-4, 50.0), (-0.98, 0.98), (1e-3, 8.0)],
          "svi": [(-0.5, 2.0), (1e-5, 5.0), (-0.98, 0.98), (-2.0, 2.0), (1e-3, 3.0)]}


def heston_iv(p, S, K, T, r, q):
    """Implied volatility of a Heston price and its derivative in (v0, kappa, theta, xi, rho)."""
    o = quadrature(lambda u: k.heston_lewis_fit(S, K, T, r, q, *p, u), math.log(S / K) + (r - q) * T)
    F = S * math.exp((r - q) * T)
    phi = 1.0 if K >= F else -1.0
    pv = (S * math.exp(-q * T) if phi > 0 else K * math.exp(-r * T)) - o[0]
    iv = implied_vol(float(pv), S, K, T, r, q, phi)
    return iv, -o[1:] / float(k.bs_pv(S, K, T, r, q, iv, phi)[1])


def residuals(kind: str, p, quotes, S, r, q, beta):
    """Weighted errors in implied volatility, and their gradient by the kernels' own derivatives."""
    e, J = [], []
    for T, K, iv, w in quotes:
        F = S * math.exp((r - q) * T)
        if kind == "heston":
            v, g = heston_iv(p, S, K, T, r, q)
        elif kind == "sabr":
            o = k.hagan(K, F, T, p[0], beta, p[1], p[2])
            v, g = float(o[0]), np.array([o[1], o[2], o[3]], float)
        else:
            o = k.svi(math.log(K / F), *p)
            tot = max(float(o[0]), 1e-8)
            v = math.sqrt(tot / T)
            g = np.array(o[1:6], float) / (2 * v * T)
        e.append(math.sqrt(w) * (v - iv))
        J.append(math.sqrt(w) * np.asarray(g))
    return np.array(e), np.array(J)


def starts(kind: str, quotes, S, r, q) -> list:
    T = np.array([x[0] for x in quotes])
    near = min(quotes, key=lambda x: abs(math.log(x[1] / S)) + 0.01 * x[0])[2]
    if kind == "heston":
        v = near**2
        far = quotes[int(T.argmax())][2] ** 2
        return [[v, 1.5, far, 0.5, -0.5], [v, 4.0, v, 1.0, -0.2], [v, 0.6, 1.3 * v, 0.3, 0.3]]
    if kind == "sabr":
        return [[None, -0.3, 0.5], [None, 0.3, 1.0], [None, -0.7, 2.0]]
    w = near**2 * T[0]
    return [[0.5 * w, 0.1 * math.sqrt(T[0]), -0.4, 0.0, 0.1], [0.8 * w, 0.04, 0.0, 0.0, 0.3], [0.2 * w, 0.2 * math.sqrt(T[0]), -0.7, 0.1, 0.2]]


def fit(kind: str, quotes, S, r, q, beta) -> np.ndarray:
    lo, hi = map(np.array, zip(*BOUNDS[kind]))
    best = None

    def f(y):
        e, J = residuals(kind, lo + (hi - lo) * y, quotes, S, r, q, beta)
        return 1e4 * float(e @ e), 2e4 * (J * (hi - lo)).T @ e
    for p in starts(kind, quotes, S, r, q):
        if p[0] is None:
            near = min(quotes, key=lambda x: abs(math.log(x[1] / S)))
            p = [near[2] * S ** (1 - beta), *p[1:]]
        y = np.clip((np.array(p) - lo) / (hi - lo), 1e-6, 1 - 1e-6)
        res = minimize(f, y, jac=True, method="L-BFGS-B", bounds=[(0, 1)] * len(p), options={"maxiter": 800, "ftol": 1e-16, "gtol": 1e-10, "maxcor": 20})
        if best is None or res.fun < best.fun:
            best = res
        if best.fun < 1e4 * len(quotes) * (2e-6) ** 2:
            break
    return lo + (hi - lo) * best.x


def smile(kind: str, p, kk, T: float, S, r, q, beta=0.5):
    """Total variance w(k) of a fitted slice with Durrleman's g."""
    F = S * math.exp((r - q) * T)
    if kind == "svi":
        o = k.svi(kk, *p)
        return o[0], o[8]
    o = k.sabr_w(kk, T, F, p[0], beta, p[1], p[2])
    return o[0], k.durrleman(kk, o[0], o[1], o[2])[0]


def calibrate(deck: dict) -> dict:
    """Fits the asked-for model to the .quote cards, then audits the fit for static arbitrage."""
    c, m, quotes = deck["calibrate"], deck["model"], sorted(deck["quotes"])
    kind, S, r, q, beta = c["kind"], m["S0"], m["r"], m["q"], c["beta"]
    expiries = sorted({x[0] for x in quotes})
    groups = {None: quotes} if kind == "heston" else {T: [x for x in quotes if x[0] == T] for T in expiries}
    params, rows = {}, []
    for T, group in groups.items():
        need = len(BOUNDS[kind])
        if len(group) < need:
            raise Refused(f".calibrate {kind}: {'the surface' if T is None else f'expiry {T:g}'} has {len(group)} quotes and needs {need}")
        params[T] = fit(kind, group, S, r, q, beta)
        e, _ = residuals(kind, params[T], [(a, b, v, 1.0) for a, b, v, _ in group], S, r, q, beta)
        rows += [(a, b, v, v + float(d)) for (a, b, v, _), d in zip(group, e)]
    err = np.array([x[3] - x[2] for x in rows])
    out = {"kind": kind, "params": params, "rows": rows, "rms_bps": 1e4 * math.sqrt(float(np.mean(err**2))), "warnings": []}
    slices = {}
    for T in expiries:
        F = S * math.exp((r - q) * T)
        ks = [math.log(x[1] / F) for x in quotes if x[0] == T]
        pad = 0.25 * (max(ks) - min(ks)) + 0.02
        kk = np.linspace(min(ks) - pad, max(ks) + pad, 81)
        if kind == "heston":
            w, g = heston_slice(params[None], kk, S, T, r, q)
        else:
            w, g = smile(kind, params[T], kk, T, S, r, q, beta)
        slices[T] = (kk, w, g)
        if np.min(g) < 0:
            out["warnings"].append(f"butterfly arbitrage at T={T:g}: the implied density is negative near K={F * math.exp(kk[int(np.argmin(g))]):.4g}")
    for a, b in zip(expiries, expiries[1:]):
        lo, hi = max(slices[a][0][0], slices[b][0][0]), min(slices[a][0][-1], slices[b][0][-1])
        kk = np.linspace(lo, hi, 61) if hi > lo else np.zeros(1)
        wa, wb = np.interp(kk, *slices[a][:2]), np.interp(kk, *slices[b][:2])
        if np.min(wb - wa) < -1e-10:
            out["warnings"].append(f"calendar arbitrage between T={a:g} and T={b:g}: total variance falls near k={kk[int(np.argmin(wb - wa))]:.3f}")
    out["slices"] = slices
    return out


def heston_slice(p, kk, S, T, r, q):
    F, w, g = S * math.exp((r - q) * T), [], []
    for x in kk:
        K = F * math.exp(x)
        o = quadrature(lambda u: k.heston_lewis(S, K, T, r, q, *p, u), -x)
        phi = 1.0 if x >= 0 else -1.0
        pv = (S * math.exp(-q * T) if phi > 0 else K * math.exp(-r * T)) - o[0]
        w.append(implied_vol(float(pv), S, K, T, r, q, phi) ** 2 * T)
        g.append(-o[13] * math.exp(r * T) * K / float(k.smile_density(x, w[-1], 1.0)[0]))    # C_KK over the density at g = 1
    return np.array(w), np.array(g)


def local_vol(m: dict, K: float, T: float) -> float:
    """Dupire's local volatility of a Heston, Merton or Kou surface, from its exact price derivatives."""
    o = quadrature(lewis_of(m, m["S0"], K, T), math.log(m["S0"] / K) + (m["r"] - m["q"]) * T)
    iK, iKK = (o[12], o[13]) if m["kind"] == "heston" else (o[8], o[9])
    eq = m["S0"] * math.exp(-m["q"] * T)
    v = float(k.dupire_c(K, m["r"], m["q"], eq - o[0], -m["q"] * eq - o[4], -iK, -iKK)[0])
    return math.sqrt(v)


def reweight(values: list, targets: list, bins: int = 64, rounds: int = 200) -> np.ndarray:
    """Path weights closest to uniform (in relative entropy) that give each expiry the target distribution: a discrete
    Schrodinger bridge, by iterative proportional fitting. values[e] is S at expiry e per path, targets[e] its wanted CDF."""
    N = len(values[0])
    w, cells = np.full(N, 1 / N), []
    for v, cdf in zip(values, targets):
        edges = np.quantile(v, np.linspace(0, 1, bins + 1)[1:-1])
        cells.append((np.searchsorted(edges, v), np.diff(np.r_[0.0, [cdf(e) for e in edges], 1.0])))
    for _ in range(rounds):
        worst = 0.0
        for idx, want in cells:
            have = np.bincount(idx, w, minlength=bins)
            worst = max(worst, float(np.abs(have - want).max()))
            w = w * (want / np.maximum(have, 1e-300))[idx]
        if worst < 1e-12:
            break
    return w


def reweighted(deck: dict, sim: dict, dr: Draws, vol: float, bins: int = 1024) -> dict:
    """The book on paths reweighted so that S is lognormal with volatility vol at every leg's expiry. The paths stay as they
    were drawn, so what depends on the way there still follows the deck's own model."""
    m, legs, t, S = deck["model"], deck["legs"], sim["t"], sim["S"]
    r, q, S0, expiries = m["r"], m["q"], m["S0"], sorted({g["T"] for g in legs})
    cdf = lambda T: lambda s: float(k.bs_digital(S0, s, T, r, q, vol, -1.0)[0]) * math.exp(r * T)
    w, last = reweight([S[index(t, T)] for T in expiries], [cdf(T) for T in expiries], bins), expiries[-1]
    out = {"vol": vol, "effective": 1 / float(w @ w), "drift": float(w @ S[index(t, last)]) * math.exp((q - r) * last) / S0 - 1, "legs": {}}
    for g in legs:
        if g["ex"] == "european":
            y = value(m, g, sim, dr)["y"]
            out["legs"][g["name"]] = {"before": float(np.mean(y)), "PV": float(w @ y)}
    return out


# --- Level-5 American PDE, Variance-Reduced Exotic MC, Multi-Curve / NSS Yield Curves, CVaR & Treasury Runway ---------------

def american_pde(m: dict, leg: dict, nx: int = 1200, nt: int = 600, lcp: str = "brennan-schwartz", surface: bool = False) -> dict:
    """Crank-Nicolson + Rannacher 4-half-step American Put/Call PDE solver with Brennan-Schwartz, PSOR, or policy-iteration LCP."""
    if lcp not in ("brennan-schwartz", "psor", "policy"):
        raise Refused(f"american_pde: unknown LCP solver '{lcp}' (expected brennan-schwartz, psor, or policy)")
    am_leg = {**leg, "ex": "american"}
    am_leg.setdefault("name", "AMER")
    am_leg.setdefault("qty", 1.0)
    return pde1d(m, am_leg, nx=nx, nt=nt, surface=surface, lcp=lcp)


def mc_asian_barrier(m: dict, leg: dict, paths: int = 65536, steps: int = 64, seed: int = 1) -> dict:
    """Antithetic + scrambled-Sobol + analytical control-variate Monte Carlo for Asian and Barrier options with 95% CI."""
    if paths % 64 != 0 or paths < 64:
        raise Refused("mc_asian_barrier: paths must be a positive multiple of 64")
    g = dict(leg)
    g.setdefault("name", "EXOTIC")
    g.setdefault("qty", 1.0)
    g.setdefault("ex", "european")
    if g["kind"].startswith("asian"):
        g.setdefault("obs", 12)
        g.setdefault("avg", "arith")
    dr = Draws(paths, seed)
    t = grid(m, [g], steps, fine=True)
    sim = simulate(m, t, dr)
    val = value(m, g, sim, dr)
    ST = sim["S"][index(t, g["T"])]
    ctl = [ST * math.exp(-m["r"] * g["T"]) - m["S0"] * math.exp(-m["q"] * g["T"])]
    ctl += extra_controls(m, g, sim, dr, ST)
    pv, se = estimate(val["y"], ctl)
    _, qmc_se = estimate(val["y"], [])
    # Compare against crude i.i.d. pseudo-random Monte Carlo (no Sobol, no antithetic, no control variate)
    rng = np.random.default_rng(seed + 104729)
    n_steps = len(t) - 1
    z_crude = rng.standard_normal((2 if m["kind"] in ("heston", "sabr") else 1, n_steps, paths))
    sim_crude = simulate(m, t, dr, z=z_crude)
    y_crude = value(m, g, sim_crude, dr)["y"]
    crude_se = float(np.std(y_crude, ddof=1) / math.sqrt(paths))
    half_ci = 1.959963984540054 * se
    return {
        "PV": pv,
        "se": se,
        "ci95": (pv - half_ci, pv + half_ci),
        "ci_low": pv - half_ci,
        "ci_high": pv + half_ci,
        "qmc_se": qmc_se,
        "crude_se": crude_se,
        "cv_vr_ratio": (qmc_se / max(se, 1e-18)) ** 2,
        "vr_ratio": (crude_se / max(se, 1e-18)) ** 2,
        "paths": paths,
    }


class ZeroCurve:
    """Piecewise log-linear discount curve (piecewise-flat instantaneous forward rate) with exact par re-pricing."""

    def __init__(self, times, dfs):
        t = np.asarray(times, dtype=float)
        d = np.asarray(dfs, dtype=float)
        if t.ndim != 1 or len(t) != len(d) or len(t) == 0:
            raise Refused("ZeroCurve: times and dfs must be non-empty 1D arrays of equal length")
        if t[0] > 0.0:
            t = np.r_[0.0, t]
            d = np.r_[1.0, d]
        if np.any(np.diff(t) <= 0.0) or np.any(d <= 0.0):
            raise Refused("ZeroCurve: times must be strictly increasing and discount factors strictly positive")
        self.times = t
        self.dfs = d
        self.log_dfs = np.log(d)
        self._tail_fwd = -(self.log_dfs[-1] - self.log_dfs[-2]) / (self.times[-1] - self.times[-2]) if len(t) > 1 else 0.0

    def log_df(self, T):
        arr = np.asarray(T, dtype=float)
        if np.any(arr < -1e-15):
            raise Refused("ZeroCurve: maturity T must be non-negative")
        arr_c = np.maximum(arr, 0.0)
        interp = np.interp(arr_c, self.times, self.log_dfs)
        beyond = arr_c > self.times[-1]
        if np.any(beyond):
            interp = np.where(beyond, self.log_dfs[-1] - self._tail_fwd * (arr_c - self.times[-1]), interp)
        return float(interp) if np.ndim(T) == 0 else interp

    def df(self, T):
        val = np.exp(self.log_df(T))
        return float(val) if np.ndim(T) == 0 else val

    def zero_rate(self, T: float, compounding: str = "continuous", freq: int = 2) -> float:
        if T <= 1e-12:
            T = 1e-8
        p = self.df(T)
        r_cont = -math.log(p) / T
        if compounding == "continuous":
            return r_cont
        if compounding == "simple":
            return (1.0 / p - 1.0) / T
        if compounding == "periodic":
            return freq * (p ** (-1.0 / (freq * T)) - 1.0)
        raise Refused(f"ZeroCurve: unknown compounding '{compounding}'")

    def forward_rate(self, T1: float, T2: float, compounding: str = "simple") -> float:
        if T2 <= T1:
            raise Refused("ZeroCurve.forward_rate: needs T2 > T1")
        dt = T2 - T1
        ratio = self.df(T1) / self.df(T2)
        if compounding == "simple":
            return (ratio - 1.0) / dt
        if compounding == "continuous":
            return math.log(ratio) / dt
        raise Refused(f"ZeroCurve.forward_rate: unknown compounding '{compounding}'")

    def shifted(self, bp: float) -> "ZeroCurve":
        shift = bp * 1e-4
        return ZeroCurve(self.times, self.dfs * np.exp(-shift * self.times))


def bootstrap_zero_curve(instruments: list[dict], discount_curve: ZeroCurve | None = None) -> ZeroCurve:
    """Exact sequential log-linear discount bootstrap across deposits, zero rates, OIS swaps, and multi-curve IBOR swaps."""
    if not instruments:
        raise Refused("bootstrap_zero_curve: requires at least one market instrument")
    quotes = sorted(instruments, key=lambda q: float(q["T"]))
    ts = [0.0]
    ldfs = [0.0]

    def interp_df(t_val: float, t_end: float, ldf_end: float) -> tuple[float, float]:
        if t_val <= ts[-1] + 1e-14:
            p = float(np.exp(np.interp(t_val, ts, ldfs)))
            return p, 0.0
        w = (t_val - ts[-1]) / (t_end - ts[-1])
        p = math.exp(ldfs[-1] + w * (ldf_end - ldfs[-1]))
        return p, w * p

    for q in quotes:
        kind = q["kind"].lower()
        T = float(q["T"])
        rate = float(q["rate"])
        if T <= ts[-1] + 1e-12:
            raise Refused(f"bootstrap_zero_curve: duplicate or non-increasing pillar T={T}")
        if kind == "zero":
            ldf = -rate * T
        elif kind == "deposit":
            if 1.0 + rate * T <= 0.0:
                raise Refused(f"bootstrap_zero_curve: invalid deposit rate {rate} at T={T}")
            ldf = -math.log(1.0 + rate * T)
        elif kind in ("swap", "ois", "bond"):
            freq = int(q.get("freq", 2))
            n_pay = max(1, int(round(T * freq)))
            pay_dates = np.linspace(T / n_pay, T, n_pay)
            dts = np.diff(np.r_[0.0, pay_dates])
            ldf = ldfs[-1] - rate * (T - ts[-1])
            if discount_curve is None:
                for _ in range(40):
                    f_val, df_dx = -1.0, 0.0
                    for tj, dtj in zip(pay_dates, dts):
                        pj, dpj = interp_df(float(tj), T, ldf)
                        f_val += rate * float(dtj) * pj
                        df_dx += rate * float(dtj) * dpj
                    p_end = math.exp(ldf)
                    f_val += p_end
                    df_dx += p_end
                    step = f_val / df_dx
                    ldf -= step
                    if abs(step) < 1e-15:
                        break
            else:
                pv_fixed = sum(rate * float(dtj) * discount_curve.df(float(tj)) for tj, dtj in zip(pay_dates, dts))
                prev_dates = np.r_[0.0, pay_dates[:-1]]
                for _ in range(50):
                    pv_flt, dflt_dx = 0.0, 0.0
                    for t0, t1 in zip(prev_dates, pay_dates):
                        p0, dp0 = (1.0, 0.0) if t0 == 0.0 else interp_df(float(t0), T, ldf)
                        p1, dp1 = interp_df(float(t1), T, ldf)
                        pd = discount_curve.df(float(t1))
                        ratio = p0 / p1
                        pv_flt += (ratio - 1.0) * pd
                        dflt_dx += ((dp0 * p1 - p0 * dp1) / (p1 * p1)) * pd
                    diff = pv_flt - pv_fixed
                    step = diff / dflt_dx
                    ldf -= step
                    if abs(step) < 1e-15:
                        break
        else:
            raise Refused(f"bootstrap_zero_curve: unknown instrument kind '{kind}'")
        ts.append(T)
        ldfs.append(ldf)
    return ZeroCurve(np.array(ts[1:]), np.exp(np.array(ldfs[1:])))


class MultiCurve:
    """Dual-curve OIS discounting + forward tenor projection engine."""

    def __init__(self, discount: ZeroCurve, projection: ZeroCurve | None = None):
        self.discount = discount
        self.projection = projection or discount

    def schedule(self, T: float, freq: int = 2) -> tuple[np.ndarray, np.ndarray]:
        n_pay = max(1, int(round(T * freq)))
        pay = np.linspace(T / n_pay, T, n_pay)
        return pay, np.diff(np.r_[0.0, pay])

    def annuity(self, T: float, freq: int = 2) -> float:
        pay, dts = self.schedule(T, freq)
        return float(np.sum(dts * self.discount.df(pay)))

    def float_leg_pv(self, T: float, freq: int = 2, notional: float = 1.0) -> float:
        pay, dts = self.schedule(T, freq)
        starts = np.r_[0.0, pay[:-1]]
        fwds = [(self.projection.df(float(a)) / self.projection.df(float(b)) - 1.0) / float(dt) for a, b, dt in zip(starts, pay, dts)]
        return notional * float(np.sum(dts * np.array(fwds) * self.discount.df(pay)))

    def par_swap_rate(self, T: float, freq: int = 2) -> float:
        return self.float_leg_pv(T, freq, 1.0) / self.annuity(T, freq)

    def swap_npv(self, fixed_rate: float, T: float, freq: int = 2, notional: float = 1.0, payer: bool = True) -> float:
        pv = self.float_leg_pv(T, freq, notional) - notional * fixed_rate * self.annuity(T, freq)
        return pv if payer else -pv

    def swap_dv01(self, fixed_rate: float, T: float, freq: int = 2, notional: float = 1.0, payer: bool = True) -> dict:
        ois_up = MultiCurve(self.discount.shifted(0.5), self.projection).swap_npv(fixed_rate, T, freq, notional, payer)
        ois_dn = MultiCurve(self.discount.shifted(-0.5), self.projection).swap_npv(fixed_rate, T, freq, notional, payer)
        prj_up = MultiCurve(self.discount, self.projection.shifted(0.5)).swap_npv(fixed_rate, T, freq, notional, payer)
        prj_dn = MultiCurve(self.discount, self.projection.shifted(-0.5)).swap_npv(fixed_rate, T, freq, notional, payer)
        par_up = MultiCurve(self.discount.shifted(0.5), self.projection.shifted(0.5)).swap_npv(fixed_rate, T, freq, notional, payer)
        par_dn = MultiCurve(self.discount.shifted(-0.5), self.projection.shifted(-0.5)).swap_npv(fixed_rate, T, freq, notional, payer)
        return {"parallel_dv01": par_up - par_dn, "ois_dv01": ois_up - ois_dn, "projection_dv01": prj_up - prj_dn}


class NSSCurve:
    """Nelson-Siegel-Svensson yield curve backed by symbolic Selection Calculus kernel `k.nss`."""

    def __init__(self, b0: float, b1: float, b2: float, b3: float, tau1: float, tau2: float):
        if tau1 <= 0.0 or tau2 <= 0.0:
            raise Refused("NSSCurve: tau1 and tau2 must be positive")
        self.params = (float(b0), float(b1), float(b2), float(b3), float(tau1), float(tau2))

    def zero_rate(self, T):
        arr = np.maximum(np.asarray(T, dtype=float), 0.0)
        y = k.nss(arr, *self.params)[0]
        return float(y) if np.ndim(T) == 0 else np.asarray(y, dtype=float)

    def forward_rate(self, T):
        arr = np.maximum(np.asarray(T, dtype=float), 0.0)
        fwd = k.nss(arr, *self.params)[8]
        return float(fwd) if np.ndim(T) == 0 else np.asarray(fwd, dtype=float)

    def df(self, T):
        arr = np.maximum(np.asarray(T, dtype=float), 0.0)
        p = k.nss(arr, *self.params)[9]
        return float(p) if np.ndim(T) == 0 else np.asarray(p, dtype=float)

    def shifted(self, bp: float) -> "NSSCurve":
        b0, b1, b2, b3, tau1, tau2 = self.params
        return NSSCurve(b0 + bp * 1e-4, b1, b2, b3, tau1, tau2)


def fit_nss(maturities, yields, weights=None) -> dict:
    """Fit 6-parameter Nelson-Siegel-Svensson curve via multi-start grid + L-BFGS-B with exact .sel analytical Jacobian."""
    t = np.asarray(maturities, dtype=float)
    y = np.asarray(yields, dtype=float)
    if t.ndim != 1 or y.ndim != 1 or len(t) != len(y) or len(t) < 6:
        raise Refused("fit_nss: needs matching 1D maturities and yields with at least 6 points")
    if np.any(t <= 0.0):
        raise Refused("fit_nss: maturities must be positive")
    w = np.ones_like(t) if weights is None else np.asarray(weights, dtype=float)
    sw = np.sqrt(w)

    # Stage 1: exact linear least squares over (b0..b3) across a grid of (tau1, tau2)
    candidates = []
    tau1_grid = (0.35, 0.75, 1.25, 2.0, 3.5)
    tau2_grid = (1.5, 3.0, 5.0, 8.0, 12.0)
    for t1 in tau1_grid:
        for t2 in tau2_grid:
            if t2 <= t1 * 1.25:
                continue
            o = k.nss(t, 0.0, 1.0, 0.0, 0.0, t1, t2)
            l1 = np.broadcast_to(o[2], t.shape)
            l2 = np.broadcast_to(o[3], t.shape)
            l3 = np.broadcast_to(o[4], t.shape)
            X = np.column_stack([np.ones_like(t), l1, l2, l3]) * sw[:, None]
            beta, *_ = np.linalg.lstsq(X, y * sw, rcond=1e-12)
            pred = k.nss(t, *beta, t1, t2)[0]
            loss = float(np.sum(w * (pred - y) ** 2))
            candidates.append((loss, np.array([*beta, t1, t2], dtype=float)))
    candidates.sort(key=lambda item: item[0])

    # Stage 2: bounded L-BFGS-B polish using exact symbolic .sel gradient k.nss(...)[1:7]
    bounds = [(-0.05, 0.30), (-0.30, 0.30), (-0.50, 0.50), (-0.50, 0.50), (0.05, 25.0), (0.10, 40.0)]

    def obj(p):
        o = k.nss(t, *p)
        res = w * (np.asarray(o[0], dtype=float) - y)
        J = np.column_stack([np.broadcast_to(o[i], t.shape) for i in range(1, 7)])
        return 1e6 * float(np.sum(w * (np.asarray(o[0], dtype=float) - y) ** 2)), 2e6 * (J.T @ res)

    best = None
    for _, start in candidates[:5]:
        clipped = np.array([np.clip(v, lo + 1e-6, hi - 1e-6) for v, (lo, hi) in zip(start, bounds)])
        res = minimize(obj, clipped, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 600, "ftol": 1e-16, "gtol": 1e-12})
        if best is None or res.fun < best.fun:
            best = res
    curve = NSSCurve(*best.x)
    fitted = curve.zero_rate(t)
    rms_bps = 1e4 * math.sqrt(float(np.mean((fitted - y) ** 2)))
    dense_t = np.linspace(max(1e-3, float(t.min()) * 0.5), float(t.max()) * 1.1, 120)
    min_fwd = float(np.min(curve.forward_rate(dense_t)))
    return {
        "curve": curve,
        "params": dict(zip(("beta0", "beta1", "beta2", "beta3", "tau1", "tau2"), map(float, best.x))),
        "fitted": fitted,
        "rms_bps": rms_bps,
        "min_forward": min_fwd,
    }


def bond_analytics(coupon_rate: float, T: float, curve_or_yield, freq: int = 2, face: float = 100.0) -> dict:
    """Exact bond PV, YTM, Macaulay/Modified duration, DV01, and Convexity via symbolic .sel `bond_cf_pv`."""
    if T <= 0.0 or freq < 1 or face <= 0.0:
        raise Refused("bond_analytics: T, freq, and face must be positive")
    n_pay = max(1, int(round(T * freq)))
    times = np.linspace(T - (n_pay - 1) / freq, T, n_pay)
    if times[0] <= 0.0:
        times = np.linspace(T / n_pay, T, n_pay)
    cfs = np.full(n_pay, face * coupon_rate / freq, dtype=float)
    cfs[-1] += face

    if isinstance(curve_or_yield, (int, float)):
        y_cont = float(curve_or_yield)
        price = float(np.sum(k.bond_cf_pv(cfs, times, y_cont)[0]))
    else:
        dfs = np.array([curve_or_yield.df(float(ti)) for ti in times], dtype=float)
        price = float(np.sum(cfs * dfs))
        y_cont = max(-0.04, coupon_rate)

    # Solve exact continuous YTM via Halley iteration using symbolic .sel 1st and 2nd yield derivatives
    for _ in range(50):
        pv_i, dp_i, d2p_i = k.bond_cf_pv(cfs, times, y_cont)
        f0 = float(np.sum(pv_i)) - price
        f1 = float(np.sum(dp_i))
        f2 = float(np.sum(d2p_i))
        step = f0 / f1
        y_cont -= step / max(0.5, 1.0 - 0.5 * step * f2 / f1)
        if abs(step) < 1e-15:
            break

    pv_i, dp_i, d2p_i = k.bond_cf_pv(cfs, times, y_cont)
    pv = float(np.sum(pv_i))
    dp_dy = float(np.sum(dp_i))
    d2p_dy2 = float(np.sum(d2p_i))

    # Periodic YTM (compounded `freq` times per year) and exact periodic Modified Duration & Convexity
    y_per = freq * (math.exp(y_cont / freq) - 1.0)
    one_plus = 1.0 + y_per / freq
    macaulay = -dp_dy / pv
    mod_duration_cont = -dp_dy / pv
    mod_duration_per = macaulay / one_plus
    convexity_cont = d2p_dy2 / pv
    convexity_per = float(np.sum(cfs * np.exp(-y_cont * times) * times * (times + 1.0 / freq))) / (pv * one_plus * one_plus)
    dv01_cont = -dp_dy * 1e-4
    # Curve parallel-shift DV01 when a curve object is supplied
    if not isinstance(curve_or_yield, (int, float)) and hasattr(curve_or_yield, "shifted"):
        p_dn = float(np.sum(cfs * np.array([curve_or_yield.shifted(-0.5).df(float(ti)) for ti in times])))
        p_up = float(np.sum(cfs * np.array([curve_or_yield.shifted(0.5).df(float(ti)) for ti in times])))
        curve_dv01 = p_dn - p_up
    else:
        curve_dv01 = dv01_cont
    return {
        "price": price,
        "ytm_continuous": y_cont,
        "ytm_periodic": y_per,
        "macaulay_duration": macaulay,
        "modified_duration": mod_duration_per,
        "modified_duration_continuous": mod_duration_cont,
        "convexity": convexity_per,
        "convexity_continuous": convexity_cont,
        "dv01": dv01_cont,
        "curve_dv01": curve_dv01,
    }


def parametric_cvar(
    mu,
    sigma_or_cov,
    alpha: float = 0.99,
    horizon: float = 1.0,
    wealth: float = 1.0,
    weights=None,
) -> dict:
    """Exact parametric Gaussian VaR and Expected Shortfall (CVaR_alpha) with symbolic .sel Euler sensitivities."""
    if not 0.0 < alpha < 1.0 or horizon <= 0.0 or wealth <= 0.0:
        raise Refused("parametric_cvar: needs alpha in (0, 1), positive horizon, and positive wealth")
    za = float(ndtri(alpha))
    tailp = 1.0 - alpha
    if weights is None and np.ndim(mu) == 0:
        m_val, s_val = float(mu), float(sigma_or_cov)
        if s_val < 0.0:
            raise Refused("parametric_cvar: volatility must be non-negative")
        o = list(map(float, k.gauss_tail(m_val, max(s_val, 1e-18), horizon, za, tailp)))
        return {
            "alpha": alpha,
            "VaR": wealth * o[0],
            "CVaR": wealth * o[4],
            "dVaR_dmu": wealth * o[1],
            "dVaR_dsigma": wealth * o[2],
            "dCVaR_dmu": wealth * o[5],
            "dCVaR_dsigma": wealth * o[6],
            "dCVaR_dT": wealth * o[7],
        }
    mu_vec = np.asarray(mu, dtype=float)
    cov = np.asarray(sigma_or_cov, dtype=float)
    w = np.ones(len(mu_vec)) / len(mu_vec) if weights is None else np.asarray(weights, dtype=float)
    if cov.shape != (len(mu_vec), len(mu_vec)) or len(w) != len(mu_vec):
        raise Refused("parametric_cvar: incompatible weights, mean vector, and covariance dimensions")
    eig_min = float(np.linalg.eigvalsh(0.5 * (cov + cov.T))[0])
    if eig_min < -1e-12:
        raise Refused(f"parametric_cvar: covariance matrix is not positive semidefinite (eigenvalue {eig_min:.4g})")
    port_mu = float(w @ mu_vec)
    port_var = max(float(w @ cov @ w), 0.0)
    port_sig = math.sqrt(port_var)
    o = list(map(float, k.gauss_tail(port_mu, max(port_sig, 1e-18), horizon, za, tailp)))
    grad_sig = (cov @ w) / port_sig if port_sig > 1e-18 else np.zeros_like(w)
    marginal_cvar = wealth * (o[5] * mu_vec + o[6] * grad_sig)
    component_cvar = w * marginal_cvar
    return {
        "alpha": alpha,
        "portfolio_return": port_mu,
        "portfolio_vol": port_sig,
        "VaR": wealth * o[0],
        "CVaR": wealth * o[4],
        "marginal_cvar": marginal_cvar,
        "component_cvar": component_cvar,
    }


def historical_cvar(returns_or_pnl, alpha: float = 0.99, wealth: float = 1.0) -> dict:
    """Exact Acerbi-Tasche coherent empirical VaR_alpha and Expected Shortfall (CVaR_alpha) on historical/simulated P&L."""
    if not 0.0 < alpha < 1.0 or wealth <= 0.0:
        raise Refused("historical_cvar: needs alpha in (0, 1) and positive wealth")
    x = np.asarray(returns_or_pnl, dtype=float).ravel()
    if len(x) == 0 or not np.all(np.isfinite(x)):
        raise Refused("historical_cvar: requires non-empty finite sample")
    losses = np.sort(-wealth * x)
    n = len(losses)
    idx = min(max(int(math.ceil(alpha * n)) - 1, 0), n - 1)
    var_a = float(losses[idx])
    tail_mass = 1.0 - alpha
    tail_sum = float(np.sum(losses[idx + 1:])) / n if idx + 1 < n else 0.0
    frac = ((idx + 1) / n - alpha) * float(losses[idx])
    cvar_a = (tail_sum + frac) / tail_mass
    return {"alpha": alpha, "VaR": var_a, "CVaR": cvar_a, "n": n}


def kelly_allocation(
    mu,
    cov,
    r: float = 0.0,
    fraction: float = 1.0,
    long_only: bool = False,
    max_leverage: float | None = None,
    alpha: float = 0.99,
) -> dict:
    """Continuous-time full or fractional Kelly portfolio maximizing expected log-growth rate."""
    if not 0.0 < fraction <= 2.0:
        raise Refused("kelly_allocation: fraction must be in (0, 2]")
    mu_v = np.asarray(mu, dtype=float)
    C = 0.5 * (np.asarray(cov, dtype=float) + np.asarray(cov, dtype=float).T)
    if C.shape != (len(mu_v), len(mu_v)) or float(np.linalg.eigvalsh(C)[0]) <= 0.0:
        raise Refused("kelly_allocation: covariance must be symmetric positive definite")
    excess = mu_v - r
    if not long_only and max_leverage is None:
        full_k = np.linalg.solve(C, excess)
        w = fraction * full_k
    else:
        # Maximize excess^T u - 0.5 u^T C u under u >= 0 (and sum(u) <= max_leverage / fraction), then scale w = fraction * u
        d = len(mu_v)
        bounds = [(0.0, None)] * d if long_only else [(None, None)] * d
        cons = []
        if max_leverage is not None:
            cap = max_leverage / fraction
            cons.append({"type": "ineq", "fun": lambda u, cap=cap: cap - float(np.sum(np.abs(u)))})
        res = minimize(
            lambda u: float(0.5 * u @ C @ u - excess @ u),
            np.zeros(d),
            jac=lambda u: C @ u - excess,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"ftol": 1e-14, "maxiter": 500},
        )
        w = fraction * res.x
    port_ret = float(r + w @ excess)
    port_var = float(w @ C @ w)
    port_vol = math.sqrt(max(port_var, 0.0))
    growth = float(r + w @ excess - 0.5 * port_var)
    risk = parametric_cvar(port_ret, port_vol, alpha=alpha)
    return {
        "weights": w,
        "cash_weight": float(1.0 - np.sum(w)),
        "expected_return": port_ret,
        "volatility": port_vol,
        "log_growth_rate": growth,
        "sharpe": (port_ret - r) / port_vol if port_vol > 1e-15 else 0.0,
        "CVaR": risk["CVaR"],
        "VaR": risk["VaR"],
    }


def mean_variance_frontier(
    mu,
    cov,
    r: float = 0.0,
    points: int = 25,
    long_only: bool = True,
    alpha: float = 0.99,
) -> dict:
    """Markowitz Mean-Variance efficient frontier with minimum-variance, maximum-Sharpe tangency, and parametric CVaR_alpha."""
    mu_v = np.asarray(mu, dtype=float)
    C = 0.5 * (np.asarray(cov, dtype=float) + np.asarray(cov, dtype=float).T)
    d = len(mu_v)
    if d < 2 or C.shape != (d, d) or float(np.linalg.eigvalsh(C)[0]) <= 0.0:
        raise Refused("mean_variance_frontier: requires >= 2 assets and positive-definite covariance")
    bounds = [(0.0, 1.0)] * d if long_only else [(None, None)] * d
    w0 = np.full(d, 1.0 / d)
    sum1 = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(d)}

    res_mv = minimize(
        lambda w: 0.5 * float(w @ C @ w),
        w0,
        jac=lambda w: C @ w,
        method="SLSQP",
        bounds=bounds,
        constraints=[sum1],
        options={"ftol": 1e-14, "maxiter": 600},
    )
    w_mv = res_mv.x
    mu_min = float(w_mv @ mu_v)
    mu_max = float(np.max(mu_v)) if long_only else float(mu_min + 2.0 * max(float(np.max(mu_v)) - mu_min, 0.05))

    frontier = []
    targets = np.linspace(mu_min, mu_max, max(2, int(points)))
    best_sharpe = None
    for target_mu in targets:
        if long_only and abs(target_mu - mu_max) < 1e-13:
            w = np.zeros(d)
            w[int(np.argmax(mu_v))] = 1.0
        else:
            ret_eq = {"type": "eq", "fun": lambda w, tm=target_mu: float(w @ mu_v - tm), "jac": lambda w: mu_v}
            res = minimize(
                lambda w: 0.5 * float(w @ C @ w),
                w_mv,
                jac=lambda w: C @ w,
                method="SLSQP",
                bounds=bounds,
                constraints=[sum1, ret_eq],
                options={"ftol": 1e-14, "maxiter": 600},
            )
            w = res.x
        ret = float(w @ mu_v)
        vol = math.sqrt(max(float(w @ C @ w), 0.0))
        sh = (ret - r) / vol if vol > 1e-15 else 0.0
        cvar = parametric_cvar(ret, vol, alpha=alpha)["CVaR"]
        pt = {"weights": w, "expected_return": ret, "volatility": vol, "sharpe": sh, "CVaR": cvar}
        frontier.append(pt)
        if best_sharpe is None or sh > best_sharpe["sharpe"]:
            best_sharpe = pt

    # Polish exact maximum-Sharpe tangency portfolio via Cornuejols-Tutuncu homogenization y = w / (excess^T w)
    excess = mu_v - r
    if np.any(excess > 1e-9):
        b_h = [(0.0, None)] * d if long_only else [(None, None)] * d
        y_init = np.maximum(excess, 1e-4) if long_only else np.linalg.solve(C, excess)
        y_init = y_init / max(float(excess @ y_init), 1e-6)
        res_sh = minimize(
            lambda y: 0.5 * float(y @ C @ y),
            y_init,
            jac=lambda y: C @ y,
            method="SLSQP",
            bounds=b_h,
            constraints=[{"type": "eq", "fun": lambda y: float(excess @ y - 1.0), "jac": lambda y: excess}],
            options={"ftol": 1e-15, "maxiter": 600},
        )
        if res_sh.success and abs(float(np.sum(res_sh.x))) > 1e-12:
            w_tan = res_sh.x / float(np.sum(res_sh.x))
            if not long_only or np.all(w_tan >= -1e-8):
                ret_t = float(w_tan @ mu_v)
                vol_t = math.sqrt(max(float(w_tan @ C @ w_tan), 0.0))
                sh_t = (ret_t - r) / vol_t if vol_t > 1e-15 else 0.0
                best_sharpe = {
                    "weights": w_tan,
                    "expected_return": ret_t,
                    "volatility": vol_t,
                    "sharpe": sh_t,
                    "CVaR": parametric_cvar(ret_t, vol_t, alpha=alpha)["CVaR"],
                }

    return {"min_variance": frontier[0], "max_sharpe": best_sharpe, "frontier": frontier}


def treasury_runway_plan(
    monthly_net_savings_cents: list[int],
    monthly_spend_cents: list[int],
    reserve_cents: int,
    *,
    hardware_goal_cents: int = 1349900,
    gst_inclusive: bool = False,
    business_deductible: bool = True,
    piggy_bank_cents: int = 0,
    annual_risk_free_rate: float = 0.0,
    curve: ZeroCurve | NSSCurve | None = None,
    min_runway_months: float = 6.0,
    alpha: float = 0.95,
) -> dict:
    """Connect oLedger integer-cent monthly cashflows to oFinance yield-curve discounting and CVaR runway risk."""
    if not monthly_spend_cents or not monthly_net_savings_cents:
        raise Refused("treasury_runway_plan: requires non-empty monthly spend and net savings histories")
    if reserve_cents < 0 or hardware_goal_cents <= 0:
        raise Refused("treasury_runway_plan: reserve_cents must be >= 0 and hardware_goal_cents > 0")
    spends = np.asarray(monthly_spend_cents, dtype=float)
    savings = np.asarray(monthly_net_savings_cents, dtype=float)
    avg_burn_cents = int(round(float(np.mean(spends))))
    avg_save_cents = int(round(float(np.mean(savings))))

    # Alberta 5% GST Input Tax Credit (ITC) recovery for Thoughtscape Inc. business workstation purchases
    if gst_inclusive:
        gross_goal_cents = int(hardware_goal_cents)
        ab_gst_itc_cents = int(round(gross_goal_cents * 5.0 / 105.0)) if business_deductible else 0
    else:
        ab_gst_itc_cents = int(round(hardware_goal_cents * 0.05)) if business_deductible else 0
        gross_goal_cents = int(hardware_goal_cents) + (int(round(hardware_goal_cents * 0.05)) if not business_deductible else ab_gst_itc_cents)
    net_effective_goal_cents = gross_goal_cents - ab_gst_itc_cents

    deterministic_runway_months = (reserve_cents / avg_burn_cents) if avg_burn_cents > 0 else math.inf
    safety_floor_cents = int(round(min_runway_months * avg_burn_cents))
    deployable_surplus_cents = max(0, reserve_cents + max(0, piggy_bank_cents) - safety_floor_cents)
    remaining_goal_cents = max(0, net_effective_goal_cents - deployable_surplus_cents)

    r_annual = float(curve.zero_rate(1.0)) if curve is not None else float(annual_risk_free_rate)
    r_month = math.expm1(r_annual / 12.0)

    if remaining_goal_cents == 0:
        months_det = 0
        months_yield = 0
        pv_goal_cents = net_effective_goal_cents
    elif avg_save_cents <= 0 and r_month <= 0.0:
        months_det = None
        months_yield = None
        pv_goal_cents = net_effective_goal_cents
    else:
        months_det = math.ceil(remaining_goal_cents / avg_save_cents) if avg_save_cents > 0 else None
        bal = float(deployable_surplus_cents)
        m_cnt = 0
        while bal + 1e-6 < net_effective_goal_cents and m_cnt < 1200:
            bal = bal * (1.0 + r_month) + avg_save_cents
            m_cnt += 1
        months_yield = m_cnt if bal + 1e-6 >= net_effective_goal_cents else None
        T_goal = (months_yield or 0) / 12.0
        df_goal = float(curve.df(T_goal)) if curve is not None else math.exp(-r_annual * T_goal)
        pv_goal_cents = int(round(net_effective_goal_cents * df_goal))

    # Monthly Cashflow-at-Risk (CVaR_alpha) on monthly net savings (in CAD)
    cvar_res = historical_cvar(savings / 100.0, alpha=alpha, wealth=1.0)
    mu_m = float(np.mean(savings / 100.0))
    sd_m = float(np.std(savings / 100.0, ddof=1)) if len(savings) > 1 else 0.0
    param_cvar = parametric_cvar(mu_m, sd_m, alpha=alpha, horizon=1.0, wealth=1.0)["CVaR"]

    return {
        "avg_monthly_burn_cents": avg_burn_cents,
        "avg_monthly_net_savings_cents": avg_save_cents,
        "deterministic_runway_months": deterministic_runway_months,
        "safety_floor_cents": safety_floor_cents,
        "gross_goal_cents": gross_goal_cents,
        "alberta_gst_itc_cents": ab_gst_itc_cents,
        "net_effective_goal_cents": net_effective_goal_cents,
        "deployable_surplus_cents": deployable_surplus_cents,
        "remaining_goal_cents": remaining_goal_cents,
        "months_to_goal_zero_rate": months_det,
        "months_to_goal_with_yield": months_yield,
        "present_value_goal_cents": pv_goal_cents,
        "monthly_cashflow_cvar_cad": round(cvar_res["CVaR"], 2),
        "monthly_parametric_cvar_cad": round(param_cvar, 2),
        "annual_risk_free_rate": r_annual,
    }


# --- command line ------------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    import argparse
    import pathlib
    ap = argparse.ArgumentParser(description="Price a deck with the reference engine.")
    ap.add_argument("deck", type=pathlib.Path, help="a deck file, such as examples/files/condor/condor.deck")
    text = ap.parse_args(argv).deck.read_text()
    try:
        deck = parse(text)
        out = price(deck)
        for n in deck["notices"]:
            print(f"! {n}")
        if deck["legs"]:
            print(f"{'leg':12s}{'qty':>6s}{'closed':>13s}{'PDE':>13s}{'Monte Carlo':>13s} {'95%':>9s}{'Delta':>11s}{'Gamma':>11s}{'Vega':>11s}")
        for g in deck["legs"]:
            r = out["legs"][g["name"]]
            show = lambda v, n: f"{v:{n}.6g}" if v is not None else " " * (n - 1) + "-"
            mc = r["mc"] or {}
            print(f"{g['name']:12s}{g['qty']:6g}{show((r['closed'] or {}).get('PV'), 13)}{show((r['pde'] or {}).get('PV'), 13)}{show(mc.get('PV'), 13)}"
                  f" {'+-' + format(1.96 * mc['se'], '.2g') if 'se' in mc else '':>9s}" + "".join(show(r["best"].get(n), 11) for n in ("Delta", "Gamma", "Vega")))
        if out["mc"] and out["mc"].get("martingale"):
            drift, se = out["mc"]["martingale"]
            print(f"martingale error {drift:.2g} +-{1.96 * se:.2g}")
        if deck["calibrate"]:
            c = calibrate(deck)
            print(f"{deck['calibrate']['kind']} fit: {c['rms_bps']:.3g} bps rms")
            for w in c["warnings"]:
                print(f"! {w}")
    except Refused as e:
        print(f"refused: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
