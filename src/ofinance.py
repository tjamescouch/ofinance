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
from scipy.special import ndtri

import _stochastic_gen as k
from _tables_gen import SOBOL


class Refused(ValueError):
    """A deck this engine will not price; the message names the reason."""


# --- decks -----------------------------------------------------------------------------------------------------------

EQ = {"S0": 100.0, "r": 0.0, "q": 0.0}
MODELS = {
    "gbm": {**EQ, "sigma": None}, "cev": {**EQ, "sigma": None, "beta": None},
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
            deck["model"] = {"kind": kind, **fields(kv, MODELS[kind], f"{at} {kind}")}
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
            if not plain or plain[0] not in ("heston", "sabr", "svi", *MESHES):
                raise Refused(f"{at}: calibrates heston, sabr, svi, localvol or slv")
            deck["calibrate"] = {"kind": plain[0], "beta": number(kv.get("beta", "0.5"), at)}
            if plain[0] in MESHES:
                for key in kv:
                    if key not in ("noise", "nodes"):
                        raise Refused(f"{at}: unknown option '{key}'")
                deck["calibrate"] |= {"noise": number(kv.get("noise", "1"), at), "nodes": int(number(kv.get("nodes", "24"), at))}
                if not 0.01 <= deck["calibrate"]["noise"] <= 1000 or not 8 <= deck["calibrate"]["nodes"] <= 60:
                    raise Refused(f"{at}: noise must be from 0.01 to 1000 (bps), nodes from 8 to 60")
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
    if deck["calibrate"] and deck["calibrate"]["kind"] == "slv" and kind != "heston":
        raise Refused(f".calibrate slv needs .model heston for the variance, not {kind}")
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
    if kind == "cev" and not 0 < m["beta"] <= 1.5:
        raise Refused(f".model cev: beta must be in (0, 1.5], not {m['beta']:g}")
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

def implied_vol(price: float, S: float, K: float, T: float, r: float, q: float, phi: float) -> float:
    """Halley's iteration on the log of the out-of-the-money price, started where the price is steepest in volatility."""
    F, D = S * math.exp((r - q) * T), math.exp(-r * T)
    lo, hi = D * max(phi * (F - K), 0), D * (F if phi > 0 else K)
    if not lo < price < hi:
        raise Refused(f"no implied volatility: the price {price:g} is outside ({lo:g}, {hi:g})")
    side = 1.0 if K >= F else -1.0
    target = price - D * phi * (F - K) if side != phi else price
    s = max(math.sqrt(2 * abs(math.log(F / K)) / T), 2.5 * target / (D * math.sqrt(F * K * T)))
    a, b = 1e-6, 1e3
    for _ in range(80):
        p, ve, vo = map(float, k.bs_pv(S, K, T, r, q, s, side))
        if p > target:
            b = s
        else:
            a = s
        new = -1.0
        if p > 0 and ve > 0:
            f, f1 = math.log(p / target), ve / p
            step = f / f1
            new = s - step / max(0.5, 1 - 0.5 * step * (vo / ve - f1))
        if abs(new - s) < 1e-14 * s:
            return new
        if not a < new < b:
            new = math.sqrt(a * b)
        s = new
    return s


# --- finite differences: one space dimension ---------------------------------------------------------------------------------

def tri_solve(lo, di, up, rhs):
    return solve_banded((1, 1), np.array([np.r_[0, up[:-1]], di, np.r_[lo[1:], 0]]), rhs)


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


def pde1d(m: dict, leg: dict, nx: int = 800, nt: int = 400, surface: bool = False) -> dict:
    """Crank-Nicolson for the Feynman-Kac equation in log S, after Rannacher's four damping half-steps.

    Vega and Rho are the derivative of the scheme itself, carried along with the price. An American option solves each
    step's complementarity problem exactly, by policy iteration."""
    leg = dict(leg)
    r, S0, T, K = m["r"], m["S0"], leg["T"], leg["K"]
    if leg.get("barrier", "").endswith("in"):    # in = vanilla - out, and the rebate is paid at T if it never knocks in
        plain = {a: v for a, v in leg.items() if a not in ("B", "barrier", "rebate")}
        out = pde1d(m, {**leg, "barrier": leg["barrier"].replace("in", "out"), "rebate": 0.0, "less": leg.get("rebate", 0.0)}, nx, nt)
        van = pde1d(m, plain, nx, nt)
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
    if kind in MESHES:
        return audit(calibrate_mesh(deck), S, r, q)
    groups = {None: quotes} if kind == "heston" else {T: [x for x in quotes if x[0] == T] for T in expiries}
    params, rows = {}, []
    for T, group in groups.items():
        need = len(BOUNDS[kind])
        if len(group) < need:
            raise Refused(f".calibrate {kind}: {'the surface' if T is None else f'expiry {T:g}'} has {len(group)} quotes and needs {need}")
        params[T] = fit(kind, group, S, r, q, beta)
        e, _ = residuals(kind, params[T], [(a, b, v, 1.0) for a, b, v, _ in group], S, r, q, beta)
        rows += [(a, b, v, v + float(d)) for (a, b, v, _), d in zip(group, e)]
    slices = {}
    for T in expiries:
        F = S * math.exp((r - q) * T)
        ks = [math.log(x[1] / F) for x in quotes if x[0] == T]
        pad = 0.25 * (max(ks) - min(ks)) + 0.02
        kk = np.linspace(min(ks) - pad, max(ks) + pad, 81)
        slices[T] = (kk, *(heston_slice(params[None], kk, S, T, r, q) if kind == "heston" else smile(kind, params[T], kk, T, S, r, q, beta)))
    return audit({"kind": kind, "params": params, "rows": rows, "slices": slices, "warnings": []}, S, r, q)


def audit(out: dict, S: float, r: float, q: float) -> dict:
    """Adds a fit's error, and warnings of static arbitrage in its slices."""
    out["rms_bps"] = 1e4 * math.sqrt(float(np.mean([(x[3] - x[2]) ** 2 for x in out["rows"]])))
    slices = out["slices"]
    for T, (kk, _, g) in slices.items():
        if np.min(g) < 0:
            out["warnings"].append(f"butterfly arbitrage at T={T:g}: the implied density is negative near K={S * math.exp((r - q) * T + kk[int(np.argmin(g))]):.4g}")
    for a, b in zip(slices, list(slices)[1:]):
        lo, hi = max(slices[a][0][0], slices[b][0][0]), min(slices[a][0][-1], slices[b][0][-1])
        kk = np.linspace(lo, hi, 61) if hi > lo else np.zeros(1)
        wa, wb = np.interp(kk, *slices[a][:2]), np.interp(kk, *slices[b][:2])
        if np.min(wb - wa) < -1e-10:
            out["warnings"].append(f"calendar arbitrage between T={a:g} and T={b:g}: total variance falls near k={kk[int(np.argmin(wb - wa))]:.3f}")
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


# --- calibration of volatility meshes ------------------------------------------------------------------------------------------------------
# sigma(t_k, S_j), or SLV's leverage L(t_k, S_j), chosen so that a forward equation reprices the quotes. Prices are undiscounted and over
# the forward, strikes are k = K/F(T). A forward sweep returns the price of every quote and a function that pulls derivatives by those
# prices back to the logs of the mesh: the adjoint of the very same steps, so the gradient is the discrete objective's own.

MESHES = ("localvol", "slv")
LINE_GRID, PLANE_GRID = (400, 160), (240, 48, 90)    # nodes in k and steps; nodes in k and v, and steps
LINE_FINE = 600, 240, 54    # the grid that a fit's own grid is judged by


def spread_grid(h: float, wide: float, half: int) -> np.ndarray:
    """k = e^y with y from -wide to wide: steps of h at the forward that widen like a sinh, and a node on the forward."""
    s, i = 1e-9, np.arange(-half, half + 1)
    if wide > h * half:
        lo, hi = 1e-9, 50.0 / half
        for _ in range(100):
            s = (lo + hi) / 2
            lo, hi = (s, hi) if math.sinh(s * half) / s < wide / h else (lo, s)
    return np.exp(wide * np.sinh(s * i) / math.sinh(s * half))


def clock(expiries: list, n: int) -> tuple[np.ndarray, np.ndarray, list]:
    """Steps even in sqrt(t) that end on every expiry: their lengths, their implicit weights (four implicit half-steps, then
    Crank-Nicolson), and the number of steps to each expiry."""
    dt, ends, s0 = [], [], 0.0
    for T in expiries:
        s1 = math.sqrt(T)
        m = max(math.ceil((s1 - s0) / math.sqrt(expiries[-1]) * n), 6 if ends else 20)
        dt += list(np.diff((s0 + (s1 - s0) * np.arange(m + 1) / m) ** 2))
        ends.append(len(dt) + 2)
        s0 = s1
    dt = np.array([dt[0] / 2, dt[0] / 2, dt[1] / 2, dt[1] / 2, *dt[2:]])
    return dt, np.r_[np.ones(4), np.full(len(dt) - 4, 0.5)], ends


def reading(k_: np.ndarray, x: float) -> tuple[int, np.ndarray]:
    """The cubic through the four nodes around x: the first of them and their weights. Exact for what is linear in k."""
    i = min(max(int(np.searchsorted(k_, x)) - 2, 0), len(k_) - 4)
    n = k_[i:i + 4]
    return i, np.array([np.prod([(x - n[b]) / (n[a] - n[b]) for b in range(4) if b != a]) for a in range(4)])


class Sheet:
    """The quotes over the forward, the mesh that fits them, and where grid points lie in the mesh."""

    def __init__(self, m: dict, quotes: list, noise: float, most: int):
        self.S0, self.b, self.noise = m["S0"], m["r"] - m["q"], 1e-4 * noise
        self.T = sorted({x[0] for x in quotes})
        self.q = np.array([(T, K / self.forward(T), iv, w) for T, K, iv, w in quotes])
        T, kq, iv, w = self.q.T
        self.at = [self.T.index(t) for t in T]
        self.near = [float(min(self.q[T == t], key=lambda x: abs(math.log(x[1])))[2]) for t in self.T]
        sds = [s * math.sqrt(t) for s, t in zip(self.near, self.T)]
        self.fine, self.span = min(sds), max(sds) / min(sds)
        self.wide = max(6 * float(np.max(iv * np.sqrt(T))), 1.3 * float(np.max(np.abs(np.log(kq)))) + 2 * max(sds))
        self.t = np.array([0.0, *self.T])
        self.x = mesh_line([math.log(x[1]) for x in quotes], math.log(self.S0), max(sds), most)
        self.shape = (len(self.t), len(self.x))
        self.level = np.log(np.interp(self.t, self.T, self.near))[:, None] * np.ones(self.shape)

    def forward(self, t):
        return self.S0 * np.exp(self.b * t)

    def places(self, t: np.ndarray, k_: np.ndarray):
        """For each time and each k, the mesh cell that S = F(t) k lies in and the shares across it. Past its edge a mesh is flat."""
        x = np.log(self.forward(t))[:, None] + np.log(k_)[None, :]
        j = np.clip(np.searchsorted(self.x, x, side="right") - 1, 0, len(self.x) - 2)
        fx = np.clip((x - self.x[j]) / (self.x[j + 1] - self.x[j]), 0, 1)
        i = np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 2)[:, None] * np.ones_like(j)
        ft = (t[:, None] - self.t[i]) / (self.t[i + 1] - self.t[i])
        a = i * self.shape[1] + j
        return np.stack([a, a + 1, a + self.shape[1], a + self.shape[1] + 1]), fx, ft

    def misfit(self, c: np.ndarray) -> tuple[float, np.ndarray]:
        """The quotes' part of the objective and its derivative by each price."""
        o = k.lv_misfit(c, *self.q[:, [1, 0, 2]].T, self.q[:, 3] / self.noise**2)
        return float(np.sum(o[0])), o[1]

    def slope(self) -> np.ndarray:
        """The errors' derivative by each price: one over the quote's vega over the forward."""
        x = self.q[:, [1, 0, 2]].T
        return k.lv_error(np.ones(len(self.q)), *x)[0] - k.lv_error(np.zeros(len(self.q)), *x)[0]

    def rough(self, u: np.ndarray) -> tuple[float, np.ndarray]:
        """The regularizer's part, for a mesh's logs u over their start, and its gradient. Lengths count in units of 0.25 in
        log S and of one in sqrt(t); each time carries the same weight."""
        nt, nx = self.shape
        h, ds, unit = np.diff(self.x), np.diff(np.sqrt(self.t)), 0.25
        cell = np.r_[h[0], h[1:] + h[:-1], h[-1]] / 2 / unit
        wb = np.r_[0, cell[1:-1], 0] * unit**4
        hl, hr = np.r_[h[0], h], np.r_[h, h[-1]]
        left, right, late = np.r_[0, np.arange(nx - 1)], np.r_[np.arange(1, nx), nx - 1], np.r_[np.arange(1, nt), nt - 1]
        wt = np.r_[10 / ds, 0][:, None] * cell
        ws = np.r_[unit / h, 0] * 1e-2
        o = k.lv_rough(u[:, left], u, u[:, right], u[late], hl, hr, wb, wt, ws, 1e-3 * cell)
        g = o[2].copy()
        np.add.at(g, (slice(None), left), o[1])
        np.add.at(g, (slice(None), right), o[3])
        np.add.at(g, late, o[4])
        return float(np.sum(o[0])), g


def mesh_line(x: list, x0: float, wide: float, most: int) -> np.ndarray:
    """The mesh's nodes in log S: the strikes and the spot where they are far enough apart, points between them while there is
    room, and one node past either end."""
    lo, hi = min(*x, x0), max(*x, x0)
    gap, out = max((hi - lo) / (most - 3), 1e-3), [x0]
    for v in sorted(set(x), key=lambda v: abs(v - x0)):
        if min(abs(v - o) for o in out) > 0.75 * gap:
            out.append(v)
    out = sorted(out)
    while len(out) < most - 2:
        d = np.diff(out)
        i = int(np.argmax(d))
        if len(out) >= 9 and d[i] < 0.08:
            break
        out.insert(i + 1, (out[i] + out[i + 1]) / 2)
    pad = max(0.5 * wide, out[1] - out[0], out[-1] - out[-2])
    return np.array([out[0] - pad, *out, out[-1] + pad])


class Line:
    """Dupire's forward equation on a grid of k, for a mesh of local volatility."""

    def __init__(self, s: Sheet, nx: int = LINE_GRID[0], nt: int = LINE_GRID[1], per: float = 36):
        self.s, self.k = s, spread_grid(s.fine / per, s.wide, nx // 2)
        self.dt, self.th, self.ends = clock(s.T, nt)
        t = np.cumsum(self.dt)
        self.cells, self.fx, self.ft = s.places(t - self.dt / 2, self.k[1:-1])
        self.read = [(self.ends[e], *reading(self.k, x[1])) for e, x in zip(s.at, s.q)]

    def sweep(self, u: np.ndarray):
        """The quotes' prices under the mesh of logs u, and the adjoint sweep: derivatives by those prices to derivatives by u."""
        k_, dt, th = self.k, self.dt[:, None], self.th[:, None]
        corner = u.ravel()[self.cells]
        vol = k.lv_vol(*corner, self.fx, self.ft)[0]
        n, c = len(self.dt), np.maximum(1 - k_, 0)
        a = [np.broadcast_to(v, vol.shape) for v in k.lv_row(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, k_[:-2], k_[1:-1], k_[2:], vol, dt, th)]
        C = np.empty((n + 1, len(k_)))
        C[0] = c
        edge = lambda v, e: np.r_[e, v, e]
        for i in range(n):
            rhs = C[i].copy()
            rhs[1:-1] = -(a[3][i] * C[i][:-2] + a[4][i] * C[i][1:-1] + a[5][i] * C[i][2:])
            C[i + 1] = tri_solve(edge(a[0][i], 0), edge(a[1][i], 1), edge(a[2][i], 0), rhs)

        self.calls = [C[e] for e in self.ends]

        def pull(bar: np.ndarray) -> np.ndarray:
            Z, load = np.zeros((n + 1, len(k_))), np.zeros((n + 1, len(k_)))
            for (e, i, w), b in zip(self.read, bar):
                load[e, i:i + 4] -= w * b
            for i in range(n - 1, -1, -1):
                rhs = load[i + 1]
                if i < n - 1:
                    z = Z[i + 2][1:-1]
                    rhs[:-2] -= a[3][i + 1] * z
                    rhs[1:-1] -= a[4][i + 1] * z
                    rhs[2:] -= a[5][i + 1] * z
                    rhs[0] += Z[i + 2][0]
                    rhs[-1] += Z[i + 2][-1]
                Z[i + 1] = tri_solve(np.r_[0, 0, a[2][i]], edge(a[1][i], 1), np.r_[a[0][i], 0, 0], rhs)
            new, old = C[1:], C[:-1]
            g = k.lv_step(Z[1:, 1:-1], new[:, :-2], new[:, 1:-1], new[:, 2:], old[:, :-2], old[:, 1:-1], old[:, 2:],
                          k_[:-2], k_[1:-1], k_[2:], *corner, self.fx, self.ft, dt, th)[1:]
            return np.bincount(self.cells.ravel(), np.stack(g).ravel(), minlength=u.size).reshape(u.shape)
        return np.array([w @ C[e, i:i + 4] for e, i, w in self.read]), pull


def fit_mesh(s: Sheet, model, start: np.ndarray, rounds: int = 25) -> tuple[np.ndarray, np.ndarray, int, float]:
    """The logs that minimize the misfit plus the roughness over the start, by damped Gauss-Newton: the logs, the quotes' prices, the
    number of steps, and the share of the objective that a full step from there still promises to remove. The gradient is exact at each step. A row of the Jacobian is an adjoint sweep for one quote, so the Jacobian
    is only renewed after a step that did not cut the objective to a fifth. The damping follows how much of the gain that the
    quadratic model promised came true; the search ends once both the gain and the promise are small."""
    n, w = start.size, 2 * s.q[:, 3] / s.noise**2 * s.slope() ** 2
    R = np.array([s.rough(e.reshape(start.shape))[1].ravel() for e in np.eye(n)])

    def value(u):
        try:
            c, pull = model.sweep(u)
        except FloatingPointError:
            return (math.inf,)
        (a, bar), (b, g) = s.misfit(c), s.rough(u - start)
        return a + b, bar, g, c, pull
    u, now, damp, J, steps = start, value(start), 1e-3, None, 0
    while steps < rounds:
        F, bar, g, c, pull = now
        fresh = J is None
        if fresh:
            J = np.array([pull(e).ravel() for e in np.eye(len(w))])
        g = (g + pull(bar)).ravel()
        H = R + J.T @ (w[:, None] * J)
        while damp < 1e8:
            d = -np.linalg.solve(H + damp * np.diag(np.diag(R)), g).reshape(u.shape)
            d *= min(1, 0.7 / float(np.max(np.abs(d))))
            new = value(u + d)
            if new[0] < F:
                break
            damp *= 8
        else:
            if fresh:
                break
            J, damp = None, 1e-3
            continue
        gain, hope = F - new[0], -float(g @ d.ravel() + d.ravel() @ H @ d.ravel() / 2)
        u, now, steps = u + d, new, steps + 1
        damp *= 0.2 if gain > 0.75 * hope else 1 if gain > 0.25 * hope else 5
        if max(gain, hope) < 3e-3 * F + 1e-3 * len(w):
            break
        if new[0] > 0.2 * F:
            J = None
    F, bar, g, c, pull = now
    if J is None:
        J = np.array([pull(e).ravel() for e in np.eye(len(w))])
    g = (g + pull(bar)).ravel()
    left = float(g @ np.linalg.solve(R + J.T @ (w[:, None] * J), g)) / 2
    return u, c, steps, left / (F + 1e-3 * len(w))


def variance_line(v0: float, theta: float, kappa: float, xi: float, T: float, n: int, sds: float = 8) -> np.ndarray:
    """n + 1 nodes of v from 0 to `sds` standard deviations above, closer together near 0, with v0 on one of them."""
    var = max(v0 * xi**2 / kappa * (math.exp(-kappa * t) - math.exp(-2 * kappa * t)) + theta * xi**2 / (2 * kappa) * (1 - math.exp(-kappa * t)) ** 2
              for t in np.linspace(T / 20, T, 20))
    top = max(v0, theta) + sds * math.sqrt(var)
    at = lambda s, i: top * math.sinh(s * i / n) / math.sinh(s)
    i = min(max(next(i for i in range(n) if at(4.0, i) >= v0), 3), n - 1)
    lo, hi = 1e-6, 20.0
    for _ in range(80):
        s = (lo + hi) / 2
        lo, hi = (s, hi) if at(s, i) > v0 else (lo, s)
    return np.array([at(s, j) for j in range(n + 1)])


class Plane:
    """The Fokker-Planck equation of S / F and Heston's v under a mesh of leverage, by Craig and Sneyd's splitting. The state is the
    probability at each node; its operators are the transposes of the generator's, so the total and the forward are kept."""

    def __init__(self, s: Sheet, h: dict, nx: int = PLANE_GRID[0], nv: int = PLANE_GRID[1], nt: int = PLANE_GRID[2], per: float = 24,
                 sds: float = 8):
        self.s, self.h = s, h
        per = min(per, max(per / 2.4, math.sqrt(200 * nt) / s.span))    # the split steps are only stable while the longest one spreads
        nt = max(nt, math.ceil((s.span * per) ** 2 / 200))    # over a bounded number of cells, set by the nearest expiry
        self.nt, self.per = nt, per
        self.k = k_ = spread_grid(s.fine / per, s.wide, nx // 2)
        self.v = v = variance_line(h["v0"], h["theta"], h["kappa"], h["xi"], s.T[-1], nv, sds)
        self.dt, self.th, self.ends = clock(s.T, nt)
        self.cells, self.fx, self.ft = s.places(np.cumsum(self.dt) - self.dt / 2, k_[1:-1])
        self.pay = []
        for x in s.q:
            i, w = reading(k_, x[1])
            self.pay.append(w @ np.maximum(k_ - k_[i:i + 4, None], 0))
        self.pay = np.array(self.pay)
        self.kk = (k_[:-2, None], k_[1:-1, None], k_[2:, None])
        self.vv = (v[:-2], v[1:-1], v[2:])
        a = np.zeros((3, len(v)))
        a[:, 1:-1] = np.stack(k.slv_v(0.0, 0.0, 0.0, v[1:-1] - v[:-2], v[2:] - v[1:-1], v[1:-1], h["kappa"], h["theta"], h["xi"]))
        a[1:, 0] = k.slv_end(0.0, 0.0, v[1] - v[0], v[0], h["kappa"], h["theta"])
        d0, d1 = k.slv_end(0.0, 0.0, v[-2] - v[-1], v[-1], h["kappa"], h["theta"])
        a[1, -1], a[0, -1] = d0, d1
        self.a2 = a[:, None, :] * np.r_[0, np.ones(len(k_) - 2), 0][:, None]

    # A tridiagonal operator a = (left, middle, right) along the last axis: on a function, its transpose on a density, and
    # (1 - g a) f = y or its transpose solved, all lines in one system.
    @staticmethod
    def on(a, f):
        out = a[1] * f
        out[:, 1:] += a[0][:, 1:] * f[:, :-1]
        out[:, :-1] += a[2][:, :-1] * f[:, 1:]
        return out

    @staticmethod
    def back(a, p):
        out = a[1] * p
        out[:, :-1] += (a[0] * p)[:, 1:]
        out[:, 1:] += (a[2] * p)[:, :-1]
        return out

    @staticmethod
    def solve(a, g, y, flip):
        lo, up = -g * a[0].ravel(), -g * a[2].ravel()
        if flip:
            lo, up = np.r_[0, up[:-1]], np.r_[lo[1:], 0]
        return tri_solve(lo, 1 - g * a[1].ravel(), up, y.ravel()).reshape(y.shape)

    def parts(self, L):
        """The generator's part along k, with lines along the last axis, and its cross term's coefficient, for L at the inner nodes."""
        a1 = np.zeros((3, len(self.v), len(self.k)))
        L = L[:, None]
        a1[:, :, 1:-1] = np.stack(k.slv_s(0.0, 0.0, 0.0, *self.kk, self.v, L)).transpose(0, 2, 1)
        return a1, k.slv_x(0.0, 0.0, 0.0, 0.0, *self.kk, *self.vv, L, self.h["xi"], self.h["rho"])[0]

    @staticmethod
    def cross(x, f):
        out = np.zeros_like(f)
        out[1:-1, 1:-1] = x * (f[2:, 2:] - f[2:, :-2] - f[:-2, 2:] + f[:-2, :-2])
        return out

    @staticmethod
    def back_cross(x, p):
        q, out = x * p[1:-1, 1:-1], np.zeros_like(p)
        out[2:, 2:] += q
        out[2:, :-2] -= q
        out[:-2, 2:] -= q
        out[:-2, :-2] += q
        return out

    def step(self, p, L, dt, th):
        a1, x = self.parts(L)
        g = th * dt
        q1, q2 = self.back(a1, p.T).T, self.back(self.a2, p)
        y0 = p + dt * (self.back_cross(x, p) + q1 + q2)
        y1 = self.solve(a1, g, (y0 - g * q1).T, True).T
        r = self.solve(self.a2, g, y1 - g * q2, True) - p
        w1 = self.solve(a1, g, (y0 + dt / 2 * self.back_cross(x, r) - g * q1).T, True).T
        new = self.solve(self.a2, g, w1 - g * q2, True)
        if not np.sum(np.abs(new)) < 2:    # a total of one, with little below zero: more is an instability
            raise FloatingPointError
        return new, (p, y1, r, w1)

    def start(self):
        p = np.zeros((len(self.k), len(self.v)))
        p[len(self.k) // 2, int(np.argmin(np.abs(self.v - self.h["v0"])))] = 1
        return p

    def project(self, u: np.ndarray) -> np.ndarray:
        """The start: Gyongy's leverage for the local volatility exp(u), sigma / sqrt(E[v | S]), read off one sweep that uses it as it
        goes, and laid on the mesh by least squares in its log, weighted by the density. Where there is no density to condition on,
        the mean is that of the nearest node that has some."""
        s, p = self.s, self.start()
        lv = k.lv_vol(*u.ravel()[self.cells], self.fx, self.ft)[0]
        n, eye = u.size, np.eye(u.size)
        A = np.array([s.rough(e.reshape(u.shape))[1].ravel() for e in eye]) * 1e-6
        rhs = np.zeros(n)
        lk, floor = np.log(self.k), 0.02 * min(self.h["v0"], self.h["theta"])
        for i, (dt, th) in enumerate(zip(self.dt, self.th)):
            m = p.sum(1)
            good = np.flatnonzero(m > 1e-5 * m.max())
            good = good[(good > 0) & (good < len(m) - 1)]
            mean = np.interp(lk, lk[good], np.maximum((p[good] @ self.v) / m[good], floor))[1:-1]
            L = lv[i] / np.sqrt(mean)
            fx, ft = self.fx[i], self.ft[i]
            share = np.stack([(1 - ft) * (1 - fx), (1 - ft) * fx, ft * (1 - fx), ft * fx])
            row = np.zeros((len(fx), n))
            for c, w in zip(self.cells[:, i], share):
                row[np.arange(len(fx)), c] += w
            w = dt * np.maximum(m[1:-1], 0)
            A += row.T @ (w[:, None] * row)
            rhs += row.T @ (w * np.log(L))
            p, _ = self.step(p, L, dt, th)
        return np.linalg.solve(A, rhs).reshape(u.shape)

    def sweep(self, u: np.ndarray, hold: bool = True):
        """As for Line. Without `hold` the states are not kept, and there is no adjoint sweep."""
        corner = u.ravel()[self.cells]
        lev = k.lv_vol(*corner, self.fx, self.ft)[0]
        p, held, marg = self.start(), [], {}
        for i, (dt, th) in enumerate(zip(self.dt, self.th)):
            p, kept = self.step(p, lev[i], dt, th)
            if hold:
                held.append(kept)
            if i + 1 in self.ends:
                marg[i + 1] = p.sum(1)
        at = [self.ends[e] for e in self.s.at]
        self.calls = [np.maximum(self.k - self.k[:, None], 0) @ marg[e] for e in self.ends]

        def pull(bar: np.ndarray) -> np.ndarray:
            lam, out = np.zeros_like(p), np.zeros(u.size)
            nil, inner = np.zeros_like(p), np.r_[0, np.ones(len(self.v) - 2), 0]    # no cross term at the ends of the v grid
            wide = np.r_[self.v[0] - 1, self.v, self.v[-1] + 1]
            for i in range(max((e for e, b in zip(at, bar) if b), default=0) - 1, -1, -1):
                for e, pay, b in zip(at, self.pay, bar):
                    if e == i + 1:
                        lam = lam + b * pay[:, None]
                dt, th = self.dt[i], self.th[i]
                g = th * dt
                a1, x = self.parts(lev[i])
                w = self.solve(self.a2, g, lam, False)
                c = self.solve(a1, g, w.T, False).T
                r_ = dt / 2 * self.cross(x, c)
                a = self.solve(self.a2, g, r_, False)
                b = self.solve(a1, g, a.T, False).T
                s = c + b
                lam = s - r_ + dt * self.cross(x, s) + (dt - g) * self.on(a1, s.T).T + self.on(self.a2, dt * s - g * (w + a))
                old, y1, r, w1 = held[i]
                for z, f, y, d in ((old, (dt - g) * s, old, dt * s), (y1, g * b, r, dt / 2 * c), (w1, g * c, nil, nil)):
                    y, d = y * inner, np.pad(d, ((0, 0), (1, 1)))
                    o = k.slv_step(z[1:-1], f[:-2], f[1:-1], f[2:], y[1:-1], d[2:, 2:], d[2:, :-2], d[:-2, 2:], d[:-2, :-2], *self.kk, wide[:-2],
                                   self.v, wide[2:], *(q[:, None] for q in corner[:, i]), self.fx[i][:, None], self.ft[i][:, None],
                                   self.h["xi"], self.h["rho"])[1:]
                    out += np.bincount(self.cells[:, i].ravel(), np.stack([np.sum(q, 1) for q in o]).ravel(), minlength=u.size)
            return out.reshape(u.shape)
        return np.array([pay @ marg[e] for e, pay in zip(at, self.pay)]), pull


def sheet_faults(quotes: list, m: dict) -> list:
    """Static arbitrage in the quotes themselves, which no volatility surface can fit: a butterfly of neighbouring strikes, or a
    total variance that falls between expiries at one strike over the forward."""
    out, S, b = [], m["S0"], m["r"] - m["q"]
    lines = {}
    for T, K, iv, _ in quotes:
        x = K / (S * math.exp(b * T))
        lines.setdefault(T, []).append((x, K, float(k.bs_pv(1.0, x, T, 0.0, 0.0, iv, 1.0)[0]), iv * iv * T))
    for T, line in lines.items():
        x, c = [0.0, *(y[0] for y in line)], [1.0, *(y[2] for y in line)]    # a strike of zero is the forward itself, one without end is worth nothing
        slope = [*((c[i + 1] - c[i]) / (x[i + 1] - x[i]) for i in range(len(line))), 0.0]
        i = int(np.argmin(np.diff(slope)))
        if slope[i + 1] < slope[i]:
            out.append(f"the quotes hold butterfly arbitrage at T={T:g}, strikes " + ", ".join(f"{y[1]:g}" for y in line[max(i - 1, 0):i + 2]))
    for (Ta, a), (Tb, b_) in zip(lines.items(), list(lines.items())[1:]):
        xa, xb = np.log([x[0] for x in a]), np.log([x[0] for x in b_])
        kk = [x for x in sorted([*xa, *xb]) if max(xa[0], xb[0]) <= x <= min(xa[-1], xb[-1])]
        d = [float(np.interp(x, xb, [y[3] for y in b_]) - np.interp(x, xa, [y[3] for y in a])) for x in kk]
        if d and min(d) < 0:
            out.append(f"the quotes hold calendar arbitrage between T={Ta:g} and T={Tb:g}: total variance falls near k={kk[int(np.argmin(d))]:.3f}")
    return out


def calibrate_mesh(deck: dict) -> dict:
    """.calibrate localvol or slv: the mesh, the quotes it was fitted to, and what a smile's audit needs."""
    c, m, quotes = deck["calibrate"], deck["model"], sorted(deck["quotes"])
    kind, at = c["kind"], f".calibrate {c['kind']}"
    expiries = sorted({x[0] for x in quotes})
    if len(expiries) < 2:
        raise Refused(f"{at}: the surface has {len(expiries)} expiry and needs 2")
    for T in expiries:
        n = sum(x[0] == T for x in quotes)
        if n < 3:
            raise Refused(f"{at}: expiry {T:g} has {n} quotes and needs 3")
    for a, b in zip(quotes, quotes[1:]):
        if a[:2] == b[:2]:
            raise Refused(f"{at}: two quotes for T={a[0]:g} K={a[1]:g}")
    for T, K, iv, w in quotes:
        if w <= 0:
            raise Refused(f"{at}: the weight of the quote T={T:g} K={K:g} must be positive")
        if not 0.01 <= iv <= 3:
            raise Refused(f"{at}: the quote T={T:g} K={K:g} has volatility {iv:g}, outside 0.01 to 3")
        if abs(math.log(K / m["S0"]) - (m["r"] - m["q"]) * T) > 5 * iv * math.sqrt(T):
            raise Refused(f"{at}: the quote T={T:g} K={K:g} is over 5 standard deviations from the forward, where its price says nothing about volatility")
    s = Sheet(m, quotes, c["noise"], c["nodes"])
    line = Line(s)
    u, price, steps, left = fit_mesh(s, line, s.level)
    warnings, inner = sheet_faults(quotes, m), np.exp(u[:, 1:-1])
    if np.max(np.abs(u - s.level)[:, 1:-1]) > math.log(5):
        warnings.append(f"the quotes ask for local volatility from {np.min(inner):.3g} to {np.max(inner):.3g}: they are close to arbitrage, or past it")
    out = {"kind": kind, "params": {}, "mesh": {"t": s.t, "S": np.exp(s.x), "vol": np.exp(u)}}
    grid = line
    if kind == "slv":
        grid = Plane(s, m)
        try:
            start = grid.project(u)
            grid.sweep(start)
        except FloatingPointError:
            raise Refused(f"{at}: no stable leverage: the local volatility of these quotes runs from {np.min(inner):.3g} to {np.max(inner):.3g}") from None
        u, price, more, left = fit_mesh(s, grid, start)
        steps += more
        out["mesh"]["leverage"] = np.exp(u)
    if left > 0.05:
        warnings.append(f"the fit stopped after {steps} steps short of its best: about {100 * min(left, 1):.0f}% of its objective could still go")
    try:
        true = (Plane(s, m, 360, 96, math.ceil(2.25 * grid.nt), 1.5 * grid.per, 14).sweep(u, False) if kind == "slv" else Line(s, *LINE_FINE).sweep(u))[0]
        off = 3e4 * float(np.sqrt(np.mean(((true - price) * s.slope()) ** 2)))    # a finer, wider grid moves by a third of the error or more
    except FloatingPointError:
        off = math.inf
    if off > 2:
        warnings.append(f"the grid itself may be {off:.2g} bps rms off under this mesh, whatever the error at the quotes says")
    rows = []
    for (T, K, iv, _), x, p in zip(quotes, s.q[:, 1], price):
        rows.append((T, K, iv, otm_vol(p, x, T)))
    slices = {}
    for T, call in zip(expiries, grid.calls):
        ks = [math.log(x[1]) for x in s.q if x[0] == T]
        pad = 0.25 * (max(ks) - min(ks)) + 0.02
        kk = np.linspace(min(ks) - pad, max(ks) + pad, 81)
        w = np.array([otm_vol(float(b @ call[i:i + 4]), x, T) ** 2 * T for x in np.exp(kk) for i, b in [reading(grid.k, x)]])
        bend = np.r_[0, np.diff(np.diff(call) / np.diff(grid.k)) / (grid.k[2:] - grid.k[:-2]) * 2, 0]
        slices[T] = (kk, w, np.interp(np.exp(kk), grid.k, bend) * np.exp(kk) / k.smile_density(kk, w, 1.0)[0])
    return {**out, "rows": rows, "steps": steps, "left": left, "grid_bps": off, "slices": slices, "warnings": warnings}


def otm_vol(call: float, x: float, T: float) -> float:
    """Implied volatility of an undiscounted call over the forward, from its out-of-the-money side."""
    return implied_vol(max(float(call) - max(1 - x, 0), 1e-15), 1.0, x, T, 0.0, 0.0, 1.0 if x >= 1 else -1.0)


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
            print(f"{deck['calibrate']['kind']} fit: {c['rms_bps']:.3g} bps rms" + (f", on a grid good to about {c['grid_bps']:.2g} bps; legs are priced under .model {deck['model']['kind']}" if "mesh" in c else ""))
            for w in c["warnings"]:
                print(f"! {w}")
    except Refused as e:
        print(f"refused: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
