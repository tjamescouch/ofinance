"""Early exercise on several assets, its lower and upper bounds, and the full matrices of cross-Greeks, in float64 NumPy.

viewer/multiasset.mjs is the same engine for the browser and viewer/gpu_multiasset.mjs the same on WebGPU: the same paths, features and
regressions, so tests compare them number by number. ofinance.py reads the decks and calls price() here.

Everything is in today's money, and rests on features that are martingales whatever the exercise rule: options on one asset and on
products of assets, swaps, and polynomials of the Brownian motions. At every date the value one date later is regressed on the
features now (what waiting is worth) and on their moves over the step (the hedge). The normal equations of every date are formed at once
and factorized together by Cholesky's method; then the dates are solved from the last to the first.
  Lower bound: the fitted rule, used on paths it has not seen. The gains of the hedge average zero, so they are taken off as a control.
  Upper bound: the best exercise with hindsight, less the same gains (Rogers; Haugh and Kogan). No rule can beat it on average.
Where the issuer may call, it chooses the least, and the two bounds change places.
  Greeks: Malliavin weights on what the hedge leaves over, plus the Greeks of the hedge itself, which are formulas.
"""
from __future__ import annotations

import math

import numpy as np

import _stochastic_gen as k

RIDGE = 1e-4      # on normal equations with a unit diagonal; large enough for float32 to factorize them too
STILL = 3e-3      # in the unit of each feature, the least root mean square it must have to be used
CLOSE = 1 - 1e-6  # the largest correlation a swap is priced with, since its formula divides by the volatility of the ratio
SINGULAR = 1e-6   # below about this smallest eigenvalue the correlation matrix has no usable inverse, and there are no Greeks
FIT_PATHS = 32768
FIT_SEED = 7919   # the rule is fitted on paths of another seed than the ones it is valued on


def cholesky(c):
    """L with c = L L'; a column whose pivot vanishes is left at zero, so a singular correlation matrix has one too."""
    n = len(c)
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = c[i][j] - L[i, :j] @ L[j, :j]
            L[i, j] = math.sqrt(max(s, 0)) if i == j else s / L[j, j] if L[j, j] > 1e-8 else 0.0
    return L


def solve(G, b, N):
    """The regression over N paths: normal equations scaled to a unit diagonal, a small ridge, Cholesky. A feature that hardly moves
    is left out: a digital far from its strike, whose move is rounding or a handful of paths."""
    d = np.sqrt(np.maximum(np.diag(G), 0))
    s = np.where(d > STILL * math.sqrt(N), 1 / np.maximum(d, 1e-300), 0)
    A = G * s[:, None] * s
    A[np.diag_indices(len(A))] = 1 + RIDGE
    L = np.linalg.cholesky(A)
    return s * np.linalg.solve(L.T, np.linalg.solve(L, s * b))


# --- what a leg pays ------------------------------------------------------------------------------------------------------------------

def plan(leg, r):
    """The dates of a leg, with the discount factor of what is paid at each, and whether its owner (or issuer) may choose there."""
    kind, T = leg["kind"], leg["T"]
    n = int(leg["obs"] if kind == "range-accrual" else leg["dates"] if kind == "autocall" or leg["ex"] == "bermudan" else 1)
    every = n // int(leg["dates"]) if kind == "range-accrual" else 1
    t = T * np.arange(n + 1) / n
    pay = T * np.ceil(np.arange(n + 1) / every) * every / n    # what a range earns is paid on its next coupon date
    can = np.array([leg["ex"] == "bermudan" and 0 < i < n and i % every == 0 for i in range(n + 1)])
    return {"t": t, "disc": np.exp(-r * t), "paid": np.exp(-r * pay), "can": can, "sign": -1.0 if kind in ("range-accrual", "autocall") else 1.0}


def settle(leg, p, i, x):
    """At date i with log prices x: what is paid whatever happens, whether the leg ends there, and what it pays when it ends or is ended."""
    kind, X, n, D = leg["kind"], np.exp(x), len(p["t"]) - 1, p["disc"][i]
    zero, last = np.zeros(x.shape[1]), np.full(x.shape[1], i == n)
    if kind == "range-accrual":
        inside = k.pay_range(X.min(axis=0), X.max(axis=0), leg["lo"], leg["hi"])[0]
        return p["paid"][i] * leg["notional"] * leg["coupon"] * leg["T"] / n * inside, last, zero + D * leg["notional"]
    if kind == "autocall":
        low, gain = X.min(axis=0), leg["coupon"] * p["t"][i]
        if i == n:
            return zero, last, D * leg["notional"] * k.pay_autocall(low, leg["trigger"], leg["protect"], leg["K"], gain)[0]
        return zero, low >= leg["trigger"], zero + D * leg["notional"] * (1 + gain)
    if kind == "exchange":
        return zero, last, D * k.pay_option(X[0] - X[1], 0.0, 1.0)[0]
    level = X.max(axis=0) if kind[:4] == "best" else X.min(axis=0) if kind[:5] == "worst" else np.exp(x.mean(axis=0)) if leg.get("avg") == "geom" else X.sum(axis=0)
    return zero, last, D * k.pay_option(level, leg["K"], 1.0 if kind.endswith("call") else -1.0)[0]


# --- features: martingales in today's money ---------------------------------------------------------------------------------------------

ONE, MOVE, WICK, CALL, SWAP, ABOVE = range(6)


def table(leg, a):
    """Rows of (what, i, j, strike, ends at the next date?, unit it is counted in). Asset d is the product of powers of assets that stands in for the basket."""
    d, kind, K = a["d"], leg["kind"], leg.get("K", 0)
    each, T, X = range(d), leg["T"], a["unit"]
    call = lambda i, K, e: (CALL, i, i, K, e, 1 / X)
    above = lambda i, K, e: (ABOVE, i, i, K, e, 0.1)
    f = [(ONE, 0, 0, 0, 0, 1)] + [(MOVE, i, i, 0, 0, 1 / math.sqrt(T)) for i in each] + [(WICK, i, j, 0, 0, 1 / T) for i in each for j in range(i + 1)]
    f += [call(i, 1e-3 * X, 0) for i in each]    # struck near nothing: the asset itself
    if kind == "exchange":
        return f + [(SWAP, 0, 1, 0, 0, 1 / X)]
    if kind == "range-accrual":
        return f + [above(i, b, 1) for i in each for b in (leg["lo"], leg["hi"])]
    if kind == "autocall":
        f += [call(i, K, 0) for i in each] + [above(i, b, e) for i in each for b, e in ((leg["trigger"], 1), (leg["protect"], 0))]
        return f + [(SWAP, 0, j, 0, 0, 1 / X) for j in range(1, d)]
    ends = (0, 1) if leg["ex"] == "bermudan" else (0,)
    if kind.startswith("basket"):
        share = a["X0"] / a["X0"].sum()
        return f + [call(d, K, e) for e in ends] + ([] if leg.get("avg") == "geom" else [call(i, K * share[i], e) for i in each for e in ends])
    return f + [call(i, K, e) for i in each for e in ends] + [(SWAP, 0, j, 0, e, 1 / X) for j in range(1, d) for e in ends]


def market(m, A, corr, leg):
    d = len(A)
    X0, q, s = (np.array(v, float) for v in zip(*[(x["S0"] * x["w"], x["q"], x["sigma"]) for x in A]))
    share = np.full(d, 1 / d) if leg.get("avg") == "geom" else X0 / X0.sum()
    level = 0.0 if leg.get("avg") == "geom" else math.log(X0.sum()) - share @ np.log(X0)
    v = share * s
    sG = math.sqrt(max(v @ corr @ v, 1e-12))
    qG = m["r"] - sG**2 / 2 - share @ (m["r"] - q - s**2 / 2)
    return {"d": d, "r": m["r"], "X0": X0, "unit": float(X0.mean()), "q": np.r_[q, qG], "s": np.r_[s, sG], "corr": corr, "rho": np.minimum(corr, CLOSE), "share": share, "level": level, "geom": leg.get("avg") == "geom"}


def ranked(leg, x):
    """Which asset each feature speaks of. Best-of and worst-of legs, and autocalls, count from the asset that matters most now: a
    fixed order over the step, so the moves are still martingales. Baskets and ranges treat every
    asset alike, and keep the deck's order."""
    if leg["kind"].startswith(("basket", "range", "exchange")):
        return None
    return np.argsort(-x if leg["kind"].startswith("best") else x, axis=0, kind="stable")


def stand_in(a, x):
    """(level, share, q, s) of the product of powers that follows the basket from log prices x on: the weights the assets have there,
    path by path. They stay fixed over the step, so its moves are martingales too. Of a geometric basket it is the basket itself."""
    if a["geom"]:
        return a["level"], a["share"][:, None], a["q"][-1], a["s"][-1]
    X = np.exp(x)
    total = X.sum(axis=0)
    share = X / total
    v = share * a["s"][:-1, None]
    s = np.sqrt(np.maximum((v * (a["corr"] @ v)).sum(axis=0), 1e-12))
    return np.log(total) - (share * x).sum(axis=0), share, a["r"] - s * s / 2 - (a["r"] - a["q"][:-1] - a["s"][:-1] ** 2 / 2) @ share, s


def features(rows, a, x, W, t, T, soon, order, basket):
    """Every feature at time t, given log prices x and Brownian motions W; soon is the next date."""
    d, r, D = a["d"], a["r"], math.exp(-a["r"] * t)
    who = np.arange(d)[:, None] if order is None else order
    own = np.arange(x.shape[1])[None]
    q, s = (np.vstack([v[who] + 0 * x, np.zeros((1, x.shape[1])) + of]) for v, of in ((a["q"], basket[2]), (a["s"], basket[3])))
    y, B = np.vstack([x[who, own], basket[0] + (basket[1] * x).sum(axis=0)]), W[who, own]
    out = np.empty((len(rows), x.shape[1]))
    for n, (what, i, j, K, e, unit) in enumerate(rows):
        tau = (soon if e else T) - t
        if what == ONE:
            out[n] = 1
        elif what == MOVE:
            out[n] = B[i]
        elif what == WICK:
            out[n] = k.wick2(B[i], B[j], a["corr"][who[i], who[j]] * t)[0]
        elif what == CALL:
            out[n] = D * k.mm_call(y[i], K, tau, r, q[i], s[i], 1.0)[0]
        elif what == ABOVE:
            out[n] = D * k.mm_above(y[i], K, tau, r, q[i], s[i])[0]
        else:
            out[n] = D * k.mm_swap(y[i], y[j], tau, q[i], q[j], s[i], s[j], a["rho"][who[i], who[j]])[0]
        out[n] *= unit
    return out


def walk(a, dr, t, L, brownian):
    """Brownian motions W[asset, date, path], correlated, and the standard normals behind them."""
    z = brownian(dr, t, a["d"])
    B = np.concatenate([np.zeros((a["d"], 1, dr.N)), np.cumsum(z * np.sqrt(np.diff(t))[:, None], axis=1)], axis=1)
    return np.tensordot(L, B, 1), z


def logs(a, W, t):
    """Log prices, from the exact flow of the law."""
    return np.array([np.log(k.asset_at(a["X0"][i], a["r"], a["q"][i], a["s"][i], t, W[i])[0]) for i in range(a["d"])])


# --- the rule and its hedge -------------------------------------------------------------------------------------------------------------

def rows_at(leg, p, a, rows, i, W):
    """The regressors of step i: the features and the payoff now, then the moves of the features over the step."""
    t, T = p["t"], p["t"][-1]
    x, x1 = logs(a, W[:, i], t[i]), logs(a, W[:, i + 1], t[i + 1])
    order, basket = ranked(leg, x), stand_in(a, x)
    now, then = (features(rows, a, y, W[:, j], t[j], T, t[i + 1], order, basket) for y, j in ((x, i), (x1, i + 1)))
    flow, dead, end = settle(leg, p, i, x) if i else (0.0, np.zeros(W.shape[2], bool), np.zeros(W.shape[2]))
    move = (then - now)[1:]
    if i == 0:
        now[1:] = 0    # every path starts from the same prices
    return np.vstack([now, end * (~dead & p["can"][i]) / (leg.get("notional") or a["unit"])]), move, flow, dead, end


def fit(leg, p, a, rows, W):
    n = len(p["t"]) - 1
    flow, _, end = settle(leg, p, n, logs(a, W[:, n], p["t"][n]))
    V, beta = flow + end, [None] * n
    for i in range(n - 1, -1, -1):
        now, move, flow, dead, end = rows_at(leg, p, a, rows, i, W)
        Z = np.vstack([now, move]) * ~dead
        beta[i] = solve(Z @ Z.T, Z @ V, Z.shape[1])
        c = len(now)
        stay = beta[i][:c] @ now
        left = V - beta[i][c:] @ move
        stop = dead | (p["can"][i] & (p["sign"] * (end - stay) > 0) & (p["sign"] * end > (0 if p["sign"] > 0 else -math.inf)))
        V = flow + np.where(stop, end, left)
    return beta


def run(leg, p, a, rows, beta, W):
    """Follow the rule along fresh paths: what it pays less the hedge, the best with hindsight less the hedge, and the
    hedge's moves while the leg is alive, with whether it is."""
    N, n = W.shape[2], len(p["t"]) - 1
    alive, open_ = np.ones(N, bool), np.ones(N, bool)
    got, M, R, U, dM = np.zeros(N), np.zeros(N), np.zeros(N), np.full(N, -np.inf), np.zeros((n, N))
    going = np.ones((n, N), bool)
    for i in range(n):
        now, move, flow, dead, end = rows_at(leg, p, a, rows, i, W)
        c = len(now)
        got = got + flow
        if i:
            stop = dead | (p["can"][i] & (p["sign"] * (end - beta[i][:c] @ now) > 0) & (p["sign"] * end > (0 if p["sign"] > 0 else -math.inf)))
            R = np.where(alive & stop, got + end - M, R)
            alive = alive & ~stop
            U = np.where(open_ & (dead | p["can"][i]), np.maximum(U, p["sign"] * (got + end - M)), U)
            open_ = open_ & ~dead
        step = beta[i][c:] @ move
        dM[i], going[i] = np.where(alive, step, 0), alive
        M = M + step
    flow, _, end = settle(leg, p, n, logs(a, W[:, n], p["t"][n]))
    last = got + flow + end - M
    return np.where(alive, last, R), p["sign"] * np.where(open_, np.maximum(U, p["sign"] * last), U), dM, going


# --- cross-Greeks --------------------------------------------------------------------------------------------------------------------

def inverted(L):
    """P = C^-1 = L^-T L^-1, or None where the correlation matrix is singular."""
    if np.diag(L).min() ** 2 < SINGULAR:
        return None
    inv = np.linalg.solve(L, np.eye(len(L)))
    P = inv.T @ inv
    return None if np.trace(P) > 1 / SINGULAR else P    # the trace is at least one over the smallest eigenvalue


def hedge_greeks(rows, a, beta, T, soon):
    """The hedge at the start is worth beta times its features, so its slope and curvature in the log prices are formulas."""
    d, r = a["d"], a["r"]
    g, H, x = np.zeros(d), np.zeros((d, d)), np.log(a["X0"])
    who = np.append(np.arange(d) if a["first"] is None else a["first"], d)
    lean = np.vstack([np.eye(d), a["share"]])    # how each asset, and the stand-in, moves with each log price
    y = np.append(x, a["level"] + a["share"] @ x)
    for (what, i, j, K, e, unit), b in zip(rows[1:], beta):
        i, j, tau, b = who[i], who[j], soon if e else T, b * unit
        u, v, first, second = lean[i], lean[j], (0.0, 0.0), (0.0, 0.0, 0.0)
        if what == MOVE:
            first = (1 / a["s"][i], 0.0)
        elif what == WICK:
            o = k.wick2_d(0.0, 0.0, 0.0)
            second = (0.0, float(o[3]) / (a["s"][i] * a["s"][j]), 0.0)
        elif what == SWAP:
            o = [float(q) for q in k.mm_swap_d(y[i], y[j], tau, a["q"][i], a["q"][j], a["s"][i], a["s"][j], a["rho"][i, j])]
            first, second = o[1:3], o[3:]
        else:
            o = k.mm_call_d(y[i], K, tau, r, a["q"][i], a["s"][i], 1.0) if what == CALL else k.mm_above_d(y[i], K, tau, r, a["q"][i], a["s"][i])
            first, second = (float(o[1]), 0.0), (float(o[2]), 0.0, 0.0)
        g += b * (first[0] * u + first[1] * v)
        H += b * (second[0] * np.outer(u, u) + second[1] * (np.outer(u, v) + np.outer(v, u)) + second[2] * np.outer(v, v))
    return g, H


def weighed(p, a, P, z, L, left, dM, alive):
    """Per path: what the hedge leaves over, times the weights. The first step's weights give Delta and Gamma; every step the path is
    alive for gives Vega and the correlations, where the hedge's own moves meet the weights of their step."""
    d, dt = a["d"], np.diff(p["t"])
    s, out = a["s"], {}
    w, u = np.tensordot(L, z, 1), np.tensordot(P @ L, z, 1)
    for i in range(d):
        for j in range(i + 1):
            o = k.mal_first(0.0, 0.0, s[i], s[j], s[i], s[j], dt[0], w[i, 0], w[j, 0], u[i, 0], u[j, 0], P[i, i], P[i, j], P[j, j])
            out["D", i] = left * o[1]
            out["H", i, j] = left * (o[2] if i == j else o[3])
    for i in range(d):
        for j in range(i + 1):
            y = np.zeros(z.shape[2])
            for n in range(len(dt)):
                q = (k.mal_sigma(0.0, 0.0, s[i], s[i], s[i], s[i], dt[n], w[i, n], w[i, n], u[i, n], 0.0, P[i, i], 0.0, 0.0) if i == j
                     else k.mal_corr(0.0, u[i, n], u[j, n], P[i, i], P[i, j], P[j, j]))[1]
                y = y + alive[n] * (left + dM[n]) * q
            out["V", i, j] = y
    return out


def price(m, assets, corr, leg, paths, seed, Draws, brownian, estimate, cross=True):
    """One leg: the value of the fitted rule, the two bounds, and the matrices of Greeks."""
    p, a, L = plan(leg, m["r"]), market(m, assets, corr, leg), cholesky(corr)
    rows, d, T, soon = table(leg, a), len(assets), p["t"][-1], p["t"][1]
    a["first"] = ranked(leg, np.log(a["X0"])[:, None])
    a["first"] = None if a["first"] is None else a["first"][:, 0]
    beta = fit(leg, p, a, rows, walk(a, Draws(min(paths, FIT_PATHS), seed + FIT_SEED), p["t"], L, brownian)[0])
    W, z = walk(a, Draws(paths, seed), p["t"], L, brownian)
    got, best, dM, alive = run(leg, p, a, rows, beta, W)
    pv, se = estimate(got, [])
    out = {"PV": pv, "se": se, "paths": got + dM.sum(axis=0)}
    if p["can"].any():
        other = estimate(best, [])
        names = ("lower", "upper") if p["sign"] > 0 else ("upper", "lower")
        for name, (v, e) in zip(names, ((pv, se), other)):
            out[name], out[name + "_se"] = v, e
    P = inverted(L) if cross else None
    if P is None:
        return out
    c = len(rows) + 1
    g, H = hedge_greeks(rows, a, beta[0][c:], T, soon)
    w = {key: estimate(y, []) for key, y in weighed(p, a, P, z, L, got - beta[0][0], dM, alive).items()}
    out["cross"] = matrices(a, assets, g, H, w)
    for i in range(d):
        out[f"Delta{i + 1}"], out[f"Delta{i + 1}_se"] = float(out["cross"]["Delta"][i]), float(out["cross"]["Delta_se"][i])
    return out


def matrices(a, assets, g, H, w):
    """From slopes in log prices to Greeks per unit of price, volatility and correlation."""
    d, S = a["d"], [x["S0"] for x in assets]
    grid = lambda f: [[f(max(i, j), min(i, j)) for j in range(d)] for i in range(d)]
    slope = [g[i] + w["D", i][0] for i in range(d)]
    return {"Delta": [float(slope[i] / S[i]) for i in range(d)], "Delta_se": [w["D", i][1] / S[i] for i in range(d)],
            "Vega": [w["V", i, i][0] for i in range(d)], "Vega_se": [w["V", i, i][1] for i in range(d)],
            "Gamma": grid(lambda i, j: float(H[i, j] + w["H", i, j][0] - (slope[i] if i == j else 0)) / (S[i] * S[j])),
            "Gamma_se": grid(lambda i, j: w["H", i, j][1] / (S[i] * S[j])),
            "Corr": grid(lambda i, j: 0.0 if i == j else w["V", i, j][0]), "Corr_se": grid(lambda i, j: 0.0 if i == j else w["V", i, j][1])}
