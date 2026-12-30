"""Claims on one to three assets by quadrature: an answer that shares neither method nor code with src/multiasset.py.

The value on each date is tabulated over independent Brownian motions and carried to the date before by the Gaussian kernel, summed
over the grid along one axis at a time. Every payoff is written out again here. A jump is spread over one cell of the grid, and an
answer is the mean over grids shifted by parts of a cell.
"""
import numpy as np


def _once(S, q, s, corr, r, leg, n, wide, shift):
    d, T = len(S), leg["T"]
    kind = leg["kind"]
    dates = leg.get("obs") or leg.get("dates") or 1
    every = dates // leg["dates"] if kind == "range-accrual" else 1
    choice, dt, L = leg.get("ex") == "bermudan", T / dates, np.linalg.cholesky(np.asarray(corr, float))
    V = None
    for i in range(dates, 0, -1):
        t = i * dt
        h = 2 * wide * np.sqrt(t) / n    # the grid widens with the motions
        w = (np.arange(n + 1) - n / 2 + shift) * h
        if V is not None:    # from the grid of the later date back to this one
            z = (later[None, :] - w[:, None]) / np.sqrt(dt)
            K = np.exp(-z * z / 2)
            K /= K.sum(axis=1, keepdims=True)
            for a in range(d):
                V = np.moveaxis(np.tensordot(K, V, (1, a)), 0, a)
            V *= np.exp(-r * dt)
        W = np.meshgrid(*[w] * d, indexing="ij", sparse=True)
        X = [S[a] * np.exp((r - q[a] - s[a] ** 2 / 2) * t + s[a] * sum(L[a, b] * W[b] for b in range(a + 1))) for a in range(d)]
        X = np.stack(np.broadcast_arrays(*X, np.zeros((n + 1,) * d))[:d])
        low, high = X.min(axis=0), X.max(axis=0)
        cell = h * max(s[a] * np.abs(L[a]).sum() for a in range(d))
        above = lambda x, level: np.clip(np.log(x / level) / cell + 0.5, 0, 1)
        if kind == "range-accrual":
            pay = 100 * leg["coupon"] * dt * np.exp(-r * dt * ((-i) % every)) * above(low, leg["lo"]) * (1 - above(high, leg["hi"]))
            V = pay + (100.0 if i == dates else np.minimum(V, 100) if choice and i % every == 0 else V)
        elif kind == "autocall":
            up = 100 * (1 + leg["coupon"] * t)
            if i == dates:
                safe = above(low, leg["protect"])
                V = 100 * safe + 100 * low / leg["K"] * (1 - safe)
            over = above(low, leg["trigger"])
            V = up * over + V * (1 - over)
        else:
            level = {"best": high, "wors": low}.get(kind[:4], X.sum(axis=0) if leg.get("avg") != "geom" else np.exp(np.log(X).mean(axis=0)))
            now = np.maximum(level - leg["K"] if kind.endswith("call") else leg["K"] - level, 0)
            V = now if V is None else np.maximum(V, now) if choice else V
        later = w
    p = np.exp(-later**2 / (2 * dt))
    p /= p.sum()
    for _ in range(d):
        V = np.tensordot(p, V, (0, 0))
    return float(np.exp(-r * dt) * V)


def value(S, q, s, corr, r, leg, n=80, wide=6.0, shifts=4):
    return float(np.mean([_once(S, q, s, corr, r, leg, n, wide, (j + 0.5) / shifts - 0.5) for j in range(shifts)]))


def greeks(S, q, s, corr, r, leg, h=0.02, value=value, **grid):
    """Central differences of value(): Delta, Vega, the matrix of gammas, and that of derivatives by correlation."""
    S, s, corr, d = np.array(S, float), np.array(s, float), np.array(corr, float), len(S)
    f = lambda S=S, s=s, corr=corr: value(S, q, s, corr, r, leg, **grid)
    e, mid = np.eye(d), f()
    up, dn = [f(S=S * (1 + h * e[i])) for i in range(d)], [f(S=S * (1 - h * e[i])) for i in range(d)]
    G, C = np.zeros((d, d)), np.zeros((d, d))
    for i in range(d):
        G[i, i] = (up[i] - 2 * mid + dn[i]) / (h * S[i]) ** 2
        for j in range(i):
            G[i, j] = G[j, i] = sum(a * b * f(S=S * (1 + h * (a * e[i] + b * e[j]))) for a in (1, -1) for b in (1, -1)) / (4 * h * h * S[i] * S[j])
            C[i, j] = C[j, i] = sum(a * f(corr=corr + a * h * (np.outer(e[i], e[j]) + np.outer(e[j], e[i]))) for a in (1, -1)) / (2 * h)
    return {"PV": mid, "Delta": (np.array(up) - dn) / (2 * h * S), "Vega": np.array([(f(s=s + 0.005 * e[i]) - f(s=s - 0.005 * e[i])) / 0.01 for i in range(d)]), "Gamma": G, "Corr": C}
