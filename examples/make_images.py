"""Draws the picture of every example, and the page's social preview, from what the reference engine computes.

    pip install matplotlib                          # needed here only, never by the engines
    python examples/make_images.py                  # all of them
    python examples/make_images.py heston condor    # some; "social" is viewer/social-preview.png
"""
from __future__ import annotations

import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import ofinance as f    # noqa: E402

FILES = ROOT / "examples" / "files"
INK, MID, DIM, GRID, BACK = "#ffffff", "#a6a6ad", "#66666d", "#232326", "#0a0a0a"
plt.rcParams.update({
    "font.family": "DejaVu Sans Mono", "font.size": 13, "text.color": "#e5e5e5", "axes.labelcolor": "#c4c4ca", "axes.titlecolor": INK,
    "axes.titlesize": 14, "axes.titlelocation": "left", "axes.titlepad": 10, "axes.edgecolor": "#3a3a3f", "axes.linewidth": 1, "axes.grid": True,
    "axes.axisbelow": True, "axes.facecolor": BACK, "figure.facecolor": BACK, "savefig.facecolor": BACK, "grid.color": GRID, "grid.linewidth": 1,
    "xtick.color": MID, "ytick.color": MID, "xtick.labelsize": 12, "ytick.labelsize": 12, "lines.linewidth": 2.4, "lines.solid_capstyle": "round",
    "legend.frameon": False, "legend.fontsize": 12, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160})


def figure(rows: int = 1, cols: int = 1, **ratios):
    return plt.subplots(rows, cols, figsize=(8, 4.5), layout="constrained", gridspec_kw=ratios or None)


def legs_of(deck: dict) -> dict:
    return {g["name"]: g for g in deck["legs"]}


def european(kind: str, K: float, T: float, name: str = "A") -> dict:
    return {"name": name, "kind": kind, "K": float(K), "T": T, "ex": "european", "qty": 1.0}


def value(m: dict, leg: dict, S: float) -> float:
    at = {**m, "S0": float(S)}
    return (f.closed(at, leg) or f.pde1d(at, leg, 600, 200))["PV"]


def paths(deck: dict, count: int, steps: int):
    m, T, dr = deck["model"], max(g["T"] for g in deck["legs"]), f.Draws(count, deck["mc"]["seed"])
    t = np.linspace(0, T, steps + 1)
    return t, f.simulate(m, t, dr)["S"]


def cloud(ax, t, S, lo: float, hi: float, lines: int = 40, rows: int = 220) -> None:
    """How many paths pass each level at each date, brighter for more, with a few of them drawn."""
    fine = np.linspace(t[0], t[-1], 480)
    at = [np.array([np.interp(x, t, S[:, p]) for x in fine]) for p in range(lines)]
    share = np.array([np.histogram(s, bins=rows, range=(lo, hi))[0] / S.shape[1] for s in S[1:]]).T
    ax.imshow(np.sqrt(share), extent=(t[1] / 2, t[-1], lo, hi), origin="lower", aspect="auto", cmap="gray", vmin=0, vmax=np.sqrt(np.percentile(share[:, len(t) // 4:], 99.5)) * 1.5,
              interpolation="bilinear")
    for line in at:
        ax.plot(fine, line, color=INK, lw=0.7, alpha=0.4)
    ax.set(xlim=(0, t[-1]), ylim=(lo, hi))


def american_put(deck):
    m, g = deck["model"], legs_of(deck)
    S = np.linspace(60, 140, 81)
    V = {n: np.array([value(m, leg, s) for s in S]) for n, leg in g.items()}
    fig, (a, b) = figure(2, 1, height_ratios=(3, 2))
    a.plot(S, V["AMER"], color=INK, label="American")
    a.plot(S, V["EURO"], color=MID, ls=(0, (4, 2)), label="European")
    a.plot(S, np.maximum(100 - S, 0), color=DIM, lw=1.6, ls=":", label="exercise now")
    a.set(title="The right to exercise a put early", ylabel="value ($)", xlim=(60, 140), ylim=(0, 42))
    a.tick_params(labelbottom=False)
    a.legend()
    b.fill_between(S, V["AMER"] - V["EURO"], color="#3b3b40")
    b.plot(S, V["AMER"] - V["EURO"], color=INK, label="American")
    b.plot(S, V["BERM"] - V["EURO"], color=MID, ls=(0, (4, 2)), label="quarterly dates")
    b.set(xlabel="spot S ($)", ylabel="premium ($)", xlim=(60, 140), ylim=(0, None))
    b.legend(title="worth over the European")
    return fig


def basket(deck):
    A, c, r, g = deck["assets"], deck["corr"], deck["model"]["r"], legs_of(deck)
    T, z = 1.0, np.array([f.Draws(4096, 1).normal(i) for i in range(2)])
    def ends(rho):
        w = [z[0], rho * z[0] + math.sqrt(1 - rho * rho) * z[1]]
        return [a["S0"] * np.exp((r - a["q"] - a["sigma"] ** 2 / 2) * T + a["sigma"] * math.sqrt(T) * x) for a, x in zip(A, w)]
    fig, (a, b) = figure(1, 2, width_ratios=(1, 1))
    X, Y = ends(c[0, 1])
    a.scatter(X, Y, s=3, color=INK, alpha=0.35, lw=0)
    a.plot([0, 200], [0, 200], color=MID, lw=1.6, ls=(0, (4, 2)))
    a.text(12, 184, "dashed: OIL = GAS", fontsize=12, bbox={"facecolor": BACK, "edgecolor": "none", "pad": 3})
    a.set(title="Prices after a year", xlabel="OIL ($)", ylabel="GAS ($)", xlim=(0, 200), ylim=(0, 200))
    rho = np.linspace(-0.95, 0.95, 20)
    V = {n: [] for n in g}
    for x in rho:
        d = {**deck, "corr": np.array([[1, x], [x, 1]]), "mc": {**deck["mc"], "paths": 16384}}
        for n, leg in f.monte_carlo(d)["legs"].items():
            V[n].append(leg["PV"])
    for n, style, label, x, y in (("BSKT", "-", "basket call", -0.55, 11.8), ("SPREAD", (0, (5, 2)), "exchange", -0.6, 27.6), ("WORST", ":", "worst-of call", -0.35, 2.2)):
        b.plot(rho, V[n], color=INK, ls=style)
        b.text(x, y, label, fontsize=12)
    b.axvline(c[0, 1], color=DIM, lw=1.2)
    b.text(c[0, 1] - 0.04, 32.8, "this deck", ha="right", color=MID, fontsize=11)
    b.set(title="Value by correlation", xlabel="correlation of OIL and GAS", ylabel="value ($)", xlim=(-1, 1), ylim=(0, 36))
    return fig


def bonds(deck):
    m = deck["model"]
    T = 5.0
    t = np.linspace(0, T, 101)
    z = f.brownian(f.Draws(16384, 1), t, 1)[0]
    x = np.empty((101, 16384))
    x[0] = m["r0"]
    for i in range(100):
        mean, sd = f.k.ou_step(x[i], m["kappa"], m["theta"], m["sigma"], t[i + 1] - t[i])[:2]
        x[i + 1] = mean + sd * z[i]
    fig, (a, b) = figure(1, 2)
    for lo, hi, shade in ((5, 95, "#2a2a2e"), (25, 75, "#46464c")):
        a.fill_between(t, *(100 * np.percentile(x, (lo, hi), axis=1)), color=shade, lw=0)
    a.plot(t, 100 * x[:, :5], color=INK, lw=0.9, alpha=0.75)
    a.axhline(100 * m["theta"], color=INK, lw=1.6, ls=(0, (4, 2)))
    a.text(4.95, 7.55, "bands: 50% and 90% of paths", ha="right", fontsize=10.5, color=MID)
    a.set(title="A rate pulled to 4.5%", xlabel="years", ylabel="short rate (%)", xlim=(0, T), ylim=(0, 8))
    tau = np.linspace(0.05, 15, 80)
    for r0, style in ((0.07, ":"), (m["r0"], "-"), (0.01, (0, (5, 2)))):
        y = [-100 * math.log(f.closed({**m, "r0": r0}, {"name": "Z", "kind": "zcb", "T": float(s), "ex": "european"})["PV"]) / s for s in tau]
        b.plot(tau, y, color=INK, ls=style, label=f"rate now {100 * r0:.0f}%")
    b.legend(loc="upper right")
    b.set(title="Its yield curves", xlabel="maturity (years)", ylabel="zero-coupon yield (%)", xlim=(0, 15), ylim=(0, 8))
    return fig


def calibrate_heston(deck):
    fit, m = f.calibrate(deck), deck["model"]
    fig, a = figure()
    for (T, (kk, w, _)), shade in zip(fit["slices"].items(), (INK, "#c8c8ce", "#96969d", "#6c6c74")):
        F = m["S0"] * math.exp((m["r"] - m["q"]) * T)
        K = F * np.exp(kk)
        keep = (K > 77) & (K < 123)
        a.plot(K[keep], 100 * np.sqrt(np.maximum(w, 0) / T)[keep], color=shade, label=f"{T:g} y")
        q = [(x[1], 100 * x[2]) for x in fit["rows"] if x[0] == T]
        a.plot(*zip(*q), "o", ms=8, mfc=BACK, mec=shade, mew=2)
    a.legend(title="line: fit · ring: quote", loc="upper right")
    a.set(title=f"One Heston model through 20 quotes, {fit['rms_bps']:.2f} bp rms", xlabel="strike K ($)", ylabel="implied volatility (%)", xlim=(76, 124), ylim=(17, 30))
    return fig


def calibrate_svi(deck):
    fit = f.calibrate(deck)
    (ka, wa, _), (kb, wb, _) = fit["slices"][0.5], fit["slices"][1.0]
    k = np.linspace(max(ka[0], kb[0]), min(ka[-1], kb[-1]), 400)
    a6, a12 = np.interp(k, ka, wa), np.interp(k, kb, wb)
    fig, a = figure()
    a.fill_between(k, a6, a12, where=a12 < a6, color="#5a5a62", hatch="//", edgecolor="#8a8a92", lw=0)
    a.plot(k, a6, color=INK, ls=(0, (5, 2)), label="6 months")
    a.plot(k, a12, color=INK, label="1 year")
    for T, (x, F) in {0.5: ("o", 100), 1.0: ("s", 100)}.items():
        a.plot(*zip(*((math.log(q[1] / F), q[2] ** 2 * T) for q in fit["rows"] if q[0] == T)), x, ms=7, mfc=BACK, mec=INK, mew=1.8)
    i = int(np.argmin(a12 - a6))
    a.annotate("arbitrage: the later expiry\nholds less total variance", (k[i], (a6[i] + a12[i]) / 2), (k[i] - 0.02, 0.0475), ha="center", fontsize=13, color=INK, arrowprops={"arrowstyle": "-", "color": INK})
    a.legend(loc="upper right")
    a.set(title="A calendar arbitrage in fitted SVI smiles", xlabel="log-moneyness ln(K / F)", ylabel="total variance σ²T", xlim=(k[0], k[-1]), ylim=(0.018, 0.066))
    return fig


def calibrate_localvol(deck):
    fit, m = f.calibrate(deck), deck["model"]
    known = lambda t, S: 0.17 + 0.05 * t / (0.5 + t) - 0.07 * np.exp(-0.6 * t) * np.tanh(4 * np.log(S / 100))    # what the quotes were made from
    fig, (a, b) = figure(1, 2)
    for (T, (kk, w, _)), shade in zip(fit["slices"].items(), (INK, "#c8c8ce", "#96969d", "#6c6c74")):
        F = m["S0"] * math.exp((m["r"] - m["q"]) * T)
        a.plot(F * np.exp(kk), 100 * np.sqrt(np.maximum(w, 0) / T), color=shade, label=f"{T:g} y")
        a.plot(*zip(*((x[1], 100 * x[2]) for x in fit["rows"] if x[0] == T)), "o", ms=6, mfc=BACK, mec=shade, mew=1.6)
    a.legend(title="line: fit · ring: quote", loc="upper right", fontsize=10, title_fontsize=10)
    a.set(title=f"28 quotes, {fit['rms_bps']:.2f} bp rms", xlabel="strike K ($)", ylabel="implied volatility (%)", xlim=(55, 155), ylim=(14, 26))
    mesh = fit["mesh"]
    for t, shade in ((0.4, INK), (1.0, "#b4b4bb"), (2.0, "#7a7a82")):
        S = np.linspace(55, 170, 200)
        b.plot(S, 100 * known(t, S), color=shade, label=f"t = {t:g} y")
        i = int(np.argmin(np.abs(np.array(mesh["t"]) - t)))
        inside = [x[1] for x in fit["rows"] if x[0] == t]
        for s, v in zip(mesh["S"], mesh["vol"][i]):
            b.plot(s, 100 * v, "o", ms=5.5, mfc=shade if min(inside) <= s <= max(inside) else BACK, mec=shade, mew=1.4)
    b.legend(title="line: truth · dot: fit\nring: past the quotes", loc="upper right", fontsize=10, title_fontsize=10)
    b.set(title="The local volatility", xlabel="spot S ($)", ylabel="local volatility (%)", xlim=(55, 170), ylim=(12, 29))
    return fig


def calibrate_slv(deck):
    fit, m = f.calibrate(deck), deck["model"]
    fig, (a, b) = figure(1, 2)
    for T, shade in ((0.25, INK), (2.0, "#96969d")):
        (kk, w, _), F = fit["slices"][T], m["S0"] * math.exp((m["r"] - m["q"]) * T)
        K = F * np.exp(kk)
        keep = (K > 77) & (K < 123)
        a.plot(K[keep], 100 * np.sqrt(w / T)[keep], color=shade, label=f"{T:g} y, with leverage")
        a.plot(K[keep], [100 * f.heston_iv([m[n] for n in ("v0", "kappa", "theta", "xi", "rho")], m["S0"], x, T, m["r"], m["q"])[0] for x in K[keep]], color=shade, ls=(0, (4, 2)), lw=1.8, label=f"{T:g} y, Heston alone")
        a.plot(*zip(*((x[1], 100 * x[2]) for x in fit["rows"] if x[0] == T)), "o", ms=7, mfc=BACK, mec=shade, mew=1.8)
    a.legend(title="ring: quote", loc="upper right", fontsize=10, title_fontsize=10)
    a.set(title=f"20 quotes, {fit['rms_bps']:.3f} bp rms", xlabel="strike K ($)", ylabel="implied volatility (%)", xlim=(76, 124), ylim=(16, 34))
    mesh = fit["mesh"]
    b.axhline(1, color=DIM, lw=1.4, ls=(0, (2, 2)))
    for t, shade in ((0.25, INK), (1.0, "#b4b4bb"), (2.0, "#7a7a82")):
        i = int(np.argmin(np.abs(np.array(mesh["t"]) - t)))
        b.plot(mesh["S"], mesh["leverage"][i], "o-", ms=5, color=shade, label=f"t = {t:g} y")
    b.legend(loc="upper right", fontsize=10)
    b.set(title="The leverage that does it", xlabel="spot S ($)", ylabel="leverage L(t, S)", xlim=(76, 124), ylim=(0.7, 1.6))
    return fig


def cev(deck):
    m, T = deck["model"], 1.0
    K = np.linspace(60, 150, 46)
    iv = [100 * f.implied_vol(f.pde1d(m, european("put" if x < 100 else "call", x, T), 800, 300)["PV"], m["S0"], x, T, m["r"], m["q"], -1.0 if x < 100 else 1.0) for x in K]
    fig, a = figure()
    a.plot(K, 100 * m["sigma"] * (K / m["S0"]) ** (m["beta"] - 1), color=MID, ls=(0, (5, 2)), label="volatility while S is there")
    a.plot(K, iv, color=INK, label="implied volatility at strike K")
    a.axhline(100 * m["sigma"], color=DIM, lw=1.6, ls=":", label="β = 1: no skew")
    a.legend(loc="upper right")
    a.set(title="CEV, β = 0.3: volatility rises as the price falls", xlabel="price S, or strike K ($)", ylabel="volatility (%)", xlim=(60, 150), ylim=(16, 38))
    return fig


def condor(deck):
    m, S = deck["model"], np.linspace(65, 135, 141)
    pay = sum(g["qty"] * np.maximum(f.phi_of(g) * (S - g["K"]), 0) for g in deck["legs"])
    now = np.array([sum(g["qty"] * value(m, g, s) for g in deck["legs"]) for s in S])
    got = -sum(g["qty"] * value(m, g, m["S0"]) for g in deck["legs"]) * math.exp(m["r"] * 0.5)
    fig, (a, b) = figure(1, 2, width_ratios=(1.25, 1))
    a.axhline(0, color=DIM, lw=1.2)
    a.fill_between(S, pay + got, 0, where=pay + got > 0, color="#3b3b40", lw=0)
    a.plot(S, pay + got, color=INK, label="at expiry")
    a.plot(S, now + got, color=MID, ls=(0, (4, 2)), label="now")
    a.legend(loc="upper right")
    a.set(title="Iron condor: profit", xlabel="spot S ($)", ylabel="premium kept + value ($)", xlim=(65, 135), ylim=(-8, 6.5))
    for run, shade, style in zip(f.hedge(deck)["runs"], (DIM, MID, INK), (":", (0, (4, 2)), "-")):
        h, e = np.histogram(run["pnl"], bins=40, range=(-2.5, 2.5), density=True)
        b.plot((e[1:] + e[:-1]) / 2, h, color=shade if style != ":" else MID, ls=style, lw=2, label=f"{run['n']} times")
    b.legend(title="rebalanced", loc="upper right")
    b.set(title="Error left by hedging", xlabel="hedging P&L ($)", ylabel="density (per $)", xlim=(-2.5, 2.5), ylim=(0, 1.95))
    return fig


def exotics(deck):
    m, g = deck["model"], legs_of(deck)["KNOCK"]
    t, S = paths(deck, 1024, 250)
    fig, (a, b) = figure(1, 2, width_ratios=(1.25, 1))
    show = np.flatnonzero(S.max(axis=0) > g["B"])[:7].tolist() + np.flatnonzero(S.max(axis=0) < g["B"])[:14].tolist()
    for p in show:
        hit = np.flatnonzero(S[:, p] >= g["B"])
        if len(hit):
            i = hit[0]
            a.plot(np.r_[t[:i], t[i]], np.r_[S[:i, p], g["B"]], color=INK, lw=1.1)
            a.plot(t[i], g["B"], "x", color=INK, ms=10, mew=2.4, zorder=5)
        else:
            a.plot(t, S[:, p], color=DIM, lw=0.9)
    a.axhline(g["B"], color=INK, lw=1.8)
    a.text(0.02, g["B"] + 4.5, f"barrier ${g['B']:.0f}: one touch ends it", fontsize=11)
    a.set(title="An up-and-out call", xlabel="years", ylabel="spot S ($)", xlim=(0, 1), ylim=(60, 146))
    x = np.linspace(65, 150, 171)
    plain = {k: v for k, v in g.items() if k not in ("B", "barrier")}
    b.plot(x, [value(m, plain, s) for s in x], color=MID, ls=(0, (4, 2)), label="plain call")
    b.plot(x, [value(m, g, s) if s < g["B"] else 0 for s in x], color=INK, label="knock-out")
    b.axvline(g["B"], color=DIM, lw=1.2)
    b.legend(loc="upper left")
    b.set(title="Its value today", xlabel="spot S ($)", ylabel="value ($)", xlim=(65, 150), ylim=(0, 30))
    return fig


def lognormal(S, m, T, vol):
    return np.exp(-(np.log(S / m["S0"]) - (m["r"] - m["q"] - vol * vol / 2) * T) ** 2 / (2 * vol * vol * T)) / (S * vol * math.sqrt(2 * math.pi * T))


def heston(deck):
    m, T = deck["model"], 1.0
    t, S = paths(deck, 65536, 96)
    lo, hi = 35, 160
    fig, (a, b) = figure(1, 2, width_ratios=(2.3, 1))
    cloud(a, t, S, lo, hi)
    a.set(title="65,536 Heston paths", xlabel="years", ylabel="spot S ($)")
    h, e = np.histogram(S[-1], bins=80, range=(lo, hi), density=True)
    b.fill_betweenx((e[1:] + e[:-1]) / 2, h, color="#46464c", lw=0, step="mid")
    fp, x = f.fokker_planck(m, T), np.linspace(lo, hi, 400)
    b.plot(np.interp(np.log(x), fp["x"], fp["p"]) / x, x, color=INK, label="Fokker–Planck")
    b.plot(lognormal(x, m, T, float(np.log(S[-1]).std())), x, color=MID, lw=1.8, ls=(0, (4, 2)), label="lognormal")
    b.legend(loc="upper center", bbox_to_anchor=(0.56, 1.02), fontsize=11, handlelength=1.6)
    b.set(title="Density at 1 year", xlabel="per $", ylim=(lo, hi), xlim=(0, None))
    b.set_xticks([0.01, 0.02])
    b.tick_params(labelleft=False)
    return fig


def kou(deck):
    m, T = deck["model"], 0.5
    y = np.linspace(-0.75, 0.6, 271)
    below = np.array([f.closed(m, european("digital-put", m["S0"] * math.exp(v), T))["PV"] for v in np.r_[y - 1e-3, y + 1e-3]]) * math.exp(m["r"] * T)
    p = (below[271:] - below[:271]) / 2e-3
    mean = float((p * y).sum() / p.sum())
    sd = math.sqrt(float((p * (y - mean) ** 2).sum() / p.sum()))
    fig, a = figure()
    _, S = paths(deck, 262144, 1)
    h, e = np.histogram(np.log(S[-1] / m["S0"]), bins=68, range=(-0.75, 0.6), density=True)
    c = (e[1:] + e[:-1]) / 2
    a.plot(c[h > 5e-4], h[h > 5e-4], "o", ms=5, mfc=BACK, mec=MID, mew=1.4, label="simulated")
    a.plot(y, p, color=INK, label="Kou, by Fourier")
    a.plot(y, np.exp(-((y - mean) / sd) ** 2 / 2) / (sd * math.sqrt(2 * math.pi)), color=MID, ls=(0, (5, 2)), label="normal, same variance")
    a.legend(loc="upper right")
    a.set(yscale="log", title="Exponential jumps make straight, heavy tails", xlabel="log return over six months", ylabel="density (log scale)", xlim=(-0.75, 0.6), ylim=(3e-4, 200))
    return fig


def merton(deck):
    m, g = deck["model"], deck["legs"][0]
    _, S = paths(deck, 262144, 1)
    D = math.exp(-m["r"] * g["T"])
    pnl = -D * np.maximum(g["K"] - S[-1], 0) + f.closed(m, g)["PV"]
    risk = f.tail(pnl - pnl.mean())
    fig, a = figure()
    n, e = np.histogram(pnl, bins=54, range=(-52, 2))
    a.bar(e[:-1], 100 * n / len(pnl), width=np.diff(e), align="edge", color=["#5c5c64" if x > -risk["VaR99"] else "#c8c8ce" for x in e[1:]], edgecolor=BACK, lw=0.6)
    for v, name, high in ((-risk["CVaR99"], "average of the worst 1%", 6), (-risk["VaR99"], "worst 1% begins", 50)):
        a.axvline(v, color=INK, lw=1.8, ls=(0, (4, 2)), ymax=0.95 if high > 10 else 0.78)
        a.text(v - 0.8, high, f"{name}\n−${-v:.1f}", ha="right", va="center", fontsize=12)
    a.annotate(f"no loss: keep\nthe ${pnl.max():.2f} premium", (0.9, 60), (-3.2, 40), ha="right", va="center", fontsize=12, arrowprops={"arrowstyle": "-", "color": INK})
    a.set(yscale="log", title="Short put under rare crashes: small gains, large losses", xlabel="profit at expiry, in today's money ($)", ylabel="share of paths (%)", xlim=(-52, 3), ylim=(1e-3, 200))
    return fig


def sabr(deck):
    m, T = deck["model"], 1.0
    K = np.arange(60, 151, 6.0)
    legs = [european("put" if x < 100 else "call", x, T, f"L{i}") for i, x in enumerate(K)]
    mc = f.monte_carlo({**deck, "legs": legs, "mc": {**deck["mc"], "paths": 262144, "steps": 64}})["legs"]
    F = m["S0"] * math.exp((m["r"] - m["q"]) * T)
    hagan = lambda x: 1e2 * float(f.k.hagan(x, F, T, m["alpha"], m["beta"], m["rho"], m["nu"])[0])
    got, bar = [], []
    for g in legs:
        phi, r = f.phi_of(g), mc[g["name"]]
        iv = f.implied_vol(r["PV"], m["S0"], g["K"], T, m["r"], m["q"], phi)
        got.append(100 * iv)
        bar.append(196 * r["se"] / float(f.k.bs(m["S0"], g["K"], T, m["r"], m["q"], iv, phi)[3]))
    got, bar, x = np.array(got), np.array(bar), np.linspace(58, 152, 200)
    fig, (a, b) = figure(2, 1, height_ratios=(3, 2))
    a.plot(x, [hagan(s) for s in x], color=INK, label="Hagan's expansion")
    a.plot(K, got, "o", ms=7, mfc=BACK, mec=MID, mew=2, label="Monte Carlo")
    a.legend()
    a.set(title="How far off is Hagan's SABR formula?", ylabel="implied vol. (%)", xlim=(58, 152))
    a.tick_params(labelbottom=False)
    b.axhline(0, color=DIM, lw=1.4)
    b.errorbar(K, 100 * (np.array([hagan(s) for s in K]) - got), yerr=100 * bar, fmt="o", ms=6, color=INK, ecolor=MID, elinewidth=1.6, capsize=3)
    b.set(xlabel="strike K ($)", ylabel="gap (bp)", xlim=(58, 152))
    return fig


def social():
    """1280 x 640, for links to the page. The words stay clear of the edges, which some sites crop."""
    deck = f.parse((FILES / "heston" / "heston.deck").read_text())
    t, S = paths(deck, 65536, 96)
    fig = plt.figure(figsize=(8, 4))
    a, b = fig.add_axes((0, 0, 0.8, 1)), fig.add_axes((0.8, 0, 0.2, 1))
    lo, hi = 30, 185
    cloud(a, t, S, lo, hi, lines=60)
    a.set_xlim(t[1], t[-1])
    h, e = np.histogram(S[-1], bins=90, range=(lo, hi), density=True)
    b.fill_betweenx((e[1:] + e[:-1]) / 2, h, color="#46464c", lw=0, step="mid")
    fp, x = f.fokker_planck(deck["model"], 1.0), np.linspace(lo, hi, 400)
    b.plot(np.interp(np.log(x), fp["x"], fp["p"]) / x, x, color=INK)
    b.set(xlim=(0, 0.034), ylim=(lo, hi))
    for ax in (a, b):
        ax.axis("off")
    fig.text(0.06, 0.83, "ofinance", fontsize=40, weight="bold", color=INK)
    fig.text(0.06, 0.755, "derivatives pricing in your browser", fontsize=14.5, color="#d4d4d8")
    fig.text(0.06, 0.08, "tjamescouch.github.io/ofinance", fontsize=12, color="#c4c4ca")
    return fig


def main(names: list[str]) -> None:
    every = sorted(p.name for p in FILES.iterdir() if p.is_dir())
    for name in names or [*every, "social"]:
        fig = social() if name == "social" else globals()[name](f.parse((FILES / name / f"{name}.deck").read_text()))
        out = ROOT / "viewer" / "social-preview.png" if name == "social" else FILES / name / f"{name}.png"
        fig.savefig(out, metadata={"Software": None})
        plt.close(fig)
        print(out.relative_to(ROOT))


if __name__ == "__main__":
    main(sys.argv[1:])
