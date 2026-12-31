"""Independent analytical, binomial-tree, quadrature, fixed-income, and risk reference oracle.

Strict isolation invariant: ZERO imports of `ofinance`, `_stochastic_gen`, `live`, or any `.sel` artifact.
Used alongside QuantLib as the second independent oracle under Thoughtscape's Universal Dual-Oracle Standard.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize
from scipy.stats import norm


def bsm_analytical(S: float, K: float, T: float, r: float, q: float, sigma: float, phi: float = 1.0) -> dict[str, float]:
    """First-principles closed-form Black-Scholes-Merton price and 1st/2nd-order Greeks."""
    rt = math.sqrt(T)
    sv = sigma * rt
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sv
    d2 = d1 - sv
    eq = math.exp(-q * T)
    er = math.exp(-r * T)
    nd1 = float(norm.cdf(phi * d1))
    nd2 = float(norm.cdf(phi * d2))
    pdf1 = float(norm.pdf(d1))

    pv = phi * (S * eq * nd1 - K * er * nd2)
    delta = phi * eq * nd1
    gamma = eq * pdf1 / (S * sv)
    vega = S * eq * rt * pdf1
    theta = -(S * eq * pdf1 * sigma) / (2.0 * rt) + phi * (q * S * eq * nd1 - r * K * er * nd2)
    rho = phi * K * T * er * nd2
    rho_f = -phi * S * T * eq * nd1
    vanna = -eq * pdf1 * d2 / sigma
    volga = vega * d1 * d2 / sigma
    return {
        "PV": pv,
        "Delta": delta,
        "Gamma": gamma,
        "Vega": vega,
        "Theta": theta,
        "Rho": rho,
        "Rho_f": rho_f,
        "Vanna": vanna,
        "Volga": volga,
    }


def garman_kohlhagen_analytical(
    S: float, K: float, T: float, rd: float, rf: float, sigma: float, phi: float = 1.0
) -> dict[str, float]:
    """Garman-Kohlhagen (1983) FX option closed-form price and sensitivities."""
    return bsm_analytical(S, K, T, rd, rf, sigma, phi)


def fd_greeks_bsm(S: float, K: float, T: float, r: float, q: float, sigma: float, phi: float = 1.0) -> dict[str, float]:
    """Fourth-order central finite-difference Greek verifier from scalar BSM prices alone."""
    p = lambda s_, t_, r_, q_, sig_: bsm_analytical(s_, K, t_, r_, q_, sig_, phi)["PV"]
    d1_4 = lambda fn, x, h: (-fn(x + 2 * h) + 8 * fn(x + h) - 8 * fn(x - h) + fn(x - 2 * h)) / (12.0 * h)
    d2_4 = lambda fn, x, h: (-fn(x + 2 * h) + 16 * fn(x + h) - 30 * fn(x) + 16 * fn(x - h) - fn(x - 2 * h)) / (12.0 * h * h)
    hS, hs, hr, hT = 2e-3 * S, 4e-3 * sigma, 2e-4, 2e-4 * T
    return {
        "Delta": d1_4(lambda x: p(x, T, r, q, sigma), S, hS),
        "Gamma": d2_4(lambda x: p(x, T, r, q, sigma), S, hS),
        "Vega": d1_4(lambda x: p(S, T, r, q, x), sigma, hs),
        "Theta": -d1_4(lambda x: p(S, x, r, q, sigma), T, hT),
        "Rho": d1_4(lambda x: p(S, T, x, q, sigma), r, hr),
        "Rho_f": d1_4(lambda x: p(S, T, r, x, sigma), q, hr),
        "Vanna": d1_4(lambda sig_: d1_4(lambda s_: p(s_, T, r, q, sig_), S, hS), sigma, hs),
        "Volga": d2_4(lambda x: p(S, T, r, q, x), sigma, hs),
    }


def brent_implied_vol(price: float, S: float, K: float, T: float, r: float, q: float, phi: float = 1.0) -> float:
    """Independent Brent root-finder on OTM Black-Scholes price."""
    F = S * math.exp((r - q) * T)
    D = math.exp(-r * T)
    side = 1.0 if K >= F else -1.0
    target = price - D * phi * (F - K) if side != phi else price
    return float(
        brentq(
            lambda s: bsm_analytical(S, K, T, r, q, s, side)["PV"] - target,
            1e-8,
            20.0,
            xtol=1e-15,
            rtol=1e-15,
            maxiter=300,
        )
    )


def merton_jump_analytical(
    S: float, K: float, T: float, r: float, q: float, sigma: float, lam: float, mu_j: float, sigma_j: float, phi: float = 1.0
) -> float:
    """Merton (1976) exact Poisson-weighted Black-Scholes mixture."""
    k_bar = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    lam_p = lam * (1.0 + k_bar)
    total = 0.0
    weight = math.exp(-lam_p * T)
    for n in range(120):
        r_n = r - lam * k_bar + n * (mu_j + 0.5 * sigma_j * sigma_j) / T
        sig_n = math.sqrt(sigma * sigma + n * sigma_j * sigma_j / T)
        total += weight * bsm_analytical(S, K, T, r_n, q, sig_n, phi)["PV"]
        weight *= lam_p * T / (n + 1)
        if weight < 1e-17:
            break
    return total


def heston_gil_pelaez(
    S: float, K: float, T: float, r: float, q: float, v0: float, kappa: float, theta: float, xi: float, rho: float, phi: float = 1.0
) -> float:
    """Independent Albrecher et al. ('Little Heston Trap') characteristic-function Gil-Pelaez Fourier pricer."""
    x0 = math.log(S)

    def char_fn(u: complex) -> complex:
        iu = 1j * u
        d = np.sqrt((kappa - rho * xi * iu) ** 2 + xi * xi * (iu + u * u))
        g = (kappa - rho * xi * iu - d) / (kappa - rho * xi * iu + d)
        exp_dt = np.exp(-d * T)
        C = iu * (x0 + (r - q) * T) + (kappa * theta / (xi * xi)) * ((kappa - rho * xi * iu - d) * T - 2.0 * np.log((1.0 - g * exp_dt) / (1.0 - g)))
        D = ((kappa - rho * xi * iu - d) / (xi * xi)) * ((1.0 - exp_dt) / (1.0 - g * exp_dt))
        return np.exp(C + D * v0)

    lk = math.log(K)
    phi_m1 = char_fn(-1j)
    p1 = 0.5 + (1.0 / math.pi) * quad(lambda u: float(np.real(np.exp(-1j * u * lk) * char_fn(u - 1j) / (1j * u * phi_m1))), 1e-10, 250.0, epsabs=1e-12, epsrel=1e-12, limit=250)[0]
    p2 = 0.5 + (1.0 / math.pi) * quad(lambda u: float(np.real(np.exp(-1j * u * lk) * char_fn(u) / (1j * u))), 1e-10, 250.0, epsabs=1e-12, epsrel=1e-12, limit=250)[0]
    call = S * math.exp(-q * T) * p1 - K * math.exp(-r * T) * p2
    return call if phi > 0 else call - (S * math.exp(-q * T) - K * math.exp(-r * T))


def _bbs_crr_tree(S: float, K: float, T: float, r: float, q: float, sigma: float, phi: float, N: int) -> float:
    """Broadie-Detemple Binomial Black-Scholes Cox-Ross-Rubinstein tree (smooth O(1/N) convergence)."""
    dt = T / N
    rt = math.sqrt(dt)
    u = math.exp(sigma * rt)
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)
    q_prob = 1.0 - p
    j = np.arange(N, dtype=float)
    st = S * (u ** (2.0 * j - (N - 1)))
    # Exact analytical Black-Scholes continuation on the penultimate slice t = T - dt removes strike sawtooth noise
    d1 = (np.log(st / K) + (r - q + 0.5 * sigma * sigma) * dt) / (sigma * rt)
    d2 = d1 - sigma * rt
    bs_cont = phi * (st * math.exp(-q * dt) * norm.cdf(phi * d1) - K * disc * norm.cdf(phi * d2))
    v = np.maximum(bs_cont, np.maximum(phi * (st - K), 0.0))
    for _ in range(N - 2, -1, -1):
        st = st[:-1] * u
        cont = disc * (p * v[1:] + q_prob * v[:-1])
        v = np.maximum(cont, phi * (st - K))
    return float(v[0])


def crr_american_richardson(
    S: float, K: float, T: float, r: float, q: float, sigma: float, phi: float = -1.0, steps: int = 800
) -> float:
    """Broadie-Detemple BBSR Richardson-extrapolated Cox-Ross-Rubinstein binomial tree (2 * V_{2N} - V_N)."""
    v1 = _bbs_crr_tree(S, K, T, r, q, sigma, phi, steps)
    v2 = _bbs_crr_tree(S, K, T, r, q, sigma, phi, 2 * steps)
    return 2.0 * v2 - v1


def geometric_asian_analytical(
    S: float, K: float, T: float, r: float, q: float, sigma: float, phi: float = 1.0, obs: int = 12
) -> float:
    """Exact discrete equally-spaced geometric average price Asian option."""
    m = float(obs)
    sig_g = sigma * math.sqrt((m + 1.0) * (2.0 * m + 1.0) / (6.0 * m * m))
    b_g = 0.5 * (r - q - 0.5 * sigma * sigma) * (m + 1.0) / m + 0.5 * sig_g * sig_g
    return bsm_analytical(S, K, T, r, r - b_g, sig_g, phi)["PV"]


def bootstrap_loglinear_reference(instruments: list[dict], discount_fn=None):
    """Independent brentq log-linear discount bootstrapper returning callable df(T)."""
    quotes = sorted(instruments, key=lambda item: float(item["T"]))
    ts = [0.0]
    ldfs = [0.0]

    def eval_df(t_val: float, t_new: float | None = None, ldf_new: float | None = None) -> float:
        t_arr = ts if t_new is None else [*ts, t_new]
        l_arr = ldfs if ldf_new is None else [*ldfs, ldf_new]
        if t_val <= 0.0:
            return 1.0
        if t_val <= t_arr[-1]:
            return float(np.exp(np.interp(t_val, t_arr, l_arr)))
        slope = (l_arr[-1] - l_arr[-2]) / (t_arr[-1] - t_arr[-2])
        return math.exp(l_arr[-1] + slope * (t_val - t_arr[-1]))

    for q in quotes:
        kind = q["kind"].lower()
        T = float(q["T"])
        rate = float(q["rate"])
        if kind == "zero":
            ldf = -rate * T
        elif kind == "deposit":
            ldf = -math.log(1.0 + rate * T)
        else:
            freq = int(q.get("freq", 2))
            n_pay = max(1, int(round(T * freq)))
            pay = np.linspace(T / n_pay, T, n_pay)
            dts = np.diff(np.r_[0.0, pay])
            if discount_fn is None:
                ldf = float(
                    brentq(
                        lambda x: sum(rate * float(dt) * eval_df(float(tj), T, x) for tj, dt in zip(pay, dts)) + math.exp(x) - 1.0,
                        -5.0,
                        1.0,
                        xtol=1e-15,
                    )
                )
            else:
                pv_fix = sum(rate * float(dt) * discount_fn(float(tj)) for tj, dt in zip(pay, dts))
                starts = np.r_[0.0, pay[:-1]]
                ldf = float(
                    brentq(
                        lambda x: sum((eval_df(float(a), T, x) / eval_df(float(b), T, x) - 1.0) * discount_fn(float(b)) for a, b in zip(starts, pay)) - pv_fix,
                        -5.0,
                        1.0,
                        xtol=1e-15,
                    )
                )
        ts.append(T)
        ldfs.append(ldf)
    return lambda t_query: eval_df(float(t_query))


def nss_yield_reference(T: float, b0: float, b1: float, b2: float, b3: float, tau1: float, tau2: float) -> tuple[float, float, float]:
    """Independent Nelson-Siegel-Svensson (zero_yield, instant_forward, discount_factor) at maturity T."""
    if T <= 1e-12:
        y = b0 + b1
        return y, y, 1.0
    x1, x2 = T / tau1, T / tau2
    e1, e2 = math.exp(-x1), math.exp(-x2)
    l1 = (1.0 - e1) / x1
    l2 = l1 - e1
    l3 = (1.0 - e2) / x2 - e2
    y = b0 + b1 * l1 + b2 * l2 + b3 * l3
    fwd = b0 + b1 * e1 + b2 * x1 * e1 + b3 * x2 * e2
    return y, fwd, math.exp(-y * T)


def bond_metrics_reference(coupon_rate: float, T: float, y_or_df_fn, freq: int = 2, face: float = 100.0) -> dict[str, float]:
    """Independent fixed-rate bond pricing, YTM, Macaulay/Modified duration, DV01, and Convexity."""
    n_pay = max(1, int(round(T * freq)))
    times = np.linspace(T / n_pay, T, n_pay)
    cfs = np.full(n_pay, face * coupon_rate / freq)
    cfs[-1] += face
    if callable(y_or_df_fn):
        price = float(np.sum([c * y_or_df_fn(float(ti)) for c, ti in zip(cfs, times)]))
    else:
        price = float(np.sum(cfs * np.exp(-float(y_or_df_fn) * times)))
    y_cont = float(brentq(lambda y: float(np.sum(cfs * np.exp(-y * times))) - price, -0.5, 2.0, xtol=1e-15))
    y_per = freq * (math.exp(y_cont / freq) - 1.0)
    disc_cf = cfs * np.exp(-y_cont * times)
    mac = float(np.sum(times * disc_cf)) / price
    mod_per = mac / (1.0 + y_per / freq)
    conv_cont = float(np.sum(times * times * disc_cf)) / price
    conv_per = float(np.sum(times * (times + 1.0 / freq) * disc_cf)) / (price * (1.0 + y_per / freq) ** 2)
    dv01 = mac * price * 1e-4
    return {
        "price": price,
        "ytm_continuous": y_cont,
        "ytm_periodic": y_per,
        "macaulay_duration": mac,
        "modified_duration": mod_per,
        "convexity": conv_per,
        "convexity_continuous": conv_cont,
        "dv01": dv01,
    }


def parametric_cvar_reference(mu: float, sigma: float, alpha: float = 0.99, horizon: float = 1.0, wealth: float = 1.0) -> dict[str, float]:
    z = float(norm.ppf(alpha))
    var_a = wealth * (-mu * horizon + sigma * math.sqrt(horizon) * z)
    cvar_a = wealth * (-mu * horizon + sigma * math.sqrt(horizon) * float(norm.pdf(z)) / (1.0 - alpha))
    return {"VaR": var_a, "CVaR": cvar_a}


def historical_cvar_reference(returns, alpha: float = 0.99, wealth: float = 1.0) -> dict[str, float]:
    losses = np.sort(-wealth * np.asarray(returns, dtype=float).ravel())
    n = len(losses)
    k = max(0, int(math.ceil(alpha * n)) - 1)
    var_a = float(losses[k])
    cvar_a = (float(np.sum(losses[k + 1:])) / n + ((k + 1) / n - alpha) * var_a) / (1.0 - alpha)
    return {"VaR": var_a, "CVaR": cvar_a}


def kelly_unconstrained_reference(mu, cov, r: float = 0.0, fraction: float = 1.0) -> dict[str, object]:
    mu_v = np.asarray(mu, dtype=float)
    C = np.asarray(cov, dtype=float)
    excess = mu_v - r
    w = fraction * np.linalg.solve(C, excess)
    ret = float(r + w @ excess)
    var = float(w @ C @ w)
    return {"weights": w, "expected_return": ret, "volatility": math.sqrt(var), "log_growth_rate": float(r + w @ excess - 0.5 * var)}


def mv_unconstrained_tangency_reference(mu, cov, r: float = 0.0) -> np.ndarray:
    mu_v = np.asarray(mu, dtype=float)
    C = np.asarray(cov, dtype=float)
    raw = np.linalg.solve(C, mu_v - r)
    return raw / float(np.sum(raw))
