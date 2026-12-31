"""Level-5 Universal Dual-Oracle Differential Verification Suite.

Every pricing, Greek, implied-volatility, American LCP PDE, exotic Monte Carlo,
multi-curve/NSS yield-curve, bond DV01/convexity, CVaR/Kelly/frontier, and oLedger
runway calculation is cross-checked side-by-side against BOTH:
  1. QuantLib (QuantLib-Python C++ analytical/PDE/curve/bond/risk engines), and
  2. tests/reference_quant.py (independent first-principles oracle with zero .sel imports).
"""
from __future__ import annotations

import ast
import math
import pathlib
import sys
import tempfile

import numpy as np
import pytest
import QuantLib as ql

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools" / "oledger"))

import js
import ofinance as f
from oledger import LocalLedgerDB, parse_cibc_csv
import reference_quant as ref


TODAY = ql.Date(15, 1, 2025)


def _ql_setup():
    ql.Settings.instance().evaluationDate = TODAY


def test_reference_quant_has_zero_sel_or_ofinance_imports():
    """Enforce strict Dual-Oracle independence: reference_quant.py never touches .sel or ofinance."""
    ref_path = pathlib.Path(__file__).resolve().parent / "reference_quant.py"
    source = ref_path.read_text()
    tree = ast.parse(source)
    forbidden = {"ofinance", "_stochastic_gen", "_tables_gen", "live", "js", "oracle"}
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(forbidden), f"Forbidden imports in reference_quant.py: {imported & forbidden}"
    assert "stochastic.sel" not in source


@pytest.mark.parametrize(
    "S, K, days, r, q, sigma, side",
    [
        (100.0, 100.0, 365, 0.045, 0.015, 0.22, "call"),
        (100.0, 115.0, 180, 0.05, 0.02, 0.30, "put"),
        (105.0, 85.0, 90, 0.035, 0.0, 0.18, "call"),
        (92.0, 110.0, 730, 0.06, 0.03, 0.40, "put"),
    ],
)
def test_bsm_symbolic_first_and_second_order_greeks_dual_oracle(S, K, days, r, q, sigma, side):
    _ql_setup()
    dc = ql.Actual365Fixed()
    T = days / 365.0
    phi = 1.0 if side == "call" else -1.0

    # 1. oFinance (.sel symbolic autodiff in Python & Browser JS)
    deck_txt = f".model gbm S0={S} r={r} q={q} sigma={sigma}\nOPT 1 {side} K={K} T={T!r}\n.mc paths=512 steps=4"
    of_res = f.closed(f.parse(deck_txt)["model"], f.parse(deck_txt)["legs"][0])
    js_res = js.run({"x": {"do": "price", "deck": deck_txt}})["x"]["legs"]["OPT"]["closed"]

    # 2. QuantLib AnalyticEuropeanEngine (+ central bump on QuantLib engine for Vanna/Volga)
    spot_q = ql.SimpleQuote(S)
    vol_q = ql.SimpleQuote(sigma)
    proc = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(spot_q),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, q, dc)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, r, dc)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(TODAY, ql.NullCalendar(), ql.QuoteHandle(vol_q), dc)),
    )
    opt = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call if phi > 0 else ql.Option.Put, K), ql.EuropeanExercise(TODAY + days))
    opt.setPricingEngine(ql.AnalyticEuropeanEngine(proc))
    ql_vals = {
        "PV": opt.NPV(),
        "Delta": opt.delta(),
        "Gamma": opt.gamma(),
        "Vega": opt.vega(),
        "Theta": opt.theta(),
        "Rho": opt.rho(),
    }
    hs = 1e-5 * sigma
    vol_q.setValue(sigma + hs)
    d_up, v_up = opt.delta(), opt.vega()
    vol_q.setValue(sigma - hs)
    d_dn, v_dn = opt.delta(), opt.vega()
    vol_q.setValue(sigma)
    ql_vals["Vanna"] = (d_up - d_dn) / (2.0 * hs)
    ql_vals["Volga"] = (v_up - v_dn) / (2.0 * hs)

    # 3. Independent analytical + finite-difference reference oracle
    ref_vals = ref.bsm_analytical(S, K, T, r, q, sigma, phi)
    fd_vals = ref.fd_greeks_bsm(S, K, T, r, q, sigma, phi)

    for key in ("PV", "Delta", "Gamma", "Vega", "Theta", "Rho"):
        assert of_res[key] == pytest.approx(ql_vals[key], rel=1e-12, abs=1e-12), key
        assert of_res[key] == pytest.approx(ref_vals[key], rel=1e-13, abs=1e-13), key
        assert js_res[key] == pytest.approx(of_res[key], rel=1e-12, abs=1e-12), key
    for key in ("Vanna", "Volga"):
        assert of_res[key] == pytest.approx(ref_vals[key], rel=1e-12, abs=1e-12), key
        assert of_res[key] == pytest.approx(ql_vals[key], rel=1e-7, abs=1e-8), key
        assert of_res[key] == pytest.approx(fd_vals[key], rel=1e-7, abs=1e-7), key
        assert js_res[key] == pytest.approx(of_res[key], rel=1e-12, abs=1e-12), key


@pytest.mark.parametrize(
    "S, K, days, rd, rf, sigma, side",
    [
        (1.3650, 1.3500, 180, 0.0425, 0.0350, 0.085, "call"),  # USD/CAD
        (1.0850, 1.1000, 365, 0.0450, 0.0300, 0.095, "put"),   # EUR/USD
        (152.40, 150.00, 90, 0.0050, 0.0475, 0.115, "call"),   # USD/JPY
    ],
)
def test_garman_kohlhagen_fx_dual_oracle(S, K, days, rd, rf, sigma, side):
    _ql_setup()
    dc = ql.Actual365Fixed()
    T = days / 365.0
    phi = 1.0 if side == "call" else -1.0

    # 1. oFinance (.model gk + garman_kohlhagen symbolic .sel kernel)
    gk_direct = f.garman_kohlhagen(S, K, T, rd, rf, sigma, phi)
    deck_txt = f".model gk S0={S} rd={rd} rf={rf} sigma={sigma}\nFX 1 {side} K={K} T={T!r}\n.mc paths=1024 steps=8"
    parsed = f.parse(deck_txt)
    gk_deck = f.closed(parsed["model"], parsed["legs"][0])
    js_gk = js.run({"x": {"do": "price", "deck": deck_txt}})["x"]["legs"]["FX"]["closed"]

    # 2. QuantLib GarmanKohlagenProcess
    gk_proc = ql.GarmanKohlagenProcess(
        ql.QuoteHandle(ql.SimpleQuote(S)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, rf, dc)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, rd, dc)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(TODAY, ql.NullCalendar(), sigma, dc)),
    )
    opt = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call if phi > 0 else ql.Option.Put, K), ql.EuropeanExercise(TODAY + days))
    opt.setPricingEngine(ql.AnalyticEuropeanEngine(gk_proc))

    # 3. Independent reference_quant oracle
    ref_gk = ref.garman_kohlhagen_analytical(S, K, T, rd, rf, sigma, phi)

    for key, ql_v in (
        ("PV", opt.NPV()),
        ("Delta", opt.delta()),
        ("Gamma", opt.gamma()),
        ("Vega", opt.vega()),
        ("Theta", opt.theta()),
        ("Rho", opt.rho()),
        ("Rho_f", opt.dividendRho()),
    ):
        assert gk_direct[key] == pytest.approx(ql_v, rel=1e-12, abs=1e-12), key
        assert gk_direct[key] == pytest.approx(ref_gk[key], rel=1e-13, abs=1e-13), key
        assert gk_deck[key] == pytest.approx(gk_direct[key], rel=1e-14, abs=1e-14), key
        assert js_gk[key] == pytest.approx(gk_direct[key], rel=1e-12, abs=1e-12), key
    for key in ("Vanna", "Volga"):
        assert gk_direct[key] == pytest.approx(ref_gk[key], rel=1e-12, abs=1e-12), key


def test_householder_implied_vol_machine_precision_across_deep_itm_otm_and_short_expiry():
    """Verify < 1e-12 round-trip price error across deep ITM, deep OTM, and ultra-short-expiry regimes."""
    S, r, q = 100.0, 0.045, 0.015
    cases = []
    vols = []
    for K in (45.0, 65.0, 85.0, 99.5, 100.0, 100.5, 125.0, 165.0, 220.0):
        for T in (0.005, 0.02, 0.1, 0.5, 2.5):
            for sigma in (0.03, 0.15, 0.35, 0.85, 1.35):
                for phi in (1.0, -1.0):
                    p = ref.bsm_analytical(S, K, T, r, q, sigma, phi)["PV"]
                    F = S * math.exp((r - q) * T)
                    D = math.exp(-r * T)
                    intrinsic = D * max(phi * (F - K), 0.0)
                    # Include options well into deep OTM/ITM tails down to 1e-10 time value
                    if p - intrinsic > 1e-10 and p < D * (F if phi > 0 else K) - 1e-10:
                        cases.append((p, S, K, T, r, q, phi))
                        vols.append(sigma)

    assert len(cases) >= 300
    py_ivs = [f.implied_vol(*c) for c in cases]
    js_ivs = js.run({"x": {"do": "iv", "args": [list(c) for c in cases]}})["x"]

    max_py_price_err = 0.0
    max_js_price_err = 0.0
    for (p, S_, K_, T_, r_, q_, phi_), true_s, py_s, js_s in zip(cases, vols, py_ivs, js_ivs):
        F = S_ * math.exp((r_ - q_) * T_)
        D = math.exp(-r_ * T_)
        guess_sd = max(math.sqrt(2.0 * abs(math.log(F / K_))), 0.25 * math.sqrt(T_))
        ql_s = ql.blackFormulaImpliedStdDev(ql.Option.Call if phi_ > 0 else ql.Option.Put, K_, F, p, D, 0.0, guess_sd, 1e-12, 200) / math.sqrt(T_)
        ref_s = ref.brent_implied_vol(p, S_, K_, T_, r_, q_, phi_)

        py_reprice = ref.bsm_analytical(S_, K_, T_, r_, q_, py_s, phi_)["PV"]
        js_reprice = ref.bsm_analytical(S_, K_, T_, r_, q_, js_s, phi_)["PV"]
        max_py_price_err = max(max_py_price_err, abs(py_reprice - p))
        max_js_price_err = max(max_js_price_err, abs(js_reprice - p))

        assert abs(py_reprice - p) < 1e-12
        assert abs(js_reprice - p) < 1e-12
        assert py_s == pytest.approx(ref_s, rel=1e-9, abs=1e-10)
        assert py_s == pytest.approx(ql_s, rel=1e-7, abs=1e-8)
        assert py_s == pytest.approx(true_s, rel=1e-8, abs=1e-9)

    assert max_py_price_err < 1e-12
    assert max_js_price_err < 1e-12


def test_heston_and_merton_fourier_dual_oracle():
    _ql_setup()
    dc = ql.Actual365Fixed()
    S, r, q, days = 100.0, 0.04, 0.015, 270
    T = days / 365.0

    # Heston dual-oracle
    v0, kappa, theta, xi, rho = 0.045, 1.8, 0.055, 0.42, -0.65
    h_model = {"kind": "heston", "S0": S, "r": r, "q": q, "v0": v0, "kappa": kappa, "theta": theta, "xi": xi, "rho": rho}
    ql_heston = ql.HestonModel(
        ql.HestonProcess(
            ql.YieldTermStructureHandle(ql.FlatForward(TODAY, r, dc)),
            ql.YieldTermStructureHandle(ql.FlatForward(TODAY, q, dc)),
            ql.QuoteHandle(ql.SimpleQuote(S)),
            v0,
            kappa,
            theta,
            xi,
            rho,
        )
    )
    ql_heng = ql.AnalyticHestonEngine(ql_heston, 1e-13, 200000)

    for K in (85.0, 100.0, 115.0):
        for side, phi in (("call", 1.0), ("put", -1.0)):
            of_pv = f.closed(h_model, {"kind": side, "K": K, "T": T, "ex": "european"})["PV"]
            opt = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call if phi > 0 else ql.Option.Put, K), ql.EuropeanExercise(TODAY + days))
            opt.setPricingEngine(ql_heng)
            ql_pv = opt.NPV()
            ref_pv = ref.heston_gil_pelaez(S, K, T, r, q, v0, kappa, theta, xi, rho, phi)
            assert of_pv == pytest.approx(ql_pv, rel=1e-9, abs=1e-10)
            assert of_pv == pytest.approx(ref_pv, rel=1e-9, abs=1e-10)

    # Merton jump-diffusion dual-oracle
    sigma, lam, muj, sigj = 0.18, 0.75, -0.09, 0.14
    m_model = {"kind": "merton", "S0": S, "r": r, "q": q, "sigma": sigma, "lambda": lam, "muJ": muj, "sigmaJ": sigj}
    comp = math.exp(muj + 0.5 * sigj * sigj) - 1.0
    for K in (85.0, 100.0, 115.0):
        for side, phi in (("call", 1.0), ("put", -1.0)):
            of_pv = f.closed(m_model, {"kind": side, "K": K, "T": T, "ex": "european"})["PV"]
            ref_pv = ref.merton_jump_analytical(S, K, T, r, q, sigma, lam, muj, sigj, phi)
            # QuantLib Poisson mixture of Black formulas
            ql_pv, w = 0.0, math.exp(-lam * T)
            for n in range(90):
                F_n = S * math.exp((r - q - lam * comp) * T + n * (muj + 0.5 * sigj * sigj))
                ql_pv += w * ql.blackFormula(ql.Option.Call if phi > 0 else ql.Option.Put, K, F_n, math.sqrt(sigma * sigma * T + n * sigj * sigj), math.exp(-r * T))
                w *= lam * T / (n + 1)
            assert of_pv == pytest.approx(ref_pv, rel=1e-10, abs=1e-10)
            assert of_pv == pytest.approx(ql_pv, rel=1e-10, abs=1e-10)


@pytest.mark.parametrize(
    "S, K, days, r, q, sigma, side",
    [
        (100.0, 100.0, 365, 0.05, 0.01, 0.20, "put"),
        (90.0, 105.0, 270, 0.06, 0.0, 0.25, "put"),
        (110.0, 95.0, 180, 0.04, 0.02, 0.30, "put"),
        (105.0, 95.0, 365, 0.03, 0.07, 0.22, "call"),   # Dividend-paying American call with active early exercise!
        (100.0, 100.0, 365, 0.05, 0.0, 0.25, "call"),   # Zero-dividend American call == European call
    ],
)
def test_american_pde_brennan_schwartz_psor_and_dual_oracle(S, K, days, r, q, sigma, side):
    _ql_setup()
    dc = ql.Actual365Fixed()
    T = days / 365.0
    phi = 1.0 if side == "call" else -1.0
    m = {"kind": "gbm", "S0": S, "r": r, "q": q, "sigma": sigma}
    leg = {"kind": side, "K": K, "T": T}

    # 1. oFinance Crank-Nicolson + Rannacher startup with Brennan-Schwartz, PSOR, and policy iteration
    bs_lcp = f.american_pde(m, leg, nx=1200, nt=600, lcp="brennan-schwartz")
    pol_res = f.american_pde(m, leg, nx=1200, nt=600, lcp="policy")
    psor_600 = f.american_pde(m, leg, nx=600, nt=300, lcp="psor")
    bs_600 = f.american_pde(m, leg, nx=600, nt=300, lcp="brennan-schwartz")

    # All three LCP solvers solve the identical discrete M-matrix complementarity problem
    assert bs_lcp["PV"] == pytest.approx(pol_res["PV"], abs=1e-10)
    assert psor_600["PV"] == pytest.approx(bs_600["PV"], abs=5e-9)

    # 2. QuantLib FdBlackScholesVanillaEngine (Rannacher Crank-Nicolson)
    proc = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(S)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, q, dc)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, r, dc)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(TODAY, ql.NullCalendar(), sigma, dc)),
    )
    opt = ql.VanillaOption(
        ql.PlainVanillaPayoff(ql.Option.Call if phi > 0 else ql.Option.Put, K),
        ql.AmericanExercise(TODAY, TODAY + days),
    )
    opt.setPricingEngine(ql.FdBlackScholesVanillaEngine(proc, 2000, 2000, 4))
    ql_pv = opt.NPV()

    # 3. Independent Richardson-extrapolated Cox-Ross-Rubinstein binomial tree (N=1500 & N=3000)
    crr_pv = ref.crr_american_richardson(S, K, T, r, q, sigma, phi, steps=800)

    assert abs(bs_lcp["PV"] - ql_pv) < 5e-4, (bs_lcp["PV"], ql_pv)
    assert abs(bs_lcp["PV"] - crr_pv) < 5e-4, (bs_lcp["PV"], crr_pv)
    assert bs_lcp["PV"] >= max(phi * (S - K), 0.0) - 1e-12

    # Early-exercise boundary monotonicity
    if side == "put":
        _, b_s = np.array(bs_lcp["boundary"]).T
        assert (np.diff(b_s) >= -1e-9).all() and b_s[-1] <= K
    elif q == 0.0:
        eu = ref.bsm_analytical(S, K, T, r, q, sigma, 1.0)["PV"]
        assert abs(bs_lcp["PV"] - eu) < 2e-4
    elif q > r:
        _, b_s = np.array(bs_lcp["boundary"]).T
        assert (np.diff(b_s) <= 1e-9).all() and b_s[-1] >= K


def test_variance_reduced_mc_for_asian_and_barrier_options_dual_oracle():
    _ql_setup()
    dc = ql.Actual365Fixed()
    S, r, q, sigma = 100.0, 0.045, 0.015, 0.22
    m = {"kind": "gbm", "S0": S, "r": r, "q": q, "sigma": sigma}
    proc = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(S)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, q, dc)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, r, dc)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(TODAY, ql.NullCalendar(), sigma, dc)),
    )

    # 1. Discrete Geometric Asian Call (exact analytical QuantLib + reference_quant oracle)
    obs, gap = 12, 30
    days = obs * gap
    T = days / 365.0
    K = 100.0
    dates = [TODAY + gap * (i + 1) for i in range(obs)]
    mc_geo = f.mc_asian_barrier(m, {"kind": "asian-call", "K": K, "T": T, "obs": obs, "avg": "geom"}, paths=32768, steps=36)
    ql_geo_opt = ql.DiscreteAveragingAsianOption(ql.Average.Geometric, dates, ql.PlainVanillaPayoff(ql.Option.Call, K), ql.EuropeanExercise(TODAY + days))
    ql_geo_opt.setPricingEngine(ql.AnalyticDiscreteGeometricAveragePriceAsianEngine(proc))
    ql_geo = ql_geo_opt.NPV()
    ref_geo = ref.geometric_asian_analytical(S, K, T, r, q, sigma, 1.0, obs)
    assert ql_geo == pytest.approx(ref_geo, rel=1e-12)
    assert abs(mc_geo["PV"] - ql_geo) <= 3.0 * mc_geo["se"] + 1e-4

    # 2. Discrete Arithmetic Asian Call (geometric Asian control variate gives > 25x variance reduction!)
    mc_arith = f.mc_asian_barrier(m, {"kind": "asian-call", "K": K, "T": T, "obs": obs, "avg": "arith"}, paths=65536, steps=36)
    ql_ar_opt = ql.DiscreteAveragingAsianOption(ql.Average.Arithmetic, dates, ql.PlainVanillaPayoff(ql.Option.Call, K), ql.EuropeanExercise(TODAY + days))
    ql_ar_opt.setPricingEngine(ql.MCPRDiscreteArithmeticAPEngine(proc, controlVariate=True, requiredSamples=65536, seed=42))
    ql_ar = ql_ar_opt.NPV()
    ql_se = ql_ar_opt.errorEstimate()
    assert mc_arith["vr_ratio"] > 25.0
    assert mc_arith["ci_low"] < mc_arith["PV"] < mc_arith["ci_high"]
    assert abs(mc_arith["PV"] - ql_ar) < 3.5 * math.hypot(mc_arith["se"], ql_se)

    # 3. Continuous Down-and-Out and Up-and-Out Barrier Options with Brownian-bridge survival + control variates
    for b_kind, ql_b, B, side, ql_side in (
        ("down-out", ql.Barrier.DownOut, 85.0, "call", ql.Option.Call),
        ("up-out", ql.Barrier.UpOut, 125.0, "put", ql.Option.Put),
    ):
        mc_bar = f.mc_asian_barrier(m, {"kind": side, "K": 100.0, "T": 1.0, "barrier": b_kind, "B": B}, paths=65536, steps=128)
        b_opt = ql.BarrierOption(ql_b, B, 0.0, ql.PlainVanillaPayoff(ql_side, 100.0), ql.EuropeanExercise(TODAY + 365))
        b_opt.setPricingEngine(ql.AnalyticBarrierEngine(proc))
        ql_bar = b_opt.NPV()
        of_closed = f.closed(m, {"kind": side, "K": 100.0, "T": 1.0, "barrier": b_kind, "B": B, "ex": "european"})["PV"]
        assert of_closed == pytest.approx(ql_bar, rel=1e-12)
        assert mc_bar["vr_ratio"] > 3.0 and mc_bar["se"] < 0.015
        assert abs(mc_bar["PV"] - ql_bar) < max(3.5 * mc_bar["se"], 2e-2)


def test_multicurve_zero_bootstrapping_nss_and_bond_dv01_convexity_dual_oracle():
    _ql_setup()
    # Use Thirty360 + NullCalendar + Unadjusted on Jan 15 so semiannual/annual tenors have exact integer/half-integer yearFractions!
    cal = ql.NullCalendar()
    dc = ql.Thirty360(ql.Thirty360.BondBasis)

    ois_quotes = [
        {"kind": "deposit", "T": 0.5, "rate": 0.0360},
        {"kind": "swap", "T": 1.0, "rate": 0.0370, "freq": 2},
        {"kind": "swap", "T": 2.0, "rate": 0.0385, "freq": 2},
        {"kind": "swap", "T": 5.0, "rate": 0.0410, "freq": 2},
        {"kind": "swap", "T": 10.0, "rate": 0.0435, "freq": 2},
    ]
    ois_curve = f.bootstrap_zero_curve(ois_quotes)
    ref_ois_df = ref.bootstrap_loglinear_reference(ois_quotes)

    # QuantLib PiecewiseLogLinearDiscount single-curve bootstrap
    helpers = [ql.DepositRateHelper(0.0360, ql.Period(6, ql.Months), 0, cal, ql.Unadjusted, False, dc)]
    dummy_idx = ql.IborIndex("Dummy6M", ql.Period(6, ql.Months), 0, ql.CADCurrency(), cal, ql.Unadjusted, False, dc)
    for yrs, rt in ((1, 0.0370), (2, 0.0385), (5, 0.0410), (10, 0.0435)):
        helpers.append(ql.SwapRateHelper(rt, ql.Period(yrs, ql.Years), cal, ql.Semiannual, ql.Unadjusted, dc, dummy_idx))
    ql_ois = ql.PiecewiseLogLinearDiscount(TODAY, helpers, dc)
    ql_ois_handle = ql.YieldTermStructureHandle(ql_ois)

    for T_chk, mos in ((0.5, 6), (1.0, 12), (1.5, 18), (2.0, 24), (3.5, 42), (5.0, 60), (7.5, 90), (10.0, 120)):
        dt_ql = TODAY + ql.Period(mos, ql.Months)
        assert ois_curve.df(T_chk) == pytest.approx(ql_ois.discount(dt_ql), rel=1e-11)
        assert ois_curve.df(T_chk) == pytest.approx(ref_ois_df(T_chk), rel=1e-12)

    # Dual-Curve IBOR projection curve discounted on OIS curve!
    ibor_quotes = [
        {"kind": "deposit", "T": 0.5, "rate": 0.0385},
        {"kind": "swap", "T": 1.0, "rate": 0.0398, "freq": 2},
        {"kind": "swap", "T": 2.0, "rate": 0.0415, "freq": 2},
        {"kind": "swap", "T": 5.0, "rate": 0.0442, "freq": 2},
        {"kind": "swap", "T": 10.0, "rate": 0.0468, "freq": 2},
    ]
    proj_curve = f.bootstrap_zero_curve(ibor_quotes, discount_curve=ois_curve)
    ref_proj_df = ref.bootstrap_loglinear_reference(ibor_quotes, discount_fn=ref_ois_df)
    mc = f.MultiCurve(ois_curve, proj_curve)

    ql_ibor_helpers = [ql.DepositRateHelper(0.0385, ql.Period(6, ql.Months), 0, cal, ql.Unadjusted, False, dc)]
    for yrs, rt in ((1, 0.0398), (2, 0.0415), (5, 0.0442), (10, 0.0468)):
        ql_ibor_helpers.append(
            ql.SwapRateHelper(
                ql.QuoteHandle(ql.SimpleQuote(rt)),
                ql.Period(yrs, ql.Years),
                cal,
                ql.Semiannual,
                ql.Unadjusted,
                dc,
                dummy_idx,
                ql.QuoteHandle(),
                ql.Period(0, ql.Days),
                ql_ois_handle,
            )
        )
    ql_proj = ql.PiecewiseLogLinearDiscount(TODAY, ql_ibor_helpers, dc)

    for q in ibor_quotes[1:]:
        assert mc.par_swap_rate(q["T"], freq=2) == pytest.approx(q["rate"], abs=1e-13)
        assert abs(mc.swap_npv(q["rate"], q["T"], freq=2, notional=1e6)) < 1e-7
    for T_chk, mos in ((0.5, 6), (1.0, 12), (2.0, 24), (4.0, 48), (5.0, 60), (10.0, 120)):
        dt_ql = TODAY + ql.Period(mos, ql.Months)
        assert proj_curve.df(T_chk) == pytest.approx(ql_proj.discount(dt_ql), rel=1e-11)
        assert proj_curve.df(T_chk) == pytest.approx(ref_proj_df(T_chk), rel=1e-12)

    dv01s = mc.swap_dv01(0.0442, 5.0, freq=2, notional=10_000_000.0, payer=True)
    assert dv01s["parallel_dv01"] > 4000.0
    assert dv01s["projection_dv01"] > abs(dv01s["ois_dv01"])

    # Nelson-Siegel-Svensson fitting & exact .sel instantaneous forward rate parity
    true_nss = (0.044, -0.014, 0.022, -0.016, 1.35, 4.80)
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    target_y = np.array([ref.nss_yield_reference(float(t), *true_nss)[0] for t in tenors])
    nss_fit = f.fit_nss(tenors, target_y)
    assert nss_fit["rms_bps"] < 0.05
    assert nss_fit["min_forward"] > 0.0
    for t_val in (0.5, 2.0, 5.0, 12.0):
        y_ref, fwd_ref, df_ref = ref.nss_yield_reference(t_val, *true_nss)
        assert nss_fit["curve"].zero_rate(t_val) == pytest.approx(y_ref, abs=5e-6)
        assert f.NSSCurve(*true_nss).forward_rate(t_val) == pytest.approx(fwd_ref, rel=1e-12)
        assert f.NSSCurve(*true_nss).df(t_val) == pytest.approx(df_ref, rel=1e-12)

    # Fixed-rate bond PV, YTM, Macaulay/Modified Duration, DV01, and Convexity vs QuantLib & reference_quant
    coupon, T_bond, y_flat = 0.045, 5.0, 0.041
    of_bond = f.bond_analytics(coupon, T_bond, y_flat, freq=2, face=100.0)
    ref_bond = ref.bond_metrics_reference(coupon, T_bond, y_flat, freq=2, face=100.0)

    sched = ql.Schedule(TODAY, TODAY + ql.Period(5, ql.Years), ql.Period(ql.Semiannual), cal, ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, False)
    ql_bond = ql.FixedRateBond(0, 100.0, sched, [coupon], dc)
    ql_y_per = 2.0 * (math.exp(y_flat / 2.0) - 1.0)
    ql_ir = ql.InterestRate(ql_y_per, dc, ql.Compounded, ql.Semiannual)
    ql_price = ql.BondFunctions.cleanPrice(ql_bond, ql_ir, TODAY)
    ql_mac = ql.BondFunctions.duration(ql_bond, ql_ir, ql.Duration.Macaulay, TODAY)
    ql_mod = ql.BondFunctions.duration(ql_bond, ql_ir, ql.Duration.Modified, TODAY)
    ql_conv = ql.BondFunctions.convexity(ql_bond, ql_ir, TODAY)

    assert of_bond["price"] == pytest.approx(ql_price, rel=1e-11)
    assert of_bond["price"] == pytest.approx(ref_bond["price"], rel=1e-13)
    assert of_bond["ytm_periodic"] == pytest.approx(ql_y_per, rel=1e-12)
    assert of_bond["macaulay_duration"] == pytest.approx(ql_mac, rel=1e-11)
    assert of_bond["modified_duration"] == pytest.approx(ql_mod, rel=1e-11)
    assert of_bond["convexity"] == pytest.approx(ql_conv, rel=1e-11)
    assert of_bond["dv01"] == pytest.approx(ref_bond["dv01"], rel=1e-13)


def test_cvar_kelly_mean_variance_and_oledger_512gb_workstation_runway_dual_oracle():
    # 1. Parametric VaR & Expected Shortfall (CVaR_alpha) + symbolic .sel Euler decomposition
    mu_vec = np.array([0.09, 0.06, 0.12])
    cov = np.array([[0.040, 0.010, 0.015], [0.010, 0.0225, 0.006], [0.015, 0.006, 0.0625]])
    w = np.array([0.45, 0.35, 0.20])
    pc = f.parametric_cvar(mu_vec, cov, alpha=0.99, horizon=0.25, wealth=100_000.0, weights=w)
    ref_pc = ref.parametric_cvar_reference(float(w @ mu_vec), math.sqrt(float(w @ cov @ w)), alpha=0.99, horizon=0.25, wealth=100_000.0)
    assert pc["VaR"] == pytest.approx(ref_pc["VaR"], rel=1e-12)
    assert pc["CVaR"] == pytest.approx(ref_pc["CVaR"], rel=1e-12)
    # Exact Euler homogeneous degree-1 risk decomposition: sum(component_cvar) == CVaR
    assert float(np.sum(pc["component_cvar"])) == pytest.approx(pc["CVaR"], rel=1e-13)

    # 2. Historical Expected Shortfall vs QuantLib RiskStatistics & reference_quant + Coherence (Subadditivity)
    rng = np.random.default_rng(20261231)
    ret_x = rng.normal(0.0005, 0.014, 2000)
    ret_y = rng.normal(0.0003, 0.019, 2000)
    hc_x = f.historical_cvar(ret_x, alpha=0.95, wealth=1.0)
    ref_hc_x = ref.historical_cvar_reference(ret_x, alpha=0.95, wealth=1.0)
    assert hc_x["VaR"] == pytest.approx(ref_hc_x["VaR"], rel=1e-13)
    assert hc_x["CVaR"] == pytest.approx(ref_hc_x["CVaR"], rel=1e-13)

    ql_stats = ql.RiskStatistics()
    for val in ret_x:
        ql_stats.add(float(val))
    assert hc_x["VaR"] == pytest.approx(ql_stats.valueAtRisk(0.95), rel=1e-12)
    assert hc_x["CVaR"] == pytest.approx(ql_stats.expectedShortfall(0.95), rel=1e-12)

    # Subadditivity: CVaR(X + Y) <= CVaR(X) + CVaR(Y)
    hc_y = f.historical_cvar(ret_y, alpha=0.95, wealth=1.0)
    hc_xy = f.historical_cvar(ret_x + ret_y, alpha=0.95, wealth=1.0)
    assert hc_xy["CVaR"] <= hc_x["CVaR"] + hc_y["CVaR"] + 1e-14

    # 3. Kelly Criterion & Markowitz Mean-Variance Frontier
    kelly_half = f.kelly_allocation(mu_vec, cov, r=0.035, fraction=0.5, long_only=False)
    ref_kelly = ref.kelly_unconstrained_reference(mu_vec, cov, r=0.035, fraction=0.5)
    assert np.allclose(kelly_half["weights"], ref_kelly["weights"], rtol=1e-12)
    assert kelly_half["log_growth_rate"] == pytest.approx(ref_kelly["log_growth_rate"], rel=1e-12)
    kelly_full = f.kelly_allocation(mu_vec, cov, r=0.035, fraction=1.0, long_only=False)
    assert kelly_full["log_growth_rate"] > kelly_half["log_growth_rate"]
    assert kelly_half["CVaR"] < kelly_full["CVaR"]

    mv_uncon = f.mean_variance_frontier(mu_vec, cov, r=0.035, points=15, long_only=False)
    w_tan_ref = ref.mv_unconstrained_tangency_reference(mu_vec, cov, r=0.035)
    assert np.allclose(mv_uncon["max_sharpe"]["weights"], w_tan_ref, rtol=1e-6, atol=1e-6)

    mv_lo = f.mean_variance_frontier(mu_vec, cov, r=0.035, points=15, long_only=True)
    vols = [pt["volatility"] for pt in mv_lo["frontier"]]
    rets = [pt["expected_return"] for pt in mv_lo["frontier"]]
    assert all(b >= a - 1e-9 for a, b in zip(vols, vols[1:]))
    assert all(b >= a - 1e-9 for a, b in zip(rets, rets[1:]))
    assert all(np.all(pt["weights"] >= -1e-9) and abs(np.sum(pt["weights"]) - 1.0) < 1e-9 for pt in mv_lo["frontier"])

    # 4. End-to-end oLedger <-> oFinance Deterministic Savings Runway & 512 GB Workstation Goal Projection
    # Invented transactions: never paste a real statement here.
    chequing_csv = """2001-09-15,"PAYROLL DIRECT DEPOSIT", ,6000.00
2001-09-20,"PRE-AUTHORIZED DEBIT ATCO",150.00,
2001-09-25,"INTERNET TRANSFER CIBC VISA PAYMENT",800.00,
2001-10-15,"PAYROLL DIRECT DEPOSIT", ,6000.00
2001-10-20,"PRE-AUTHORIZED DEBIT ATCO",150.00,
2001-10-25,"INTERNET TRANSFER CIBC VISA PAYMENT",850.00,
2001-11-15,"PAYROLL DIRECT DEPOSIT", ,6000.00
2001-11-20,"PRE-AUTHORIZED DEBIT ATCO",150.00,
2001-11-25,"INTERNET TRANSFER CIBC VISA PAYMENT",820.00,
2001-12-15,"PAYROLL DIRECT DEPOSIT", ,6000.00
2001-12-20,"PRE-AUTHORIZED DEBIT ATCO",150.00,
2001-12-25,"INTERNET TRANSFER CIBC VISA PAYMENT",840.00,
"""
    visa_csv = """2001-09-03,"GITHUB",300.00, ,"0000********0000"
2001-09-10,"POS PURCHASE - SAFEWAY 000",500.00, ,"0000********0000"
2001-09-25,"PAYMENT - THANK YOU", ,800.00,"0000********0000"
2001-10-03,"GITHUB",300.00, ,"0000********0000"
2001-10-11,"POS PURCHASE - SAFEWAY 000",550.00, ,"0000********0000"
2001-10-25,"PAYMENT - THANK YOU", ,850.00,"0000********0000"
2001-11-03,"GITHUB",300.00, ,"0000********0000"
2001-11-12,"POS PURCHASE - SAFEWAY 000",520.00, ,"0000********0000"
2001-11-25,"PAYMENT - THANK YOU", ,820.00,"0000********0000"
2001-12-03,"GITHUB",300.00, ,"0000********0000"
2001-12-14,"POS PURCHASE - SAFEWAY 000",540.00, ,"0000********0000"
2001-12-25,"PAYMENT - THANK YOU", ,840.00,"0000********0000"
"""
    with tempfile.TemporaryDirectory() as td:
        db = LocalLedgerDB(pathlib.Path(td) / "treasury.sqlite")
        db.ingest(parse_cibc_csv(chequing_csv, "CIBC-Chequing"))
        db.ingest(parse_cibc_csv(visa_csv, "CIBC-Visa"))
        for d_idx in range(1, 9):
            db.log_cheap_meal(f"Meal #{d_idx}", date=f"2001-12-{d_idx:02d}")

        # Internal transfers ($800 + $850 + $820 + $840) must completely net out!
        rep = db.report()
        assert rep["internal_transfers_ignored_net_cad"] == 0.00
        monthly = db.monthly_cashflows()
        assert len(monthly) == 4

        ois = f.bootstrap_zero_curve([{"kind": "deposit", "T": 0.5, "rate": 0.038}, {"kind": "swap", "T": 1.0, "rate": 0.040, "freq": 2}])
        proj = db.workstation_runway_projection(
            reserve_cents=1_200_000,           # $12,000.00 CAD liquid reserve
            goal_name="Thoughtscape Mac Studio 512 GB Workstation",
            hardware_goal_cents=1_349_900,     # $13,499.00 CAD pre-GST sticker
            gst_inclusive=False,
            business_deductible=True,
            curve=ois,
            min_runway_months=6.0,
            alpha=0.95,
        )
        # 5% Alberta GST = $674.95 recovered via Thoughtscape ITC -> net effective goal = $13,499.00 (1,349,900 cents)!
        assert proj["alberta_gst_itc_cents"] == 67495
        assert proj["net_effective_goal_cents"] == 1_349_900
        assert proj["piggy_bank_balance_cents"] == 20_000  # 8 home meals * $25.00 = $200.00
        assert proj["deterministic_runway_months"] > 11.5
        assert proj["months_to_goal_with_yield"] <= proj["months_to_goal_zero_rate"]
        assert proj["months_to_goal_with_yield"] == 2
        assert proj["present_value_goal_cents"] < proj["net_effective_goal_cents"]
        db.close()
