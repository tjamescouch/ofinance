"""Audit regressions: Milstein's GBM step on a large shock, and interpreter vs kernel Black-Scholes."""
import math
import pathlib

import numpy as np
import pytest

import _stochastic_gen as k

ROOT = pathlib.Path(__file__).resolve().parent.parent
SEL = (ROOT / "sel" / "stochastic.sel").read_text()

# Calculus POINT: modest Wiener increment, textbook Milstein must stay bit-identical.
POINT = dict(S=104.0, r=0.043, q=0.017, sigma=0.24, dt=0.06, z=0.7)


def textbook_milstein(S, r, q, sigma, dt, z):
    """S * (1 + mu dt + sigma sqrt(dt) z + 0.5 sigma^2 dt (z^2 - 1)), mu = r - q."""
    return S * (1.0 + (r - q) * dt + sigma * math.sqrt(dt) * z + 0.5 * sigma * sigma * dt * (z * z - 1.0))


def exact_gbm(S, r, q, sigma, dt, z):
    return S * math.exp((r - q - 0.5 * sigma * sigma) * dt + sigma * math.sqrt(dt) * z)


def test_gbm_milstein_audit_shock_does_not_overshoot_the_exact_step():
    """sel/stochastic.sel gbm_mil_step: S=100, sigma=0.8, dt=0.25, z=-8. Exact GBM stays near 3.81."""
    args = dict(S=100.0, r=0.05, q=0.0, sigma=0.8, dt=0.25, z=-8.0)
    got = float(k.gbm_mil_step(**args)[0])
    exact = float(k.gbm_step(**args)[0])
    assert exact == pytest.approx(exact_gbm(**args), rel=0, abs=1e-12)
    assert got > 0.0, got
    # The raw quadratic map returns 285.25 here; a correct step stays with the exact GBM price.
    assert got == pytest.approx(exact, rel=1e-12, abs=1e-12), (got, exact, textbook_milstein(**args))


def test_gbm_milstein_stays_positive_when_the_quadratic_map_goes_negative():
    args = dict(S=100.0, r=0.05, q=0.0, sigma=1.2, dt=1.0, z=-1.0)
    raw = textbook_milstein(**args)
    got = float(k.gbm_mil_step(**args)[0])
    exact = float(k.gbm_step(**args)[0])
    assert raw < 0.0, raw
    assert got > 0.0, got
    assert got == pytest.approx(exact, rel=1e-12, abs=1e-12), (got, exact, raw)


def test_gbm_milstein_matches_the_textbook_step_on_normal_parameters():
    got = float(k.gbm_mil_step(**POINT)[0])
    want = textbook_milstein(**POINT)
    assert got == pytest.approx(want, rel=0, abs=1e-12), (got, want)
    # A daily equity step with a 2.5-sigma draw is also inside the unchanged regime.
    daily = dict(S=100.0, r=0.05, q=0.0, sigma=0.2, dt=1 / 252, z=2.5)
    assert float(k.gbm_mil_step(**daily)[0]) == pytest.approx(textbook_milstein(**daily), rel=0, abs=1e-12)


def _paths(step, n, Z, S0, r, q, sigma, T):
    N, n_fine = Z.shape
    dt = T / n
    m = n_fine // n
    z = Z.reshape(N, n, m).sum(axis=2) / math.sqrt(m)
    S = np.full(N, S0)
    for i in range(n):
        S = step(S, r, q, sigma, dt, z[:, i])[0]
    return S


def test_gbm_milstein_weak_and_strong_convergence_against_the_exact_step():
    """Same Brownian path as the exact log-step. Errors must fall as the grid is refined."""
    S0, r, q, sigma, T, N, n_fine = 100.0, 0.05, 0.0, 0.3, 1.0, 20000, 256
    Z = np.random.default_rng(1).standard_normal((N, n_fine))
    W_T = (Z * math.sqrt(T / n_fine)).sum(axis=1)
    exact = S0 * np.exp((r - q - 0.5 * sigma * sigma) * T + sigma * W_T)
    call_exact = np.maximum(exact - 100.0, 0.0).mean()
    strong, weak = [], []
    for n in (16, 32, 64, 128):
        mil = _paths(k.gbm_mil_step, n, Z, S0, r, q, sigma, T)
        assert np.all(mil > 0.0), (n, mil.min())
        strong.append(float(np.mean(np.abs(mil - exact))))
        weak.append(float(abs(np.maximum(mil - 100.0, 0.0).mean() - call_exact)))
    # Pre-change Milstein on this seed: strong 0.0905, 0.0473, 0.0242, 0.0122; weak 0.0429, 0.0216, 0.0109, 0.0054.
    assert all(b < a for a, b in zip(strong, strong[1:])), strong
    assert all(b < a for a, b in zip(weak, weak[1:])), weak
    assert strong[-1] < 0.02 and weak[-1] < 0.01, (strong, weak)
    # Halving dt should cut the strong error by about 2 (order 1) and not stall.
    ratios = [a / b for a, b in zip(strong, strong[1:])]
    assert min(ratios) > 1.6, (strong, ratios)


def test_sel_source_uses_full_pi_and_root2():
    text = SEL
    assert "pi_ = 3.14159\n" not in text
    assert "root2 = 1.41421\n" not in text
    assert ("pi_ = pi" in text) or ("3.141592653589793" in text)
    assert ("root2 = sqrt(2.0)" in text) or ("root2 = sqrt(2)" in text) or ("1.4142135623730951" in text)


def test_interpreter_and_kernel_agree_on_the_atm_call():
    """bs(100,100,1,0.05,0,0.2,1): truncated root2 prices 10.450602476673346; full double is 10.450583572185565."""
    sel = pytest.importorskip("sel")
    kernel = float(k.bs_pv(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, 1.0)[0])
    prog = sel.Program(SEL + "\nprobe = bs(100, 100, 1, 0.05, 0, 0.2, 1)\n")
    interp = float(prog.eval("probe"))
    assert kernel == pytest.approx(10.450583572185565, rel=0, abs=1e-12)
    assert interp == pytest.approx(kernel, rel=0, abs=1e-12), (interp, kernel, interp - kernel)
