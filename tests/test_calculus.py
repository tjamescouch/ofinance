"""The kernels made from sel/stochastic.sel: every derivative against central differences, and the identities they obey."""
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from scipy import special

import _stochastic_gen as k
import js
import live

POINT = {"S": 104.0, "S0": 100.0, "S1": 97.0, "S2": 92.0, "St": 108.0, "Sref": 95.0, "K": 98.0, "F": 101.0, "T": 0.8, "r": 0.043, "q": 0.017, "sigma": 0.24, "dt": 0.06, "z": 0.7, "zp": -0.4, "za": 0.3,
         "beta": 0.6, "v": 0.05, "vn": 0.045, "v0": 0.05, "kappa": 1.7, "theta": 0.06, "xi": 0.45, "rho": -0.55, "lam": 0.6, "muj": -0.08, "sigj": 0.15, "p": 0.4, "eta1": 9.0, "eta2": 6.0,
         "n": 2.0, "zj": 0.5, "J": -0.05, "comp": 0.02, "a": 101.0, "an": 0.22, "b": 103.0, "B": 112.0, "side": 1.0, "tv": 0.003, "u": 0.4, "t": 0.5, "phi": 1.0, "H": 85.0, "R": 2.0, "eta": 1.0,
         "ca": 1.0, "cb": 0.4, "cc": -1.0, "cd": 0.3, "ce": 0.5, "cf": 0.8, "M": 12.0, "q1": 0.01, "q2": 0.02, "s1": 0.2, "s2": 0.3, "r0": 0.03, "PT": 0.95, "PU": 0.85, "tau": 2.0, "alpha": 1.9, "nu": 0.5,
         "k": 0.1, "m": 0.05, "s": 0.2, "x": 0.04, "f0": 0.03, "mu": 4.0, "sig": 20.0, "w": 0.05, "wk": -0.03, "wkk": 0.2, "wT": 0.06, "g": 0.9, "y": 0.1, "C": 9.0, "CT": 6.0, "CK": -0.5, "CKK": 0.017}
# The letters that mean something else in one kernel.
LOCAL = {"svi": {"a": 0.02, "b": 0.1, "rho": -0.4}, "bond_option": {"K": 0.9, "sigma": 0.012, "kappa": 0.4}, "vasicek_zcb": {"sigma": 0.012, "theta": 0.045}, "cir_zcb": {"sigma": 0.08, "theta": 0.045},
         "sabr_w": {"beta": 0.6}, "sabr_step": {"a": 0.2}, "sabr_tv": {"a": 0.2}, "geo_asian": {}, "look_fixed": {"K": 107.0}, "ou_step": {"sigma": 0.012}, "hw_shift": {"sigma": 0.012}}
LOCAL |= dict.fromkeys(("cev_zero", "cev_zero_d", "cev_zero_tan"), {"lo": -9.2, "l": -5.8, "h": 0.13, "beta0": 0.58, "a0": -0.2, "a1": 1e-3, "a2": 4e-4, "a3": 2e-4, "b0": -0.13, "b1": -2e-3, "b2": 3e-4, "b3": 1e-4, "da": 0.3, "db": -0.2})
# The kernels of volatility meshes, which work on neighbouring grid points.
GRID = {"ua": -1.5, "ub": -1.6, "uc": -1.4, "ud": -1.7, "fx": 0.3, "ft": 0.6, "nl": 0.13, "n0": 0.09, "nr": 0.06, "cl": 0.12, "c0": 0.085, "cr": 0.055, "kl": 0.96, "k0": 1.0, "kr": 1.05, "s": 0.22, "th": 0.5,
        "c": 0.08, "k": 1.03, "iv": 0.21, "ul": 0.1, "u0": 0.13, "ur": 0.05, "un": 0.2, "hl": 0.04, "hr": 0.05, "wb": 0.7, "wt": 2.0, "ws": 0.4, "wm": 0.1, "fl": 0.4, "f0": 0.7, "fr": 0.5, "f1": 0.6, "h": 0.02,
        "L": 1.2, "a": 0.4, "b": 0.7, "d": 0.3, "vl": 0.04, "v": 0.05, "vr": 0.065, "z": 0.7, "y": -0.3}
LOCAL |= dict.fromkeys(("lv_vol", "lv_row", "lv_step", "lv_error", "lv_misfit", "lv_rough", "slv_s", "slv_v", "slv_x", "slv_end", "slv_step"), GRID)


def rows():
    """(kernel, parameters, output, the output it is the derivative of, by what)"""
    for name, members, params in live.B:
        first = 0
        for _, _, ds in members:
            for i, d in enumerate(ds):
                if d:
                    *inner, last = d.split()
                    outer = " ".join(inner)
                    if outer in ds:
                        yield pytest.param(name, params.split(), first + i, first + ds.index(outer), last, id=f"{name}[{first + i}] d{d.replace(' ', 'd')}")
            first += len(ds)


@pytest.mark.parametrize("name, params, out, base, by", list(rows()))
def test_symbolic_derivatives_match_central_differences(name, params, out, base, by):
    at = {**POINT, **LOCAL.get(name, {})}
    f = lambda x: float(getattr(k, name)(*[x if p == by else at[p] for p in params])[base])
    x, exact = at[by], float(getattr(k, name)(*[at[p] for p in params])[out])
    best = math.inf
    for h in (4e-2, 2e-2, 1e-2, 5e-3, 2e-3):    # eighth order; the best step balances truncation against rounding
        h *= max(abs(x), 0.02)
        d = (4 / 5 * (f(x + h) - f(x - h)) - 1 / 5 * (f(x + 2 * h) - f(x - 2 * h)) + 4 / 105 * (f(x + 3 * h) - f(x - 3 * h)) - 1 / 280 * (f(x + 4 * h) - f(x - 4 * h))) / h
        best = min(best, abs(d - exact))
    assert best < 1e-8 * max(1.0, abs(exact)), (exact, best)


@pytest.mark.parametrize("name, i", [(n, i) for n, (_, grads) in live.CHOSEN.items() for i in range(len(grads))])
def test_reverse_mode_gradients_match_central_differences(name, i):
    params, grads = live.CHOSEN[name]
    test_symbolic_derivatives_match_central_differences(name, params.split(), 1 + i, 0, grads[i])


def test_the_browser_kernels_are_the_same_functions():
    jobs = {name: {"do": "kernel", "name": name, "args": [[{**POINT, **LOCAL.get(name, {})}[p] for p in params.split()]]} for name, _, params in live.B}
    for name, got in js.run(jobs).items():
        want = np.array([float(v) for v in getattr(k, name)(*jobs[name]["args"][0])])
        assert np.allclose(got[0], want, rtol=1e-11, atol=1e-13), name


def test_milstein_terms_and_the_ito_generator():
    S, s, beta, ref, v, xi = 104.0, 0.24, 0.6, 95.0, 0.05, 0.45
    cev, cir, gbm, *_ = k.milstein(S, s, beta, ref, v, xi)
    assert gbm == pytest.approx(0.5 * s * s * S, rel=1e-14)
    assert cir == pytest.approx(0.25 * xi * xi, rel=1e-14)
    assert cev == pytest.approx(0.5 * beta * (s * ref) ** 2 * (S / ref) ** (2 * beta) / S, rel=1e-13)
    of_log, of_square = k.ito(S, 4.0, 20.0)
    assert of_log == pytest.approx(4.0 / S - 200.0 / S**2, rel=1e-14)
    assert of_square == pytest.approx(8.0 * S + 400.0, rel=1e-14)


@pytest.mark.parametrize("phi", [1.0, -1.0])
def test_black_scholes_solves_the_feynman_kac_equation(phi):
    S, T = np.meshgrid(np.linspace(60, 160, 21), np.linspace(0.05, 3, 11))
    assert np.abs(k.bs_fk(S, 100.0, T, 0.04, 0.015, 0.3, phi)[0]).max() < 1e-11


def test_special_functions_against_scipy():
    x = np.r_[np.linspace(-8, 8, 401), 1e-9, 12.0, 25.0]
    p = np.r_[10.0 ** -np.arange(1, 15), np.linspace(0.001, 0.999, 201)]
    g = np.r_[np.linspace(0.05, 40, 200), 300.0, 5e3]
    got = js.run({"erf": {"do": "special", "name": "erf", "args": list(x)}, "erfc": {"do": "special", "name": "erfc", "args": list(x)}, "ninv": {"do": "special", "name": "ninv", "args": list(p)}, "lgamma": {"do": "special", "name": "lgamma", "args": list(g)}})
    assert np.allclose(got["erf"], special.erf(x), rtol=1e-14, atol=1e-16)
    assert np.allclose(got["erfc"], special.erfc(x), rtol=2e-13, atol=1e-300)
    assert np.allclose(got["ninv"], special.ndtri(p), rtol=1e-12, atol=1e-13)
    assert np.allclose(got["lgamma"], special.gammaln(g), rtol=1e-13, atol=1e-13)


def test_the_committed_kernels_are_what_the_sel_file_makes(tmp_path):
    try:
        live.find_sel2metal()
    except SystemExit:
        pytest.skip("sel2metal is not installed; set SEL2METAL to check that the generated files are current")
    made = ["src/_stochastic_gen.py", "viewer/stochastic.sel.mjs", "viewer/stochastic.wgsl.mjs", "src/_tables_gen.py", "viewer/tables.mjs"]
    for d in ("src", "viewer"):
        (tmp_path / d).mkdir()
    shutil.copy(js.ROOT / "src" / "live.py", tmp_path / "src")
    shutil.copytree(js.ROOT / "sel", tmp_path / "sel")
    subprocess.run([sys.executable, "src/live.py"], cwd=tmp_path, check=True, env={**os.environ, "SEL2METAL": live.find_sel2metal()})
    for path in made:
        assert (tmp_path / path).read_text() == (js.ROOT / path).read_text(), path
