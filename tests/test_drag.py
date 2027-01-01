"""A frame of a drag: coarser than the full solve, but close to it, and the same whether or not work was reused."""
import numpy as np
import pytest

import js

GBM = ".model gbm S0=100 r=0.06 q=0.02 sigma=0.25\n"
CEV = ".model cev S0=100 r=0.03 q=0.01 sigma=0.25 beta=0.3\n"
HESTON = ".model heston S0=100 r=0.03 q=0.01 v0=0.04 kappa=1.5 theta=0.05 xi=0.5 rho=-0.7\n"
FAST = {    # one-dimensional grids and Fourier integrals: within 5e-4 of the full table, and of the diagram's highest value
    "american put": GBM + "A 1 put K=100 T=1 ex=american", "american call": GBM + "A 1 call K=110 T=0.25 ex=american", "bermudan": GBM + "A 1 put K=100 T=1 ex=bermudan dates=4",
    "cev american": CEV + "A 1 put K=95 T=1 ex=american", "cev knock-out": CEV + "A 1 call K=100 T=1 barrier=down-out B=80", "cev knock-in": CEV + "A 1 call K=100 T=1 barrier=up-in B=120 rebate=2",
    "heston": HESTON + "A 1 call K=100 T=1", "heston, a month": HESTON + "A 1 put K=100 T=0.1", "merton": ".model merton S0=100 r=0.05 q=0.02 sigma=0.15 lambda=0.4 muJ=-0.2 sigmaJ=0.1\nA 1 put K=85 T=0.25",
    "merton american": ".model merton S0=100 r=0.05 q=0.02 sigma=0.2 lambda=0.5 muJ=-0.1 sigmaJ=0.15\nA 1 put K=100 T=1 ex=american", "kou knock-out": ".model kou S0=100 r=0.05 q=0.02 sigma=0.2 lambda=0.5 p=0.4 eta1=10 eta2=5\nA 1 call K=100 T=1 barrier=up-out B=130",
    "cir bond call": ".model cir r0=0.03 kappa=0.4 theta=0.045 sigma=0.08\nA 1 bond-call K=0.87 T=1 tau=3"}
COARSE = {    # Heston's two-dimensional grid: within 5e-3
    "heston american": HESTON + "A 1 put K=100 T=1 ex=american", "heston knock-out": HESTON + "A 1 call K=100 T=1 barrier=down-out B=80", "heston knock-in": HESTON + "A 1 put K=100 T=1 barrier=down-in B=80"}


@pytest.mark.parametrize("decks, close", [(FAST, 5e-4), (COARSE, 5e-3)], ids=["fast", "coarse"])
def test_a_frame_is_close_to_the_full_solve(decks, close):
    small = "\n.mc paths=512 steps=4\n"
    got = js.run({f"{do}|{k}": job for k, t in decks.items() for do, job in (("frame", {"do": "frames", "decks": [t]}), ("price", {"do": "price", "deck": t + small}), ("book", {"do": "book", "deck": t, "points": 81}))})
    for k in decks:
        frame, full = got[f"frame|{k}"][0], got[f"price|{k}"]["legs"]["A"]["best"]
        assert frame["legs"]["A"]["PV"] == pytest.approx(full["PV"], rel=close), k
        a, b = (np.array(r["legs"]["A"]["PV"], float) for r in (frame["book"], got[f"book|{k}"]))
        assert np.abs(a - b).max() < close * np.abs(b).max(), k


def test_the_rho_diagram_of_a_heston_knock_out_is_there_on_both_sides():
    text = ".model heston S0=100 r=0.03 q=0.01 v0=0.04 kappa=1.5 theta=0.05 xi=0.5 rho=-0.7\nA 1 call K=100 T=1 barrier=up-out B=115\n.mc paths=512 steps=4"
    got = js.run({"book": {"do": "book", "deck": text}, "price": {"do": "price", "deck": text}, "frame": {"do": "frames", "decks": [text]}})
    x, rho = np.array(got["book"]["x"]), np.array(got["book"]["legs"]["A"]["Rho"], float)
    assert np.isfinite(rho).all() and (rho[x >= 115] == 0).all()
    assert np.interp(100, x, rho) == pytest.approx(got["price"]["legs"]["A"]["best"]["Rho"], rel=0.03)
    assert not np.isfinite(np.array(got["frame"][0]["book"]["legs"]["A"]["Rho"], float)).any()    # a drag leaves it out, on both sides


def test_the_second_derivatives_of_a_heston_digital_are_drawn():
    model = ".model heston S0={} r=0.03 q=0.01 v0=0.04 kappa=1.5 theta=0.05 xi=0.5 rho=-0.7\n"
    calls = "UP 1 call K=100.05 T=1\nDN 1 call K=99.95 T=1\n.mc paths=512 steps=4"    # a digital is the slope of calls in the strike, and theirs are formulas
    got = js.run({"book": {"do": "book", "deck": model.format(100) + "D 1 digital-call K=100 T=1"},
                  **{str(s): {"do": "price", "deck": model.format(s) + calls} for s in (80, 85, 90, 100, 115)}})
    for name in ("Vanna", "Volga"):
        want = [(got[str(s)]["legs"]["DN"]["closed"][name] - got[str(s)]["legs"]["UP"]["closed"][name]) / 0.1 for s in (80, 85, 90, 100, 115)]
        drawn = np.interp((80, 85, 90, 100, 115), got["book"]["x"], np.array(got["book"]["legs"]["D"][name], float))
        assert drawn == pytest.approx(want, abs=0.03 * max(map(abs, want))), name    # a drawn curve: within 3% of its peak in this market, but up to 12% in others


def test_a_formula_price_beside_coarse_greeks_is_not_marked_rough():
    text = ".model heston S0=100 r=0.03 q=0.01 v0=0.04 kappa=1.5 theta=0.05 xi=0.5 rho=-0.7\nD 1 digital-call K=100 T=1\nA 1 put K=100 T=1 ex=american\nC 1 call K=100 T=1"
    legs = js.run({"x": {"do": "frames", "decks": [text]}})["x"][0]["legs"]
    assert [(legs[n].get("rough", False), legs[n].get("exact", False)) for n in "DAC"] == [(True, True), (True, False), (False, False)]


def test_reused_work_changes_nothing():
    text = GBM + "A 1 put K={} T=1 ex=american\nB -2 put K=100 T=1 ex=bermudan dates=4\nC 1 asian-call K=100 T=1 obs=4\nD 1 put K=100 T=1 ex=american\n"
    drag = [text.format(k) for k in (100, 101, 103, 100)]
    got = js.run({"drag": {"do": "frames", "decks": drag}, **{str(i): {"do": "frames", "decks": [t]} for i, t in enumerate(drag)}})
    assert got["drag"] == [got[str(i)][0] for i in range(len(drag))]
    assert got["drag"][0]["legs"]["A"] != got["drag"][1]["legs"]["A"]


def test_a_simulated_barrier_curve_ends_exactly_at_the_barrier():
    """Under SABR only the live side is simulated: beyond B a knock-out is worth nothing and a knock-in is the plain option."""
    text = ".model sabr S0=100 r=0.05 q=0.01 alpha=2.5 beta=0.5 rho=-0.6 nu=0.8\nKO 1 call K=100 T=1 barrier=up-out B=130\nKI 1 put K=95 T=1 barrier=down-in B=80\nP 1 put K=95 T=1\n"
    got = js.run({"x": {"do": "book", "deck": text}})["x"]
    for s, ko, ki, plain in zip(got["x"], *(got["legs"][n]["PV"] for n in ("KO", "KI", "P"))):
        assert ko == 0 if s >= 130 else ko > 0 or s < 60, s
        assert abs(ki - plain) < 1e-9 if s <= 80 else 0 <= ki <= plain + 0.3, s
