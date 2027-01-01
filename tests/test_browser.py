"""The workbench in a real Chrome: the page as a reader drives it, and WebGPU's paths against float64's."""
import os

import pytest

import chrome
import js
import ofinance as f

pytestmark = pytest.mark.skipif(not chrome.find(), reason="needs Chrome")

GBM = ".model gbm S0=100 r=0.04 q=0.01 sigma=0.25\nA 1 call K=100 T=1\n"
GPU = {"gbm": GBM, "cev": ".model cev S0=100 r=0.03 q=0.01 sigma=0.2 beta=0.5\nA 1 call K=100 T=1\n",
       "cev_at_zero": ".model cev S0=100 r=0.05 q=0.02 sigma=0.6 beta=0.2\nA 1 call K=100 T=2\n",    # 17% of the paths end at zero
       "heston": ".model heston S0=100 r=0.03 q=0.01 v0=0.04 kappa=1.5 theta=0.05 xi=0.5 rho=-0.7\nA 1 call K=100 T=1\n",
       "merton": ".model merton S0=100 r=0.05 q=0.02 sigma=0.2 lambda=0.5 muJ=-0.1 sigmaJ=0.15\nA 1 call K=100 T=1\n",
       "kou": ".model kou S0=100 r=0.05 q=0.02 sigma=0.2 lambda=0.5 p=0.4 eta1=10 eta2=5\nA 1 call K=100 T=1\n",
       "sabr": ".model sabr S0=100 r=0.03 q=0.01 alpha=0.8 beta=0.7 rho=-0.3 nu=0.4\nA 1 call K=100 T=1\n",
       "vasicek": ".model vasicek r0=0.03 kappa=0.4 theta=0.045 sigma=0.012\nA 1 zcb T=2\n", "cir": ".model cir r0=0.03 kappa=0.4 theta=0.045 sigma=0.08\nA 1 zcb T=2\n",
       "hullwhite": ".model hullwhite r0=0.03 kappa=0.1 sigma=0.01\nA 1 zcb T=2\n",
       "basket": ".model basket r=0.03\n.asset X S0=100 q=0.01 sigma=0.2 w=1\n.asset Y S0=95 q=0.02 sigma=0.25 w=2\n.asset Z S0=90 sigma=0.3 w=0.5\n.corr X Y 0.5\n.corr Y Z -0.3\nA 1 basket-call K=335 T=1\n"}


@pytest.fixture(scope="module")
def page():
    return chrome.run({}, page="ui.html")["results"]


def test_the_page_prices_its_first_deck_without_an_error(page):
    assert page["errors"] == []
    for text in ("WING_P", "SHORT_C", "3.1022", "Book"):    # 3.1022 is Black-Scholes for the short call
        assert text in page["table"]


def test_legs_strikes_and_expiries_are_controls(page):
    assert page["legs"] == 4 and page["expiries"] == 4
    assert page["strikes"][0] == ["slider", 0, "WING_P strike", "80"] and len(page["strikes"]) == 4


def test_dragging_a_strike_edits_one_number(page):
    before, after, table = page["drag"]
    changed = [(a, b) for a, b in zip(before.splitlines(), after.splitlines()) if a != b]
    assert len(changed) == 1 and changed[0][0].startswith("SHORT_C")
    strike = float(changed[0][1].split("K=")[1].split()[0])
    assert 110 < strike < 125 and changed[0][1] == changed[0][0].replace("K=110", changed[0][1].split()[3])
    m = f.parse(after)["model"]
    assert f"{f.closed(m, f.parse(after)['legs'][2])['PV']:.6g}"[:5] in table
    assert float(page["key"].split("SHORT_C -1 call K=")[1].split()[0]) > strike
    assert "SHORT_C" in page["live"] and "Delta" in page["card"]


def test_a_dragged_american_put_is_solved_in_full_on_release(page):
    assert page["frame"].startswith("frame in")
    deck = f.parse(page["dragged"][0])
    assert deck["legs"][0]["K"] > 101
    assert f"{f.pde(deck['model'], deck['legs'][0], deck['pde'])['PV']:.6g}"[:6] in page["dragged"][1]


def test_a_quick_estimate_says_so_until_the_full_solve_replaces_it(page):
    put, call, total = page["rough"]
    assert put[2] == "—" and all(v.startswith("≈") for v in (put[3], *put[6:10]))    # by a coarse PDE, not by a formula
    assert "≈" not in "".join(call) and call[2] != "—"    # by the same formula as the full solve
    assert total[2].startswith("≈")
    assert "≈" not in str(page["settled"]) and page["settled"][0][3] != "—"


def test_the_page_dims_only_its_old_numbers_while_it_waits(page):
    assert page["waiting"] == ["1", "600"]


def test_the_status_is_whole_on_a_narrow_screen(page):
    assert page["narrow"] == [[True, True]] * 3


def test_a_worker_that_failed_is_not_said_to_be_still_computing(page):
    assert page["crash"][:2] == ["failed", "failed"] and "the worker failed: planted" in page["crash"][2]


def test_a_price_known_to_be_off_says_so(page):
    assert "A: the PDE price may be off by about 0.008" in page["doubt"] and "Feller" in page["doubt"]
    assert "may be off" not in page["feller"]


def test_decks_that_a_newer_one_replaced_are_not_solved_in_full(page):
    sent, last = page["sent"]
    assert 1 <= len(sent) <= 2 and sent[-1] == last


def test_paths_can_be_reweighted_to_another_volatility(page):
    before, first, last, after = page["tilt"]
    assert before["off"] and not first["off"] and after["off"] and page["tiltHidden"]
    assert "Black–Scholes" in first["table"] and "of 65,536 equal paths" in first["status"]
    assert first["value"].endswith("80% of the model's") and last["value"].endswith("110% of the model's")
    assert last["table"] != first["table"] and after["table"] == before["table"]


def test_simulated_greeks_carry_their_error(page):
    asian, european = page["simulated"][0], page["simulated"][1]
    assert all("±" in v for v in asian[6:] if v != "—") and sum("±" in v for v in asian[6:]) >= 5
    assert not any("±" in v for v in european[6:])
    assert page["simulatedCard"].count("±") >= 5
    text = ".model gbm S0=100 sigma=0.2\n.mc paths=4096 steps=16\nAVG 1 asian-call avg=arith K=100 T=1\nEUR 1 call K=100 T=1"
    mc = js.run({"x": {"do": "price", "deck": text}})["x"]["legs"]["AVG"]["mc"]
    for shown, name in zip(asian[6:], ("Delta", "Gamma", "Vega", "Theta", "Rho", "Vanna", "Volga")):
        if "±" in shown:
            assert float(shown.split("±")[1]) == pytest.approx(1.96 * mc[name + "_se"], rel=0.06), name    # 95% confidence, to two digits
    delta, gamma, vega, theta, rho, vanna, volga = page["filled"][6:]    # a Heston digital: by PDE, but for what it does not give
    assert "—" not in "".join(page["filled"][6:])
    assert not any("±" in v for v in (delta, gamma, vega, theta, rho)) and "±" in vanna and "±" in volga


def test_every_view_draws(page):
    for name, v in page["views"].items():
        assert v["selected"] == "true", name
        if name == "calibration":
            assert ".quote" in v["message"]    # this deck has nothing to calibrate, and says so
        else:
            assert v["ink"] > 500 and not v["message"], (name, v)
    assert "65,536 paths" in page["views"]["paths"]["status"]


def test_presets_warnings_and_refusals(page):
    assert "AMER" in page["american"]
    assert "calendar arbitrage" in page["svi"][0] and page["svi"][2] == "true"
    assert "Feller" in page["feller"]
    assert "beta above 1 is unsupported" in page["beta"]
    assert "sigma must be positive" in page["refused"][0] and "no .model" in page["empty"]


def test_a_share_link_opens_the_same_deck(page):
    assert page["link"] == "the link is in the address bar"
    assert page["hash"].startswith("#deck=") and page["shared"] == page["key"]


def test_webgpu_paths_are_float64s():
    out = chrome.run({k: {"deck": t, "density": k in ("gbm", "cev", "cev_at_zero", "heston", "vasicek", "cir")} for k, t in GPU.items()})
    if not out["adapter"]:
        assert not os.environ.get("OFINANCE_REQUIRE_GPU"), "no WebGPU adapter"
        pytest.skip("no WebGPU adapter")
    for name, r in out["results"].items():
        assert "error" not in r, r
        assert r["median"] < 1e-5 and r["p99"] < 1e-3, (name, r["median"], r["p99"])
        assert r["start"][0] == pytest.approx(r["start"][1], rel=1e-6)
        if not r["cpu"]:    # rates and baskets take no summary from the paths
            continue
        for a, b in zip(r["gpu"]["martingale"], r["cpu"]["martingale"]):
            assert a == pytest.approx(b, abs=1e-4)
        assert r["gpu"]["VaR99"] == pytest.approx(r["cpu"]["VaR99"], rel=1e-3)
        if r["ks"] is not None:    # Ito against Fokker-Planck, on 65,536 paths
            assert r["ks"] < 1e-2, name
