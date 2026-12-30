"""The deck language: both parsers read it alike, refuse alike, and an edit touches one number only."""
import itertools
import json
import math

import pytest

import js
import ofinance as f

GBM = ".model gbm S0=100 r=0.05 q=0.02 sigma=0.2\n"
HESTON = ".model heston S0=100 r=0.03 q=0.01 v0=0.04 kappa=1.5 theta=0.05 xi=0.5 rho=-0.7\n"
SABR = ".model sabr S0=100 r=0.02 q=0 alpha=0.2 beta=1 rho=-0.3 nu=0.4\n"
BASKET = ".model basket r=0.05\n.asset X S0=100 sigma=0.2\n.asset Y S0=95 sigma=0.3\n.asset Z S0=95 sigma=0.3\n"
CALL = "A 1 call K=100 T=1"
REFUSED = {
    "": "no .model card", ".model bachelier S0=100": "unknown model 'bachelier'", GBM: "no legs", GBM + CALL + "\n" + CALL: "same name",
    GBM.replace("0.2\n", "0\n") + CALL: "sigma must be positive", GBM.replace("0.2\n", "abc\n") + CALL: "'abc' is not a number", GBM.replace("0.2\n", "0.2 vol=3\n") + CALL: "unknown parameter 'vol'",
    ".model gbm S0=100\n" + CALL: "needs sigma", GBM + "A 1 call K=100 T=-1": "T must be positive", GBM + "A 1 call K=100": "needs T", GBM + "A 1 call T=1": "needs K",
    GBM + "A 1 chooser K=100 T=1": "unsupported payoff 'chooser'", GBM + "A 1 zcb T=1": "zcb is unsupported under gbm", GBM + "A 1 call K=100 T=1 barrier=up-out B=90": "wrong side of S0",
    GBM + "A 1 call K=100 T=1 barrier=up-out": "needs the barrier level B", GBM + "A 1 put K=100 T=1 ex=american barrier=down-in B=90": "early exercise of a knock-in",
    GBM + CALL + "\n.broker nyse": "unknown card '.broker'", GBM + CALL + "\n.mc paths=100": "multiple of 64", GBM + CALL + "\n.calibrate heston": "needs .quote cards",
    SABR + "A 1 call K=100 T=1 barrier=up-out B=120 rebate=2": "rebates are unsupported under sabr", SABR + "A 1 put K=100 T=1 ex=american": "early exercise is unsupported under sabr",
    SABR + "A 1 call K=100 T=1\nB 1 call K=100 T=2": "same T", HESTON.replace("-0.7", "-1") + CALL: "rho must be inside (-1, 1)",
    BASKET + ".corr X Y 0.9\n.corr Y Z 0.9\n.corr X Z -0.9\nA 1 basket-call K=290 T=1": "not positive semidefinite (eigenvalue -0.8", BASKET + ".corr X Y 1.2\nA 1 basket-call K=290 T=1": "outside [-1, 1]",
    BASKET + "A 1 worstof-put K=90 T=1 ex=american": "use ex=bermudan dates=N", BASKET + "A 1 basket-put K=290 T=1 avg=median": "avg", GBM + "A 1 autocall T=1 dates=4 K=100 trigger=100 protect=60 coupon=0.1": "autocall is unsupported under gbm",
    BASKET + "A 1 autocall T=1 dates=4 K=100 trigger=100 coupon=0.1": "needs protect", BASKET + "A 1 autocall T=1 dates=4 K=100 trigger=90 protect=95 coupon=0.1": "protect",
    BASKET + "A 1 range-accrual T=1 obs=10 dates=4 lo=70 hi=130 coupon=0.1": "obs", BASKET + "A 1 range-accrual T=1 obs=8 dates=4 lo=130 hi=70 coupon=0.1": "lo", BASKET + "A 1 range-accrual T=1 obs=128 dates=4 lo=70 hi=130 coupon=0.1": "obs",
    BASKET + "A 1 basket-put K=290 T=1 trigger=3": "trigger", BASKET + "".join(f".asset A{i} S0=100 sigma=0.2\n" for i in range(6)) + "A 1 worstof-put K=90 T=1 ex=bermudan dates=4": "up to 8 assets, not 9",
    ".model basket r=0.05\n.asset X S0=100 sigma=0.2\n.asset Y S0=95 sigma=0.3\nA 1 exchange T=1 ex=bermudan dates=4": "early exercise goes on call and put",
}


def test_what_is_refused_is_named_by_both_parsers():
    got = js.run({str(i): {"do": "parse", "deck": t} for i, t in enumerate(REFUSED)})
    for i, (text, why) in enumerate(REFUSED.items()):
        with pytest.raises(f.Refused) as e:
            f.parse(text)
        assert why in str(e.value), text
        assert got[str(i)].get("refused") and why in got[str(i)]["error"], (text, got[str(i)])


def test_a_leg_is_either_refused_or_priced():
    models = [GBM, ".model cev S0=100 r=0.03 q=0.01 sigma=0.2 beta=0.5\n", HESTON, SABR, ".model merton S0=100 r=0.05 q=0.02 sigma=0.2 lambda=0.5 muJ=-0.1 sigmaJ=0.15\n",
              ".model kou S0=100 r=0.05 q=0.02 sigma=0.2 lambda=0.5 p=0.4 eta1=10 eta2=5\n"]
    legs = [f"{kind} K=100 T=1" for kind in sorted(f.EQUITY_LEGS)] + ["asian-put K=100 T=1 avg=geom", "lookback-call T=1", "put K=100 T=1 ex=american"]
    legs += [f"put K=100 T=1 barrier={b}{r}{x}" for b, r, x in itertools.product(("up-out B=120", "down-in B=80", "down-out B=80"), ("", " rebate=2"), ("", " ex=bermudan dates=4"))]
    priced, texts = 0, [m + "A 1 " + g + "\n.mc paths=512 steps=4\n.pde nx=60 nt=10" for m in models for g in legs]
    theirs = js.run({str(i): {"do": "price", "deck": t} for i, t in enumerate(texts)})
    for i, text in enumerate(texts):
        try:
            deck = f.parse(text)
        except f.Refused as e:
            assert theirs[str(i)]["error"].split(":")[0] == str(e).split(":")[0], text
            continue
        a, b = f.price(deck)["legs"]["A"]["best"]["PV"], theirs[str(i)]["legs"]["A"]["best"]["PV"]
        assert math.isfinite(a) and a == pytest.approx(b, rel=1e-2, abs=1e-2), text
        priced += 1
    assert priced > 70


def test_feller_violation_is_a_notice_and_the_variance_stays_positive():
    import numpy as np
    deck = f.parse(HESTON + CALL)
    assert "Feller condition violated" in deck["notices"][0]
    v = f.simulate(deck["model"], np.linspace(0, 1, 33), f.Draws(4096, 1))["v"]
    assert np.isfinite(v).all() and v.min() >= 0


def presets():
    code = "import('./viewer/presets.mjs').then(m => console.log(JSON.stringify(m.PRESETS)))"
    import subprocess
    return json.loads(subprocess.run(["node", "-e", code], cwd=js.ROOT, capture_output=True, text=True, check=True).stdout)


def test_examples_are_the_presets_and_both_engines_price_them():
    decks = {k: text for k, _, text in presets()}
    assert decks == {p.stem: p.read_text() for p in (js.ROOT / "examples" / "files").glob("*/*.deck")}
    small = {k: t.replace(".end", ".mc paths=2048 steps=8\n.end") for k, t in decks.items()}
    theirs = js.run({k: {"do": "price", "deck": t} for k, t in small.items()})
    for k, text in small.items():
        for leg, r in f.price(f.parse(text))["legs"].items():
            loose = not r["closed"] and not r["pde"]
            assert theirs[k]["legs"][leg]["best"]["PV"] == pytest.approx(r["best"]["PV"], rel=1e-3 if loose else 1e-7), (k, leg)


def test_an_edit_changes_one_number_and_keeps_every_comment():
    text = "* mine: keep  this spacing\n.model gbm S0=100   r=0.05 sigma=0.2 ; K=1 in a comment\nA  1 call K=100   T=1 ; the strike K=100\nB -1 call K=120 T=1 barrier=up-out B=150\n.end\n"
    want = text.replace("call K=100 ", "call K=104.5 ", 1).replace("B=150", "B=160")
    r = js.run({"e": {"do": "edit", "deck": text, "edits": [["A", "K", "104.5"], ["B", "B", "160"]]}, **{k: {"do": "edit", "deck": t, "edits": [["SHORT_C", "K", "115"], ["SHORT_C", "K", "110"]]} for k, _, t in presets()}})
    assert r["e"] == want
    assert all(r[k] == t for k, _, t in presets())


def test_share_links_carry_the_deck_exactly():
    odd = GBM + "* σ → Σ, \"quotes\" & <tags>\n" + CALL
    assert js.run({"x": {"do": "fragment", "deck": odd}})["x"] == odd


def test_the_command_line_prices_every_example_and_names_a_refusal(capsys, tmp_path):
    for p in sorted((js.ROOT / "examples" / "files").glob("*/*.deck")):
        assert f.main([str(p)]) == 0, p
    out = capsys.readouterr().out
    assert "SHORT_C" in out and "3.1022" in out and "calendar arbitrage" in out and "Feller" in out
    bad = tmp_path / "bad.deck"
    bad.write_text(".model gbm S0=100 sigma=0\nA 1 call K=1 T=1")
    assert f.main([str(bad)]) == 1 and "sigma must be positive" in capsys.readouterr().out
