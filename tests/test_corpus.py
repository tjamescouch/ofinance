"""Both engines against QuantLib, on seeded random decks (tests/oracle.py)."""
import pytest

import js
import ofinance as f
import oracle

PARTS = 4
# One step of these laws is exact however long it is, so their Monte Carlo has no time-step error to allow for.
EXACT = {"vanilla", "average", "basket", "merton"}


def test_the_corpus_has_250_decks():
    assert sum(n for _, n in oracle.FAMILIES.values()) >= 250


@pytest.mark.parametrize("part", range(PARTS))
@pytest.mark.parametrize("family", oracle.FAMILIES)
def test_against_quantlib(family, part):
    decks = oracle.decks(family, part, PARTS)
    ours = {"python": {n: f.price(f.parse(text))["legs"] for n, (text, _) in decks.items()},
            "browser": {n: r["legs"] for n, r in js.run({n: {"do": "price", "deck": text} for n, (text, _) in decks.items()}).items()}}
    for engine, book in ours.items():
        beyond = []
        for deck, (text, legs) in decks.items():
            model = f.parse(text)["model"]
            scale = model.get("S0", 1.0 if family == "rates" else 100.0)
            for leg, want in legs.items():
                got, pv, where = book[deck][leg], want["PV"], f"{engine} {deck} {leg}\n{text}"
                assert got["best"].get("PV") is not None, where
                if got["closed"]:
                    for name in want:
                        assert got["closed"][name] == pytest.approx(want[name], rel=1e-7, abs=1e-10), f"{name}: {where}"
                if got["pde"]:
                    tol = 1e-3 if family == "heston" else 5e-4
                    assert abs(got["pde"]["PV"] - pv) < tol * max(pv, 1), where
                if "PV" in got["mc"]:
                    se = (got["mc"]["se"] ** 2 + want.get("se", 0) ** 2) ** 0.5
                    if family == "american":    # it exercises on 50 dates only, by a fitted rule that can lose value but never add any
                        d = f.parse(text.replace("ex=american", "ex=bermudan dates=50"))
                        pv = f.pde(d["model"], next(g for g in d["legs"] if g["name"] == leg), d["pde"])["PV"]
                        assert -3 * se - 1e-3 * max(pv, 1) < got["mc"]["PV"] - pv < 3 * se + 1e-4 * max(pv, 1), where
                        continue
                    assert abs(got["mc"]["PV"] - pv) < max(3 * se, 5e-4 * scale), where
                    beyond.append(abs(got["mc"]["PV"] - pv) > 3 * se + 1e-9)
        if family in EXACT:    # 1 in 370 falls outside 3 standard errors by chance
            assert sum(beyond) <= 2, f"{engine} {family}: {sum(beyond)} of {len(beyond)} beyond 3 standard errors"


@pytest.mark.parametrize("family", oracle.FAMILIES)
def test_python_and_browser_give_the_same_numbers(family):
    text, _ = next(iter(oracle.decks(family, 3, 99).values()))
    a, b = f.price(f.parse(text))["legs"], js.run({"x": {"do": "price", "deck": text}})["x"]["legs"]
    for leg in a:
        for engine in ("closed", "pde", "mc"):
            assert bool(a[leg][engine]) == bool(b[leg][engine])
            loose = engine == "mc" and family == "american"    # the regressions are solved by different routines
            for name, v in (a[leg][engine] or {}).items():
                if isinstance(v, (int, float)):
                    assert b[leg][engine][name] == pytest.approx(v, rel=1e-3 if loose else 1e-6, abs=1e-3 if loose else 1e-8), (leg, engine, name)
