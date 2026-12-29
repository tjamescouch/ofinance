# SVI fit

Smiles at six months and one year, each fitted with its own SVI curve. The quotes were given a fault on purpose.

**[Open it in your browser](https://tjamescouch.github.io/ofinance/#deck=KiBTeW50aGV0aWMgcXVvdGVzIHdpdGggYSBmYXVsdCBwdXQgaW46IHRoZSBvbmUteWVhciBzbWlsZSBsaWVzIHVuZGVyIHRoZSBzaXgtbW9udGggb25lIG5lYXIgdGhlIG1vbmV5LgoubW9kZWwgZ2JtIFMwPTEwMCByPTAuMCBxPTAuMCBzaWdtYT0wLjIKQVRNIDEgY2FsbCBLPTEwMCBUPTEKLnF1b3RlIDAuNSAgODAgMC4zMzAKLnF1b3RlIDAuNSAgOTAgMC4yOTAKLnF1b3RlIDAuNSAxMDAgMC4yNjAKLnF1b3RlIDAuNSAxMTAgMC4yNDUKLnF1b3RlIDAuNSAxMjAgMC4yNDAKLnF1b3RlIDEuMCAgODAgMC4yNDAKLnF1b3RlIDEuMCAgOTAgMC4xOTUKLnF1b3RlIDEuMCAxMDAgMC4xNjUKLnF1b3RlIDEuMCAxMTAgMC4xNjAKLnF1b3RlIDEuMCAxMjAgMC4xNzAKLmNhbGlicmF0ZSBzdmkKLmVuZAo)**

![Total variance against log-moneyness. The one-year curve dips below the six-month curve between about minus 0.18 and 0.18; that region is shaded and labelled as arbitrage.](calibrate_svi.png)

Total variance must not fall as expiry grows. In the shaded region it does: the one-year curve lies under the six-month one, which is a calendar arbitrage.

The page and the engine both warn about it.

```text
* Synthetic quotes with a fault put in: the one-year smile lies under the six-month one near the money.
.model gbm S0=100 r=0.0 q=0.0 sigma=0.2
ATM 1 call K=100 T=1
.quote 0.5  80 0.330
.quote 0.5  90 0.290
.quote 0.5 100 0.260
.quote 0.5 110 0.245
.quote 0.5 120 0.240
.quote 1.0  80 0.240
.quote 1.0  90 0.195
.quote 1.0 100 0.165
.quote 1.0 110 0.160
.quote 1.0 120 0.170
.calibrate svi
.end
```

In the terminal: `.venv/bin/python src/ofinance.py examples/files/calibrate_svi/calibrate_svi.deck`

[All examples](../../README.md)
