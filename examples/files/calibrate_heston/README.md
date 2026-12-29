# Heston fit

Twenty implied volatilities at four expiries, fitted with the five Heston parameters. The quotes were made from a Heston model and rounded, so a good fit exists.

**[Open it in your browser](https://tjamescouch.github.io/ofinance/#deck=KiBTeW50aGV0aWMgcXVvdGVzIChtYWRlIGZyb20gYSBIZXN0b24gbW9kZWwsIHJvdW5kZWQgdG8gMC4wMSB2b2wgcG9pbnRzKSwgZml0dGVkIGJ5IEwtQkZHUy1CLgoubW9kZWwgaGVzdG9uIFMwPTEwMCByPTAuMDIgcT0wLjAxIHYwPTAuMDUga2FwcGE9MiB0aGV0YT0wLjA2IHhpPTAuNiByaG89LTAuNgpBVE0gMSBjYWxsIEs9MTAwIFQ9MQoucXVvdGUgMC4yNSA4MCAwLjI4NzkKLnF1b3RlIDAuMjUgOTAgMC4yNTIzCi5xdW90ZSAwLjI1IDEwMCAwLjIxNjEKLnF1b3RlIDAuMjUgMTEwIDAuMTg4NwoucXVvdGUgMC4yNSAxMjAgMC4xODI4Ci5xdW90ZSAwLjUgODAgMC4yNzU4Ci5xdW90ZSAwLjUgOTAgMC4yNDQyCi5xdW90ZSAwLjUgMTAwIDAuMjE0MgoucXVvdGUgMC41IDExMCAwLjE5MDkKLnF1b3RlIDAuNSAxMjAgMC4xODEwCi5xdW90ZSAxLjAgODAgMC4yNjEwCi5xdW90ZSAxLjAgOTAgMC4yMzcyCi5xdW90ZSAxLjAgMTAwIDAuMjE1OAoucXVvdGUgMS4wIDExMCAwLjE5ODMKLnF1b3RlIDEuMCAxMjAgMC4xODY2Ci5xdW90ZSAyLjAgODAgMC4yNDk2Ci5xdW90ZSAyLjAgOTAgMC4yMzQyCi5xdW90ZSAyLjAgMTAwIDAuMjIwOAoucXVvdGUgMi4wIDExMCAwLjIwOTIKLnF1b3RlIDIuMCAxMjAgMC4xOTk4Ci5jYWxpYnJhdGUgaGVzdG9uCi5lbmQK)**

![Implied volatility against strike for four expiries from 0.25 to 2 years. Every quote ring sits on its fitted line. The skew is steepest at 0.25 years and flattens with expiry.](calibrate_heston.png)

Lines are the fitted model, rings the quotes. The error is 0.24 basis points rms, about the size of the rounding.

The fit uses exact derivatives of the pricing formula, taken symbolically.

```text
* Synthetic quotes (made from a Heston model, rounded to 0.01 vol points), fitted by L-BFGS-B.
.model heston S0=100 r=0.02 q=0.01 v0=0.05 kappa=2 theta=0.06 xi=0.6 rho=-0.6
ATM 1 call K=100 T=1
.quote 0.25 80 0.2879
.quote 0.25 90 0.2523
.quote 0.25 100 0.2161
.quote 0.25 110 0.1887
.quote 0.25 120 0.1828
.quote 0.5 80 0.2758
.quote 0.5 90 0.2442
.quote 0.5 100 0.2142
.quote 0.5 110 0.1909
.quote 0.5 120 0.1810
.quote 1.0 80 0.2610
.quote 1.0 90 0.2372
.quote 1.0 100 0.2158
.quote 1.0 110 0.1983
.quote 1.0 120 0.1866
.quote 2.0 80 0.2496
.quote 2.0 90 0.2342
.quote 2.0 100 0.2208
.quote 2.0 110 0.2092
.quote 2.0 120 0.1998
.calibrate heston
.end
```

In the terminal: `.venv/bin/python src/ofinance.py examples/files/calibrate_heston/calibrate_heston.deck`

[All examples](../../README.md)
