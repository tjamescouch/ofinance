# Stochastic local volatility fit

A Heston model with too little skew for its quotes, and the leverage L(t, S) on its volatility that makes it fit all the same.

**[Open it in your browser](https://tjamescouch.github.io/ofinance/#deck=KiBUaGUgcXVvdGVzIG9mIHRoZSBIZXN0b24gZXhhbXBsZSwgdW5kZXIgYSBIZXN0b24gbW9kZWwgdGhhdCBkb2VzIG5vdCBmaXQgdGhlbTogbGV2ZXJhZ2UgTCh0LCBTKSBvbiBpdHMgdm9sYXRpbGl0eSBtYWtlcyB1cCB0aGUgcmVzdC4KLm1vZGVsIGhlc3RvbiBTMD0xMDAgcj0wLjAyIHE9MC4wMSB2MD0wLjA0IGthcHBhPTEuNSB0aGV0YT0wLjA1IHhpPTAuMyByaG89LTAuMwpBVE0gMSBjYWxsIEs9MTAwIFQ9MQoucXVvdGUgMC4yNSA4MCAwLjI4NzkKLnF1b3RlIDAuMjUgOTAgMC4yNTIzCi5xdW90ZSAwLjI1IDEwMCAwLjIxNjEKLnF1b3RlIDAuMjUgMTEwIDAuMTg4NwoucXVvdGUgMC4yNSAxMjAgMC4xODI4Ci5xdW90ZSAwLjUgODAgMC4yNzU4Ci5xdW90ZSAwLjUgOTAgMC4yNDQyCi5xdW90ZSAwLjUgMTAwIDAuMjE0MgoucXVvdGUgMC41IDExMCAwLjE5MDkKLnF1b3RlIDAuNSAxMjAgMC4xODEwCi5xdW90ZSAxLjAgODAgMC4yNjEwCi5xdW90ZSAxLjAgOTAgMC4yMzcyCi5xdW90ZSAxLjAgMTAwIDAuMjE1OAoucXVvdGUgMS4wIDExMCAwLjE5ODMKLnF1b3RlIDEuMCAxMjAgMC4xODY2Ci5xdW90ZSAyLjAgODAgMC4yNDk2Ci5xdW90ZSAyLjAgOTAgMC4yMzQyCi5xdW90ZSAyLjAgMTAwIDAuMjIwOAoucXVvdGUgMi4wIDExMCAwLjIwOTIKLnF1b3RlIDIuMCAxMjAgMC4xOTk4Ci5jYWxpYnJhdGUgc2x2Ci5lbmQK)**

![Two charts. Left, implied volatility against strike at 0.25 and 2 years: the dashed Heston lines miss the quote rings by up to several points, the solid lines with leverage pass through them. Right, leverage against spot at three times, falling from between 1.2 and 1.5 at spot 80 to between 0.85 and 1 at 120.](calibrate_slv.png)

The dashed lines are the Heston model alone. Multiplying its volatility by L(t, S) moves every smile onto its quotes and leaves the way variance moves as it was. Where L is above 1 the model alone had too little volatility.

The variance keeps the `v0 kappa theta xi rho` of the `.model heston` card; only L is fitted. In the page, the buttons above the plot show the residuals, the local volatility and the leverage in 3D.

```text
* The quotes of the Heston example, under a Heston model that does not fit them: leverage L(t, S) on its volatility makes up the rest.
.model heston S0=100 r=0.02 q=0.01 v0=0.04 kappa=1.5 theta=0.05 xi=0.3 rho=-0.3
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
.calibrate slv
.end
```

In the terminal: `.venv/bin/python src/ofinance.py examples/files/calibrate_slv/calibrate_slv.deck`

[All examples](../../README.md)
