# Heston

Stochastic variance, correlated with the price at −0.7. The Feller condition fails here, so the variance can reach zero.

**[Open it in your browser](https://tjamescouch.github.io/ofinance/#deck=KiBIZXN0b24gd2l0aCB2YXJpYW5jZSB0aGF0IHRvdWNoZXMgemVybyAodGhlIEZlbGxlciBjb25kaXRpb24gZmFpbHM7IHNlZSB0aGUgbm90aWNlKS4KLm1vZGVsIGhlc3RvbiBTMD0xMDAgcj0wLjAzIHE9MC4wMSB2MD0wLjA0IGthcHBhPTEuNSB0aGV0YT0wLjA1IHhpPTAuNSByaG89LTAuNwpBVE0gIDEgY2FsbCBLPTEwMCBUPTEKT1RNIC0yIGNhbGwgSz0xMTUgVD0xClRBSUwgMSBwdXQgIEs9ODAgIFQ9MQouZW5kCg)**

![Left, a fan of simulated prices spreading from 100 over one year, brightest in the middle. Right, the density at one year on the same price axis: the Fokker–Planck curve follows the simulated histogram, peaks near 110 and has a long lower tail that the dashed lognormal lacks.](heston.png)

Left: 65,536 simulated paths, brighter where more of them pass. Right: their histogram after a year, under the density from the Fokker–Planck equation. A lognormal of the same log variance (dashed) misses the long lower tail and the peak.

The page draws the same picture on the GPU, and redraws it as you change the model.

```text
* Heston with variance that touches zero (the Feller condition fails; see the notice).
.model heston S0=100 r=0.03 q=0.01 v0=0.04 kappa=1.5 theta=0.05 xi=0.5 rho=-0.7
ATM  1 call K=100 T=1
OTM -2 call K=115 T=1
TAIL 1 put  K=80  T=1
.end
```

In the terminal: `.venv/bin/python src/ofinance.py examples/files/heston/heston.deck`

[All examples](../../README.md)
