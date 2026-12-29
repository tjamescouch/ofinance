# SABR

SABR prices usually come from Hagan's expansion, which is approximate. Here Monte Carlo prices the same options without it.

**[Open it in your browser](https://tjamescouch.github.io/ofinance/#deck=KiBTQUJSIG9uIGEgZm9yd2FyZC4gSGFnYW4ncyBleHBhbnNpb24gcHJpY2VzIGl0OyBNb250ZSBDYXJsbyBzaG93cyBob3cgZmFyIG9mZiB0aGUgZXhwYW5zaW9uIGlzLgoubW9kZWwgc2FiciBTMD0xMDAgcj0wLjAyIHE9MC4wMiBhbHBoYT0yLjAgYmV0YT0wLjUgcmhvPS0wLjM1IG51PTAuNQpSSVNLX0MgIDEgY2FsbCBLPTExMCBUPTEKUklTS19QIC0xIHB1dCAgSz05MCAgVD0xCi5lbmQK)**

![Two stacked charts against strike from 60 to 150. Top, implied volatility falls from about 30 to 18 percent, with Monte Carlo rings on Hagan's curve. Bottom, the gap between them falls from about 24 basis points at strike 60 to nearly zero above 100, with error bars.](sabr.png)

Top: both smiles. Bottom: Hagan's volatility less the simulated one, in basis points, with 95% intervals. The formula is close near the money and more than 20 bp too high at the lowest strikes.

Barriers and lookbacks work under SABR too, by Monte Carlo.

```text
* SABR on a forward. Hagan's expansion prices it; Monte Carlo shows how far off the expansion is.
.model sabr S0=100 r=0.02 q=0.02 alpha=2.0 beta=0.5 rho=-0.35 nu=0.5
RISK_C  1 call K=110 T=1
RISK_P -1 put  K=90  T=1
.end
```

In the terminal: `.venv/bin/python src/ofinance.py examples/files/sabr/sabr.deck`

[All examples](../../README.md)
