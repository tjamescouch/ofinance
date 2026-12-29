# Kou jumps

Jumps with double-exponential sizes: up with probability 0.35, down otherwise, once a year on average. The deck holds a straddle.

**[Open it in your browser](https://tjamescouch.github.io/ofinance/#deck=KiBKdW1wcyB3aXRoIGV4cG9uZW50aWFsIHRhaWxzLCB1cCB3aXRoIHByb2JhYmlsaXR5IHAgYW5kIGRvd24gb3RoZXJ3aXNlLgoubW9kZWwga291IFMwPTEwMCByPTAuMDMgcT0wLjAgc2lnbWE9MC4xNiBsYW1iZGE9MS4wIHA9MC4zNSBldGExPTIwIGV0YTI9MTIKU1RSQURfQyAxIGNhbGwgSz0xMDAgVD0wLjUKU1RSQURfUCAxIHB1dCAgSz0xMDAgVD0wLjUKLmVuZAo)**

![Density of six-month log returns on a log scale. Simulated rings lie on the solid Kou curve, whose left tail is almost straight; the dashed normal curve with the same variance falls away far below it beyond minus 0.4.](kou.png)

The density of the six-month log return on a log scale. The simulated rings follow the Fourier curve. Exponential jumps make its left tail nearly straight, far above a normal of the same variance.

The simulation draws the jumps one by one; the Fourier integral never does. Their agreement checks both.

```text
* Jumps with exponential tails, up with probability p and down otherwise.
.model kou S0=100 r=0.03 q=0.0 sigma=0.16 lambda=1.0 p=0.35 eta1=20 eta2=12
STRAD_C 1 call K=100 T=0.5
STRAD_P 1 put  K=100 T=0.5
.end
```

In the terminal: `.venv/bin/python src/ofinance.py examples/files/kou/kou.deck`

[All examples](../../README.md)
