# CEV

Volatility is σ(S/S₀)^(β−1). With β = 0.3 it rises as the price falls, which makes a skew with no second random factor.

**[Open it in your browser](https://tjamescouch.github.io/ofinance/#deck=KiBWb2xhdGlsaXR5IHJpc2VzIGFzIHNwb3QgZmFsbHM6IHNpZ21hIChTL1MwKV4oYmV0YS0xKS4KLm1vZGVsIGNldiBTMD0xMDAgcj0wLjAzIHE9MC4wMSBzaWdtYT0wLjI1IGJldGE9MC4zClBVVCAgMSBwdXQgSz05NSBUPTEgZXg9YW1lcmljYW4KT1VUICAxIGNhbGwgSz0xMDAgVD0xIGJhcnJpZXI9ZG93bi1vdXQgQj04MAouZW5kCg)**

![Volatility against price or strike from 60 to 150. The dashed instantaneous volatility falls from about 36 to 19 percent, the solid implied volatility from about 30 to 22 percent; both cross the flat 25 percent line at 100.](cev.png)

Dashed: the volatility while the price is at S. Solid: the implied volatility of a one-year option with strike K, about half as steep, because it averages over the prices on the way there.

The deck holds an American put and a down-and-out call, both priced by PDE and by Monte Carlo.

```text
* Volatility rises as spot falls: sigma (S/S0)^(beta-1).
.model cev S0=100 r=0.03 q=0.01 sigma=0.25 beta=0.3
PUT  1 put K=95 T=1 ex=american
OUT  1 call K=100 T=1 barrier=down-out B=80
.end
```

In the terminal: `.venv/bin/python src/ofinance.py examples/files/cev/cev.deck`

[All examples](../../README.md)
