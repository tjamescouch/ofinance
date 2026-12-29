# Merton jumps

Prices diffuse quietly, and about once in two and a half years they jump down by some 20%. The deck sells one put with strike 85.

**[Open it in your browser](https://tjamescouch.github.io/ofinance/#deck=KiBSYXJlIGRvd253YXJkIGp1bXBzLiBUaGUgc2hvcnQgcHV0IGVhcm5zIHByZW1pdW0gdW50aWwgb25lIGFycml2ZXM6IGNvbXBhcmUgQ1ZhUiB3aXRoIHNkLgoubW9kZWwgbWVydG9uIFMwPTEwMCByPTAuMDMgcT0wLjAgc2lnbWE9MC4xNSBsYW1iZGE9MC40IG11Sj0tMC4yIHNpZ21hSj0wLjEKQ1JBU0ggLTEgcHV0IEs9ODUgVD0wLjUKLmVuZAo)**

![Histogram of the short put's profit on a log scale. A tall bar near plus 1 dollar holds most paths; a long tail of losses runs to beyond minus 40 dollars. Dashed lines mark where the worst 1 percent begins, minus 19.4, and its average, minus 25.0.](merton.png)

The seller's profit, with the share of paths on a log scale. Most paths keep the $1.02 premium. The worst 1% (light bars) begin with a loss near $19 and average $25.

The page shows the 99% VaR and CVaR under its price table.

```text
* Rare downward jumps. The short put earns premium until one arrives: compare CVaR with sd.
.model merton S0=100 r=0.03 q=0.0 sigma=0.15 lambda=0.4 muJ=-0.2 sigmaJ=0.1
CRASH -1 put K=85 T=0.5
.end
```

In the terminal: `.venv/bin/python src/ofinance.py examples/files/merton/merton.deck`

[All examples](../../README.md)
