# Exotic payoffs

A knock-out call, a knock-in put, an Asian call, a lookback put and ten digital calls, on one asset.

**[Open it in your browser](https://tjamescouch.github.io/ofinance/#deck=KiBUaGUga25vY2stb3V0IGRpZXMgaWYgc3BvdCBldmVyIHRvdWNoZXMgQiwgYmV0d2VlbiB0aGUgZ3JpZCBwb2ludHMgdG9vLgoubW9kZWwgZ2JtIFMwPTEwMCByPTAuMDUgcT0wLjAyIHNpZ21hPTAuMgpLTk9DSyAxIGNhbGwgSz0xMDAgVD0xIGJhcnJpZXI9dXAtb3V0IEI9MTM1CktJTiAgIDEgcHV0ICBLPTEwMCBUPTEgYmFycmllcj1kb3duLWluIEI9ODUKQVNJQU4gMSBhc2lhbi1jYWxsIEs9MTAwIFQ9MSBvYnM9MTIKTE9PSyAgMSBsb29rYmFjay1wdXQgSz0xMDAgVD0xCkRJR0kgMTAgZGlnaXRhbC1jYWxsIEs9MTEwIFQ9MQouZW5kCg)**

![Two charts. Left, simulated price paths over a year, with crosses where some touch the barrier at 135. Right, the plain call rises steadily with spot, while the knock-out call peaks below 5 dollars near spot 108 and falls to zero at 135.](exotics.png)

Left: simulated paths against the knock-out's barrier at 135; the crosses mark where a path kills the option. Right: near the barrier the knock-out loses value as the price rises, while the plain call keeps gaining.

The barrier is watched continuously: a crossing between two time steps counts too.

```text
* The knock-out dies if spot ever touches B, between the grid points too.
.model gbm S0=100 r=0.05 q=0.02 sigma=0.2
KNOCK 1 call K=100 T=1 barrier=up-out B=135
KIN   1 put  K=100 T=1 barrier=down-in B=85
ASIAN 1 asian-call K=100 T=1 obs=12
LOOK  1 lookback-put K=100 T=1
DIGI 10 digital-call K=110 T=1
.end
```

In the terminal: `.venv/bin/python src/ofinance.py examples/files/exotics/exotics.deck`

[All examples](../../README.md)
