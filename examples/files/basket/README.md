# Basket

Three options on oil and gas prices with correlation 0.6: swap one for the other, a call on their sum, and a call on the worse of the two.

**[Open it in your browser](https://tjamescouch.github.io/ofinance/#deck=KiBUd28gY29ycmVsYXRlZCBhc3NldHMuIC5jb3JyIG11c3QgbGVhdmUgdGhlIG1hdHJpeCBwb3NpdGl2ZSBzZW1pZGVmaW5pdGUuCi5tb2RlbCBiYXNrZXQgcj0wLjA0Ci5hc3NldCBPSUwgUzA9ODAgcT0wLjAxIHNpZ21hPTAuMzUgdz0xCi5hc3NldCBHQVMgUzA9NzAgcT0wLjAgIHNpZ21hPTAuNDUgdz0xCi5jb3JyIE9JTCBHQVMgMC42ClNQUkVBRCAxIGV4Y2hhbmdlIFQ9MSAgICAgICAgICAgIDsgTWFyZ3JhYmUKQlNLVCAgIDEgYmFza2V0LWNhbGwgSz0xNTAgVD0xCldPUlNUICAxIHdvcnN0b2YtY2FsbCBLPTY1IFQ9MQouZW5kCg)**

![Left, a scatter of simulated oil and gas prices after one year, stretched along the diagonal. Right, option values against correlation: the exchange option falls from about 28 to 11 dollars, the basket call rises from 9 to 25 and the worst-of call from 1 to 15.](basket.png)

Left: simulated prices after a year. Right: each option's value as the correlation changes. The exchange option gains when the two move apart, the other two when they move together.

The exchange option has a closed form (Margrabe's), which the simulation is checked against.

```text
* Two correlated assets. .corr must leave the matrix positive semidefinite.
.model basket r=0.04
.asset OIL S0=80 q=0.01 sigma=0.35 w=1
.asset GAS S0=70 q=0.0  sigma=0.45 w=1
.corr OIL GAS 0.6
SPREAD 1 exchange T=1            ; Margrabe
BSKT   1 basket-call K=150 T=1
WORST  1 worstof-call K=65 T=1
.end
```

In the terminal: `.venv/bin/python src/ofinance.py examples/files/basket/basket.deck`

[All examples](../../README.md)
