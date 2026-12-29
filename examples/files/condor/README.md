# Iron condor

Sell the 90 put and the 110 call, buy the 80 put and the 120 call. The position earns its premium while the price stays between the middle strikes, and the wings cap the loss.

**[Open it in your browser](https://tjamescouch.github.io/ofinance/#deck=KiBJcm9uIGNvbmRvcjogc2VsbCB0aGUgbWlkZGxlIHN0cmlrZXMsIGJ1eSB0aGUgd2luZ3MuIERyYWcgYSBzdHJpa2UgaW4gUEFZT0ZGICYgR1JFRUtTLgoubW9kZWwgZ2JtIFMwPTEwMCByPTAuMDQgcT0wLjAxIHNpZ21hPTAuMjIKV0lOR19QICAgMSBwdXQgIEs9ODAgIFQ9MC41ClNIT1JUX1AgLTEgcHV0ICBLPTkwICBUPTAuNQpTSE9SVF9DIC0xIGNhbGwgSz0xMTAgVD0wLjUKV0lOR19DICAgMSBjYWxsIEs9MTIwIFQ9MC41Ci5oZWRnZSBuPTEyLDUyLDI1MiBjb3N0PTAKLmVuZAo)**

![Two charts. Left, the iron condor's profit at expiry: a plateau of about 3 dollars between spot 90 and 110, falling to a loss of about 7 dollars below 80 and above 120, with today's smooth curve under it. Right, hedging error distributions that narrow as rebalancing goes from 12 to 252 times.](condor.png)

Left: profit against the spot price at expiry and today, premium included. Right: what is left after delta-hedging the position 12, 52 and 252 times. Rebalancing more often narrows the error.

Drag a strike on the payoff diagram and the prices, Greeks and hedging errors follow.

```text
* Iron condor: sell the middle strikes, buy the wings. Drag a strike in PAYOFF & GREEKS.
.model gbm S0=100 r=0.04 q=0.01 sigma=0.22
WING_P   1 put  K=80  T=0.5
SHORT_P -1 put  K=90  T=0.5
SHORT_C -1 call K=110 T=0.5
WING_C   1 call K=120 T=0.5
.hedge n=12,52,252 cost=0
.end
```

In the terminal: `.venv/bin/python src/ofinance.py examples/files/condor/condor.deck`

[All examples](../../README.md)
