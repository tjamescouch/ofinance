# American put

The same put with three rights: exercise at any time, on four quarterly dates, or only at expiry. At a spot of 100 they are worth 7.66, 7.49 and 7.02.

**[Open it in your browser](https://tjamescouch.github.io/ofinance/#deck=KiBBbWVyaWNhbiwgQmVybXVkYW4gYW5kIEV1cm9wZWFuIHB1dHM6IHRoZSBwcmljZSBvZiB0aGUgcmlnaHQgdG8gZXhlcmNpc2UgZWFybHkuCi5tb2RlbCBnYm0gUzA9MTAwIHI9MC4wNiBxPTAuMCBzaWdtYT0wLjI1CkFNRVIgMSBwdXQgSz0xMDAgVD0xIGV4PWFtZXJpY2FuCkJFUk0gMSBwdXQgSz0xMDAgVD0xIGV4PWJlcm11ZGFuIGRhdGVzPTQgICA7IHF1YXJ0ZXJseQpFVVJPIDEgcHV0IEs9MTAwIFQ9MQouZW5kCg)**

![Two stacked charts against spot price from 60 to 140. Top, the American put lies above the European put and meets the exercise-now line near spot 77. Bottom, the early-exercise premium falls from over 5 dollars at spot 60 to almost nothing at 140, with quarterly exercise a little lower.](american_put.png)

Top: the American put never falls below what exercising now pays; the European one does. Bottom: the premium for early exercise, which grows as the put goes deeper into the money.

The premium comes from interest: with `r=0` it vanishes.

```text
* American, Bermudan and European puts: the price of the right to exercise early.
.model gbm S0=100 r=0.06 q=0.0 sigma=0.25
AMER 1 put K=100 T=1 ex=american
BERM 1 put K=100 T=1 ex=bermudan dates=4   ; quarterly
EURO 1 put K=100 T=1
.end
```

In the terminal: `.venv/bin/python src/ofinance.py examples/files/american_put/american_put.deck`

[All examples](../../README.md)
