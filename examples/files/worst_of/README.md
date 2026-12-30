# Worst-of

Three notes on four correlated shares. `NOTE` ends early, with its coupon, once every share is at or above 100 on a date, and loses with the worst share if that one ends below 50. `WORST` is a put on the worst share that its holder may exercise each quarter. `RANGE` pays for every month-end with all four shares between 70 and 150, and its issuer may repay it on any coupon date.

**[Open it in your browser](https://tjamescouch.github.io/ofinance/#deck=KiBGb3VyIGNvcnJlbGF0ZWQgc2hhcmVzLiBUaGUgaXNzdWVyIG1heSBzdG9wIFJBTkdFIGFuZCB0aGUgaG9sZGVyIG1heSBzdG9wIFdPUlNUOiBzZWUgdGhlaXIgbG93ZXIgYW5kIHVwcGVyIGJvdW5kcy4KLm1vZGVsIGJhc2tldCByPTAuMDQKLmFzc2V0IE9JTCAgUzA9MTAwIHE9MC4wMyBzaWdtYT0wLjI2Ci5hc3NldCBCQU5LIFMwPTEwMCBxPTAuMDQgc2lnbWE9MC4yMgouYXNzZXQgQ0hJUCBTMD0xMDAgcT0wLjAgIHNpZ21hPTAuMzAKLmFzc2V0IEZPT0QgUzA9MTAwIHE9MC4wMiBzaWdtYT0wLjE2Ci5jb3JyIE9JTCBCQU5LIDAuNQouY29yciBPSUwgQ0hJUCAwLjMKLmNvcnIgQkFOSyBDSElQIDAuNQouY29yciBCQU5LIEZPT0QgMC40Ci5jb3JyIENISVAgRk9PRCAwLjMKTk9URSAgIDEgYXV0b2NhbGwgVD0zIGRhdGVzPTYgSz0xMDAgdHJpZ2dlcj0xMDAgcHJvdGVjdD01MCBjb3Vwb249MC4xOApXT1JTVCAtMSB3b3JzdG9mLXB1dCBLPTEwMCBUPTEgZXg9YmVybXVkYW4gZGF0ZXM9NApSQU5HRSAgMSByYW5nZS1hY2NydWFsIFQ9MiBvYnM9MjQgZGF0ZXM9OCBsbz03MCBoaT0xNTAgY291cG9uPTAuMDkgZXg9YmVybXVkYW4KLmVuZAo)**

![Left, the worst-of put's lower and upper bounds, about 1 percent apart, fall together from about 21 to 16 dollars as every correlation is scaled from 0 to 1.6 times this deck's. Right, a four by four table of its cross-gammas in thousandths: about 11 on the diagonal, and between minus 1.8 and minus 3.5 off it.](worst_of.png)

Left: `WORST` is worth something between the two lines. The lower one is what a fitted exercise rule earns; the upper one is a bound that no rule can beat. Right: how the Delta in one share moves with the price of another. The negative numbers off the diagonal mean that a rise in one share makes another more likely to be the worst.

In the page, the table under the diagram gives both bounds, and pressing a leg shows its Greeks for every share and pair.

```text
* Four correlated shares. The issuer may stop RANGE and the holder may stop WORST: see their lower and upper bounds.
.model basket r=0.04
.asset OIL  S0=100 q=0.03 sigma=0.26
.asset BANK S0=100 q=0.04 sigma=0.22
.asset CHIP S0=100 q=0.0  sigma=0.30
.asset FOOD S0=100 q=0.02 sigma=0.16
.corr OIL BANK 0.5
.corr OIL CHIP 0.3
.corr BANK CHIP 0.5
.corr BANK FOOD 0.4
.corr CHIP FOOD 0.3
NOTE   1 autocall T=3 dates=6 K=100 trigger=100 protect=50 coupon=0.18
WORST -1 worstof-put K=100 T=1 ex=bermudan dates=4
RANGE  1 range-accrual T=2 obs=24 dates=8 lo=70 hi=150 coupon=0.09 ex=bermudan
.end
```

In the terminal: `.venv/bin/python src/ofinance.py examples/files/worst_of/worst_of.deck`

[All examples](../../README.md)
