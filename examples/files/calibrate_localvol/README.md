# Local volatility fit

Local volatility is the volatility σ(t, S) that a price has at each time and level. Here a mesh of it is fitted to 28 quotes at four expiries.

**[Open it in your browser](https://tjamescouch.github.io/ofinance/#deck=KiBTeW50aGV0aWMgcXVvdGVzLCBtYWRlIGZyb20gYSBrbm93biBsb2NhbCB2b2xhdGlsaXR5OiBhIHNrZXcgdGhhdCBmYWRlcyB3aXRoIHRpbWUgb3ZlciBhIGxldmVsIHRoYXQgcmlzZXMuCi5tb2RlbCBnYm0gUzA9MTAwIHI9MC4wMiBxPTAuMDEgc2lnbWE9MC4yCkFUTSAxIGNhbGwgSz0xMDAgVD0xCi5xdW90ZSAwLjIgODAgMC4yMDIwCi5xdW90ZSAwLjIgOTAgMC4xOTA0Ci5xdW90ZSAwLjIgOTUgMC4xODQyCi5xdW90ZSAwLjIgMTAwIDAuMTc3OQoucXVvdGUgMC4yIDEwNSAwLjE3MTcKLnF1b3RlIDAuMiAxMTAgMC4xNjU5Ci5xdW90ZSAwLjIgMTIwIDAuMTU1OQoucXVvdGUgMC40IDc1IDAuMjA5NwoucXVvdGUgMC40IDg1IDAuMTk5OQoucXVvdGUgMC40IDk1IDAuMTg4OAoucXVvdGUgMC40IDEwMCAwLjE4MzIKLnF1b3RlIDAuNCAxMDUgMC4xNzc2Ci5xdW90ZSAwLjQgMTE1IDAuMTY3NgoucXVvdGUgMC40IDEyNSAwLjE1OTYKLnF1b3RlIDEuMCA3MCAwLjIxNjAKLnF1b3RlIDEuMCA4MCAwLjIwODkKLnF1b3RlIDEuMCA5MCAwLjIwMDgKLnF1b3RlIDEuMCAxMDAgMC4xOTIzCi5xdW90ZSAxLjAgMTEwIDAuMTg0NAoucXVvdGUgMS4wIDEyMCAwLjE3NzcKLnF1b3RlIDEuMCAxMzUgMC4xNzAxCi5xdW90ZSAyLjAgNjAgMC4yMTk3Ci5xdW90ZSAyLjAgNzUgMC4yMTI5Ci5xdW90ZSAyLjAgOTAgMC4yMDUwCi5xdW90ZSAyLjAgMTAwIDAuMTk5NgoucXVvdGUgMi4wIDExNSAwLjE5MjQKLnF1b3RlIDIuMCAxMzAgMC4xODY5Ci5xdW90ZSAyLjAgMTUwIDAuMTgxOQouY2FsaWJyYXRlIGxvY2Fsdm9sCi5lbmQK)**

![Two charts. Left, implied volatility against strike for expiries of 0.2, 0.4, 1 and 2 years, every quote ring on its fitted line. Right, fitted local volatility against spot at three times: rings on the known curves inside the quoted strikes, drifting off them beyond.](calibrate_localvol.png)

The quotes were made from a surface that is known, by QuantLib, and rounded to 0.01 volatility points. On the right the fitted mesh is compared with that surface. It follows it where there are quotes. Past the outer strikes nothing pins it down, so it runs on smoothly instead of finding the truth.

`noise=1` is the default: quotes are trusted to about 1 basis point, and what is left free is settled by smoothness. Raise it when quotes are rough. In the page, the buttons above the plot show the residuals and the mesh in 3D.

```text
* Synthetic quotes, made from a known local volatility: a skew that fades with time over a level that rises.
.model gbm S0=100 r=0.02 q=0.01 sigma=0.2
ATM 1 call K=100 T=1
.quote 0.2 80 0.2020
.quote 0.2 90 0.1904
.quote 0.2 95 0.1842
.quote 0.2 100 0.1779
.quote 0.2 105 0.1717
.quote 0.2 110 0.1659
.quote 0.2 120 0.1559
.quote 0.4 75 0.2097
.quote 0.4 85 0.1999
.quote 0.4 95 0.1888
.quote 0.4 100 0.1832
.quote 0.4 105 0.1776
.quote 0.4 115 0.1676
.quote 0.4 125 0.1596
.quote 1.0 70 0.2160
.quote 1.0 80 0.2089
.quote 1.0 90 0.2008
.quote 1.0 100 0.1923
.quote 1.0 110 0.1844
.quote 1.0 120 0.1777
.quote 1.0 135 0.1701
.quote 2.0 60 0.2197
.quote 2.0 75 0.2129
.quote 2.0 90 0.2050
.quote 2.0 100 0.1996
.quote 2.0 115 0.1924
.quote 2.0 130 0.1869
.quote 2.0 150 0.1819
.calibrate localvol
.end
```

In the terminal: `.venv/bin/python src/ofinance.py examples/files/calibrate_localvol/calibrate_localvol.deck`

[All examples](../../README.md)
