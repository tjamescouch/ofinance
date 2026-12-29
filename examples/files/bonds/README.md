# Bonds

Under Vasicek's model the short rate wanders around a long-run level of 4.5%. The deck holds a five-year zero-coupon bond, and a call and a put on one.

**[Open it in your browser](https://tjamescouch.github.io/ofinance/#deck=KiBBIG1lYW4tcmV2ZXJ0aW5nIHNob3J0IHJhdGUsIGFuZCBvcHRpb25zIG9uIGEgemVyby1jb3Vwb24gYm9uZC4KLm1vZGVsIHZhc2ljZWsgcjA9MC4wMyBrYXBwYT0wLjQgdGhldGE9MC4wNDUgc2lnbWE9MC4wMTIKWkVSTyAgMSB6Y2IgVD01CkNBTEwgIDEgYm9uZC1jYWxsIEs9MC44NyBUPTEgdGF1PTMKUFVUICAgMSBib25kLXB1dCAgSz0wLjg3IFQ9MSB0YXU9MwouZW5kCg)**

![Left, simulated short rates over five years starting at 3 percent, inside widening bands, with a dashed line at 4.5 percent. Right, zero-coupon yield curves to 15 years for starting rates of 7, 3 and 1 percent, drawing together near 4 to 5 percent.](bonds.png)

Left: simulated short rates from 3%, with the bands that hold half and nine tenths of them. Right: the yield curve the model gives for three starting rates.

CIR and Hull–White models take the same claims.

```text
* A mean-reverting short rate, and options on a zero-coupon bond.
.model vasicek r0=0.03 kappa=0.4 theta=0.045 sigma=0.012
ZERO  1 zcb T=5
CALL  1 bond-call K=0.87 T=1 tau=3
PUT   1 bond-put  K=0.87 T=1 tau=3
.end
```

In the terminal: `.venv/bin/python src/ofinance.py examples/files/bonds/bonds.deck`

[All examples](../../README.md)
