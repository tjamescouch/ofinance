// The decks in the preset menu. examples/files/ holds the same text, one folder each; tests keep the two alike.
export const PRESETS = [
  ['condor', 'Iron condor', `* Iron condor: sell the middle strikes, buy the wings. Drag a strike in PAYOFF & GREEKS.
.model gbm S0=100 r=0.04 q=0.01 sigma=0.22
WING_P   1 put  K=80  T=0.5
SHORT_P -1 put  K=90  T=0.5
SHORT_C -1 call K=110 T=0.5
WING_C   1 call K=120 T=0.5
.hedge n=12,52,252 cost=0
.end
`],
  ['american_put', 'American put', `* American, Bermudan and European puts: the price of the right to exercise early.
.model gbm S0=100 r=0.06 q=0.0 sigma=0.25
AMER 1 put K=100 T=1 ex=american
BERM 1 put K=100 T=1 ex=bermudan dates=4   ; quarterly
EURO 1 put K=100 T=1
.end
`],
  ['exotics', 'Barriers and path-dependent claims', `* The knock-out dies if spot ever touches B, between the grid points too.
.model gbm S0=100 r=0.05 q=0.02 sigma=0.2
KNOCK 1 call K=100 T=1 barrier=up-out B=135
KIN   1 put  K=100 T=1 barrier=down-in B=85
ASIAN 1 asian-call K=100 T=1 obs=12
LOOK  1 lookback-put K=100 T=1
DIGI 10 digital-call K=110 T=1
.end
`],
  ['heston', 'Heston stochastic volatility', `* Heston with variance that touches zero (the Feller condition fails; see the notice).
.model heston S0=100 r=0.03 q=0.01 v0=0.04 kappa=1.5 theta=0.05 xi=0.5 rho=-0.7
ATM  1 call K=100 T=1
OTM -2 call K=115 T=1
TAIL 1 put  K=80  T=1
.end
`],
  ['sabr', 'SABR smile', `* SABR on a forward. Hagan's expansion prices it; Monte Carlo shows how far off the expansion is.
.model sabr S0=100 r=0.02 q=0.02 alpha=2.0 beta=0.5 rho=-0.35 nu=0.5
RISK_C  1 call K=110 T=1
RISK_P -1 put  K=90  T=1
.end
`],
  ['merton', 'Merton jump-diffusion', `* Rare downward jumps. The short put earns premium until one arrives: compare CVaR with sd.
.model merton S0=100 r=0.03 q=0.0 sigma=0.15 lambda=0.4 muJ=-0.2 sigmaJ=0.1
CRASH -1 put K=85 T=0.5
.end
`],
  ['kou', 'Kou double-exponential jumps', `* Jumps with exponential tails, up with probability p and down otherwise.
.model kou S0=100 r=0.03 q=0.0 sigma=0.16 lambda=1.0 p=0.35 eta1=20 eta2=12
STRAD_C 1 call K=100 T=0.5
STRAD_P 1 put  K=100 T=0.5
.end
`],
  ['cev', 'CEV local volatility', `* Volatility rises as spot falls: sigma (S/S0)^(beta-1).
.model cev S0=100 r=0.03 q=0.01 sigma=0.25 beta=0.3
PUT  1 put K=95 T=1 ex=american
OUT  1 call K=100 T=1 barrier=down-out B=80
.end
`],
  ['basket', 'Basket and exchange options', `* Two correlated assets. .corr must leave the matrix positive semidefinite.
.model basket r=0.04
.asset OIL S0=80 q=0.01 sigma=0.35 w=1
.asset GAS S0=70 q=0.0  sigma=0.45 w=1
.corr OIL GAS 0.6
SPREAD 1 exchange T=1            ; Margrabe
BSKT   1 basket-call K=150 T=1
WORST  1 worstof-call K=65 T=1
.end
`],
  ['bonds', 'Vasicek bond options', `* A mean-reverting short rate, and options on a zero-coupon bond.
.model vasicek r0=0.03 kappa=0.4 theta=0.045 sigma=0.012
ZERO  1 zcb T=5
CALL  1 bond-call K=0.87 T=1 tau=3
PUT   1 bond-put  K=0.87 T=1 tau=3
.end
`],
  ['calibrate_heston', 'Calibrate Heston to a surface', `* Synthetic quotes (made from a Heston model, rounded to 0.01 vol points), fitted by L-BFGS-B.
.model heston S0=100 r=0.02 q=0.01 v0=0.05 kappa=2 theta=0.06 xi=0.6 rho=-0.6
ATM 1 call K=100 T=1
.quote 0.25 80 0.2879
.quote 0.25 90 0.2523
.quote 0.25 100 0.2161
.quote 0.25 110 0.1887
.quote 0.25 120 0.1828
.quote 0.5 80 0.2758
.quote 0.5 90 0.2442
.quote 0.5 100 0.2142
.quote 0.5 110 0.1909
.quote 0.5 120 0.1810
.quote 1.0 80 0.2610
.quote 1.0 90 0.2372
.quote 1.0 100 0.2158
.quote 1.0 110 0.1983
.quote 1.0 120 0.1866
.quote 2.0 80 0.2496
.quote 2.0 90 0.2342
.quote 2.0 100 0.2208
.quote 2.0 110 0.2092
.quote 2.0 120 0.1998
.calibrate heston
.end
`],
  ['calibrate_svi', 'SVI slices with arbitrage', `* Synthetic quotes with a fault put in: the one-year smile lies under the six-month one near the money.
.model gbm S0=100 r=0.0 q=0.0 sigma=0.2
ATM 1 call K=100 T=1
.quote 0.5  80 0.330
.quote 0.5  90 0.290
.quote 0.5 100 0.260
.quote 0.5 110 0.245
.quote 0.5 120 0.240
.quote 1.0  80 0.240
.quote 1.0  90 0.195
.quote 1.0 100 0.165
.quote 1.0 110 0.160
.quote 1.0 120 0.170
.calibrate svi
.end
`],
  ['calibrate_localvol', 'Local volatility mesh from quotes', `* Synthetic quotes, made from a known local volatility: a skew that fades with time over a level that rises.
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
`],
  ['calibrate_slv', 'Stochastic local volatility from quotes', `* The quotes of the Heston example, under a Heston model that does not fit them: leverage L(t, S) on its volatility makes up the rest.
.model heston S0=100 r=0.02 q=0.01 v0=0.04 kappa=1.5 theta=0.05 xi=0.3 rho=-0.3
ATM 1 call K=100 T=1
.quote 0.25 80 0.2879
.quote 0.25 90 0.2523
.quote 0.25 100 0.2161
.quote 0.25 110 0.1887
.quote 0.25 120 0.1828
.quote 0.5 80 0.2758
.quote 0.5 90 0.2442
.quote 0.5 100 0.2142
.quote 0.5 110 0.1909
.quote 0.5 120 0.1810
.quote 1.0 80 0.2610
.quote 1.0 90 0.2372
.quote 1.0 100 0.2158
.quote 1.0 110 0.1983
.quote 1.0 120 0.1866
.quote 2.0 80 0.2496
.quote 2.0 90 0.2342
.quote 2.0 100 0.2208
.quote 2.0 110 0.2092
.quote 2.0 120 0.1998
.calibrate slv
.end
`],
];
