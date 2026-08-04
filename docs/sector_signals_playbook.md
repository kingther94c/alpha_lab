# Sector Signals Playbook

**Purpose.** A comprehensive, evidence-graded catalog of signals that drive relative performance of the
11 S&P sector ETFs — plus, inside tech, **software (IGV) vs semiconductors (SOXX)**. Backtestable signals
carry in-repo empirical numbers; news/judgment signals carry a daily reading recipe. The playbook is the
source document for generating **daily Claude cowork tasks** (see [Part 6](#part-6--generating-daily-cowork-tasks)).

**Status**: living document. Built 2026-08-04 from a 5-track idea sweep + an in-repo backtest battery
(`sector_signal_battery.py`, results summarized in Part 1). Update when a signal's evidence changes.

---

## Universe

| Sector | ETF | Satellite / purer plays |
|---|---|---|
| Technology | XLK | IGV (software), SOXX/SMH (semis) |
| Financials | XLF | KRE/KBE (banks — purer NIM play) |
| Health care | XLV | IBB (biotech), IHF (providers) |
| Energy | XLE | XOP (E&P, higher beta), OIH (services) |
| Industrials | XLI | IYT/XTN (transports), ITA (defense) |
| Cons. discretionary | XLY | XHB/ITB (homebuilders), XRT (retail) |
| Cons. staples | XLP | — |
| Utilities | XLU | VST/CEG-type IPPs = AI-power sleeve |
| Materials | XLB | GDX (gold miners), COPX (copper) |
| Real estate | XLRE (2015-) | IYR (longer history) |
| Communications | XLC (2018-) | — |

Reference instruments: SPY, RSP (equal weight), HYG/LQD/IEF (credit/duration), GLD, ^VIX, ^VIX3M.

**Signal ID convention**: `M-` macro/rates/FX/commodities/credit · `T-` price/technical/seasonality ·
`F-` flows/positioning/sentiment · `E-` events/news/calendar · `X-` IGV-vs-SOXX deep dive.

---

## Part 1 — In-repo empirical evidence (backtested here)

Method: daily adjusted closes 1999-01→2026-08 (yfinance), FRED macro series; sector returns measured
**relative to SPY**; univariate OLS / conditional means. Two evidence classes are kept strictly separate:

- **Diagnostic (same-day co-movement)** — quantifies *who moves how much when X happens*. Not a
  standalone trading rule (the move happens the same day), but the backbone for news-reaction tasks:
  when a macro shock hits intraday, this table says what the sector map should be doing.
- **Predictive (signal at month-end → next-month return)** — honest and mostly humbling; the few
  survivors are graded A/B below.

Data limits: XLRE from 2015, XLC from 2018, credit proxy (HYG/LQD) from 2007, broad USD from 2006.
FRED gotcha: `fredgraph.csv` truncates ICE BofA OAS series (~2y window) — use HYG/LQD price ratio for
backtests, OAS only for current-level reads.

### 1.1 Same-day macro sensitivity map (rel-to-SPY, bp per unit shock)

Full sample (1999–2026). Units: per **+10bp** for rates/curve, per **+1%** for USD/oil/VIX, per
**+1% LQD-over-HYG day** for credit stress. Bold = |t| ≥ 3.

| | Δ10y +10bp | Δreal10 +10bp | Δ2s10s +10bp | USD +1% | Oil +1% | Credit stress +1% | VIX +1% |
|---|---|---|---|---|---|---|---|
| XLK | **+11** | **+5** | −5 | +2 | −0 | +0 | **−2.2** |
| XLF | **+27** | **+25** | +8 | **−13** | +0 | **−45** | **−2.1** |
| XLV | **−20** | **−6** | −5 | **+39** | **−2** | **+30** | **+2.9** |
| XLE | **+26** | +1 | **+28** | **−60** | **+7.7** | **−33** | +0 |
| XLI | **+9** | **+6** | **+8** | **−14** | −0 | **−9** | +0.1 |
| XLY | −2 | −1 | −4 | −1 | **−1** | −1 | **−0.6** |
| XLP | **−33** | **−10** | −6 | **+47** | **−2** | **+48** | **+5.4** |
| XLU | **−42** | **−32** | **−16** | **+28** | **−1** | **+46** | **+5.2** |
| XLB | **+7** | −1 | **+14** | **−56** | **+1** | **−14** | −0.1 |
| XLRE | **−51** | **−41** | −14 | −14 | −0 | **+35** | **+2.9** |
| XLC | −8 | −4 | +1 | +7 | −0 | +6 | +0.2 |
| IGV | **+9** | +3 | −4 | −1 | −0 | −1 | **−1.8** |
| SOXX | **+29** | **+12** | +5 | **−34** | +1 | **−20** | **−4.8** |

Reading: e.g. a +10bp 10y day sees XLRE ~51bp *below* SPY and XLF ~27bp *above*; a +1% oil day sees
XLE ~+7.7bp/1% (t=23 — the single tightest macro-sector link in the panel).

**Regime shift (last 5y vs full sample)** — the important differences:
- **XLK/IGV rate-sign flip**: full-sample tech is *positively* rate-correlated (rates up = growth
  optimism); since 2021 XLK β→0 and IGV → **−10bp/10bp** — the long-duration discount-rate era.
  SOXX's USD beta doubled to **−97bp/1%** and credit beta to **−86bp/1%** (AI-cycle high-beta).
- XLE's rate beta jumped to +51 (inflation-shock era co-movement).
- Defensive credit betas roughly doubled (XLU +99, XLP +82 per 1% stress day).

### 1.2 Shock-day conditional map (same-day, rel-to-SPY, mean bp)

| Shock day (n) | Biggest losers | Biggest winners |
|---|---|---|
| 10y +10bp+ (316) | XLRE −79, XLU −53, XLP −42 | SOXX +46, XLF +39, XLK +22 |
| 10y −10bp (272) | XLF −52, XLE −41, SOXX −29 | XLP +49, XLU +44, XLRE +43 |
| Oil +3% (592) | XLP −26, XLV −25, XLY −17 | **XLE +126**, XLB +20, SOXX +12 |
| Oil −3% (594) | **XLE −132**, XLB −18 | XLP +37, XLV +27, XLU +24 |
| USD +0.5% (302) | XLE −50, XLB −42, XLF −27 | XLP +46, XLV +35, XLU +23 |
| Credit stress ≥0.5% (654) | XLF −46, XLE −38, SOXX −35 | XLU +63, XLP +57, XLRE +48 |
| VIX +15% (223) | SOXX −79, XLF −47, XLK −32 | **XLP +115, XLU +108**, XLV +65 |

### 1.3 Predictive scorecard (month-end signal → next-month return)

Graded honestly. **A = trade-worthy edge, B = usable tilt/conditioner, C = weak-but-right-sign, D = dead.**

| Grade | Signal | Result (in-repo) |
|---|---|---|
| **A** | Semis lead the market: SOXX 3M rel strength > 0 → SPY next month | **+1.32%/mo vs +0.30%** (t=4.6, n=297). Overlaps market momentum — still the best single risk-on/off dial here. |
| **A−** | Rates trend → IGV−SOXX: 10y up over past month → next-month spread | **−1.42%/mo** (vs +0.47% when rates fell; t=−2.5). Rising-rate months are followed by software underperforming semis. |
| **B** | Credit thermometer: HYG>LQD last month → cyclicals-minus-defensives | +0.29%/mo vs −0.23%. Right sign, modest t — a regime dial, not a trade. |
| **B** | 200dma trend filter | Return premium ≈ nil (0.84 vs 0.79%/mo) but **vol 4.4% vs 7.4%** — pure risk reduction. Use as gate, not alpha. |
| **B** | VIX>25 at month-end → next month **cyclicals beat defensives** +0.53%/mo | Contrarian: buying defensives *after* a spike is late. Defensives' edge is same-day (see 1.2), not next-month. |
| **C** | Oil 3M momentum > 0 → XLE rel next month | +0.36%/mo vs −0.14% (t=0.9). Right sign, weak. |
| **C** | Curve steepening 3M → XLF | +0.03 vs −0.26%/mo. Barely there; use KRE for the pure trade. |
| **D** | Sector momentum 12-1 (L3/S3 monthly) | **Sharpe 0.04** full sample; 0.22 since 2018. Far below literature (~0.3-0.5) on this 11-ETF universe. |
| **D** | 1M sector reversal (and its mirror, 1M continuation) | Sharpe −0.01. Dead at ETF level despite Moskowitz-Grinblatt-era evidence. |
| **D** | 10y 1M change → next-month XLU / XLRE / XLF rel | ~0. Rate moves are priced same-day; don't chase the month after. |
| **D** | USD 3M momentum → XLB | Wrong sign, insignificant. |

**Big honest conclusion**: sector-level *price* anomalies are mostly arbitraged. The durable value is
(1) the same-day sensitivity map for reacting to and interpreting shocks, (2) the two A-grades,
(3) event/news signals that never make it into daily bars (Parts E/X below).

### 1.4 Seasonality (calendar-month mean rel-to-SPY, |t|≥1.7 only)

| Ticker | Notable months |
|---|---|
| XLI | Nov +1.1% (t=2.7) |
| XLU | Nov −1.6% (t=−1.8) |
| XLB | Feb +1.6% (t=2.0), Sep −1.2%, Nov +1.2% |
| XLRE | Sep −1.7% (t=−2.8) |
| XLC | Jan +2.5% (t=2.5) |
| IGV | Oct +2.1% (t=1.9) |
| SOXX | **Feb +2.2%, May +3.6% (t=2.7), Nov +2.4%** |
| IGV−SOXX | **Feb −2.9% (t=−3.8), May −2.1% (t=−2.3)** — semis seasonally beat software in Feb & May (earnings-season structure) |

~25 obs per cell — treat as tiebreakers, never primary signals.

### 1.5 IGV vs SOXX — empirical profile

- Monthly spread: mean −0.46%, vol 6.07%, **mean |spread| 4.22%/mo** — a big, liquid intra-tech RV market.
- Daily correlation: 0.76 full sample → **0.45 last 2y** (the pair has decoupled; the relative trade
  carries more idiosyncratic signal now than at any point since 2001).
- Ratio 3M momentum: no significant edge either direction.
- Best predictor found: **trailing rate trend** (A− above). Credit risk-on months also tilt next month
  toward SOXX (spread −1.02%/mo after HYG>LQD months, t=−1.8).
- Same-day character: SOXX is the high-beta leg (VIX beta −4.8 vs IGV −1.8; USD −34 vs −1;
  credit −20 vs −1). IGV outperforms SOXX on stress days; SOXX outperforms on rate-spike and risk-on days.

---

## Part 2 — Macro / rates / FX / commodities / credit signals (M)

*Curator's note: same-day sector effects below are corroborated by the in-repo sensitivity map (§1.1–1.2)
— cross-checks flagged inline as **In-repo**. The big lesson from §1.3 applies to the whole family:
macro moves reprice sectors same-day; chasing them the following month adds nothing. Use these to
interpret and react on the day, and to set regime tilts, not as next-month timing rules.*

### [M-01] 10-year Treasury yield — level and speed of change
- **Mechanism**: The 10y is the discount rate for long-duration cash flows and the competing yield for bond-proxy dividend payers.
- **Sectors & direction**: 10y ↑ fast → XLU, XLRE, XLP underperform; XLF outperforms. 10y ↓ → mirror. Within tech: IGV hit harder than SOXX on discount-rate-driven moves (post-2021 regime).
- **Magnitude**: **In-repo**: per +10bp day, XLRE −51bp, XLU −42bp, XLP −33bp vs SPY; XLF +27bp, SOXX +29bp (full sample). On +10bp+ days: XLRE −79bp, XLU −53bp vs SOXX +46bp, XLF +39bp. Equity-duration framing: XLU ≈ −4%/100bp rel.
- **Horizon**: same-day through weeks; strongest over 1–20 sessions.
- **Data**: FRED `DGS10` (1-day lag); real-time yfinance `^TNX` (÷10).
- **Backtestable**: daily-data-yes (diagnostic); predictive next-month version is dead (§1.3 grade D).
- **Daily check**: Δ10y 1d/5d/20d; flag |Δ20d| > 40bp as "fast regime"; on fast days apply the §1.1 map.
- **Caveats**: Sign of equity-rates correlation flips by regime (deflation-scare vs inflation era) — condition on real-vs-breakeven decomposition (M-02/M-04). **In-repo**: XLK's rate beta was *positive* full-sample, ~0 last 5y; IGV turned negative — don't use pre-2021 intuition for tech.

### [M-02] 10-year real rate (TIPS yield)
- **Mechanism**: Cleanest discount-rate shock — strips the inflation component. The 2022 growth derating was overwhelmingly a real-rate event (10y real −1.1% → +1.7%).
- **Sectors & direction**: Real yield ↑ → XLK/XLC/XLY growth and XLU/XLRE underperform; IGV underperforms SOXX; gold miners fall. Real ↓ → reverse.
- **Magnitude**: **In-repo**: per +10bp real-rate day, XLRE −41bp, XLU −32bp vs SPY; XLF +25bp. IGV−SOXX spread −9bp/10bp (t=−2.8). 2022 benchmark: real +280bp; IGV −36%, XLK −28% vs SPY −19%.
- **Horizon**: same-day to months.
- **Data**: FRED `DFII10`.
- **Backtestable**: daily-data-yes.
- **Daily check**: ΔDFII10 1d/20d; decompose Δnominal = Δreal + ΔBE; label day "real-rate-driven" if |Δreal| > |ΔBE| → expect IGV<SOXX, XLK<SPY.
- **Caveats**: TIPS liquidity premium blows out in stress (Mar 2020); 1-day FRED lag.

### [M-03] 2s10s yield-curve slope
- **Mechanism**: Steeper curve widens bank NIMs and signals early-cycle reflation; deep inversion = late cycle.
- **Sectors & direction**: Bull-steepening → KRE/XLF outperform, XLU/XLRE fine; bear-steepening → XLF up but XLU/XLRE hammered. Sustained inversion → defensives lead over following 12m.
- **Magnitude**: KRE−SPY beta ≈ +1.5–3 per 100bp steepening; XLF diluted to +0.5–1. **In-repo**: XLE has the biggest curve beta (+28bp/10bp — steepening = reflation), XLU −16bp/10bp. 3M-steepening → next-month XLF: grade C (§1.3), barely there.
- **Horizon**: days-weeks (bank trade); 6–18m (cycle signal).
- **Data**: FRED `T10Y2Y`, `DGS2`, `DGS10`.
- **Backtestable**: daily-data-yes.
- **Daily check**: Δ2s10s 1d/20d decomposed into front-end vs long-end; trade KRE not XLF for the NIM expression.
- **Caveats**: Steepening from recession-cut pricing (2000, 2007) preceded bank *under*performance — cross-check credit (M-11).

### [M-04] Breakeven inflation (10y BE, 5y5y)
- **Mechanism**: Prices the inflation component of yields; real-asset/pricing-power sectors hedge it.
- **Sectors & direction**: BE ↑ → XLE (only sector with inflation beta reliably >1), XLB up; XLP/XLY/XLRE down; IGV down if Fed forced to respond. BE ↓ <2% → duration and bond proxies up.
- **Magnitude**: XLE−SPY correlates ~+0.4 with monthly ΔT10YIE; 2021–22: each +25bp BE ≈ XLE +3–6% vs SPY monthly.
- **Horizon**: weeks-months.
- **Data**: FRED `T10YIE`, `T5YIFR`.
- **Backtestable**: daily-data-yes.
- **Daily check**: ΔT10YIE 5d/60d; BE >2.5% and rising → XLE/XLB over XLP/XLRE; also labels M-01 days as real- vs BE-driven.
- **Caveats**: BE embeds oil mechanically — orthogonalize vs M-07 before stacking.

### [M-05] Fed policy-path repricing (fed funds futures / FOMC)
- **Mechanism**: Path shifts reprice front end, dollar, and financial conditions at once. The *reason* for cuts decides the winners.
- **Sectors & direction**: Dovish + stable credit → XLRE/XLU/KRE/homebuilders, IGV > SOXX. Dovish + credit widening → only XLP/XLV/XLU. Hawkish → XLU/XLRE lag, XLF/XLE hold.
- **Magnitude**: 10bp hawkish path shock ≈ −0.5 to −1% same-day XLRE/XLU vs SPY. Nov–Dec 2023 pivot: XLRE +12% vs SPY in ~8 weeks — largest rotation of that year.
- **Horizon**: same-day (FOMC/CPI) to 1–3 months.
- **Data**: CME FedWatch (free); `ZQ=F`; `DGS2` as daily proxy.
- **Backtestable**: with-effort (Δ2y is the free proxy).
- **Daily check**: change in cuts-priced-by-year-end vs yesterday; Δ2y 1d/20d; classify dove/hawk × credit direction before choosing expression.
- **Caveats**: Same headline is bullish or bearish for cyclicals depending on the growth reason — never trade the path shift without the credit cross-check.

### [M-06] Broad US dollar
- **Mechanism**: Foreign-revenue share differs hugely (Tech ~55-58%, Materials ~50% vs Utilities/RE ~0-5%); weak USD = EPS translation tailwind + commodity lift.
- **Sectors & direction**: USD ↓ → XLK/XLB/XLE and SOXX (highest foreign share) outperform; domestics (XLU, XLRE, KRE) lag. USD ↑ sharply → reverse.
- **Magnitude**: **In-repo**: per +1% USD day, XLE −60bp, XLB −56bp, SOXX −34bp vs SPY; XLP +47bp, XLV +39bp. Last 5y SOXX −97bp/1% (t=−6.7). 10% USD decline ≈ +2% S&P EPS, concentrated in high-foreign-share sectors.
- **Horizon**: same-day (commodity-linked) to months (translation).
- **Data**: FRED `DTWEXBGS` (broad, 1-day lag); real-time `DX-Y.NYB`/`UUP`.
- **Backtestable**: daily-data-yes (diagnostic). 3M-momentum predictive version: grade D.
- **Daily check**: DXY %chg 1d/20d/120d; 20d < −2% → tilt XLB/XLE/SOXX over domestic defensives.
- **Caveats**: Dollar-down-on-dovishness (risk-on) vs dollar-down-on-US-credibility (risk-off for US assets) have opposite implications; collinear with rates and oil.

### [M-07] Crude oil (WTI/Brent)
- **Mechanism**: Direct energy revenue; input cost for transports/chemicals; gasoline = tax on discretionary.
- **Sectors & direction**: WTI ↑ → XLE strongly up (XOP/OIH more); airlines/truckers in XLI down; XLY down on supply-driven moves; XLB chemicals squeezed.
- **Magnitude**: **In-repo**: XLE +7.7bp vs SPY per +1% oil day (t=23 — tightest link in the panel); ±3% oil days → XLE ±126–132bp. A +10% WTI month ≈ XLE +4–6% vs SPY.
- **Horizon**: same-day for XLE; weeks-months for consumer drag.
- **Data**: FRED `DCOILWTICO`; real-time `CL=F`, `BZ=F`, `RB=F`.
- **Backtestable**: daily-data-yes. Oil 3M momentum → XLE next month: grade C (+0.36 vs −0.14%/mo, t=0.9).
- **Daily check**: WTI %chg 1d/20d; if 20d > +15% → overweight XLE vs XLY, check BE confirmation (M-04).
- **Caveats**: Demand-driven rallies lift cyclicals broadly; supply shocks are stagflationary — XLE wins in both, rest of book differs. XLE is XOM+CVX-dominated (~40%).

### [M-08] Natural gas (Henry Hub)
- **Mechanism**: Gas E&P revenue; power-price driver — increasingly an AI-datacenter power story linking gas to XLU IPPs.
- **Sectors & direction**: NG ↑ → gas E&Ps (bigger in XOP) up; unregulated power (VST/CEG in XLU) up; regulated utilities mildly negative (fuel-cost lag); XLB chemicals squeezed.
- **Magnitude**: XLE beta to NG only ~0.1–0.15 (gas <10% of XLE); single names large (EQT ~0.5–0.7). 2022 NG +150% H1: EQT +60%, XLU flat vs SPY.
- **Horizon**: days-weeks; seasonal.
- **Data**: FRED `DHHNGSP`; real-time `NG=F`; EIA storage Thursdays (free).
- **Backtestable**: daily-data-yes (sub-industry signal).
- **Daily check**: NG %chg 1d/5d; Thursday storage surprise; NG 20d > +25% → XOP gas names, VST/CEG over regulated.
- **Caveats**: Single-name/sub-industry signal, not an 11-sector signal; storage surprises dominate.

### [M-09] Copper and copper/gold ratio
- **Mechanism**: Copper = purest global-industrial-demand price; copper/gold strips the monetary component.
- **Sectors & direction**: Ratio ↑ → XLB/XLI/XLE and SOXX-over-IGV; ratio ↓ → defensives and duration.
- **Magnitude**: XLB−SPY beta to copper ~+0.2–0.3 daily; copper +8% months → XLB/XLI beat XLP/XLU by 2–4%. Ratio's 10y-yield link broken since 2022 (CB gold buying) — growth gauge only.
- **Horizon**: weeks-months.
- **Data**: `HG=F`, `GC=F`; FRED `PCOPPUSDM` (monthly).
- **Backtestable**: daily-data-yes.
- **Daily check**: copper 20d %chg; copper/gold vs 200dma — rising through → cyclical tilt.
- **Caveats**: Supply shocks (mine outages, tariffs, COMEX-LME dislocations) fake the demand signal.

### [M-10] Gold and the gold/real-rate divergence
- **Mechanism**: Anti-real-rate, anti-confidence asset; relative strength flags risk-off/fiat-hedging regimes.
- **Sectors & direction**: Gold ↑ with real rates falling → duration fine, miners rally. Gold ↑ *despite* stable/rising real rates (2024–26 pattern) → fear/de-dollarization bid: XLP/XLV/XLU over XLF and high-multiple tech.
- **Magnitude**: GDX beta to gold ~1.5–2. Months with gold beating SPY by >5%: defensives beat cyclicals ~65% of the time.
- **Horizon**: weeks-months.
- **Data**: `GLD`/`GC=F`; FRED `DFII10`.
- **Backtestable**: daily-data-yes.
- **Daily check**: gold 20d %chg vs −1×ΔDFII10 prediction; large positive residual = stress signal → shade defensive.
- **Caveats**: Real-rate model broken since 2022 — slow regime indicator, not a daily trigger.

### [M-11] High-yield credit spreads (HY OAS)
- **Mechanism**: Real-time default-risk pricing; cyclical levered sectors are the equity tranche of the same balance sheets. **The single best regime filter for every other signal in this playbook.**
- **Sectors & direction**: Widening → XLF/XLE/XLI/XLY/XLB/XLRE down, XLP/XLV/XLU up, SOXX under IGV. Tightening from wide → junk-rally: cyclicals rip.
- **Magnitude**: **In-repo** (HYG/LQD proxy): per 1% credit-stress day, XLF −45bp, XLE −33bp, SOXX −20bp vs SPY; XLP +48bp, XLU +46bp. Last 5y the defensive betas doubled (XLU +99, XLP +82) and SOXX −86. Monthly cyc-minus-def ≈ −3 to −5% per +100bp OAS. Thresholds: OAS <3% complacent; >4.5% and rising = risk-off regime.
- **Horizon**: days-weeks; regime.
- **Data**: FRED `BAMLH0A0HYM2` (⚠ fredgraph.csv truncates to ~2y — fine for current level, useless for backtests); intraday + backtest proxy: HYG/LQD ratio (yfinance).
- **Backtestable**: daily-data-yes via HYG/LQD. Predictive: HYG>LQD month → cyc-minus-def +0.29%/mo — grade B dial.
- **Daily check**: OAS level, Δ5d, Δ20d; HYG/LQD vs 50dma for same-day read; **if OAS Δ20d > +40bp, cut cyclical overweights regardless of other signals**.
- **Caveats**: Composition matters (2015 was energy-specific); tights stay tight for years.

### [M-12] IG spreads and HY–IG dispersion
- **Mechanism**: IG OAS prices funding for the big rated issuers — utilities, REITs, banks. HY-wide/IG-stable = idiosyncratic junk stress; both widening = systemic.
- **Sectors & direction**: IG widening → XLU/XLRE (refinancing risk — **flips XLU out of its defensive role**) and XLF down; XLV/XLP up.
- **Magnitude**: +30bp IG month ≈ 2σ event: XLRE/XLU −2–3%, XLF −3–5% vs SPY (Mar 2023: IG +35bp, XLF −10% in 3 weeks).
- **Horizon**: days-weeks.
- **Data**: FRED `BAMLC0A0CM` + `BAMLH0A0HYM2` (same truncation caveat).
- **Backtestable**: daily-data-yes (LQD vs IEF spread as proxy).
- **Daily check**: IG OAS Δ5d/Δ20d; both IG+HY widening → full defensive rotation *minus* XLU/XLRE.
- **Caveats**: IG moves small and rate-correlated; separate spread risk from duration risk.

### [M-13] ISM Manufacturing PMI and New Orders − Inventories
- **Mechanism**: Canonical goods-cycle gauge; XLI/XLB/semis earnings geared to it. NO−I leads headline by 2–4 months.
- **Sectors & direction**: PMI rising through 50 → XLI/XLB/XLE and SOXX up; PMI rolling below 50 → defensives lead, SOXX lags IGV.
- **Magnitude**: SOXX−SPY 12m relative correlates ~0.5–0.6 with PMI level (pre-AI-era); 3-point beat day → XLI/XLB +0.5–1% same-day. Early-cycle phases: cyclicals-over-defensives ~+1%/mo.
- **Horizon**: same-day (1st business day) + months (trend).
- **Data**: ISM release (free headline); consensus via TradingEconomics. History needs assembly (`NAPM` discontinued on FRED).
- **Backtestable**: with-effort.
- **Daily check**: release day: headline vs consensus, NO−I spread, Prices Paid; rest of month: 3m PMI change sign = cyclical/defensive tilt.
- **Caveats**: Manufacturing <15% of GDP; services can diverge for quarters; regional Feds front-run the surprise.

### [M-14] Payrolls and initial jobless claims
- **Mechanism**: Sets growth outlook and Fed path simultaneously; claims = earliest weekly recession tell.
- **Sectors & direction**: NFP beat in tightening regime → good-news-is-bad-news: XLU/XLRE/IGV down, XLF up. Claims trending up → XLP/XLV/XLU over XLY/XLI/KRE. Soft-landing miss → rate-victims rally.
- **Magnitude**: 4wk-avg claims +15–20% off cycle low has preceded every defensive-rotation phase since 1990. ±100k NFP surprise moves 2y ~5–8bp → sector map per §1.1.
- **Horizon**: same-day (NFP Friday, claims Thursday); weeks-months (trend).
- **Data**: FRED `PAYEMS`, `ICSA`/`IC4WSA`; consensus free.
- **Backtestable**: with-effort (needs surprise history; ALFRED vintages free).
- **Daily check**: Thursday: 4wk claims vs 3m ago; NFP Friday: trade the sector map off the **2y's reaction**, not the headline.
- **Caveats**: Good-news-is-bad-news sign flip means naive surprise backtests show ~zero — condition on regime.

### [M-15] CPI/PPI surprises
- **Mechanism**: Reprices Fed path and real rates in minutes — the largest recurring sector-dispersion event of the month. Asymmetric in high-inflation regimes.
- **Sectors & direction**: Hot core → IGV/XLK/XLU/XLRE down hard, XLF holds, IGV under SOXX. Cool → duration party: XLRE/XLU/homebuilders/IGV lead (Nov 10 2022: XLRE +7.7%, Nasdaq +7.4%).
- **Magnitude**: 2022–24 rule of thumb: each 10bp core-MoM surprise ≈ ∓1% SPX same-day; long-duration-vs-short-duration sector spread ~1.5–2× the index move. Effect ~halved as inflation normalized.
- **Horizon**: same-day + drift over following week.
- **Data**: Consensus (TradingEconomics); Cleveland Fed Nowcast (free) as pre-release anchor.
- **Backtestable**: with-effort (nowcast-minus-consensus is a free tradable proxy).
- **Daily check**: CPI mornings: core MoM vs consensus and vs nowcast; shelter/supercore composition — gasoline-driven beats are faded, services-driven beats are traded.
- **Caveats**: Regime-dependent magnitude; first-print reactions sometimes fully reverse same day.

### [M-16] Housing complex: mortgage rates, NAHB, starts/permits
- **Mechanism**: Most rate-sensitive real sector and classic cycle leader; mortgage rates → affordability → NAHB → starts → builders, building products, home improvement, regional-bank credit.
- **Sectors & direction**: Mortgage ↓ 50bp → ITB/XHB, HD/LOW (XLY), XLB products, KRE, XLRE up. Mortgage ↑ toward 7%+ → all down.
- **Magnitude**: ITB−SPY ≈ −3 to −5 per 100bp mortgage move over 1–3m (Nov 22–Jan 23: mortgage 7.1→6.1%, ITB +18% vs SPY). NAHB <50 leads starts declines ~6m.
- **Horizon**: same-day (NAHB ~18th, starts ~19th) to months.
- **Data**: FRED `MORTGAGE30US` (weekly), `HOUST`, `PERMIT`; NAHB from nahb.org; daily proxy Mortgage News Daily.
- **Backtestable**: daily-data-yes (mortgage leg).
- **Daily check**: Δmortgage WoW and vs 3m ago; monthly NAHB direction; −50bp + NAHB turning up → XHB/ITB, XLB, KRE overweight.
- **Caveats**: Post-2022 lock-in effect broke the rates→volume link; builders rallied *with* 7% mortgages in 2023 — trade the *change* in affordability.

### [M-17] Consumer confidence (UMich, Conference Board)
- **Mechanism**: Proxies discretionary/big-ticket willingness; XLY-vs-XLP is effectively a consumer-health position.
- **Sectors & direction**: Rising → XLY over XLP. Falling hard → XLP over XLY; extreme lows (UMich <60: 2008/2011/2022) are contrarian XLY *buys* on 12m horizon.
- **Magnitude**: XLY/XLP ratio vs expectations index ~0.5 correlation on 6–12m changes; June 2022 UMich record low marked XLY's relative bottom within weeks. Same-day release impact small.
- **Horizon**: months; minor same-day.
- **Data**: FRED `UMCSENT`; Conference Board headline free.
- **Backtestable**: with-effort.
- **Daily check**: monthly: prelim vs consensus, expectations-vs-present gap, jobs differential; XLY/XLP ratio vs 200dma as the market's own read.
- **Caveats**: "Vibecession" decoupling post-2021 degrades the level signal; use turning points and extremes only.

### [M-18] Rate volatility / speed (MOVE index)
- **Mechanism**: Sector damage from rates depends on speed: fast disorderly moves force de-risking of all duration-sensitive and levered sectors at once; MOVE also proxies collateral/funding stress.
- **Sectors & direction**: MOVE >120–130 + yields rising → XLRE/XLU/IGV/KRE all down together, even XLF (AFS mark losses — SVB regime); XLP/XLV up. MOVE falling from spike → strong mean-reversion rally in rate-victims.
- **Magnitude**: 2022–23: MOVE>130 months → XLRE ≈ −2–3%/mo vs SPY; Nov 23–Jan 24 MOVE collapse → XLRE +12% vs SPY. "Fast" threshold: Δ10y > 30bp in 5 sessions ≈ rate-victim betas double.
- **Horizon**: days-weeks.
- **Data**: `^MOVE` (patchy free history); robust fallback: 20d realized vol of ΔDGS10 (daily-data-yes).
- **Backtestable**: daily-data-yes via the realized-vol fallback.
- **Daily check**: MOVE level + 5d change (or realized-vol proxy); >120 rising → cut XLRE/XLU/KRE/IGV regardless of direction; rolling over from spike → add back.
- **Caveats**: Episodic, silent in calm regimes; overlaps M-01/M-12 — risk multiplier, not independent alpha.

---

## Part 3 — Price-based / technical / seasonality / vol-regime signals (T)

*Curator's note: this family is where the in-repo battery disagrees most with the literature — the
classic cross-sectional anomalies (momentum, reversal) are **much weaker on the 11-ETF universe**
than published industry-portfolio results. In-repo verdicts flagged inline; trust them over the
literature numbers for this universe.*

### [T-01] Cross-sectional sector momentum (12-1)
- **Mechanism**: Winners keep winning (Moskowitz-Grinblatt JF 1999: industry momentum subsumes much of stock momentum).
- **Sectors & direction**: Long top-3 of 11 SPDRs by 12-1 return, short/underweight bottom-3.
- **Magnitude**: Literature: ~66bp/mo (t=3.1) on 1963–95 industries; ETF replications claim Sharpe 0.3–0.5. **In-repo (1999–2026, L3/S3 monthly): Sharpe 0.04 full sample, 0.22 since 2018, hit 53% — grade D.** The module exists (`alpha_lab.backtest.sector_momentum`) but the raw monthly L/S is not a standalone edge on this universe.
- **Horizon**: months.
- **Data**: yfinance closes.
- **Backtestable**: daily-data-yes (done).
- **Daily check**: 252d (or 231d skip-21) return rank of the 11 + IGV/SOXX; flag rank changes into/out of top-3/bottom-3. Use as *tilt/tiebreak*, not as the book.
- **Caveats**: Momentum crashes at regime turns (2009, Nov 2020); crowded; formation window sensitivity.

### [T-02] One-month sector continuation / reversal
- **Mechanism**: Literature (MG 1999) claims strong 1-month industry *continuation* (105bp/mo pre-1995).
- **In-repo verdict**: **both directions dead at ETF level** — 1M reversal L3/S3 Sharpe −0.01 (so continuation, its mirror, is +0.01). The pre-1995 SIC-industry effect did not survive into the sector-ETF era. Grade D. Don't trade; keep the 21d rank only as context.
- **Data/Daily check**: 21d return rank of 13 tickers; note agreement/divergence with T-01 rank.

### [T-03] 52-week-high proximity rotation
- **Mechanism**: Anchoring — underreaction near the 52w high (George-Hwang JF 2004); works at industry level.
- **Sectors & direction**: Long sectors closest to 52w high, avoid furthest below.
- **Magnitude**: ~0.46%/mo in industry replications (1963–2009). Overlaps heavily with T-01 — expect the same ETF-era haircut; not separately re-tested in-repo.
- **Horizon**: months.
- **Data**: yfinance; close ÷ rolling 252d max.
- **Backtestable**: daily-data-yes.
- **Daily check**: close/252d-max for the 13 tickers; note crossings above 0.95 or below 0.80.
- **Caveats**: Degenerates in V-recoveries; January reverses it; correlated with momentum.

### [T-04] 200-day / 10-month SMA trend filter (Faber)
- **Mechanism**: Trend filter sidesteps deep bear legs (Faber 2007).
- **Sectors & direction**: Hold sector only while above trend; combine with tilts — only overweight a sector that is above its own 200dma.
- **Magnitude**: **In-repo: return premium ≈ nil (above: +0.84%/mo, below: +0.79%/mo) but vol 4.43% vs 7.43% — the filter is real as *risk management*, not as alpha.** Grade B (gate).
- **Horizon**: months (monthly close for the Faber version).
- **Data**: yfinance; count the cash leg's yield (cost-of-cash rule).
- **Backtestable**: daily-data-yes (done).
- **Daily check**: close vs 200dma for 13 tickers; flag fresh crosses; the *count* of sectors above trend (0–11) doubles as a breadth regime dial (see T-17).
- **Caveats**: Whipsaws in range-bound tape; public/crowded — edge is drawdown control.

### [T-05] Halloween effect / sell-in-May, sector-differentiated
- **Mechanism**: Nov–Apr > May–Oct, concentrated in production/cyclical sectors (Jacobsen-Visaltanachoti); consumer/defensive sectors nearly immune — rotate, don't exit.
- **Sectors & direction**: Nov–Apr: overweight XLB/XLI/XLK/XLY. May–Oct: tilt XLP/XLV.
- **Magnitude**: Summer-winter gap significant in >2/3 of sectors in their sample. **In-repo seasonality (§1.4) partially corroborates: XLI/XLB Nov strength, XLB Sep weakness, XLRE Sep −1.7%.**
- **Horizon**: two switches/year.
- **Data**: yfinance.
- **Backtestable**: daily-data-yes.
- **Daily check**: only near Apr 30 / Oct 31: confirm calendar position; require T-04 trend agreement before the November risk-on switch.
- **Caveats**: Wide year-to-year variance; weak theory; slow to validate decay.

### [T-06] Santa Claus rally tilt
- **Mechanism**: Last 5 trading days of Dec + first 2 of Jan: thin liquidity, retail inflows, short-covering.
- **Sectors & direction**: High-beta tilt (XLY, XLK, SOXX) for the 7-day window.
- **Magnitude**: SPX +1.3% avg, ~78% positive since 1950. Failed rally = bearish Q1 datapoint.
- **Horizon**: 7 trading days.
- **Data**: calendar rule.
- **Backtestable**: daily-data-yes.
- **Daily check**: only in the window; monitor cumulative SPY return.
- **Caveats**: One obs/year; sector differentiation is inference, not measured fact.

### [T-07] Turn-of-month window tilt
- **Mechanism**: Payroll/401k inflows + institutional month-end buying concentrate returns in [last trading day, +3] (Lakonishok-Smidt; McConnell-Xu).
- **Sectors & direction**: Hold full high-beta exposure through the TOM window; historically the other ~16 days carried ≈ zero excess return.
- **Magnitude**: DJIA 1897–1986: TOM 4-day +0.47% vs +0.35% for the whole month. Halved post-2000.
- **Horizon**: 4 days, 12×/yr.
- **Data**: calendar logic.
- **Backtestable**: daily-data-yes.
- **Daily check**: in-window? If yes, suppress de-risking; cover short-term shorts into it.
- **Caveats**: Decayed; inverts in bear markets; timing modifier, not a book.

### [T-08] Monthly sector seasonality map
- **Mechanism**: Recurring calendar demand/flows (Q4 tech spend, driving season, holiday retail).
- **Magnitude**: **In-repo (§1.4) is the authoritative table for this repo** — notable: SOXX Feb/May/Nov strength (May +3.6%, t=2.7), XLC Jan +2.5%, XLI+XLB Nov, XLRE/XLB Sep weakness, XLU Nov weakness (rotation *out* of defensives). Almanac claims that did NOT survive the rel-to-SPY test here: "XLK October", "XLE Feb–May". IGV−SOXX Feb −2.9% (t=−3.8) is the strongest single cell.
- **Horizon**: weeks-months.
- **Data**: yfinance (own heatmap; don't trust almanacs).
- **Backtestable**: daily-data-yes (done).
- **Daily check**: which seasonal windows open within 5 trading days; require sign-agreement with T-01 rank.
- **Caveats**: ~25 obs/cell, multiple-comparison risk — tiebreaker only.

### [T-09] January tax-loss-reversal in loser sectors
- **Mechanism**: December tax-loss selling depresses the year's losers; pressure lifts in January.
- **Sectors & direction**: Long the 1–2 worst sectors of the prior calendar year, late Dec → late Jan.
- **Magnitude**: Stock-level: ~+5% abnormal in first 5 Jan days for high-TLS names; sector-ETF version diluted to ~1–3% relative bounce.
- **Horizon**: ~Dec 20 – Jan 31.
- **Data**: yfinance; prior-year sector returns.
- **Backtestable**: daily-data-yes.
- **Daily check**: (Dec only) YTD rank; flag sectors < −10% YTD as bounce candidates; conflicts with T-01 shorts — resolve explicitly.
- **Caveats**: Migrated earlier as it's front-run; absent after up-years; structural downtrends bounce then resume.

### [T-10] High-VIX defensive rotation
- **Mechanism**: Defensives have downside beta <1; stress regimes favor XLP/XLU/XLV.
- **Magnitude**: **In-repo: the defensive edge is same-day/coincident — VIX-spike days: XLP +115bp, XLU +108bp, XLV +65bp vs SOXX −79bp (§1.2). But at month-end VIX>25, the NEXT month cyclicals beat defensives by 0.53%/mo — rotating into defensives after the spike is late (grade B contrarian).**
- **Sectors & direction**: Use as *reaction map* intraday/same-day; post-spike, lean the other way.
- **Horizon**: days (coincident) / next-month (contrarian).
- **Data**: yfinance ^VIX.
- **Backtestable**: daily-data-yes (done).
- **Daily check**: VIX level, 5d change, 252d percentile; 20d rel return of (XLP+XLU+XLV)/3 vs SPY as regime confirmation.
- **Caveats**: XLU's rate risk and AI-power beta (E-18) have degraded its defensive purity — prefer XLP/XLV as the defensive read.

### [T-11] VIX term-structure backwardation → re-risk
- **Mechanism**: VIX/VIX3M > 1 only in panics; *resolution* of backwardation reliably precedes positive high-beta returns.
- **Sectors & direction**: While inverted: defensive. On resolution (ratio back < ~1.0): rotate into XLK/XLY/XLF/SOXX ranked by drawdown depth.
- **Magnitude**: Practitioner stat: buying resolution → ~88% positive next 5 days vs coin-flip unconditionally. ~15–20 episodes since 2006.
- **Horizon**: days-weeks.
- **Data**: yfinance ^VIX, ^VIX3M.
- **Backtestable**: daily-data-yes.
- **Daily check**: ^VIX/^VIX3M close; maintain the state machine contango → inverted → resolved.
- **Caveats**: 2008/2020 re-inverted multiple times — first resolution can be false; small N.

### [T-12] Sector dispersion / correlation regime gate
- **Mechanism**: Rotation signals only pay when cross-sector dispersion is wide and correlation low.
- **Sectors & direction**: Not directional — a **sizing multiplier** for all cross-sectional signals (T-01/T-03, F-family tilts).
- **Magnitude**: Regime-filtered rotation studies: Sharpe ~0.9 vs ~0.6 unfiltered. **In-repo corroboration: IGV-SOXX daily corr fell 0.76 → 0.45 (last 2y) — the intra-tech RV regime is unusually rich now.**
- **Horizon**: weeks-months.
- **Data**: yfinance: 63d cross-sectional std of sector 21d returns; mean pairwise 63d correlation.
- **Backtestable**: daily-data-yes.
- **Daily check**: dispersion & mean pairwise correlation vs 5y percentiles → publish a 0–1 "rotation-regime" multiplier.
- **Caveats**: Dispersion also spikes in crashes — combine with trend/VIX state.

### [T-13] Semis lead the market (SOXX/SPY relative strength)
- **Mechanism**: Semis sit at the front of the global capex/inventory cycle — the market's canary.
- **Sectors & direction**: SOXX 3M rel strength > 0 → risk-on (overweight cyclicals, high beta); breakdown while SPX makes highs → negative divergence, trim.
- **Magnitude**: **In-repo: SPY next month +1.32%/mo when SOXX 3M rel > 0 vs +0.30% otherwise (t=4.6, n=297) — grade A, the strongest predictive signal in the battery.** Overlaps general momentum; still the cleanest single dial.
- **Horizon**: weeks-months.
- **Data**: yfinance SOXX, SPY.
- **Backtestable**: daily-data-yes (done).
- **Daily check**: SOXX/SPY ratio vs 50d & 200d MA of the ratio; divergence check: SPY 20d high without a ratio 20d high.
- **Caveats**: AI-era ratio can rise on NVDA alone — check SOXX internal breadth before trusting; false negatives 2015, 2019.

### [T-14] Software vs semis rotation (IGV/SOXX ratio trend)
- **Mechanism**: Semis = cyclical/AI-capex beta; software = recurring-revenue duration. Ratio flags intra-tech risk appetite.
- **Magnitude**: **In-repo: ratio 3M momentum has NO significant edge either way (grade D). The tradable predictors are macro: trailing 1M rate trend (A−, §1.3) and credit risk-on (B). Seasonality: semis beat software in Feb (spread −2.9%, t=−3.8) and May (−2.1%).** Spread opportunity is large: mean |monthly spread| 4.2%.
- **Horizon**: weeks-months.
- **Data**: yfinance IGV, SOXX.
- **Backtestable**: daily-data-yes (done).
- **Daily check**: ratio vs 50/200dma + 20d z-score (3y window) for *positioning context*; drive direction from X-family fundamentals + rates, not ratio momentum.
- **Caveats**: Both legs top-heavy — single-name news masquerades as rotation; regime flips are event-driven and gap.

### [T-15] Dow-theory transports/industrials — contrarian version
- **Mechanism**: Classic: transports must confirm. Empirical (Hulbert, since 1950): the market does *better* after transports lag — the naive sell signal has been a buy signal (next-12m +16% vs 8.4%).
- **Sectors & direction**: Trade only the measured contrarian version; use IYT/XLI divergence as an intra-industrial rotation datum (favor defense/aero over freight when transports lag).
- **Horizon**: weeks-months.
- **Data**: yfinance IYT, XTN, XLI.
- **Backtestable**: daily-data-yes.
- **Daily check**: IYT/XLI ratio vs 50dma; flag XLI within 2% of 52w high while IYT >10% below its own.
- **Caveats**: Index composition (airlines/parcel) poorly proxies goods economy; small N of clean divergences.

### [T-16] Homebuilders lead consumer/early cycle
- **Mechanism**: Housing = most rate-sensitive, earliest-cycle sector; XHB relative strength turns up when cut expectations firm; permits → starts → durables spending.
- **Sectors & direction**: XHB/ITB 3–6m relative highs → bullish early-cycle for XLY/XLF/XLB over 1–2 quarters; breakdown → caution.
- **Magnitude**: ITB−SPY ≈ −3 to −5 per 100bp mortgage move (see M-16); assume 2–5% XLY relative per confirmed housing turn.
- **Horizon**: months.
- **Data**: yfinance XHB/ITB; FRED `PERMIT`.
- **Backtestable**: with-effort (lead-lag).
- **Daily check**: XHB/SPY 63d rel return; ratio vs 200dma; monthly permits YoY sign.
- **Caveats**: Lock-in effect decoupled builders from rates 2023–24; XHB holds HD/LOW (overlaps XLY).

### [T-17] Breadth regime: equal-weight ratio + sectors-above-trend count
- **Mechanism**: RSP/SPY and breadth measure whether gains are broad or mega-cap-narrow; determines *which* sector book works. Non-linear: washout = bottom signal; very high breadth = low correction risk.
- **Sectors & direction**: Narrow tape (RSP/SPY falling) → ride XLK/XLC momentum, avoid value cyclicals. Broadening from lows → rotate XLI/XLF/XLB (RSP holds ~2× their weight). Washout (<3 of 11 sectors above 200dma) → contrarian buy beaten sectors.
- **Magnitude**: Breadth >70%: 3m correction odds 14.9% vs 25.2% baseline; strongest forward returns after washouts.
- **Horizon**: weeks-months.
- **Data**: yfinance RSP, SPY; proxy breadth = count of 11 sector ETFs above own 200dma (free, from T-04's daily check).
- **Backtestable**: daily-data-yes (proxy version).
- **Daily check**: RSP/SPY vs 50/200dma of ratio; sector-above-trend count; flag transitions through 3 and 9.
- **Caveats**: Divergences can run 12+ months (2023–24) — never short narrowness alone.

### [T-18] Quarter-end institutional rebalancing flows
- **Mechanism**: Fixed-policy-weight funds mechanically sell the quarter's equity winners into quarter-end (~39% of excess returns rebalanced; Harvey et al.); pressure then reverses.
- **Sectors & direction**: Last week of Mar/Jun/Sep/Dec after a strong quarter: expect relative weakness in the quarter's top sector winners, support for losers; unwind after the 1st (dovetails with T-07).
- **Magnitude**: ~−17bp next-day effects around rebalance-pressure days; $100B+ programs after lopsided quarters. Bps-scale — conditioner only.
- **Horizon**: last 3–5 days of quarter + reversal week.
- **Data**: yfinance; SPY-minus-IEF QTD spread as flow-size proxy (>|8%| = large).
- **Backtestable**: with-effort.
- **Daily check**: within 5 days of quarter-end: QTD sector ranks + SPY−IEF QTD spread; fade extremes short-term.
- **Caveats**: Pre-traded by fast money; decay documented; swamped by news.

---

## Part 4 — Flows / positioning / sentiment / ownership signals (F)

*Curator's note: the weakest evidence family — most entries are conditioners/dials, not standalone
edges, and several need paid or scraped data. Prioritize F-01/F-14 (free, daily, mechanical) and treat
the sentiment surveys (F-06/F-07) as tail-only contrarian dials. F-16 is a confirmed in-repo NO-GO.*

### [F-01] Daily sector ETF creation/redemption flows (short-horizon momentum)
- **Mechanism**: Primary-market flows (Δshares-outstanding × NAV) reveal AP creation/redemption pressure; unexpected flows predict same-direction next-day returns briefly.
- **Sectors & direction**: Momentum read — tilt toward yesterday's largest positive-flow sector, fade largest outflow. IGV-vs-SOXX daily flow differential is a clean rotation input.
- **Magnitude**: Academic (all US ETFs 2012–16): ~14% ann., Sharpe ~0.88 net. Sector-only subset untested; expect materially weaker on 11 names.
- **Horizon**: 1–5 days.
- **Data**: etf.com fund-flows tool + sectorspdrs.com daily shares outstanding (free); DIY proxy = Δshares × NAV.
- **Backtestable**: daily-data-yes (reconstruct shares-outstanding history).
- **Daily check**: prior-day net flow ($ and % AUM) for 13 ETFs; flag |flow| > 2σ of trailing 60d; note premium/discount sign.
- **Caveats**: T+1 reporting; institutional hedging pollutes; single model-platform rebalances print huge no-information flows.

### [F-02] Multi-week sector flow extremes (contrarian)
- **Mechanism**: Persistent retail/advisor flows chase performance; high-inflow segments subsequently underperform (Frazzini-Lamont "dumb money").
- **Sectors & direction**: Fade sectors with 4–13-week cumulative flows >2σ; favor the most-redeemed if fundamentals stable.
- **Magnitude**: Single-digit annualized, slow. Moderate, low-frequency.
- **Horizon**: 1–6 months.
- **Data**: same as F-01, aggregated weekly.
- **Backtestable**: with-effort (10y+ shares-outstanding history needed).
- **Daily check**: rolling 4w/13w cumulative flow % of AUM; act only at ±2σ.
- **Caveats**: Same prints feed F-01 with opposite sign — horizon discipline *is* the signal.

### [F-03] Sector ETF short interest (FINRA, bi-monthly)
- **Mechanism**: ETF SI is mostly hedge demand; extremes in days-to-cover = squeeze fuel.
- **Sectors & direction**: Contrarian at extremes: top-decile SI + improving momentum → squeeze long; rapid SI collapse → hedges lifted, bullish confirmation.
- **Magnitude**: Weak for ETFs (create-to-lend, hedging noise). Conditioner only.
- **Horizon**: weeks.
- **Data**: FINRA equity SI files (free, 2×/month, ~9-day lag).
- **Backtestable**: with-effort (respect publication lag).
- **Daily check**: none daily; on publication days recompute SI% and days-to-cover vs 3y percentile.
- **Caveats**: "Record XLE short interest" headlines are usually hedging, not direction.

### [F-04] Per-sector-ETF put/call ratio
- **Mechanism**: Elevated puts = hedging/fear concentration → contrarian at extremes; call frenzy = froth.
- **Sectors & direction**: Contrarian at tails on the 13 ETFs; SOXX/SMH call-volume spikes have repeatedly marked short-term semi tops.
- **Magnitude**: Modest at aggregate level; per-ETF noisier — act only beyond 90th/10th percentile of trailing year.
- **Horizon**: days–4 weeks.
- **Data**: CBOE daily stats (free); Barchart per-ticker (free-limited); clean history paid.
- **Backtestable**: with-effort.
- **Daily check**: prior-day P/C vs own 252d percentile; flag >90th / <10th.
- **Caveats**: Institutional overlay dominates; expiry noise; OI ratio slower but stickier.

### [F-05] Sector ETF options skew (25Δ put–call IV)
- **Mechanism**: Steepening downside skew = informed crash-protection demand; single-name research (Xing-Zhang-Zhao) shows smirks predict underperformance.
- **Sectors & direction**: Sector whose skew steepens fastest vs own history underperforms over weeks; flattening after selloff = re-risking tell. Watch SOXX-vs-IGV skew spread.
- **Magnitude**: ~10–15bp/week at stock level; sector-ETF level unproven.
- **Horizon**: 1–6 weeks.
- **Data**: Market Chameleon (view free); clean history paid (ORATS). Log it daily yourself going forward.
- **Backtestable**: with-effort (paid history).
- **Daily check**: 30d 25Δ put-minus-call IV for 13 ETFs; rank WoW change; flag >1 vol-point steepening in a week.
- **Caveats**: Skew levels differ structurally by sector — compare to own history only.

### [F-06] AAII bull-bear spread → cyclical/defensive dial
- **Mechanism**: Retail sentiment extremes are contrarian; post-extreme-bearish rallies are led by high-beta cyclicals.
- **Sectors & direction**: Spread < −20 → contrarian long cyclicals vs defensives; > +25 → tilt defensive. Mid-range = noise.
- **Magnitude**: Modest; a risk-appetite dial riding beta, not independent alpha.
- **Horizon**: 1–6 months.
- **Data**: aaii.com/sentimentsurvey (free Thursdays, history to 1987).
- **Backtestable**: daily-data-yes (weekly).
- **Daily check**: Thursdays: spread vs ±1.5σ of trailing 3y; combine with F-07.
- **Caveats**: Small self-selected sample; famous multi-year "wrong" stretches (2022–23).

### [F-07] NAAIM Exposure Index
- **Mechanism**: Active-RIA self-reported equity exposure; <30 = capitulation (contrarian-bullish), >100 = complacency.
- **Sectors & direction**: <30 → long XLK/XLY/SOXX vs XLP/XLU for the snapback; >100 sustained → rotate to XLV/XLP.
- **Magnitude**: ~1–2% over following weeks at extremes; secondary confirmation.
- **Horizon**: 2–8 weeks.
- **Data**: naaim.org (free Thursdays, history since 2006).
- **Backtestable**: daily-data-yes (weekly).
- **Daily check**: Thursdays: headline + dispersion; flag <30 or >100.
- **Caveats**: ~60–90 respondents; jumpy; pair with AAII/flows.

### [F-08] CFTC COT positioning (ES + oil/gold/copper/rates legs)
- **Mechanism**: Weekly futures positioning; crowded extremes precede unwinds. Commodity/rates legs map to sectors: WTI→XLE, copper→XLB/XLI, 10Y→XLU/XLRE/XLF.
- **Sectors & direction**: Contrarian at percentile extremes: WTI managed-money >90th pct → fade XLE momentum; record 10Y spec shorts → contrarian long XLU/XLRE; ES leveraged-fund extreme shorts → squeeze risk-on.
- **Magnitude**: Weak-contrarian, unstable; crowding overlay on a price signal, not a trigger.
- **Horizon**: 2–12 weeks.
- **Data**: cftc.gov COT (free Fridays 3:30pm ET, Tuesday data, decades of history).
- **Backtestable**: daily-data-yes (weekly; respect release timing).
- **Daily check**: Fridays: 3y-lookback percentiles for WTI, gold, copper, 10Y, ES → map extremes to sector tilts for the following week.
- **Caveats**: 3-day staleness; basis-trade distortion in ES and rates legs — commodity legs more informative.

### [F-09] 13F cloning — aggregate HF sector tilt changes
- **Mechanism**: Quarterly filings reveal informed managers' sector shifts; slower money follows.
- **Sectors & direction**: Overweight the 2–3 sectors with largest positive Δweight among top funds; IGV-vs-SOXX version = HF dollar shift between software and semi constituents.
- **Magnitude**: 2–4%/yr in pre-2015 cloning literature; decayed, diluted at sector level. Weak-moderate.
- **Horizon**: 1–2 quarters.
- **Data**: EDGAR (free); WhaleWisdom (9 quarters free); Dataroma (free). 45-day lag — signal on filing date.
- **Backtestable**: with-effort.
- **Daily check**: none daily; 4×/yr after the deadline: recompute Δweights, reset tilts.
- **Caveats**: Stale; longs-only; use Δweight never level (XLK overweight is permanent).

### [F-10] Insider buying aggregated by sector (Form 4 clusters)
- **Mechanism**: Officers buying with personal money after a sector drawdown = insiders think the selloff overshot.
- **Sectors & direction**: Contrarian-value: cluster-buy wave after >15% sector drawdown → long that sector (XLF Mar-2020, XLE 2020, banks Mar-2023).
- **Magnitude**: 5–10% annualized at stock level for opportunistic buys; sector-aggregate diluted but timing value at panic lows repeatedly demonstrated. Moderate.
- **Horizon**: 1–6 months.
- **Data**: openinsider.com (free, business-daily, sector screens, CSV export); EDGAR Form 4 (2-day filing deadline).
- **Backtestable**: with-effort.
- **Daily check**: cluster-buys screen; $25k+ CEO/CFO buys per sector trailing 20d vs 1y average; flag >3× normal.
- **Caveats**: Sales uninformative; financials dominate raw counts — normalize; 10b5-1 buys are noise.

### [F-11] Buyback announcements & blackout calendar by sector
- **Mechanism**: Buybacks ≈ $1T/yr of demand, mechanically suppressed in pre-earnings blackouts, surging after; tech/financials feel it most.
- **Sectors & direction**: Overweight high-buyback sectors (XLK/XLF/XLC) in the post-earnings re-open window; caution when >60% of S&P cap is in blackout with weak other demand. Mega-announcements (>5% of cap) are positive.
- **Magnitude**: Academically weak (10b5-1 continues in blackout); desk estimates claim drawdown asymmetry. Conditioner.
- **Horizon**: 2–6 weeks, quarterly rhythm.
- **Data**: MarketBeat/TipRanks trackers (free); blackout % DIY from earnings calendar.
- **Backtestable**: with-effort.
- **Daily check**: new announcements >$1B or >5% cap by sector; weekly blackout % recompute.
- **Caveats**: Announcement ≠ execution; convention not regulation.

### [F-12] Retail flow trackers (Vanda/JPM) — crowding proxy
- **Mechanism**: Retail concentrates in semis/mega-tech/discretionary; record one-sided buying = froth, capitulation = bottoms.
- **Sectors & direction**: Persistent buying = short-term XLK/SOXX/XLY support; >95th pct weekly inflow = fade; net-selling capitulation = contrarian long. SOXX = most retail-crowded exposure.
- **Magnitude**: Vendor-documented, no clean public backtest; good data is paid.
- **Horizon**: days (momentum) / 1–2 months (extremes).
- **Data**: VandaTrack (paid); free crumbs via media + @VandaTrack. Free proxy: SOXL/TQQQ/TECL flows & volume vs 60d average.
- **Backtestable**: judgmental (free tier); the leveraged-ETF proxy is daily-data-yes.
- **Daily check**: leveraged sector ETF volume/flow z-scores; note any Vanda/JPM headline numbers.
- **Caveats**: Proxy conflates retail with systematic rebalance flows.

### [F-13] CTA/trend-follower positioning estimates
- **Mechanism**: ~$300–400B trades mechanically on price triggers; at 0th/100th percentile, forward flows are one-sided and knowable.
- **Sectors & direction**: Max-long → trim high-beta index-heavy sectors; max-short + price stabilizing → long high-beta for the re-leveraging bid. Commodity-leg CTA trends read through to XLE/XLB.
- **Magnitude**: Regime/asymmetry information, not standalone alpha.
- **Horizon**: 1–4 weeks.
- **Data**: bank estimates via media (free, irregular); DIY: replicate 20/50/200d trend state on ES/NQ/CL/HG/GC (free, backtestable).
- **Backtestable**: with-effort (DIY replica).
- **Daily check**: DIY trend-state per asset + distance to flip triggers; scan for fresh GS/UBS percentile quotes.
- **Caveats**: Bank models disagree by tens of $B; sector mapping only through index beta.

### [F-14] Sector ETF volume/AUM anomalies
- **Mechanism**: Extreme volume vs own history = capitulation (down-tape) or blow-off attention (up-tape); high-volume return premium (Gervais et al.) at stock level.
- **Sectors & direction**: Volume >3× 60d avg on a −2% day → contrarian long candidate; on a parabolic up day → froth warning.
- **Magnitude**: Decayed at stock level; ETF version anecdotal. Confirmation flag.
- **Horizon**: days–4 weeks.
- **Data**: yfinance volume (free, perfect history).
- **Backtestable**: daily-data-yes.
- **Daily check**: volume z-score (60d) for 13 ETFs + day's return sign; exclude quad-witching weeks.
- **Caveats**: Tells you *that* something is happening, not which way it resolves.

### [F-15] Google Trends attention on sector themes
- **Mechanism**: Search volume = retail attention before flow (Da-Engelberg-Gao); FEARS-type terms predict same-day risk-off + next-day reversal.
- **Sectors & direction**: Theme-attention momentum → short-run strength then multi-week reversal; "software stocks" vs "semiconductor stocks" search ratio as an IGV/SOXX attention spread.
- **Magnitude**: Bps-level, heavily arbitraged post-2011. Weak; sizing input at best.
- **Horizon**: days-2 weeks then reversal.
- **Data**: trends.google.com / pytrends (free, rate-limited, rescaled-per-query — pull consistently).
- **Backtestable**: with-effort.
- **Daily check**: weekly: z-scores of a fixed 8–10 sector-theme + 5 fear terms.
- **Caveats**: Rescaling makes series unstable; term choice is a degrees-of-freedom minefield.

### [F-16] Congressional trading by sector (STOCK Act PTRs)
- **Mechanism**: Committee-relevant trades theoretically embed policy foresight.
- **In-repo verdict**: **NO-GO — studied in this repo (2026-06, decision record in `docs/research_decisions/`): real but buy-only short-horizon effect, no beta-adjusted alpha after the disclosure lag.** Kept here for completeness; do not build tasks on it beyond an occasional cluster-buy scan.
- **Data**: capitoltrades.com (free); quiverquant (freemium). Kadoa-style bulk pulls cap at ~5,000 trades — aggregate per-filer.
- **Daily check**: only worth a glance for 3+ member same-sector committee-aligned cluster buys within 2 weeks.
- **Caveats**: 45-day lag kills tradability; range-only amounts; crowded by copy-trading ETFs.

---

## Part 5 — Event / news / calendar-driven signals (E)

*Curator's note: this family is where non-backtestable signals earn their keep — the daily cowork task
is largely "scan these calendars and headline patterns, map to the §1.1 sensitivity table". Same-day
magnitudes below are event-study-style estimates from the sweep; treat directions as conditional on
the surprise, not the event.*

### [E-01] FOMC decision days & Fed-speak
- **Mechanism**: 2:00pm statement/dots move the 2y; 2:30pm presser moves the long end; documented positive announcement-day drift. Jackson Hole + dot-plot quarters (Mar/Jun/Sep/Dec) are the high-variance versions.
- **Sectors & direction**: Dovish surprise → XLRE/XLU/XLK up, XLF mixed; hawkish → XLU/XLRE/XLK down, XLE/XLF relative winners. Note: XLU/XLRE often lag on FOMC days even when rates fall (uncertainty-resolution flows favor cyclicals).
- **Magnitude**: SPX ±0.8–1.2% typical range; XLU/XLRE ±1–2% on a 10bp+ 10y move; the presser frequently reverses the 2:00pm move ("Powell reversal") — fade the knee-jerk.
- **Horizon**: same-day; dot repricing persists days-weeks.
- **Data**: federalreserve.gov FOMC calendar; CME FedWatch (both free).
- **Backtestable**: daily-data-yes (clean event dates since 1994).
- **Daily check**: FOMC or scheduled Powell/Waller/Williams speech today/tomorrow? FedWatch pricing vs yesterday? In blackout (10 days pre-meeting) = quiet tape.
- **Caveats**: Direction requires a view on the surprise; two-stage day (statement vs presser).

### [E-02] CPI / PPI / NFP release-day surprise matrix
- **Mechanism**: 8:30am prints move the 2y 5–10bp within a minute; sector reaction is a pure duration/cyclicality sort on the rate move. Input = deviation from consensus, not level.
- **Sectors & direction**: Hot CPI → sell duration (XLU/XLRE/XLK/IGV), XLE/XLF relative winners; cool → mirror. NFP is regime-dependent: good-news-is-bad-news in inflation regimes, risk-on in growth-scare regimes.
- **Magnitude**: CPI-day SPX ~1% (2022–23) decayed to ~0.5–0.7%; 0.1pp core surprise ≈ 30–50bp SPX and 1%+ XLU-vs-XLF spread. Concentrated in first 30–60 min.
- **Horizon**: same-day; regime info persists weeks.
- **Data**: bls.gov schedule; consensus via TradingEconomics/investing.com; Cleveland Fed nowcast as whisper (all free).
- **Backtestable**: daily-data-yes (surprise archives).
- **Daily check**: econ calendar for 8:30 prints; note consensus, nowcast whisper, and the current regime (is the tape selling strong data or weak data?).
- **Caveats**: Good/bad-news mapping flips by regime; shutdown-delayed stale prints get discounted.

### [E-03] NVDA earnings → SOXX / semi-complex spillover
- **Mechanism**: NVDA is the AI-capex nowcast; its DC revenue + guide reprice suppliers, competitors, memory, power names the same evening (off-cycle: late Feb/May/Aug/Nov).
- **Sectors & direction**: Beat-and-raise → SOXX/XLK up, spillover to AVGO/ANET, MU, VRT + CEG/VST (XLU), TSM. Miss → chain down, defensives relative winners. IGV reacts less (second-derivative AI play).
- **Magnitude**: Options imply ±6.5–8% (avg implied ±8.3%); realized has undershot implied 7+ straight quarters. SOXX ±1.5–3% next day; NVDA ~8% of SOXX (weight-capped) but ~15% of XLK.
- **Horizon**: same-day + 1–3 day supply-chain drift.
- **Data**: earningswhispers for date; marketchameleon/barchart for implied move (free tiers).
- **Backtestable**: daily-data-yes (event dates + daily returns).
- **Daily check**: NVDA or top-5 SOXX name reporting within 48h? Implied move? Positioning into it (±5% prior week = asymmetry)?
- **Caveats**: Chronically priced-in — straddles have lost repeatedly; guide > print; "good but not perfect" sells off an extended SOXX.

### [E-04] Hyperscaler capex guidance → SOXX vs IGV divergence
- **Mechanism**: MSFT/GOOGL/META/AMZN calls (late Jan/Apr/Jul/Oct) set the AI capex budget = semi revenue; the spender's own stock often falls on margin fear; software trades the opposite leg.
- **Sectors & direction**: Capex-raise week → SOXX > IGV, XLU power names up. Capex-discipline / "AI efficiency" narrative → IGV > SOXX. DeepSeek day (2025-01-27) is the template: NVDA −17%, SOX −9%, VST −28% while software outperformed.
- **Magnitude**: Aggregate guide revisions +10%+ → 2–4% SOXX-vs-IGV within a week; single-name spenders ±5–11%.
- **Horizon**: days (pair trade), quarters (cycle).
- **Data**: earnings calendar + transcripts (free); tally the four capex guides each season (cross-ref X-06).
- **Backtestable**: with-effort (transcript-extracted guidance series).
- **Daily check**: which hyperscaler reports tonight; scan for capex guidance vs prior; off-season watch conference pre-announcements.
- **Caveats**: Mapping inverts on efficiency news; only delta-vs-whisper moves prices; ORCL/PLTR inside IGV dilute the hedge.

### [E-05] Monthly semi-cycle cadence: TSM revenue + SIA/WSTS + SEMI billings
- **Mechanism**: TSM monthly revenue (~10th) = highest-frequency public AI-demand read; SIA monthly sales (first week, 2m lag) and SEMI billings date the broader cycle.
- **Sectors & direction**: Accelerating TSM YoY → long SOXX/XLK; decelerating → rotate SOXX→IGV or defensives. WSTS YoY inflections mark multi-month SOXX turns.
- **Magnitude**: Single releases small (±0.5–1% TSM ADR) — trend signal; cycle turns precede 20–40% SOXX swings.
- **Horizon**: weeks-months.
- **Data**: investor.tsmc.com monthly revenue; semiconductors.org; semi.org (all free). Book-to-bill discontinued 2017 — billings momentum is the surviving series.
- **Backtestable**: daily-data-yes for TSM-YoY → SOXX forward returns; with-effort for WSTS vintages.
- **Daily check**: ~10th: TSM print vs prior YoY trend; first week: SIA headline growth.
- **Caveats**: Lumpy (FX, shipment timing); everyone watches — only inflections carry signal.

### [E-06] Semi bellwether earnings: ASML bookings, AVGO AI guide, MU memory
- **Mechanism**: Three off-NVDA cycle reads: ASML bookings = 12–18m forward fab capex; AVGO = AI networking/custom silicon; MU = memory first-mover, reports 2 weeks before everyone (late Dec/Mar/Jun/Sep).
- **Sectors & direction**: Strong → SOXX/XLK up; ASML miss hits equipment (AMAT/LRCX/KLAC) 1.5–2× SOXX; MU miss hits memory but can spare AI logic — watch internal dispersion.
- **Magnitude**: Reporter ±8–16%; SOXX sympathy ±2–5% on genuine cycle news. (ASML Oct-2024 bookings leak: ASML −16%, SOX −5.3%; AVGO Dec-2024 AI-SAM guide: +24%.)
- **Horizon**: same-day + one-week drift.
- **Data**: earnings calendars (free); ASML reports pre-US-open — SOXX gap set by 9:30.
- **Backtestable**: daily-data-yes (surprise → next-day/5d returns).
- **Daily check**: ASML/AVGO/MU/TSM within 48h? MU = earliest cycle read each quarter — flag it.
- **Caveats**: ASML bookings lumpy (single EUV orders); AVGO sandbagging by design; MU memory-specific.

### [E-07] JPM-led bank earnings kickoff → XLF
- **Mechanism**: JPM/WFC/C (mid-Jan/Apr/Jul/Oct) open the season; NII guide, trading revenue, provisions, Dimon commentary set the XLF template.
- **Sectors & direction**: NII up + benign credit → XLF and especially KRE up. Reserve builds / consumer deterioration → XLF down and bleeds into XLY/XLI as a macro warning.
- **Magnitude**: JPM ±2–4%; XLF ±1–2% kickoff day; KRE amplifies credit commentary 1.5–2×.
- **Horizon**: same-day + sets tone for the 2-week bank window.
- **Data**: earnings calendars, JPM IR (free).
- **Backtestable**: daily-data-yes (kickoff-day XLF has positive lead correlation with season XLF).
- **Daily check**: mid-month Jan/Apr/Jul/Oct: which banks pre-open; scan "NII guidance", "provisions", "charge-offs" by 7:30am.
- **Caveats**: JPM scale idiosyncrasies; trading beats dismissed as low-quality; Dimon soundbites move tape independently.

### [E-08] Sector guidance-revision breadth (earnings-season tape)
- **Mechanism**: Positive-to-negative guidance ratio + revision breadth per sector identify upgrade/downgrade cycles; price follows with multi-week lag.
- **Sectors & direction**: Long 2–3 improving-revision sectors, avoid deteriorating; strongest at inflections (energy 2021–22, AI 2023–26 vs staples).
- **Magnitude**: Top-vs-bottom revision-breadth spread worth several %/quarter, decaying as season ends.
- **Horizon**: weeks (weekly rebalance in season).
- **Data**: FactSet Earnings Insight PDF — free every Friday; Yardeni free charts.
- **Backtestable**: with-effort (archived weekly series).
- **Daily check**: Friday: pull Earnings Insight, note where guide-cuts cluster; in-season: count guide-downs per sector in the morning scan.
- **Caveats**: Revisions lag price at turns; small-N for XLRE/XLB.

### [E-09] OPEC+ meetings & quota decisions → XLE
- **Mechanism**: Ministerials/JMMC (roughly monthly, often weekends) set supply; surprise cuts gap crude and XLE at next open.
- **Sectors & direction**: Cut → XLE up (E&Ps > majors > refiners); XLI airlines down. Raise/compliance breakdown → XLE down, airlines relative winners.
- **Magnitude**: Genuine surprises: crude ±4–7%, XLE ±2–4.5% (Apr-2023 surprise cut: WTI +6%, XLE +4.5%); telegraphed rollovers <0.5%.
- **Horizon**: same-day gap (often Monday); persists if the balance path changed.
- **Data**: opec.org calendar + PRs; delegate-leak headlines carry most of the move pre-meeting.
- **Backtestable**: with-effort ("surprise" classification needs judgment).
- **Daily check**: OPEC+ meeting this week? Friday: leak scan; Monday: crude futures gap = verdict before US open.
- **Caveats**: Leaks make meetings non-events; XLE capital-discipline era damps crude beta.

### [E-10] EIA Wednesday petroleum inventories → XLE intraday
- **Mechanism**: Wed 10:30am ET report vs consensus moves WTI in minutes; API Tuesday 4:30pm sets the whisper; crude→XLE beta ~0.4–0.6.
- **Sectors & direction**: Big draw → crude/XLE up (E&Ps lead); build → down. Gasoline draws favor refiners (VLO/MPC/PSX) over integrateds.
- **Magnitude**: 3–5mb surprise: WTI ±1–3%, XLE ±0.5–1.5% intraday.
- **Horizon**: intraday-to-same-day; fades unless confirming a multi-week trend.
- **Data**: eia.gov (free); consensus at investing.com; API overnight.
- **Backtestable**: daily-data-yes.
- **Daily check**: Wednesdays ~10:25: consensus + API print, then the release; note Cushing/gasoline sub-lines.
- **Caveats**: Single-week noise (SPR, weather); muted when OPEC/geopolitics dominate.

### [E-11] Geopolitical oil-supply shocks → XLE vs market
- **Mechanism**: Supply-disrupting geopolitics gap crude; XLE is the only sector with reliable positive beta to the shock while the tape sells off — a rare same-day hedge.
- **Sectors & direction**: XLE up (XLI defense too); airlines/transports down; big enough → everything but XLE down. (Jun-2025 Israel-Iran: Brent +7%, XLE +1.7%, SPX down; 2022 Russia: XLE +13% in a down month.)
- **Magnitude**: Crude +5–12% on genuine supply risk; XLE beats SPX 2–5% same week; retraces fast if no barrels actually lost.
- **Horizon**: same-day gap; persistence only with actual supply loss.
- **Data**: headline-driven; Brent overnight; Polymarket/Kalshi conflict markets for probability.
- **Backtestable**: judgmental.
- **Daily check**: overnight Brent gap >2% = geopolitics scan; crude up + ES down → XLE-over-market rotation is on.
- **Caveats**: Risk premium without lost barrels decays in days — fade, don't chase.

### [E-12] Atlantic hurricane season (Jun–Nov) → refiners, insurers, utilities
- **Mechanism**: Gulf landfall threats shut refining capacity → cracks spike (Harvey 2017: gasoline crack +25%); insurers price expected losses pre-landfall.
- **Sectors & direction**: Pre-landfall: refiners up on cracks, P&C insurers (TRV/ALL/CB in XLF) −1–3%, Gulf utilities down. Post: insurers rally on "less than feared"; generators/rebuild names (GNRC, URI) up.
- **Magnitude**: Major-hurricane weeks: refiner sub-group ±3–8%; headline ETF moves <1% — an intra-sector single-name trade.
- **Horizon**: days (formation → landfall → assessment).
- **Data**: nhc.noaa.gov cones (free); RBOB crack via barchart.
- **Backtestable**: with-effort.
- **Daily check**: Jun–Nov: NHC 7-day outlook; Gulf-bound system ≥40% odds → watch RBOB/WTI spread + insurer tape.
- **Caveats**: Well-forecast storms priced days ahead; insurer relief-rally short is crowded.

### [E-13] FDA/PDUFA & drug-pricing policy headlines → XLV
- **Mechanism**: Two clocks: scheduled PDUFA/adcomm binaries (single-name), and unscheduled pricing-policy headlines (IRA lists, MFN orders) hitting large pharma broadly.
- **Sectors & direction**: Pricing crackdown → XLV down (pharma > biotech > devices); vague-on-details follow-through → relief rally (May-2025 MFN order = template). Approvals: single-name ±10–30%, XLV <0.3%.
- **Magnitude**: Policy headlines: XLV −1–2% day one, 50%+ retraced within a week.
- **Horizon**: same-day; policy premium builds/decays over months.
- **Data**: biopharmacatalyst PDUFA calendar (free tier); fda.gov adcomm calendar; cms.gov/White House feeds.
- **Backtestable**: judgmental (policy); with-effort (PDUFA event study, single names).
- **Daily check**: scan "drug pricing", "MFN", "IRA negotiation", HHS/FDA personnel; check this week's PDUFA dates vs XLV top-20.
- **Caveats**: Policy bark > legislative bite — selloffs have been fades for a decade; XLV is LLY-driven (~12%) — obesity news swamps all.

### [E-14] CMS Medicare Advantage rate notices → managed care
- **Mechanism**: Statutory calendar: Advance Notice (~late Jan) proposes, Final (~first Monday of April) sets MA rates; the surprise vs advance is the trade.
- **Sectors & direction**: Better-than-proposed final → managed care up (HUM most levered, then UNH/CVS/ELV/CNC), XLV +0.5–1%. Weak January proposal → managed care down.
- **Magnitude**: Rate-day surprises: names ±5–12% (Apr-2025: final +5.06% vs +2.23% proposed → HUM +10%, UNH +6%; Apr-2026: +2.48% vs +0.09% → UNH +11%, HUM +12%).
- **Horizon**: next-open gap (release after close); sets 12m sector earnings tone.
- **Data**: cms.gov newsroom (free, pre-scheduled dates); Oct star ratings as secondary event.
- **Backtestable**: daily-data-yes (15+ years of announcement dates; HUM/UNH as levered instruments).
- **Daily check**: late Jan + first week of April: notice due? After 4pm: final-vs-advance spread = the signal.
- **Caveats**: Utilization trends can swamp a good rate; UNH idiosyncratic risk (DOJ/Optum) contaminates.

### [E-15] Election cycles → sector policy trades
- **Mechanism**: Elections reprice policy expectations overnight (2024-11-06: XLF +6.2%, regionals +13%, TAN −10%+).
- **Sectors & direction**: R-sweep: long XLF/XLE/defense, short clean energy/tariff victims; D-sweep: mirror; gridlock: fade all policy trades.
- **Magnitude**: Day-after: winners +3–6%, losers −5–12%; positioning builds ~3 months prior — trade the odds, not the date.
- **Horizon**: weeks pre + violent day-after gap + months of decay.
- **Data**: Polymarket/Kalshi odds (free); TAN/XLE ratio as the D-odds tracker.
- **Backtestable**: with-effort (tiny N; odds-weighted daily testable 2016+).
- **Daily check**: election years from ~Aug: odds delta vs sector-pair moves; post-election: which trades overshot the legislative reality.
- **Caveats**: N tiny; 2016's "obvious" trades half-reversed; only pays on polling misses.

### [E-16] Tariff & China export-control headlines → SOXX
- **Mechanism**: Semis carry 25–30% China revenue + Taiwan concentration; tariff/BIS-rule escalations cut addressable revenue directly. Semis are the highest-beta tariff instrument.
- **Sectors & direction**: Escalation → SOXX down hard, XLK/XLI down, XLP/XLU relative winners, KRE/XLRE spared; de-escalation → violent SOXX squeezes (2025-04-03 "Liberation Day": SOX −9.9%; Apr 9 pause: SOX +18.7%). Export controls hit equipment + NVDA China SKUs specifically.
- **Magnitude**: Major escalation days SOXX −4–10%; relief +5–19%; "considering tariffs" headlines ±1–2% and fade.
- **Horizon**: same-day gap; regime persists through the negotiation cycle.
- **Data**: headline-driven; bis.doc.gov, USTR (free); Polymarket tariff markets.
- **Backtestable**: judgmental (headline taxonomy); the "SOXX 2× SPX on tariff days" conditional is verifiable.
- **Daily check**: pre-market scan "tariff", "export controls", "BIS", "Section 301", "chip curbs"; check whether SOXX−SPX futures spread already reflects it.
- **Caveats**: Extreme headline-fatigue decay; carve-outs neuter announced rules; direction inverts when controls imply subsidy offsets.

### [E-17] Antitrust & platform-regulation → XLK/XLC mega-caps
- **Mechanism**: DOJ/FTC suits and remedy rulings hit names that are 40%+ of XLC (GOOGL+META) and 40%+ of XLK. Filing days small; ruling days large.
- **Sectors & direction**: Adverse-ruling risk: XLC > XLK; lenient remedies → relief rallies + cross-name spillover (Sep-2025 Google remedies: GOOGL +8–9%, AAPL +4%).
- **Magnitude**: Filings −1–2.5% single name, fades; rulings ±5–9% name, ±1.5–3% XLC.
- **Horizon**: same-day rulings; multi-year arcs between.
- **Data**: justice.gov/ftc.gov feeds (free); ruling windows flagged by sell-side previews.
- **Backtestable**: judgmental (small N).
- **Daily check**: scan "DOJ/FTC/antitrust/remedies/DMA" × GOOGL/META/AAPL/AMZN/MSFT; know the next scheduled ruling date.
- **Caveats**: Market discounts ~zero until a ruling is imminent; remedies land lighter than feared (fade the fear).

### [E-18] AI data-center & power-deal news → XLU as the AI-power trade
- **Mechanism**: Hyperscaler nuclear/power PPAs reprice unregulated generators inside XLU (CEG/VST/NRG); FERC rejections and AI-capex doubt are equally violent the other way. **XLU is now partially high-beta — position accordingly.**
- **Sectors & direction**: New PPA → named generator +8–22%, XLU up modestly; rejection or AI doubt → generators down double-digits (CEG-MSFT deal: CEG +22%; FERC Talen rejection: CEG −13%; DeepSeek day: VST −28%).
- **Magnitude**: Single names ±8–28%; XLU ±1–2%; XLU-vs-XLP spread now proxies the AI-power premium.
- **Horizon**: same-day gaps; multi-year theme.
- **Data**: company PRs, ferc.gov dockets (free); hyperscaler capex calls (E-04/X-06) are the upstream feed.
- **Backtestable**: judgmental (deal catalog small); the XLU/XLP correlation-regime shift is testable daily.
- **Daily check**: scan "data center", "PPA", "nuclear", "co-location", "FERC", "gigawatt"; any capex event doubles as an XLU-generator event.
- **Caveats**: Regulated ~60% of XLU doesn't participate; crowds fast, unwinds on any AI-capex doubt.

### [E-19] Treasury QRA, debt-ceiling & shutdown events → rate-sensitive sectors
- **Mechanism**: Quarterly Refunding (est. Monday, composition Wednesday 8:30am; early Feb/May/Aug/Nov) sets long-end supply (Aug-2023 QRA kicked off the 10y's run to 5% — XLU/XLRE bled 3 months; Nov-2023 lighter coupons ignited the duration rally). Shutdowns also black out BLS data, muting E-02.
- **Sectors & direction**: Coupon-heavy surprise → XLU/XLRE/XLK down; bill-tilted → duration sectors rally. Shutdown scares → XLP/XLU classic defensives; defense primes wobble on appropriations.
- **Magnitude**: QRA surprise: 10y ±5–15bp same morning → XLU/XLRE ±1–2%; the 2023 episodes moved duration sectors 8–10% over following weeks. Shutdowns: SPX historically flat-to-up through them.
- **Horizon**: same-day + multi-week supply regime.
- **Data**: home.treasury.gov refunding page (free, scheduled); Kalshi/Polymarket shutdown odds.
- **Backtestable**: with-effort (surprise needs dealer-expectation data).
- **Daily check**: first week of Feb/May/Aug/Nov: Monday estimate then Wednesday composition — watch the 10y at 8:30; late Sep: shutdown odds.
- **Caveats**: QRA only matters when term premium is the active worry; shutdown fear is a reliable fade.

### [E-20] Apple product-launch cycle → XLK
- **Mechanism**: September iPhone event + June WWDC are buy-rumor/sell-news setups for ~14–15% of XLK; suppliers trade the same calendar.
- **Sectors & direction**: Typical September event: AAPL flat-to-down, XLK drag ~10–20bp; genuine platform surprises invert (WWDC-2024 Apple Intelligence: AAPL +7.3% next day).
- **Magnitude**: AAPL event-day ±1–2% typical, ±7% on narrative shifts; XLK ≈ 0.15× AAPL move.
- **Horizon**: same-day + pre-event drift weeks (long into event, flat after is the pattern).
- **Data**: Apple newsroom (dates ~2 weeks ahead); supply-chain leaks set expectations.
- **Backtestable**: daily-data-yes (event dates archived since 2007).
- **Daily check**: Apple event this month? Track run-up; on the day, judge announcements vs leak-set expectations.
- **Caveats**: Hardware 95% priced by leaks; AAPL's XLK weight slipping; decayed as upgrade cycles lengthened.

---

## Part 6 — IGV vs SOXX deep dive (X)

*Curator's note: the highest-value family for this playbook given the §1.5 finding — the pair has
decoupled (daily corr 0.45 last 2y) and the monthly spread averages ±4.2%. Context as of mid-2026:
memory-price supercycle (DRAM contract +90–100% QoQ prints), hyperscaler capex guided ~$725B (+77%
YoY), software de-rated below the S&P forward P/E for the first time ever, SOXX-vs-IGV trailing-1y
spread ~171pp — the widest in the pair's history. The cross-checks: rates trend (§1.3 A−) and credit
(B) are the backtested macro drivers; the entries below are the fundamental clock.*

### [X-01] SIA/WSTS global semiconductor sales YoY (second derivative)
- **Mechanism**: SOXX earnings are levered to the ~3.5–4yr global chip revenue cycle; software revenue is contracted/acyclical to it. YoY of 3MMA sales = the canonical cycle clock.
- **Direction**: YoY accelerating → SOXX over IGV; rolling over from peak → IGV.
- **Magnitude**: −20% YoY (2023 trough) → +104% YoY (May 2026); WSTS 2026 forecast +90% to $1.5T (memory +~250%). SOX relative tops historically *lead* the sales-YoY peak by 2–4 months — the peak print confirms, doesn't lead.
- **Horizon**: 3–9 months.
- **Data**: semiconductors.org (~first week of M+2, free); wsts.org forecasts 2×/yr.
- **Backtestable**: with-effort (monthly, stitch archives).
- **Daily check**: release day only: YoY, 3M change in YoY, distance from cycle peak; flag >5pp deceleration from peak.
- **Caveats**: 2026 YoY is ASP-driven (memory prices), not units — price-led peaks roll over violently; 5–8 week lag; market front-runs by 1–2 quarters.

### [X-02] Korea semiconductor exports (1st-of-month + 20-day flash)
- **Mechanism**: Korea = Samsung + SK Hynix = the world's memory complex; earliest hard-data read on the global cycle (full month on day 1, 20-day flash ~the 21st). Leads SIA sales by 1–2 months.
- **Direction**: Chip-export YoY accelerating → SOXX; >10pp deceleration from trend = early turn warning → IGV.
- **Magnitude**: Jul 1–20 2026: semi exports +180% YoY. Tightest correlation to MU (top SOXX weight ~11.6%) and the memory sleeve.
- **Horizon**: weeks-months.
- **Data**: Korea customs 20-day flash via TradingEconomics (free); MOTIE full month day 1.
- **Backtestable**: with-effort.
- **Daily check**: only the 1st and ~21st: semis-line YoY vs prior print; **two consecutive decelerations = de-risk the SOXX leg**.
- **Caveats**: Working-day/FX distortions; ASP-driven — can stay hot on prices while units fade; extreme base effects after +180% prints.

### [X-03] TSMC monthly revenue YoY
- **Mechanism**: TSM (~7–8% of SOXX, physical throughput of NVDA/AMD/AVGO silicon) reports monthly (~10th) — highest-frequency company-level AI-demand read.
- **Direction**: 3MMA YoY accelerating → SOXX; below guidance-implied run-rate → IGV (and flags NVDA/AVGO risk).
- **Magnitude**: 2026: Mar +45%, Apr +17.5%, May +30%, Jun +68% (record); monthly prints lump ±25pp — only the 3MMA is signal.
- **Horizon**: weeks-months.
- **Data**: investor.tsmc.com/english/monthly-revenue (free, history to 2003).
- **Backtestable**: with-effort.
- **Daily check**: ~10th: 3MMA YoY vs prior; implied QTD vs guidance; >5pp shortfall → trim SOXX-over-IGV.
- **Caveats**: NT$ FX noise; shipment-timing lumps; confirms rather than diversifies the AI bet (AI/HPC >60% of revenue).

### [X-04] Memory spot prices — DXI / DRAM-NAND spot vs contract
- **Mechanism**: Memory is the most cyclical, price-transparent semi segment and now SOXX's biggest lever (MU top weight; memory > half of 2026 industry revenue). Spot leads contract by 1–2 quarters.
- **Direction**: Spot rising / spot-over-contract widening → SOXX; **spot rolling over while contract still rises = the classic late-cycle top signal → IGV**.
- **Magnitude**: 1Q26 DRAM contract +93–98% QoQ (records); 3Q26 server DRAM guided only +13–18% QoQ — deceleration already underway.
- **Horizon**: days-weeks (spot), months (contract inflection).
- **Data**: DXI daily at dramexchange.com (headline free); trendforce.com/price/dram/dram_spot (free daily); contract PRs monthly.
- **Backtestable**: daily-data-yes (DXI history from 2003, scrape).
- **Daily check**: DXI daily %chg + 20d slope; DDR5 spot direction; **flag first sustained (5d+) spot decline after a parabolic run**.
- **Caveats**: LTAs now smooth contract prices, muting the signal; spot market thin vs hyperscaler direct deals; spot top → SOXX top gap can be only weeks.

### [X-05] Semiconductor days-of-inventory (DOI) cycle
- **Mechanism**: Falling DOI = pricing power and upward revisions; DOI building above seasonal norms = downcycle 2–3 quarters out. Software has no inventory — one-sided signal.
- **Direction**: DOI falling YoY / distributor inventories below band → SOXX; restock complete + DOI building → IGV.
- **Magnitude**: TI distributor inventory normalized in Q1-2026, nine quarters after the analog peak; mature-node excess cleared — analog/industrial restock is a second demand leg.
- **Horizon**: months (quarterly data).
- **Data**: 10-Qs (TI/ADI/NXP/MCHP); MacroMicro aggregate DOI chart (freemium).
- **Backtestable**: with-effort.
- **Daily check**: none; each earnings season tally DOI YoY direction across 8–10 constituents + distributor book-to-ship commentary.
- **Caveats**: Quarterly and stale; AI inventory (HBM/GPUs) is pre-sold so DOI misleads there; strategic tariff stockpiling fakes demand.

### [X-06] Hyperscaler capex guidance revisions (MSFT/GOOGL/AMZN/META)
- **Mechanism**: Hyperscaler capex IS semi revenue — and compresses software-side FCF margins. The four quarterly guides are the single biggest fundamental driver of the pair.
- **Direction**: Raised guides → SOXX over IGV. **The first flat/cut guide from any of the four is the regime-flip trigger** — expect violent SOXX underperformance and an IGV relief rally.
- **Magnitude**: 2026 combined guided ~$725B (+77% vs 2025's $410B; AMZN ~$200B, MSFT ~$190B, GOOGL $175–185B, META $125–145B); 2027 street >$1T. Each ~$10B raise ≈ low-single-digit % SOXX revenue tailwind.
- **Horizon**: months; discrete events late Jan/Apr/Jul/Oct.
- **Data**: earnings calls/10-Qs (free); track capex guidance language verbatim.
- **Backtestable**: with-effort (event study: guide change vs next-63d spread).
- **Daily check**: earnings weeks: sum of latest FY guides vs prior; any single-name deceleration in capex-growth language; depreciation-drag commentary (hurts IGV's MSFT/ORCL EPS).
- **Caveats**: MSFT/ORCL sit in IGV — cuts hurt their cloud narrative too, the flip trade isn't clean; capex is sticky and announced late; SPV/lease structures blur totals.

### [X-07] "AI eats software seats" — NRR breadth deterioration
- **Mechanism**: Agentic AI cannibalizes per-seat licensing; falling net-revenue-retention breadth is the hard-data confirmation of the narrative that de-rated IGV (~$2T SaaS market cap erased since start of 2026; software forward P/E 22.7× — below the S&P 500 for the first time ever).
- **Direction**: NRR deterioration broadening → SOXX over IGV; **NRR stabilization + quantified AI-upsell (price-per-seat up offsetting seats down) is the contrarian long-IGV trigger**.
- **Magnitude**: Median software EV/R ~3.4× (Mar 2026); enterprise software 5.6×→4.2× in Q1-26 alone; IGV top-10 down 19–43% YTD-2026. AI-native platforms still 25–30× EV/R — bifurcation, not uniform decay.
- **Horizon**: months (quarterly cadence).
- **Data**: 10-Qs/shareholder letters; SEG annual SaaS report, multiples.vc (free).
- **Backtestable**: judgmental (inconsistent disclosure).
- **Daily check**: in season: log every IGV-top-20 NRR/seat-count print vs prior quarter; count NRR beats vs misses.
- **Caveats**: NRR definitions vary; one credible "AI monetization" quarter (e.g. Copilot attach inflection) reverses the narrative; heavily priced already.

### [X-08] 10y real-rate impulse (duration spread trade)
- **Mechanism**: Software's value sits further out on recurring-revenue DCFs — historically the more rate-sensitive leg (2022: IGV −35% vs SOXX −30% with software EV/S halving).
- **Direction**: Real yields falling → IGV over SOXX; rising → SOXX (relatively). **Verify the sign with a rolling beta before trading — regime-dependent.**
- **Magnitude**: **In-repo: IGV−SOXX spread β = −9bp per +10bp real-rate day (t=−2.8 full sample); −20bp per +10bp nominal (t=−6.8). And the monthly version is the A− predictive signal (§1.3): 10y up over past month → next-month spread −1.42%/mo.** 2025–26 rolling betas unstable — AI-narrative beta now rivals rate beta.
- **Horizon**: days-weeks.
- **Data**: FRED `DFII10`, `DGS10`; yfinance IGV/SOXX.
- **Backtestable**: daily-data-yes (done).
- **Daily check**: Δreal 1d vs 20d avg; recompute rolling 63d spread beta weekly; only trade the impulse when |β| t-stat > 2.
- **Caveats**: Beta instability is the whole caveat; CPI/FOMC days conflate growth and rate shocks.

### [X-09] Relative earnings-revision breadth (SOXX vs IGV constituents)
- **Mechanism**: Bottom-up NTM-EPS revision breadth leads relative performance by weeks-months; the AI boom has produced the most lopsided revision spread on record.
- **Direction**: SOXX-minus-IGV breadth positive and widening → SOXX; **narrowing spread (semi upgrades stalling while software downgrades bottom) is the earliest fundamental reversal signal → IGV**.
- **Magnitude**: AI-infrastructure 2026 EPS revised +55% since Dec-2024 vs S&P ex-AI −1%; semis ≈ 39% of total 2026 S&P EPS growth.
- **Horizon**: weeks-months.
- **Data**: FactSet Earnings Insight (weekly free summary); constituent-level needs paid. yfinance analyst fields unreliable.
- **Backtestable**: with-effort (point-in-time estimates DB).
- **Daily check**: weekly: % of top-15 SOXX names with rising NTM EPS minus same for IGV; **alert when the spread halves from peak**.
- **Caveats**: Revisions chase price (endogeneity); NVDA/MU herding makes SOXX breadth binary.

### [X-10] IGV/SOXX ratio trend & relative momentum
- **Mechanism**: Industry-pair relative strength persists when driven by a slow-moving fundamental (AI capex) — exactly when momentum should work best.
- **Direction**: Ratio below 200dma + negative 12-1M relative return → stay SOXX-over-IGV; ratio reclaiming 50dma with breadth confirmation → the turn.
- **Magnitude**: Trailing 1y: SOXX +179.5% vs IGV −1.9% — ~171pp, widest ever. **In-repo caveat: naive 3M ratio momentum has NO monthly predictive edge (§1.5) — use the trend state as *position context* and let X-06/X-04/X-09 time the turn.**
- **Horizon**: weeks-months.
- **Data**: yfinance IGV, SOXX (both since 2001 — cleanest backtest in this family).
- **Backtestable**: daily-data-yes (done).
- **Daily check**: ratio vs 50/200dma, 12-1M rel return sign, 20d z-score on 3y window (z < −2 = snap-back risk, tighten stops on short-IGV).
- **Caveats**: Vicious counter-trend rallies at capitulation extremes; momentum crashes when the capex driver inflects — X-06 is the override.

### [X-11] Relative valuation spread mean reversion (software EV/S vs semi P/E)
- **Mechanism**: Multi-year z-score extremes in the cross-sector valuation spread eventually revert — but only with a catalyst, on a quarters horizon.
- **Direction**: Current state (software fwd P/E below S&P for the first time; semi P/Es inflated by a memory-EPS spike that mean-reverts) favors contrarian long-IGV/short-SOXX **at extremes only, with a catalyst**.
- **Magnitude**: "Cheap got cheaper" has already run 4+ quarters — demonstrating the signal's poor timing value alone.
- **Horizon**: months to 18 months (slowest in this family).
- **Data**: multiples.vc monthly (free); use mid-cycle or P/S for semis to dodge peak-EPS distortion.
- **Backtestable**: with-effort.
- **Daily check**: none; monthly z-score (5y window); **arm only at |z|>2 AND a confirming catalyst from X-04/X-06/X-07/X-13**.
- **Caveats**: Valuation is a condition, not a trigger; semi "cheap P/E" at memory peaks is the classic value trap; structural seat-model damage can permanently reset software's fair multiple.

### [X-12] Mega-cap earnings-event calendar (NVDA/AVGO/MU vs MSFT/ORCL/CRM)
- **Mechanism**: Pair vol clusters around scheduled prints: NVDA/AVGO/MU/AMD ≈ 35%+ of SOXX; MSFT/ORCL/PLTR/CRM/NOW dominate IGV (top-10 ≈ 59%). Guidance, not EPS, moves the ETF; post-earnings drift extends 1–4 weeks.
- **Direction**: Semi bellwether beat-and-raise → add SOXX leg; software guide-downs → press short-IGV; fade if guides disappoint the priced implied move.
- **Magnitude**: NVDA print: implied ±5–8%, ≈ ±0.5–0.7% mechanical SOXX impact from its capped weight but sympathy multiplies to several %.
- **Horizon**: days (event) → 4 weeks (drift).
- **Data**: earnings calendars; straddle-implied moves (broker/free tiers).
- **Backtestable**: with-effort (guide-direction event study).
- **Daily check**: next 2 weeks' calendar for top-5 holdings of each ETF; implied vs 8-quarter realized; **avoid initiating new pair risk inside 48h of NVDA/MSFT prints unless expressing the event view deliberately**.
- **Caveats**: SOXX weight caps mute NVDA's index impact vs narrative impact; ORCL/MSFT carry AI-capex identity inside IGV — an NVDA blowout can lift both legs and net to nothing.

### [X-13] Software take-private / LBO wave (PE floor under IGV)
- **Mechanism**: When software gets cheap and LBO financing opens, PE take-privates at 30–40% premiums floor mid-cap software and signal smart-money disagreement with "AI kills SaaS".
- **Direction**: Accelerating take-privates + tightening HY spreads → relative long IGV; deal drought + wide financing spreads → SOXX.
- **Magnitude**: H2-25/Q1-26 software take-private flow highest since 2021 (Thoma Bravo $24.3B fund; Dayforce $12.3B; 2026 Kneat at +40% premium; TB calling the selloff "an overreaction").
- **Horizon**: months-quarters.
- **Data**: deal PRs, pe-insights.com (free); HY OAS as the financing gauge.
- **Backtestable**: judgmental (small N).
- **Daily check**: scan for new software take-private announcements (premium %, EV/ARR paid); HY OAS 20d trend.
- **Caveats**: Floor applies to mid-caps at 3–8× ARR, not IGV's mega-cap top (MSFT+ORCL ≈ 17–18%) — works better for equal-weight XSW; deals remove the cheapest names, mechanically raising IGV's multiple.

### [X-14] Semi equipment billings (SEMI / SEAJ) — capex confirmation
- **Mechanism**: Equipment billings = hard-dollar confirmation that capex intentions convert to orders; the equipment sleeve (AMAT/LRCX/KLAC ≈ 10–12% of SOXX) trades on it. NA book-to-bill discontinued Dec-2016.
- **Direction**: Billings YoY accelerating → SOXX; **billings decelerating while chip sales boom = capex cresting first, early late-cycle warning → IGV**.
- **Magnitude**: 1Q26 global billings $36.55B, only +14% YoY while chip sales run +90–104% — an ASP-led boom, not a wafer-capacity boom.
- **Horizon**: months.
- **Data**: SEMI quarterly PR (free); SEAJ Japan monthly (~3rd week, free) = best monthly proxy; ASML/AMAT/LRCX bookings commentary quarterly.
- **Backtestable**: with-effort.
- **Daily check**: monthly SEAJ YoY on release; equipment-name bookings commentary each season.
- **Caveats**: Equipment lags at tops, leads at bottoms; China export-control distortions ±20% regionally.

### [X-15] Global manufacturing cycle vs US opex cycle (PMI spread)
- **Mechanism**: Ex-AI, semis are a global industrial-cycle proxy (autos/industrial/consumer ≈ 40% of demand); software is domestic budgeted opex, recession-lagging.
- **Direction**: Global M-PMI new orders rising → SOXX over IGV; contraction with resilient US corporate budgets → IGV as the defensive-relative leg.
- **Magnitude**: Pre-2023: 6M relative returns correlated ~0.5–0.6 with global PMI momentum; AI capex has partially decoupled it — secondary/regime filter now, reasserts if the analog/auto restock (X-05) becomes the marginal driver.
- **Horizon**: months.
- **Data**: S&P Global / ISM / JPM Global M-PMI (1st business day, free headlines).
- **Backtestable**: with-effort.
- **Daily check**: 1st business day only: global new-orders delta + new-orders-minus-inventories; **regime flag: PMI rising + DOI falling (X-05) = strongest SOXX configuration**.
- **Caveats**: The AI sleeve (NVDA/AVGO/MU) doesn't care about PMIs — works through TXN/NXP/ADI (~10% of SOXX); survey head-fakes common.

---

## Part 7 — Generating daily cowork tasks

The playbook feeds a **daily sector brief** task. Structure: a mechanical tier a script computes, a
calendar tier keyed to dates, and a judgment tier (headline scan + interpretation). Everything a task
needs is referenced by signal ID.

### 7.1 Signal tiers for the daily task

**Tier 1 — mechanical daily readings** (computed by `scripts/sector_signal_scan.py`, free data):

| Reading | Signals | What to report |
|---|---|---|
| Macro shock decomposition (1d/5d/20d): Δ10y, Δreal, Δ2s10s, ΔUSD, Δoil, ΔHYG−LQD, ΔVIX | M-01/02/03/06/07/11 | Which shocks exceeded thresholds; expected sector map (§1.1) vs *actual* sector moves → flag dislocations |
| Sector 1d/20d rel-to-SPY returns + ranks | T-01 context | Leaders/laggards, rank changes into/out of top-3/bottom-3 |
| SOXX/SPY ratio vs 50/200dma + divergence check | **T-13 (grade A)** | Risk-on/off dial state; flag state changes |
| IGV/SOXX ratio state + 20d z-score + trailing-1M rate trend | **T-14, X-08/X-10 (A−)** | Pair positioning context + the rates-based next-month lean |
| VIX level/percentile + ^VIX/^VIX3M state machine | T-10/T-11 | contango / inverted / resolved; re-risk trigger on resolution |
| Breadth: count of 11 sectors above 200dma; RSP/SPY trend | T-04/T-17 | Transitions through 3 (washout) and 9 (broad) |
| Dispersion & mean pairwise correlation percentile | T-12 | The 0–1 rotation-regime multiplier |
| Volume z-scores (13 ETFs) | F-14 | Any z>3 with return sign |
| Calendar-window flags | T-05/06/07/08/09/18 | In TOM window? Near quarter-end? Seasonal cells open this month (§1.4)? |

**Tier 2 — calendar-gated checks** (only on the relevant day):

| When | Check | Signals |
|---|---|---|
| Every morning | Econ calendar: CPI/PPI/NFP/FOMC/ISM today? Note consensus + regime | E-01/E-02, M-13/14/15 |
| Wednesday | EIA inventories 10:30am (consensus + API whisper) | E-10 |
| Thursday | Jobless claims 4wk trend; AAII; NAAIM | M-14, F-06/07 |
| Friday | COT percentiles (WTI/gold/copper/10Y/ES); FactSet Earnings Insight revision breadth | F-08, E-08/X-09 |
| 1st business day | ISM/global PMI + Korea full-month chip exports | M-13, X-02/X-15 |
| ~10th | TSM monthly revenue 3MMA YoY | X-03, E-05 |
| ~21st | Korea 20-day flash chip exports | X-02 |
| Mid-Jan/Apr/Jul/Oct | Bank kickoff (JPM NII/provisions); then hyperscaler capex guides; MU is the earliest semi read each quarter | E-07, E-04/X-06, E-06 |
| Late Jan & first Mon of Apr | CMS MA advance/final rate notice | E-14 |
| First week Feb/May/Aug/Nov | Treasury QRA (Mon estimate, Wed composition) | E-19 |
| Late Feb/May/Aug/Nov | NVDA earnings ±48h protocol | E-03, X-12 |
| Jun–Nov | NHC 7-day outlook if Gulf system ≥40% | E-12 |
| OPEC+ meeting weeks | Delegate leaks Friday; crude gap Monday | E-09 |

**Tier 3 — weekly/monthly slow signals**: ETF flow z-scores (F-01/F-02), short interest on publication
days (F-03), P/C + skew percentile (F-04/F-05), insider clusters (F-10), buyback/blackout % (F-11),
memory spot DXI trend (X-04), SEAJ billings (X-14), take-private tape (X-13), NRR tally in season (X-07).

**Tier 4 — headline scan patterns** (judgment; map hits to the §1.1/§1.2 tables):
`tariff|export controls|BIS|chip curbs` → E-16 (SOXX 2× SPX beta) · `data center|PPA|nuclear|FERC|gigawatt`
→ E-18 (XLU generators) · `drug pricing|MFN|IRA negotiation` → E-13 (fade-prone) · `DOJ|FTC|antitrust|
remedies` × mega-caps → E-17 · `capex` in any hyperscaler context → X-06 · software take-private → X-13 ·
Brent gap >2% overnight → E-11 · Fed speakers → E-01.

### 7.2 Daily task prompt template

> Run `scripts/sector_signal_scan.py` (py313 interpreter). Using `docs/sector_signals_playbook.md`:
> 1. **Shock recap**: for each Tier-1 threshold breach yesterday, compare the actual sector map to the
>    §1.1 expectation; flag dislocations >1σ (a sector that *didn't* move as the shock implies) as
>    potential entries/fades, with the responsible signal IDs.
> 2. **Dial states**: report T-13 (risk dial), the IGV/SOXX lean (X-08 rate trend + X-10 context),
>    breadth/dispersion regime (T-12/T-17), VIX state machine (T-11). Note any state *changes* only.
> 3. **Today's calendar**: list Tier-2 events due today/tomorrow with the playbook's expected sector
>    map and what surprise direction would trigger which tilt.
> 4. **Headline sweep**: scan Tier-4 patterns in overnight/pre-market news; map hits to signal IDs.
> 5. **Output**: ≤1 page brief — top 3 actionable observations first, each tagged [signal-ID, grade,
>    horizon]; then dial states; then calendar. End with "no-change" sections collapsed to one line.
> Honesty rules: distinguish diagnostic (same-day, can't trade after the fact) from predictive (grades
> A/B only); when a claim relies on a C/D-grade or judgmental signal, say so.

### 7.3 Escalation triggers (daily brief → research task)

- A **grade-A dial flips** (T-13 crosses, or the X-08 monthly rate-trend lean reverses) → propose a
  positioning-change note, not just a mention.
- Any **|z| > 2 extreme** (IGV/SOXX 20d z, flow z, volume z, valuation spread) *plus* a same-family
  catalyst → spin up a focused study using the notebook template.
- A **dislocation persists 3+ days** (sector repeatedly defying its §1.1 beta) → hypothesis: the beta
  regime is shifting; rerun the battery's rolling-beta section for that pair.
- **X-06 regime-flip watch**: any hyperscaler guiding capex flat/down, or two consecutive X-02
  decelerations, or X-04 spot rolling while contract rises → escalate to a dedicated IGV/SOXX
  regime-review task same day.
- New signal idea encountered in the news → add a stub entry here with `Backtestable:` graded, rather
  than losing it.

### 7.4 Maintenance

- **Quarterly**: rerun `scripts/sector_signal_battery.py`; refresh §1 tables; re-grade §1.3 if a
  grade changes by more than one notch, note it in the changelog below.
- **When a signal fails/succeeds live**: annotate its entry (date + what happened). The playbook is a
  living checklist — same convention as the agent role files.
- **Leakage discipline**: any signal promoted from this playbook into an actual backtest/strategy goes
  through the `auditing-for-leakage` skill first; predictive claims here are point-in-time
  (signal at month-end t, return month t+1) but the sweep-sourced literature numbers are not verified.

---

## Appendix A — Data source registry (free tier)

| Source | Series/what | Cadence | Note |
|---|---|---|---|
| yfinance | all ETFs, ^VIX, ^VIX3M, futures (CL=F, HG=F, GC=F, NG=F) | daily | rate-limited; the workhorse |
| FRED | DGS10 DGS2 T10Y2Y DFII10 T10YIE DTWEXBGS DCOILWTICO VIXCLS MORTGAGE30US PERMIT ICSA UMCSENT | daily/weekly/monthly | ⚠ ICE BofA OAS series (BAMLH0A0HYM2, BAMLC0A0CM) truncated to ~2y via fredgraph.csv — current levels only; use HYG/LQD for history |
| sectorspdrs.com / etf.com | shares outstanding, flows | daily T+1 | F-01/F-02 |
| CBOE / barchart | P/C ratios | daily | F-04 |
| aaii.com / naaim.org | sentiment | Thursday | F-06/07 |
| cftc.gov | COT | Friday 3:30pm (Tue data) | F-08 |
| openinsider.com | Form 4 clusters | business-daily | F-10 |
| investor.tsmc.com | monthly revenue | ~10th | X-03 |
| TradingEconomics | Korea exports, consensus estimates | 1st + ~21st | X-02, E-02 |
| trendforce.com / dramexchange.com | DRAM spot / DXI | daily | X-04 |
| semiconductors.org / wsts.org / semi.org | SIA sales, WSTS forecast, billings | monthly/quarterly | X-01, X-14 |
| insight.factset.com | Earnings Insight PDF | Friday | E-08, X-09 |
| federalreserve.gov / bls.gov / eia.gov / cms.gov / treasury.gov / opec.org / nhc.noaa.gov | event calendars | scheduled | E-family |
| Polymarket/Kalshi | event odds | real-time | E-11/15/16/19 |
| earningswhispers / marketchameleon | earnings dates, implied moves | daily | E-03/06, X-12 |

## Appendix B — Reproduction

- Battery: `& D:\conda\envs\py313\python.exe scripts\sector_signal_battery.py` (caches prices/macro
  parquet next to output; delete cache to refresh). Produces every §1 number.
- Daily scan: `& D:\conda\envs\py313\python.exe scripts\sector_signal_scan.py` — Tier-1 readings.
- Momentum module: `alpha_lab.backtest.sector_momentum` (signal + view-weight helpers) — note grade D
  as a standalone monthly L/S on this universe.

## Changelog

- **2026-08-04** — v1. 87-signal catalog (M18/T18/F16/E20/X15) from a 5-track sweep; in-repo battery
  (1999–2026) for sensitivity maps, predictive scorecard, seasonality, IGV/SOXX profile. Key findings:
  same-day maps strong & regime-shifted post-2021; sector momentum/reversal ≈ dead on ETFs; two
  predictive edges (T-13 semis-lead A; X-08 rates→IGV/SOXX A−); IGV-SOXX correlation at
  two-decade lows → intra-tech RV is the richest venue.
