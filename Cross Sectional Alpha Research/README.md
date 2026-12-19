# Cross-Sectional Alpha Research & Portfolio Construction

A reproducible quantitative research pipeline examining cross-sectional momentum and value, point-in-time SEC fundamentals, portfolio construction, transaction costs, Fama–MacBeth regressions, and walk-forward LightGBM ranking.

**Research window:** January 2009–December 2025
**Common machine-learning out-of-sample window:** February 2016–December 2025
**Common OOS sample:** 119 months and 40,975 stock-month observations
**Universe:** Current S&P 500 constituents applied historically
**Status:** Completed research prototype; important data and universe limitations remain.

> **Main finding:** In the common out-of-sample comparison, a simple size-only sort outperformed the four-feature LightGBM model. Removing size materially weakened LightGBM. The results do not establish independent machine-learning alpha.

---

## Research questions

1. Do momentum and value predict subsequent cross-sectional stock returns?
2. Do factor premia persist across market regimes and subperiods?
3. How much do turnover and transaction costs reduce performance?
4. Does combining factors improve risk-adjusted returns?
5. Does LightGBM add value beyond simple factor and size benchmarks?

## Methods

### Signals
- **Momentum:** 12–1 month price momentum.
- **Value:** book-to-market using SEC Company Facts observations.
- **Composite:** equal-weight combination of standardized momentum and value.
- **Controls / ML features:** log market capitalization and market beta.
- Raw and sector-neutral variants are evaluated.

Cross-sectional signals are winsorized at the 1st and 99th percentiles and standardized by formation date.

### Portfolio construction
At each month-end, eligible stocks are ranked into five approximately equal-sized portfolios. Equal-weight quintile returns and the Q5–Q1 high-minus-low spread are calculated using the following month's return. Portfolio turnover and transaction costs are reported.

### Statistical analysis
- Fama–MacBeth cross-sectional regressions.
- Newey–West HAC inference.
- Spearman rank information coefficients.
- Bull/bear regime and subperiod analysis.
- Turnover and transaction-cost sensitivity.

### Machine learning
LightGBM predicts next-month cross-sectional returns using momentum, value, log market capitalization, and market beta. The expanding-window walk-forward process uses a 60-month initial training window and a conservative one-month embargo. Model and benchmark comparisons use the same OOS dates and stock-date rows.

## Data and timing

- Yahoo Finance historical prices and adjusted prices.
- SEC EDGAR Company Facts fundamentals and filing dates.
- SPY for market-regime classification and market-related calculations.

A signal formed at month-end \(t\) is evaluated against return \(t+1\). Fundamentals become usable only after the filing date plus one business day.

Two price bases are maintained:
- Total-return adjusted prices for returns and momentum.
- Split-adjusted, non-dividend-adjusted close prices with split-consistent shares for market capitalization.

The split-consistent construction is important: multiplying a dividend-adjusted historical price by shares reported at that time can introduce future corporate-action adjustments into historical market capitalization.

SEC share observations are screened for implausible scale, stale observations, and multi-class issuer complications. A market-cap jump audit is generated for review.

## Empirical results

### Traditional factor portfolios

| Strategy | Gross annualized return | Gross Sharpe | Newey–West t |
|---|---:|---:|---:|
| Momentum | 0.841% | 0.062 | 0.283 |
| Value | -3.090% | -0.256 | -0.964 |
| Momentum + Value | 0.268% | 0.028 | 0.104 |
| Momentum, sector-neutral | 0.710% | 0.069 | 0.292 |
| Value, sector-neutral | -1.526% | -0.156 | -0.574 |
| Momentum + Value, sector-neutral | 1.520% | 0.223 | 0.731 |

The traditional factor long-short spreads were not statistically significant in this sample.

### Fama–MacBeth findings

Momentum and value coefficients were statistically insignificant. Log market capitalization was negative and statistically significant in specifications that included size and beta. Market beta was positive and statistically significant in those specifications. These are conditional associations, not causal effects.

### Common-sample ML and benchmark comparison

| Strategy / model | Gross annualized return | Gross Sharpe | Newey–West t |
|---|---:|---:|---:|
| Momentum-only sort | -0.498% | -0.034 | -0.118 |
| Value-only sort | -3.339% | -0.236 | -0.689 |
| Equal-weight Momentum + Value sort | -0.750% | -0.072 | -0.206 |
| Size-only sort | **11.719%** | **1.248** | **4.400** |
| LightGBM, all four features | 11.045% | 1.152 | 3.581 |
| LightGBM, momentum + value | 4.466% | 0.610 | 1.718 |
| LightGBM, size + beta | 9.873% | 1.201 | 4.344 |
| LightGBM, no size (momentum, value, beta) | 5.228% | 0.567 | 1.803 |

The size-only benchmark outperformed the full LightGBM model on annualized return and Sharpe. Removing size from LightGBM reduced gross annualized return from 11.045% to 5.228%. This suggests substantial dependence on size-related information, but does not quantify feature importance or direct portfolio size exposure.

### Transaction costs

For the full LightGBM model:
- Gross annualized return: 11.045%.
- Gross Sharpe: 1.152.
- Mean one-way turnover: 0.686.
- Net annualized return at 5 bps per side: 10.417%.
- Net annualized return at 10 bps per side: 9.593%.
- Net annualized return at 25 bps per side: 7.120%.
- Net annualized return at 50 bps per side: 2.999%.
- Net Sharpe at 50 bps per side: 0.311.
- Break-even cost: 68.190 bps per side.

The size-only sort net annualized return at 50 bps per side was 9.799% (Sharpe 1.04), against 2.999% for the four-feature LightGBM model, at about a fifth of the turnover.

### External factor comparison

| Factor | Our annualized return | French annualized return | Correlation |
|---|---:|---:|---:|
| Momentum | 1.059% | 2.407% | 0.869 |
| Value | -3.308% | -0.896% | 0.805 |

The high correlations indicate similar broad factor movements, but the return differences reflect differences in universe, construction, and implementation.

## Conclusions

1. Traditional momentum and value sorts did not demonstrate significant long-short spreads in this sample.
2. The LightGBM model produced positive gross OOS performance but did not beat the simple size-only benchmark.
3. Removing size substantially weakened LightGBM performance.
4. Turnover and transaction costs materially reduced the full model's returns.
5. The evidence does not support a claim of independent ML alpha or a deployable trading strategy.

A negative or inconclusive empirical result is still a useful research outcome when the methodology, benchmarks, and limitations are reported transparently.

## Repository layout

```text
cross_sectional_factor_research/
├── data/processed
├── notebooks/                 # price data ... wls risk attribution, run in order
├── src/factor_lib.py          # shared research functions
├── tests/                     # unit tests and synthetic smoke tests
├── results_v2/                # result summaries; generated outputs
├── README.md
├── LICENSE.txt
├── CONCLUSION.md
└── requirements.txt
```

## Limitations

- **Survivorship bias:** current S&P 500 constituents are applied historically; point-in-time index membership and delisted constituents are not included.
- **Delisting returns:** Yahoo Finance does not provide a verified complete delisting-return history for this universe.
- **Fundamentals:** SEC Company Facts includes heterogeneous tags, amendments, restatements, and inconsistent share-count reporting.
- **Corporate actions:** split history and special distributions are not independently audited.
- **Size results:** the size-only strategy is especially exposed to survivorship and universe-selection effects.
- **Model selection:** hyperparameters are fixed; nested walk-forward tuning and a final untouched holdout are not implemented.
- **Multiple testing:** several signals and specifications are examined, which can overstate nominal statistical evidence.
- **Execution:** borrow fees, financing, market impact, taxes, and capacity are not fully modelled.
- **Missing observations:** strict, zero, total-loss, and available-case policies are sensitivities; none replaces verified delisting returns.
- **No live validation:** backtest results are not evidence of future performance.
- **Historical industry mapping:** current GICS classifications are mapped onto historical observations; historical sector membership and classification changes are not reconstructed.
- **Prototype risk model:** factor covariance uses Ledoit–Wolf shrinkage and specific risk uses trailing residual variances with a median fallback. This is simpler than vendor-grade EWMA, Bayesian shrinkage, and regime-adjusted risk models.
- **WLS efficiency assumption:** square-root market-cap weights proxy inverse specific variance; they are not estimated true inverse residual variances.
- **Pure portfolio investability:** pure factor-mimicking weights can be concentrated or extreme and do not include full borrow, financing, market-impact, or capacity constraints.

The originally considered quality factor is not implemented in this version.

## Data and compliance

Raw SEC JSON, raw price data, credentials, and private environment files are excluded from this repository. Do not commit personal API credentials or raw downloaded datasets. Review the terms and rate limits of external data providers before use.

## Disclaimer

For educational and quantitative research purposes only. Not investment advice. Historical backtests are subject to data limitations, survivorship bias, model-selection effects, and execution assumptions.


## 5A. Cross-sectional WLS and risk attribution

In 179 monthly cross-sections, the WLS size factor return was positive and statistically significant (annualized estimate 1.388%, Newey–West p=0.0197). WLS value, momentum, and beta factor returns were not statistically significant at the 5% level.

Notebook 08 also verifies the pure factor identity \(HX=I\) to a maximum absolute error of approximately \(1.91\times10^{-14}\), with all 179 cross-sections successful.

The LightGBM portfolio's mean size exposure was 1.0916, compared with 2.7590 for the dedicated small-cap portfolio. Size accounted for 33.38% of LightGBM forecast risk, while beta accounted for 22.76% and specific risk for 15.44%. The size-only portfolio was much more concentrated in size risk (78.71%).

Mean LightGBM gain importance was relatively balanced: log market capitalization 28.03%, momentum 26.25%, value 23.13%, and beta 22.60%. Gain importance is not causal attribution or portfolio risk contribution.

