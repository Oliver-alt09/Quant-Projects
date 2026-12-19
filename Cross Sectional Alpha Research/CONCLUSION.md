# Research Theory, Methodology, Results, and Conclusion

## 1. Objective

This research is designed to investigate whether cross-sectional features can account for or predict relative returns of US stocks. The research contrasts conventional factor-based strategies with non-linear machine learning-based ranking strategy.

The research concerns cross-sectional prediction as to whether a stock outperforms other stocks but not market prediction.

## 2. Universe and data

Historical universe comprises companies currently present in the S&P 500 index. Daily prices are retrieved from Yahoo Finance, and month-end observations are constructed. Accounting observations are derived from SEC EDGAR Company Facts.

Research period extends from January 2009 to December 2025. Walk-forward analysis period for LightGBM extends from February 2016 to December 2025.

### Universe limitation

The use of current constituents for past periods generates survivorship bias. The companies that have gone bankrupt, been acquired, and dropped out of the index are excluded from previous time periods. This could lead to an overestimation of performance during the past and bias factor estimates.

## 3. Return construction and timing

Let $`P_{i,t}`$ denote the total-return-adjusted month-end price of stock $`i`$ at month $`t`$. The monthly return is defined as:

```math
R_{i,t} = \frac{P_{i,t}}{P_{i,t-1}} - 1
```

A signal observed at the formation date $`t`$ earns the subsequent month's return:

```math
R_{i,t}^{\text{fwd}} = R_{i,t+1}
```

In the implementation, forward returns are aligned to the formation-month index via `returns.shift(-1)`, preventing look-ahead bias by ensuring returns realized prior to portfolio formation are not attributed to the newly formed portfolio. To maintain point-in-time integrity, fundamental observations become available for signal construction one business day after their respective SEC filing dates.

## 4. Momentum

The project uses 12–1 momentum, which measures cumulative returns over the prior 12 months while excluding the most recent month to avoid short-term reversal:

```math
\text{MOM}_{i,t} = \frac{P_{i,t-1}}{P_{i,t-12}} - 1
```

At each formation date $`t`$, raw scores are cross-sectionally winsorized at the 1st and 99th percentiles and standardized into z-scores:

```math
Z_{i,t} = \frac{X_{i,t} - \bar{X}_{t}}{s_{t}}
```

where $`\bar{X}_{t}`$ and $`s_{t}`$ denote the cross-sectional mean and standard deviation of the winsorized scores at month $`t`$. Standardization places signals on a comparable scale across time and factors; it does not eliminate underlying economic risk or guarantee predictive power.

## 5. Value

Value is represented by the book-to-market ratio:

```math
\text{B/M}_{i,t} = \frac{\text{BE}_{i,t}}{\text{ME}_{i,t}}, \qquad \text{ME}_{i,t} = P_{i,t}^{\text{split}} \times \text{Shares}_{i,t}^{\text{split}}
```

where $`\text{BE}_{i,t}`$ is point-in-time book equity, $`P_{i,t}^{\text{split}}`$ is the split-adjusted (non-dividend-adjusted) month-end closing price, and $`\text{Shares}_{i,t}^{\text{split}}`$ is the split-consistent point-in-time share count. Total-return adjusted prices ($`P_{i,t}`$) are retained strictly for return and momentum calculations.
Separating price series prevents look-ahead distortion in historical market capitalization. Because total-return prices apply backward adjustments for future dividends, multiplying them by historical share counts artificially depresses past market equity and leaks future corporate-action information into size and value signals.
SEC share observations are screened for plausible scale and reporting freshness, and multi-class issuers are excluded where entity-level share counts cannot be reliably mapped to a single traded share class. These serve as prototype data-quality safeguards rather than a substitute for an institutional security-level shares database (such as CRSP).

## 6. Portfolio construction

At each month-end formation date $`t`$, eligible securities are sorted into five approximately equal-sized quintile portfolios (Q1 through Q5) with equal weights within each leg. The long-short spread return over the subsequent holding month $`t+1`$ is defined as:

```math
R_{t+1}^{\text{Q5}-\text{Q1}} = R_{t+1}^{\text{Q5}} - R_{t+1}^{\text{Q1}}
```

Portfolio turnover is computed from target formation weights and drift-aware pre-rebalance weights (accounting for intramonth price appreciation and depreciation). Transaction costs are specified in basis points (bps) per side and applied to total two-way traded notional across both buys and sells; break-even transaction cost is likewise reported on a per-side basis.

## 7. Statistical inference

Fama–MacBeth regressions estimate month-by-month cross-sectional slopes, followed by time-series inference on those slopes. Newey–West HAC standard errors are used for monthly strategy spreads and average slopes.

Rank information coefficients measure the cross-sectional association between factor scores and subsequent returns. These are predictive associations, not causal estimates.

Newey–West inference is suppressed when fewer than 24 valid monthly observations are available.

## 8. Regimes

Bull and bear regimes are classified using SPY relative to its 200-day moving average. Subperiod results are descriptive and should not be interpreted as evidence that a factor works reliably in a particular regime, especially when samples are short.

## 9. LightGBM walk-forward model

The model predicts next-month cross-sectional returns using four features:
- Momentum z-score.
- Value z-score.
- Log market capitalization.
- Market beta.

The expanding-window procedure uses a 60-month initial training window and a conservative one-month embargo. Predictions are ranked to construct a long-short portfolio.

The model is compared on a common OOS sample with:
- Momentum-only sort.
- Value-only sort.
- Equal-weight Momentum + Value sort.
- Size-only sort.
- LightGBM with momentum and value only.
- LightGBM with size and beta only.
- LightGBM without size (momentum, value, beta).
- Full four-feature LightGBM.

All strategies share the same OOS dates and eligible stock-date rows. Portfolio return validity can still differ because holdings differ and may have different missing-return patterns.

## 10. Missing-return treatment

The primary portfolio policy is strict: if a selected holding lacks a next-month return, the corresponding bucket-month is unknown. Additional zero-return, total-loss (-100%), and available-case calculations are sensitivities only. They are not substitutes for verified delisting returns.

Missing holding-return and incomplete bucket-month fractions must be reported with performance statistics.

## 11. Empirical results

All figures below are transcribed from the user's completed Google Colab notebook outputs. The source archive contains the notebooks and research library, but does not contain the raw dataset or all generated result files. The figures have not been independently recomputed from raw observations in this packaging step.

### 11.1 Traditional factor backtests

| Signal | Months | Gross annualized | Gross Sharpe | NW t | NW p |
|---|---:|---:|---:|---:|---:|
| Momentum | 190 | 0.841% | 0.062 | 0.283 | 0.777 |
| Value | 197 | -3.090% | -0.256 | -0.964 | 0.335 |
| Momentum + Value | 190 | 0.268% | 0.028 | 0.104 | 0.917 |
| Momentum (sector-neutral) | 190 | 0.710% | 0.069 | 0.292 | 0.770 |
| Value (sector-neutral) | 196 | -1.526% | -0.156 | -0.574 | 0.566 |
| Momentum + Value (sector-neutral) | 190 | 1.520% | 0.223 | 0.731 | 0.465 |

Traditional factor spreads were not statistically significant at conventional levels. Transaction costs further weakened most results.

### 11.2 Fama–MacBeth regressions

In the specification with momentum and value, the momentum coefficient was 0.00080 (t=0.823, p=0.410) and the value coefficient was -0.00007 (t=-0.082, p=0.935).

With size and beta included:
- Momentum: 0.00098 (t=1.096, p=0.273).
- Value: -0.00069 (t=-0.868, p=0.385).
- Log market capitalization: -0.00246 (t=-6.541, p<0.001).
- Market beta: 0.00508 (t=2.005, p=0.045).

The sector-neutral specification showed the same broad pattern: momentum and value were insignificant, log market capitalization was negative and significant, and beta was positive and significant. These coefficients are conditional associations and may reflect universe and data limitations.

### 11.3 Common-sample LightGBM diagnostics

The common out-of-sample sample contains 119 months and 40,975 stock-month observations, from 2016-02-29 through 2025-12-31.

| Model | Gross annualized | Gross Sharpe | NW t | One-way turnover | Net annualized at 50 bps |
|---|---:|---:|---:|---:|---:|
| Momentum-only sort | -0.498% | -0.034 | -0.118 | 0.514 | -6.339% |
| Value-only sort | -3.339% | -0.236 | -0.689 | 0.159 | -5.520% |
| Equal-weight Momentum + Value | -0.750% | -0.072 | -0.206 | 0.443 | -5.972% |
| Size-only sort | 11.719% | 1.248 | 4.400 | 0.149 | 9.799% |
| LightGBM, all four features | 11.045% | 1.152 | 3.581 | 0.686 | 2.999% |
| LightGBM, momentum + value | 4.466% | 0.610 | 1.718 | 1.106 | -8.716% |
| LightGBM, size + beta | 9.873% | 1.201 | 4.344 | 0.741 | 1.048% |
| LightGBM, no size (momentum, value, beta) | 5.228% | 0.567 | 1.803 | 0.892 | -5.241% |

All strategies were evaluated on the same OOS dates and stock-date rows. The table's `net50bps` figures are strategy-specific strict-valid portfolio-month results; the common prediction sample does not imply identical valid holding-return months.

The size-only sort outperformed the full LightGBM model on gross annualized return and Sharpe. Removing size from LightGBM reduced gross annualized return from 11.045% to 5.228%. This is evidence that size-related information is important to the model's performance, but it does not quantify feature importance or portfolio-level size exposure.

### 11.4 Full LightGBM cost sensitivity

| Cost per side | Valid months | Net annualized | Net Sharpe | NW t | NW p |
|---:|---:|---:|---:|---:|---:|
| 0 bps | 117 | 11.241% | 1.169 | 3.634 | 0.0003 |
| 5 bps | 117 | 10.417% | 1.084 | 3.362 | 0.0008 |
| 10 bps | 117 | 9.593% | 0.998 | 3.090 | 0.0020 |
| 25 bps | 117 | 7.120% | 0.740 | 2.281 | 0.0226 |
| 50 bps | 117 | 2.999% | 0.311 | 0.952 | 0.3416 |

The model's mean one-way turnover was 0.686. Break-even cost was reported as 68.2 bps per side. At 50 bps, the Newey–West p-value was no longer statistically significant.

The top 10% of monthly returns accounted for approximately 57% of cumulative spread, indicating return concentration.

### 11.5 Factor benchmark comparison

| Factor | Months | Our annualized | French annualized | Correlation |
|---|---:|---:|---:|---:|
| Momentum | 179 | 1.059% | 2.407% | 0.869 |
| Value | 179 | -3.308% | -0.896% | 0.805 |

Correlations suggest similar broad factor movements, while return differences can arise from universe, signal definitions, weighting, rebalancing, and data construction.

## 12. Interpretation

The empirical results do not support a claim that momentum and value generated robust long-short alpha in this sample. The full LightGBM model had positive gross OOS returns, but it did not outperform a simple size-only sort. Its performance weakened materially when size was excluded, while turnover caused substantial cost drag.

The correct interpretation is not that LightGBM discovered an independent alpha signal. Rather, the diagnostic indicates that the model's results are strongly related to size information and do not demonstrate an advantage over a simple size benchmark.

No feature-importance chart or direct portfolio size-exposure statistic was produced in the supplied Notebook 07 output. The feature ablation is therefore evidence about dependence on size, not a substitute for those missing diagnostics.

## 13. Limitations

1. **Survivorship bias:** current S&P 500 constituents are used historically; point-in-time index membership is unavailable.
2. **Delisting returns:** missing Yahoo return observations may include delistings. Sensitivity policies do not replace verified delisting returns.
3. **Fundamental data quality:** SEC Company Facts has heterogeneous tags, amendments, restatements, and inconsistent share-count reporting.
4. **Corporate actions:** Yahoo split history, spin-offs, and special distributions are not independently audited.
5. **Universe effects:** size-only performance may be particularly exposed to survivorship and constituent-selection bias.
6. **Model selection:** hyperparameters are fixed; nested tuning and a final untouched holdout are not implemented.
7. **Multiple testing:** several factors and specifications are examined, potentially overstating nominal significance.
8. **Execution:** borrow, financing, market impact, taxes, and capacity are not fully modelled.
9. **Incomplete feature diagnostics:** feature importance and direct portfolio size-exposure output were not generated.
10. **No live validation:** historical results do not establish future performance.

## 14. Conclusion

This research pipeline provides a reproducible framework with point-in-time fundamentals for evaluating cross-sectional equity factors alongside a walk-forward machine-learning model. Across the evaluated sample, traditional momentum and value sorts exhibited weak standalone performance, and the LightGBM model failed to outperform a simpler size-only benchmark. Ablating size features materially degraded model performance, while realistic transaction costs eroded the remaining net returns.
The central contribution of this project is a diagnostic negative result: increased model complexity did not translate into an economic advantage over a transparent linear or single-factor baseline. Framed with appropriate methodological caveats, this finding underscores the importance of factor-exposure attribution and cost-aware benchmarking in empirical asset pricing. Accordingly, this repository is intended strictly as an educational and diagnostic research prototype rather than a validated or production-ready trading strategy.

## 15. Fundamental cross-sectional factor model

The extension estimates monthly factor returns from cross-sectional exposures known at each formation date $`t`$. The design matrix $`X_{t}`$ comprises a complete set of mutually exclusive industry indicators (omitting a separate intercept to avoid collinearity) alongside standardized style exposures for size (small-cap), value, momentum, and market beta.

At each formation date $`t`$, the weighted least squares (WLS) factor return vector is estimated as:

```math
\hat{f}_{t} = (X_{t}^{\top} W_{t} X_{t})^{-1} X_{t}^{\top} W_{t} r_{t+1}
```

where $`r_{t+1}`$ is the vector of forward asset returns and $`W_{t}`$ is a diagonal weight matrix using square-root market capitalization ($`\sqrt{\text{ME}_{i,t}}`$) for each observation. Using $`\sqrt{\text{ME}_{i,t}}`$ serves as a standard empirical proxy for lower idiosyncratic volatility among larger firms; it does not constitute true generalized least squares (GLS) unless the weights strictly equal inverse residual variances.

The corresponding factor-mimicking portfolio weight matrix is:

```math
H_{t} = (X_{t}^{\top} W_{t} X_{t})^{-1} X_{t}^{\top} W_{t}, \qquad H_{t} X_{t} = I
```

Each row of $`H_{t}`$ defines a pure factor-mimicking portfolio with unit exposure to its target factor and zero net exposure to all other included style and industry factors (up to numerical precision). The implementation explicitly verifies the $`H_{t} X_{t} = I`$ orthogonality condition and confirms that each pure portfolio return matches its corresponding WLS factor realization ($`\hat{f}_{t} = H_{t} r_{t+1}`$). Because these portfolios are unconstrained analytical constructs rather than investable strategies, they can exhibit substantial gross leverage.

## 16. Portfolio exposures and risk attribution

For portfolio weights $`h_{t}`$ at formation date $`t`$, the aggregate factor exposure vector is given by:

```math
x_{t} = X_{t}^{\top} h_{t}
```

where $`X_{t}`$ is the matrix of cross-sectional factor exposures. The risk prototype estimates the factor covariance matrix $`\widehat{F}_{t}`$ from the trailing 60 monthly weighted least squares (WLS) factor-return observations using Ledoit–Wolf shrinkage. Asset-specific variances $`\widehat{\delta}_{i,t}`$ are estimated from trailing WLS residual variances, using the cross-sectional median as a fallback for securities with insufficient residual history. All observations entering the risk forecast are strictly prior to the portfolio formation date $`t`$.

Ex-ante portfolio variance is decomposed into systematic factor risk and idiosyncratic specific risk:

```math
\widehat{\sigma}_{p,t}^{2} = x_{t}^{\top} \widehat{F}_{t} x_{t} + \sum_{i} h_{i,t}^{2} \widehat{\delta}_{i,t}
```

Euler risk contributions are defined for each factor $`k`$ as $`x_{k,t}(\widehat{F}_{t} x_{t})_{k} / \widehat{\sigma}_{p,t}^{2}`$, while the specific risk contribution is $`\left(\sum_{i} h_{i,t}^{2} \widehat{\delta}_{i,t}\right) / \widehat{\sigma}_{p,t}^{2}`$. These proportional contributions sum to one, though individual factor contributions may be negative when factor exposures hedge one another.

The notebook evaluates LightGBM against size-only, momentum-only, value-only, and composite long-short benchmarks. In particular, aggregate small-cap exposure directly tests whether the LightGBM strategy replicates the size tilt of the standalone size benchmark. When available, the workflow also summarizes LightGBM gain-importance metrics saved from Notebook 05; however, gain importance measures in-sample tree split usage rather than true portfolio factor exposure or causal return attribution.

## 17. Extension-specific limitations

- Current GICS sector labels are mapped onto historical dates; point-in-time historical sector membership is unavailable.
- WLS uses square-root market cap as a proxy for inverse specific variance.
- The covariance estimate is a prototype using Ledoit–Wolf shrinkage, not a full commercial risk model with EWMA, eigenfactor adjustment, regime adjustment, and Bayesian specific-risk shrinkage.
- Residual variance estimates can be noisy and the median fallback is deliberately simple.
- Pure factor portfolios may have extreme weights and are not assumed to be investable after costs and borrow constraints.
- This extension improves exposure measurement and risk attribution; it does not remove survivorship bias or establish that the size-only return is a genuine anomaly.

## 18. Cross-sectional WLS, pure factor portfolios, and risk attribution

Across 179 months, the WLS size factor return was 1.388% annualized with Sharpe 0.562 and Newey–West p=0.0197. WLS value, momentum, and beta factor returns were not statistically significant at 5%. OLS estimated a larger size return (3.014% annualized; NW t=6.927), illustrating sensitivity to cross-sectional weighting.

Pure factor portfolio construction passed the numerical identity $`HX = I`$ with maximum absolute error $`1.91 \times 10^{-14}`$. Return replication error was $`1.01 \times 10^{-15}`$; all 179 cross-sections succeeded, with maximum condition number 13.72.

The LightGBM portfolio's mean size exposure was 1.0916 versus 2.7590 for the size-only small-cap portfolio. LightGBM forecast risk contributions included size 33.38%, beta 22.76%, specific risk 15.44%, value 11.47%, and momentum 5.25%. The size-only portfolio's size risk contribution was 78.71%. This indicates meaningful but not exclusive size dependence in LightGBM.

Mean gain importance was 28.03% log market capitalization, 26.25% momentum, 23.13% value, and 22.60% beta. Gain importance is not a causal measure and should not be confused with portfolio exposure or risk contribution.