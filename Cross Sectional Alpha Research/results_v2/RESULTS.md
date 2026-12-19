# Cross-Sectional WLS and Risk Attribution

## 1. Out-of-sample style exposures

A positive `size_exposure` indicates a small-cap tilt under the convention used in the notebook.

| Portfolio | Size | Value | Momentum | Beta |
|---|---:|---:|---:|---:|
| LightGBM all features | 1.0916 | -0.5950 | 0.3431 | 0.6763 |
| Momentum only | -0.2944 | -0.7005 | 2.6236 | 0.1368 |
| Momentum + Value | 0.2541 | 1.6899 | 1.6241 | 0.1114 |
| Size-only small-cap | 2.7590 | 0.5893 | -0.2630 | 0.2892 |
| Value only | 0.7027 | 2.6103 | -0.7502 | -0.0791 |

The LightGBM portfolio has positive size, beta, and momentum exposures, alongside a negative average value exposure. Its size exposure is below that of the dedicated small-cap portfolio, so the model is not simply reproducing the size-only portfolio.

## 2. Average forecast risk contributions

| Risk component | LightGBM | Size-only |
|---|---:|---:|
| Size | 33.38% | 78.71% |
| Value | 11.47% | 7.00% |
| Momentum | 5.25% | 2.75% |
| Beta | 22.76% | 2.91% |
| Specific risk | 15.44% | 5.87% |
| Industry components | Remainder, including negative covariance contributions | Remainder, including negative covariance contributions |
| Forecast monthly volatility | 3.27% | 5.04% |

For the LightGBM portfolio, size is the largest reported component (33.38%), followed by beta (22.76%), specific risk (15.44%), and value (11.47%). Momentum accounts for 5.25%.

Some industry contributions can be negative. This can occur in covariance-based attribution when diversification effects are included. Component shares sum to approximately 100%, with small differences due to rounding.

These figures are forecast risk contributions based on the notebook's factor covariance and specific-risk estimates. They should not be interpreted as realized, ex-post P&L attribution.

## 3. LightGBM gain importance

| Feature | Mean gain importance share |
|---|---:|
| Log market capitalization | 28.03% |
| Momentum z-score | 26.25% |
| Value z-score | 23.13% |
| Market beta | 22.60% |

Gain importance measures how much a feature contributes to model split improvement. It is not a measure of causality, portfolio exposure, or risk contribution. The four features have fairly similar shares, with log market capitalization ranking first by a modest margin.

## 4. Cross-sectional factor returns

Each specification contains 179 monthly observations.

| Method | Factor | Mean monthly | Annualized return | Annualized volatility | Sharpe | NW t | NW p |
|---|---|---:|---:|---:|---:|---:|---:|
| OLS | Size exposure | 0.251% | 3.014% | 2.173% | 1.387 | 6.927 | <0.00001 |
| OLS | Value z-score | -0.037% | -0.439% | 3.257% | -0.135 | -0.460 | 0.6455 |
| OLS | Momentum z-score | 0.094% | 1.122% | 3.931% | 0.285 | 1.142 | 0.2534 |
| OLS | Beta exposure | 0.134% | 1.610% | 5.199% | 0.310 | 1.180 | 0.2380 |
| WLS, sqrt market cap | Size exposure | 0.116% | 1.388% | 2.471% | 0.562 | 2.332 | 0.0197 |
| WLS, sqrt market cap | Value z-score | -0.067% | -0.810% | 3.528% | -0.229 | -0.730 | 0.4657 |
| WLS, sqrt market cap | Momentum z-score | 0.121% | 1.451% | 4.121% | 0.352 | 1.343 | 0.1792 |
| WLS, sqrt market cap | Beta exposure | 0.174% | 2.088% | 5.197% | 0.402 | 1.454 | 0.1458 |

The size factor return is statistically significant at the 5% level in the WLS specification. The OLS estimate for size is also significant and has a larger point estimate. This difference shows that the estimated result depends on the cross-sectional weighting scheme.

These estimates are monthly cross-sectional factor returns. They do not, by themselves, establish a persistent or investable factor premium.

## 5. Numerical validation of pure factor portfolios

| Diagnostic | Result |
|---|---:|
| WLS months | 179 |
| Factors | 15 |
| Successful cross-sections | 179 |
| Skipped cross-sections | 0 |
| Maximum condition number | 13.7230 |
| Maximum absolute error in \(HX-I\) | \(1.91\times10^{-14}\) |
| Maximum pure-portfolio return replication difference | \(1.01\times10^{-15}\) |
| Style exposure coverage | 100% |

The identity \(HX=I\) and the pure-portfolio return replication both hold to floating-point precision. All 179 cross-sections completed successfully. The maximum condition number was 13.72, which does not indicate severe numerical instability in these cross-sections.

This check validates the algebraic implementation. It does not demonstrate economic profitability or robustness across alternative universes and data sources.

## 6. Main takeaways

- The LightGBM portfolio has a positive but moderate small-cap exposure of 1.0916, compared with 2.7590 for the size-only portfolio.
- Size accounts for 33.38% of forecast risk in LightGBM; beta accounts for another 22.76%.
- The size-only portfolio is more concentrated in size risk, at 78.71%.
- Gain importance is distributed fairly evenly across the four model inputs.
- The full model has meaningful size exposure, but its risk profile is not identical to that of the size-only portfolio.

The results do not establish independent alpha from LightGBM. Interpretation is limited by survivorship bias, incomplete delisting-return coverage, model-selection risk, and execution assumptions.

## 7. Limitations

- The current S&P 500 constituents are used throughout the historical sample, so survivorship bias remains.
- Yahoo Finance does not provide a verified, complete delisting-return history for this universe.
- SEC Company Facts can contain restatements, heterogeneous tags, and inconsistent share-count observations.
- The forecast covariance matrix and specific-risk estimates depend on the model and are not a live risk system.
- Gain importance is not a causal explanation of model predictions.
- The project did not use nested walk-forward hyperparameter selection or an untouched final holdout.
- These outputs were transcribed from Colab and were not regenerated from raw data during packaging.
