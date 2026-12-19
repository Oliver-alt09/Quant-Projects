from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

def winsor_zscore(frame: pd.DataFrame, lower: float = 0.01, upper: float = 0.99,
                  min_names: int = 10) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=frame.index, columns=frame.columns, dtype=float)
    for date, row in frame.iterrows():
        x = row.astype(float).dropna()
        if len(x) < min_names:
            continue
        lo, hi = x.quantile([lower, upper])
        x = x.clip(lo, hi)
        sd = x.std(ddof=0)
        if sd > 0:
            out.loc[date, x.index] = (x - x.mean()) / sd
    return out


def momentum_12_1(total_return_prices: pd.DataFrame) -> pd.DataFrame:
    return total_return_prices.shift(2) / total_return_prices.shift(13) - 1

def cumulative_split_factor(split_ratios: pd.DataFrame) -> pd.DataFrame:
    r = split_ratios.replace(0, np.nan).fillna(1.0)
    return r.cumprod()


def shares_on_today_split_basis(shares_long: pd.DataFrame,
                                cum_split: pd.DataFrame) -> pd.Series:

    c_last = cum_split.iloc[-1]
    long = (cum_split.rename_axis(index="date", columns="ticker")
            .stack().rename("c").reset_index())
    left = shares_long.reset_index(drop=True).copy()
    left["_row"] = np.arange(len(left))
    left = left.sort_values("measurement_date")
    long = long.sort_values("date")
    merged = pd.merge_asof(left, long, left_on="measurement_date", right_on="date",
                           by="ticker", direction="backward")
    merged["c"] = merged["c"].fillna(1.0)
    merged["c_last"] = merged["ticker"].map(c_last).fillna(1.0)
    merged = merged.sort_values("_row")
    return pd.Series((merged["shares"] * merged["c_last"] / merged["c"]).values,
                     index=shares_long.index, name="shares_split_basis")


def _labels(score: pd.Series, n: int) -> pd.Series:
    return pd.qcut(score.rank(method="first"), n, labels=False) + 1


def quintile_portfolios(scores: pd.DataFrame, fwd: pd.DataFrame, n: int = 5,
                        min_names_per_bucket: int = 5,
                        missing_return_policy: str = "strict"):

    if missing_return_policy not in {"strict", "zero", "total_loss", "available"}:
        raise ValueError("missing_return_policy must be 'strict', 'zero', 'total_loss', or 'available'")

    rets = {f"Q{i}": {} for i in range(1, n + 1)}
    tos = {f"Q{i}": {} for i in range(1, n + 1)}
    prev_w: dict[int, pd.Series] = {}
    miss = {f"Q{i}": {} for i in range(1, n + 1)}
    prev_date = None
    for date in scores.index:
        s = scores.loc[date].dropna()                 # scores only: no look-ahead
        r = fwd.loc[date].reindex(s.index)            # realized returns attached afterwards
        if len(s) < n * min_names_per_bucket:
            prev_w, prev_date = {}, None
            continue
        lab = _labels(s, n)
        for q in range(1, n + 1):
            names = lab[lab == q].index
            w = pd.Series(1.0 / len(names), index=names)
            bucket_r = r.reindex(names)
            missing = bucket_r.isna()
            miss[f"Q{q}"][date] = float(missing.mean())

            if missing_return_policy == "strict":
                rets[f"Q{q}"][date] = np.nan if missing.any() else float(bucket_r.mean())
            elif missing_return_policy == "zero":
                rets[f"Q{q}"][date] = float(bucket_r.fillna(0.0).mean())
            elif missing_return_policy == "total_loss":
                rets[f"Q{q}"][date] = float(bucket_r.fillna(-1.0).mean())
            else:
                rets[f"Q{q}"][date] = float(bucket_r.mean()) if bucket_r.notna().any() else np.nan

            if q in prev_w and prev_date is not None:
                pw = prev_w[q]
                prev_ret = fwd.loc[prev_date].reindex(pw.index)
                if missing_return_policy == "strict" and prev_ret.isna().any():
                    tos[f"Q{q}"][date] = np.nan
                else:
                    fill_value = -1.0 if missing_return_policy == "total_loss" else 0.0
                    prev_ret = prev_ret.fillna(fill_value)
                    drifted = pw * (1 + prev_ret)
                    drifted = drifted / drifted.sum()
                    idx = drifted.index.union(w.index)
                    tos[f"Q{q}"][date] = 0.5 * (w.reindex(idx, fill_value=0)
                                                - drifted.reindex(idx, fill_value=0)).abs().sum()
            prev_w[q] = w
        prev_date = date

    ret_df = pd.DataFrame({k: pd.Series(v) for k, v in rets.items()}).sort_index()
    to_df = pd.DataFrame({k: pd.Series(v) for k, v in tos.items()}).reindex(ret_df.index)
    miss_df = pd.DataFrame({k: pd.Series(v) for k, v in miss.items()}).reindex(ret_df.index)
    ret_df.attrs["missing_frac"] = miss_df
    ret_df.attrs["incomplete_bucket_frac"] = float((miss_df > 0).stack().mean()) if not miss_df.empty else np.nan
    ret_df.attrs["missing_return_policy"] = missing_return_policy
    return ret_df, to_df


def long_short(ret_df: pd.DataFrame, to_df: pd.DataFrame, n: int = 5):
    gross = (ret_df[f"Q{n}"] - ret_df["Q1"]).rename("gross")
    turnover = (to_df[f"Q{n}"] + to_df["Q1"]).rename("turnover_oneway")
    return pd.concat([gross, turnover], axis=1)


def net_spread(ls: pd.DataFrame, cost_bps: float) -> pd.Series:
    d = ls.dropna(subset=["gross", "turnover_oneway"])
    return d["gross"] - (cost_bps / 1e4) * 2.0 * d["turnover_oneway"]


def break_even_cost_bps(ls: pd.DataFrame) -> float:
    d = ls.dropna(subset=["gross", "turnover_oneway"])
    to = d["turnover_oneway"].mean()
    return float(d["gross"].mean() / (2.0 * to) * 1e4) if to > 0 else np.nan


def nw_mean_test(x: pd.Series, lags: int = 6, min_obs_for_inference: int = 24) -> dict:

    x = x.dropna().astype(float)
    if len(x) < 2:
        mean = float(x.mean()) if len(x) else np.nan
        return {"months": len(x), "mean_monthly": mean,
                "ann_return": 12 * mean if len(x) else np.nan,
                "ann_vol": np.nan, "sharpe": np.nan, "nw_t": np.nan, "nw_p": np.nan}
    vol = x.std(ddof=1) * np.sqrt(12)
    if len(x) < min_obs_for_inference:
        return {"months": len(x), "mean_monthly": x.mean(), "ann_return": 12 * x.mean(),
                "ann_vol": vol, "sharpe": 12 * x.mean() / vol if vol > 0 else np.nan,
                "nw_t": np.nan, "nw_p": np.nan}
    fit = sm.OLS(x.values, np.ones((len(x), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(lags, len(x) - 1)})
    return {"months": len(x), "mean_monthly": x.mean(), "ann_return": 12 * x.mean(),
            "ann_vol": vol, "sharpe": 12 * x.mean() / vol if vol > 0 else np.nan,
            "nw_t": float(fit.tvalues[0]), "nw_p": float(fit.pvalues[0])}


def fama_macbeth(panel: pd.DataFrame, features: list[str], target: str = "forward_return",
                 date_col: str = "formation_date", min_obs: int = 30, lags: int = 6):
    rows = []
    for date, g in panel.groupby(date_col):
        g = g.dropna(subset=features + [target])
        if len(g) < min_obs:
            continue
        X = sm.add_constant(g[features], has_constant="add")
        fit = sm.OLS(g[target], X).fit()
        row = fit.params.to_dict()
        row[date_col] = date
        row["r2"] = fit.rsquared
        row["n"] = len(g)
        rows.append(row)
    ts = pd.DataFrame(rows).set_index(date_col).sort_index()
    out = []
    for col in ["const"] + features:
        t = nw_mean_test(ts[col], lags)
        out.append({"variable": col, "mean_coef": t["mean_monthly"],
                    "t_stat": t["nw_t"], "p_value": t["nw_p"]})
    return pd.DataFrame(out).set_index("variable"), ts


def rank_ic(panel: pd.DataFrame, col: str, target: str = "forward_return",
            date_col: str = "formation_date", min_obs: int = 30) -> pd.Series:
    vals = {}
    for date, g in panel.groupby(date_col):
        g = g.dropna(subset=[col, target])
        if len(g) >= min_obs:
            vals[date] = spearmanr(g[col], g[target])[0]
    return pd.Series(vals).sort_index()


DEFAULT_LGB_PARAMS = dict(objective="regression", n_estimators=200, learning_rate=0.03,
                          max_depth=4, num_leaves=15, min_child_samples=100,
                          reg_lambda=5, random_state=42, verbosity=-1, n_jobs=-1)


def walk_forward_lgbm(panel: pd.DataFrame, features: list[str], target: str = "forward_return",
                      date_col: str = "formation_date", initial_train_months: int = 60,
                      purge_months: int = 1, params: dict | None = None,
                      return_importance: bool = False):

    import lightgbm as lgb
    params = {**DEFAULT_LGB_PARAMS, **(params or {})}
    dates = sorted(panel[date_col].unique())
    preds, imps = [], []
    first_train_n = None
    for i in range(initial_train_months + purge_months, len(dates)):
        test_date = dates[i]
        train_dates = dates[: i - purge_months]       # exactly initial_train_months at the first fit
        train = panel[panel[date_col].isin(train_dates)].dropna(subset=features + [target])
        # test universe depends on features only; the realized target may be NaN
        test = panel[panel[date_col] == test_date].dropna(subset=features)
        if len(train) < 1000 or len(test) < 25:
            continue
        if first_train_n is None:
            first_train_n = len(train_dates)
        m = lgb.LGBMRegressor(**params).fit(train[features], train[target])
        t = test[[date_col, "ticker", target]].copy()
        t["prediction"] = m.predict(test[features])
        preds.append(t)
        if return_importance:
            imps.append(pd.Series(m.booster_.feature_importance("gain"), index=features,
                                  name=test_date))
    pred = pd.concat(preds, ignore_index=True)
    pred.attrs["n_train_dates_first_fit"] = first_train_n
    if return_importance:
        return pred, pd.DataFrame(imps)
    return pred


def prediction_panel(pred: pd.DataFrame, target: str = "forward_return",
                     date_col: str = "formation_date", score_col: str = "prediction"):
    scores = pred.pivot(index=date_col, columns="ticker", values=score_col)
    fwd = pred.pivot(index=date_col, columns="ticker", values=target)
    return scores, fwd

def pit_panel(raw: pd.DataFrame, formation_dates, value_col: str, max_age_days: int,
              lag_bdays: int = 1, require_positive: bool = True) -> pd.DataFrame:

    raw = raw.copy()
    if "priority" not in raw:
        raw["priority"] = 1
    raw["avail"] = raw["filed_date"] + pd.offsets.BDay(lag_bdays)
    recs = []
    for cik, g in raw.groupby("cik"):
        for d in formation_dates:
            a = g[(g["avail"] < d) & (g["end_date"] <= d)]
            if a.empty:
                continue
            a = a[a["end_date"] == a["end_date"].max()]
            a = a[a["priority"] == a["priority"].min()]
            row = a.sort_values("filed_date").iloc[-1]
            if (d - row["end_date"]).days > max_age_days:
                continue
            if require_positive and row[value_col] <= 0:
                continue
            recs.append({"cik": cik, "formation_date": d, value_col: row[value_col],
                         "measurement_date": row["end_date"], "filed_date": row["filed_date"]})
    return pd.DataFrame(recs)


def sector_neutral_zscore(frame: pd.DataFrame, sector_by_ticker: pd.Series,
                          lower: float = 0.01, upper: float = 0.99,
                          min_names: int = 5) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=frame.index, columns=frame.columns, dtype=float)
    sec = sector_by_ticker.reindex(frame.columns)
    for _, cols in sec.dropna().groupby(sec.dropna()):
        cols = list(cols.index)
        out[cols] = winsor_zscore(frame[cols], lower, upper, min_names=min_names)
    return out


SHARES_MIN, SHARES_MAX = 1e6, 5e10   # explicit prototype screen: sensitivity-test it


def split_valid_range(df: pd.DataFrame, col: str, lo: float = SHARES_MIN, hi: float = SHARES_MAX):
    ok = df[col].between(lo, hi) & np.isfinite(df[col])
    return df[ok].copy(), df[~ok].copy()


_NON_COMMON = ("-P", "-W", "-U", "-R")   # preferred, warrants, units, rights suffixes


def multi_class_ciks(sec_tickers: pd.DataFrame, ticker_col: str = "ticker",
                     cik_col: str = "cik") -> set:

    t = sec_tickers[[ticker_col, cik_col]].dropna().copy()
    t[ticker_col] = t[ticker_col].astype(str).str.upper()
    is_other = t[ticker_col].apply(lambda s: any(x in s for x in _NON_COMMON) or s.endswith("-WT"))
    t = t[~is_other].drop_duplicates()
    counts = t.groupby(cik_col)[ticker_col].nunique()
    return set(counts[counts >= 2].index)


def market_cap_jump_audit(mcap: pd.DataFrame, close_sa: pd.DataFrame,
                          threshold: float = 3.0) -> pd.DataFrame:

    c = close_sa.reindex(index=mcap.index, columns=mcap.columns)
    ratio = (mcap / mcap.shift(1)) / (c / c.shift(1))
    flag = (ratio > threshold) | (ratio < 1.0 / threshold)
    out = ratio.where(flag).stack().dropna().rename("implied_share_ratio").reset_index()
    out.columns = ["formation_date", "ticker", "implied_share_ratio"]
    return out.sort_values(["ticker", "formation_date"]).reset_index(drop=True)


def cross_sectional_factor_model(
    panel: pd.DataFrame,
    style_cols: list[str],
    target: str = "forward_return",
    date_col: str = "formation_date",
    ticker_col: str = "ticker",
    sector_col: str = "sector",
    weight_col: str = "market_cap",
    weight_mode: str = "sqrt_market_cap",
    min_obs: int = 30,
):

    if weight_mode not in {"sqrt_market_cap", "equal"}:
        raise ValueError("weight_mode must be 'sqrt_market_cap' or 'equal'")
    required = [date_col, ticker_col, sector_col, target, *style_cols]
    if weight_mode == "sqrt_market_cap":
        required.append(weight_col)
    missing = [c for c in required if c not in panel.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    ols_rows, wls_rows, resid_rows, exposure_frames, pure_rows, diag_rows = [], [], [], [], [], []
    for date, raw in panel.groupby(date_col, sort=True):
        g_all = raw.dropna(subset=[ticker_col, sector_col, *style_cols]).copy()
        if weight_mode == "sqrt_market_cap":
            g_all = g_all[g_all[weight_col].gt(0) & np.isfinite(g_all[weight_col])]
        g_all = g_all.drop_duplicates(ticker_col, keep="last")
        if len(g_all) < max(min_obs, len(style_cols) + 2):
            continue
        industry_all = pd.get_dummies(g_all[sector_col].astype(str), prefix="industry", dtype=float)
        style_all = g_all[style_cols].astype(float).replace([np.inf, -np.inf], np.nan)
        valid_x = style_all.notna().all(axis=1)
        g_all, industry_all, style_all = g_all.loc[valid_x], industry_all.loc[valid_x], style_all.loc[valid_x]
        if len(g_all) < max(min_obs, len(style_cols) + 2):
            continue
        Xdf_all = pd.concat([industry_all, style_all], axis=1).astype(float)
        valid_y = g_all[target].notna() & np.isfinite(g_all[target].astype(float))
        g = g_all.loc[valid_y]
        Xdf = Xdf_all.loc[valid_y]
        if len(g) < max(min_obs, len(style_cols) + 2):
            continue
        X = Xdf.to_numpy(dtype=float)
        y = g[target].to_numpy(dtype=float)
        if weight_mode == "sqrt_market_cap":
            w = np.sqrt(g[weight_col].to_numpy(dtype=float))
            w = w / np.mean(w)
        else:
            w = np.ones(len(g), dtype=float)
        sw = np.sqrt(w)
        xw, yw = X * sw[:, None], y * sw
        rank = int(np.linalg.matrix_rank(xw))
        if rank < X.shape[1]:
            diag_rows.append({date_col: date, "n": len(g), "k": X.shape[1], "rank": rank,
                              "condition_number": np.inf, "status": "rank_deficient"})
            continue
        cond = float(np.linalg.cond(xw))
        # OLS and WLS solve the same cross-section with different observation weights.
        beta_ols, *_ = np.linalg.lstsq(X, y, rcond=None)
        beta_wls, *_ = np.linalg.lstsq(xw, yw, rcond=None)
        fitted_wls = X @ beta_wls
        residual = y - fitted_wls
        gram = X.T @ (w[:, None] * X)
        H = np.linalg.solve(gram, X.T * w[None, :])
        factor_names = list(Xdf.columns)
        ols_rows.append(pd.Series(beta_ols, index=factor_names, name=date))
        wls_rows.append(pd.Series(beta_wls, index=factor_names, name=date))
        resid_rows.append(pd.Series(residual, index=pd.Index(g[ticker_col], name=ticker_col), name=date))
        xout = Xdf_all.copy()
        xout.index = pd.MultiIndex.from_arrays([[date] * len(g_all), g_all[ticker_col].astype(str)],
                                               names=[date_col, ticker_col])
        exposure_frames.append(xout)
        for k, fname in enumerate(factor_names):
            pure_rows.extend({date_col: date, ticker_col: str(ticker), "factor": fname,
                              "weight": float(weight)}
                             for ticker, weight in zip(g[ticker_col], H[k]))
        hx_err = float(np.max(np.abs(H @ X - np.eye(X.shape[1]))))
        diag_rows.append({date_col: date, "n": len(g), "k": X.shape[1], "rank": rank,
                          "condition_number": cond, "max_abs_HX_minus_I": hx_err,
                          "mean_weight": float(w.mean()), "status": "ok"})

    if not wls_rows:
        raise ValueError("No dates produced an estimable factor model; check coverage, sectors and collinearity.")
    factor_returns_ols = pd.DataFrame(ols_rows).sort_index()
    factor_returns_wls = pd.DataFrame(wls_rows).sort_index()
    residuals_wls = pd.DataFrame(resid_rows)
    residuals_wls.index = [row.name for row in resid_rows]
    residuals_wls.index.name = date_col
    residuals_wls = residuals_wls.sort_index()
    exposures = pd.concat(exposure_frames).sort_index()
    pure_factor_weights = pd.DataFrame(pure_rows)
    diagnostics = pd.DataFrame(diag_rows).set_index(date_col).sort_index()
    return {
        "factor_returns_ols": factor_returns_ols,
        "factor_returns_wls": factor_returns_wls,
        "residuals_wls": residuals_wls,
        "exposures": exposures,
        "pure_factor_weights": pure_factor_weights,
        "diagnostics": diagnostics,
    }


def long_short_weights(scores: pd.Series, n: int = 5, min_names_per_bucket: int = 5) -> pd.Series:

    s = scores.dropna().astype(float)
    if len(s) < n * min_names_per_bucket:
        return pd.Series(dtype=float, name="weight")
    labels = _labels(s, n)
    long_names, short_names = labels[labels == n].index, labels[labels == 1].index
    if len(long_names) == 0 or len(short_names) == 0:
        return pd.Series(dtype=float, name="weight")
    w = pd.Series(0.0, index=s.index, name="weight")
    w.loc[long_names] = 1.0 / len(long_names)
    w.loc[short_names] = -1.0 / len(short_names)
    return w[w != 0]


def portfolio_factor_exposures(
    weights: pd.Series,
    exposures: pd.DataFrame,
) -> pd.Series:
    if isinstance(exposures.index, pd.MultiIndex):
        date = exposures.index.get_level_values(0)[0]
        x = exposures.xs(date, level=0)
    else:
        x = exposures
    h = weights.reindex(x.index).fillna(0.0).astype(float)
    return x.astype(float).T.dot(h).rename("exposure")


def factor_risk_decomposition(
    weights: pd.Series,
    exposures: pd.DataFrame,
    factor_returns: pd.DataFrame,
    residuals: pd.DataFrame,
    formation_date,
    lookback: int = 60,
    min_history: int = 36,
):

    from sklearn.covariance import LedoitWolf
    d = pd.Timestamp(formation_date)
    hist_f = factor_returns.loc[factor_returns.index < d].tail(lookback)
    hist_f = hist_f.dropna(axis=1, thresh=min_history)
    hist_f = hist_f.dropna(axis=0, how="any")
    if len(hist_f) < min_history:
        raise ValueError(f"Need {min_history} prior complete factor-return observations; found {len(hist_f)}")
    factor_cols = list(hist_f.columns)
    F = LedoitWolf().fit(hist_f.to_numpy(dtype=float)).covariance_

    if isinstance(exposures.index, pd.MultiIndex):
        try:
            X = exposures.xs(d, level=0)
        except KeyError as exc:
            raise ValueError(f"No factor exposures for {d.date()}") from exc
    else:
        X = exposures
    X = X.reindex(columns=factor_cols).astype(float)
    h = weights.reindex(X.index).fillna(0.0).astype(float)
    x = X.T.dot(h).to_numpy(dtype=float)
    factor_var_contrib = x * (F @ x)

    hist_r = residuals.loc[residuals.index < d].tail(lookback)
    specific_var = hist_r.var(axis=0, ddof=1)
    fallback = float(specific_var.median())
    if not np.isfinite(fallback) or fallback <= 0:
        raise ValueError("Could not estimate positive historical specific variance")
    specific_var = specific_var.reindex(X.index).fillna(fallback).clip(lower=0)
    specific_variance = float((h.pow(2) * specific_var).sum())
    factor_variance = float(factor_var_contrib.sum())
    total_variance = factor_variance + specific_variance
    if not np.isfinite(total_variance) or total_variance <= 0:
        raise ValueError("Non-positive total forecast variance")
    contributions = pd.Series(factor_var_contrib / total_variance, index=factor_cols,
                              name="variance_contribution")
    contributions.loc["specific"] = specific_variance / total_variance
    out_exp = pd.Series(x, index=factor_cols, name="exposure")
    return {
        "exposures": out_exp,
        "variance_contributions": contributions,
        "factor_variance": factor_variance,
        "specific_variance": specific_variance,
        "total_variance": total_variance,
        "forecast_monthly_volatility": float(np.sqrt(total_variance)),
        "factor_covariance": pd.DataFrame(F, index=factor_cols, columns=factor_cols),
    }
