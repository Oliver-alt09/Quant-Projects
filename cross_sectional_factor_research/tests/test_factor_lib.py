import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import factor_lib as fl


def _dates(n):
    return pd.date_range("2010-01-31", periods=n, freq="ME")


def test_shares_split_basis_simple():
    idx = _dates(10)
    ratios = pd.DataFrame(0.0, index=idx, columns=["AAA"])
    ratios.loc[idx[5], "AAA"] = 2.0
    cum = fl.cumulative_split_factor(ratios)
    sh = pd.DataFrame({"ticker": ["AAA", "AAA"],
                       "measurement_date": [idx[2], idx[7]],
                       "shares": [100.0, 200.0]})
    out = fl.shares_on_today_split_basis(sh, cum)
    assert np.allclose(out.values, [200.0, 200.0])


def _simulate_splitting_universe(n_stocks=400, n_months=240, seed=0):
    rng = np.random.default_rng(seed)
    idx = _dates(n_months + 1)
    shares0 = np.exp(rng.normal(np.log(2e8), 0.8, n_stocks))
    p0 = np.exp(rng.normal(np.log(60), 0.5, n_stocks))
    rets = rng.normal(0.007, 0.08, (n_months, n_stocks))
    price = np.zeros((n_months + 1, n_stocks)); price[0] = p0
    shares = np.zeros_like(price); shares[0] = shares0
    split = np.zeros_like(price)
    for t in range(1, n_months + 1):
        price[t] = price[t - 1] * (1 + rets[t - 1]); shares[t] = shares[t - 1]
        hit = price[t] > 150
        price[t, hit] /= 2; shares[t, hit] *= 2; split[t, hit] = 2.0
    cols = [f"S{i}" for i in range(n_stocks)]
    traded = pd.DataFrame(price, idx, cols)                   # as-traded price
    shares_df = pd.DataFrame(shares, idx, cols)               # as-traded shares
    ratios = pd.DataFrame(split, idx, cols)
    cum = fl.cumulative_split_factor(ratios)
    close_split_adj = traded * (cum / cum.iloc[-1])
    tr = close_split_adj.pct_change()
    return idx, cols, traded, shares_df, cum, close_split_adj, tr


def test_split_leak_is_real_and_fixed():
    idx, cols, traded, shares_df, cum, close_adj, tr = _simulate_splitting_universe()
    fwd = tr.shift(-1)

    true_mcap = traded * shares_df
    old_mcap = shares_df * close_adj
    long = (shares_df.stack().rename("shares").reset_index())
    long.columns = ["measurement_date", "ticker", "shares"]
    long["shares_basis"] = fl.shares_on_today_split_basis(long, cum).values
    sb = long.pivot(index="measurement_date", columns="ticker", values="shares_basis")
    new_mcap = (sb * close_adj).reindex(columns=cols)

    assert np.allclose(new_mcap.values, true_mcap.values, rtol=1e-9)

    def mean_ic(m):
        ics = []
        for d in idx[13:-2]:
            s = -np.log(m.loc[d]); r = fwd.loc[d]
            ok = s.notna() & r.notna()
            ics.append(pd.Series(s[ok]).rank().corr(pd.Series(r[ok]).rank()))
        return float(np.mean(ics)), float(np.std(ics) / np.sqrt(len(ics)))

    ic_old, se_old = mean_ic(old_mcap)
    ic_new, se_new = mean_ic(new_mcap)
    print(f"\n'small-cap' rank IC  old={ic_old:+.4f} (se {se_old:.4f})  "
          f"new={ic_new:+.4f} (se {se_new:.4f})")
    assert abs(ic_new) < 3 * se_new
    assert ic_old > 3 * se_old and ic_old > ic_new


def test_cost_convention_and_break_even():
    idx = _dates(24)
    ls = pd.DataFrame({"gross": 0.01, "turnover_oneway": 0.5}, index=idx)
    assert np.allclose(fl.net_spread(ls, 10), 0.01 - 0.0010)
    be = fl.break_even_cost_bps(ls)                           # 0.01 / (2*0.5) = 100 bps
    assert abs(be - 100.0) < 1e-9
    assert abs(fl.net_spread(ls, be).mean()) < 1e-12


def test_turnover_static_vs_random():
    rng = np.random.default_rng(1)
    idx, n = _dates(36), 500
    cols = [f"S{i}" for i in range(n)]
    static = pd.DataFrame(np.tile(rng.normal(size=n), (36, 1)), idx, cols)
    random = pd.DataFrame(rng.normal(size=(36, n)), idx, cols)
    fwd = pd.DataFrame(rng.normal(0, 0.05, (36, n)), idx, cols)
    _, to_s = fl.quintile_portfolios(static, fwd)
    _, to_r = fl.quintile_portfolios(random, fwd)
    assert to_s.iloc[1:].mean().mean() < 0.10
    assert 0.7 < to_r.iloc[1:].mean().mean() < 0.9


def test_quintile_spread_recovers_signal():
    rng = np.random.default_rng(2)
    idx, n = _dates(60), 400
    cols = [f"S{i}" for i in range(n)]
    score = pd.DataFrame(rng.normal(size=(60, n)), idx, cols)
    fwd = 0.01 * score + pd.DataFrame(rng.normal(0, 0.05, (60, n)), idx, cols)
    r, to = fl.quintile_portfolios(score, fwd)
    ls = fl.long_short(r, to)
    t = fl.nw_mean_test(ls["gross"])
    assert t["mean_monthly"] > 0.01 and t["nw_t"] > 5


def test_fama_macbeth_recovers_slope():
    rng = np.random.default_rng(3)
    rows = []
    for d in _dates(80):
        x = rng.normal(size=300); z = rng.normal(size=300)
        y = 0.002 + 0.01 * x + 0.0 * z + rng.normal(0, 0.05, 300)
        rows.append(pd.DataFrame({"formation_date": d, "x": x, "z": z, "forward_return": y,
                                  "ticker": range(300)}))
    panel = pd.concat(rows)
    res, _ = fl.fama_macbeth(panel, ["x", "z"])
    assert abs(res.loc["x", "mean_coef"] - 0.01) < 0.002 and res.loc["x", "t_stat"] > 5
    assert abs(res.loc["z", "t_stat"]) < 3


def _wf_panel(signal, seed=4, n_months=90, n=120):
    rng = np.random.default_rng(seed)
    rows = []
    for d in _dates(n_months):
        f = rng.normal(size=(n, 3))
        y = signal * f[:, 0] + rng.normal(0, 0.05, n)
        rows.append(pd.DataFrame({"formation_date": d, "ticker": [f"S{i}" for i in range(n)],
                                  "f0": f[:, 0], "f1": f[:, 1], "f2": f[:, 2],
                                  "forward_return": y}))
    return pd.concat(rows, ignore_index=True)


def test_walk_forward_noise_vs_signal_and_purge():
    feats = ["f0", "f1", "f2"]
    p = dict(n_estimators=60, min_child_samples=50)
    noise = fl.walk_forward_lgbm(_wf_panel(0.0), feats, initial_train_months=48, params=p)
    sig = fl.walk_forward_lgbm(_wf_panel(0.03), feats, initial_train_months=48, params=p)
    ic_n = fl.rank_ic(noise, "prediction").mean()
    ic_s = fl.rank_ic(sig, "prediction").mean()
    assert abs(ic_n) < 0.03          # no signal -> no skill
    assert ic_s > 0.2                # planted signal is found out of sample
    dates = sorted(_wf_panel(0.0)["formation_date"].unique())
    assert noise["formation_date"].min() == dates[49]        # 48 train months + 1 purged month
    assert noise.attrs["n_train_dates_first_fit"] == 48


def test_pit_panel_no_lookahead_and_restatement():
    raw = pd.DataFrame({
        "cik": ["1"] * 3,
        "end_date": pd.to_datetime(["2020-12-31", "2020-12-31", "2021-03-31"]),
        "filed_date": pd.to_datetime(["2021-02-26", "2021-06-15", "2021-05-07"]),
        "value": [100.0, 90.0, 110.0],        # 90 = later restatement of FY2020
    })
    dates = pd.to_datetime(["2021-02-26", "2021-03-31", "2021-05-31", "2021-06-30"])
    out = fl.pit_panel(raw, dates, "value", max_age_days=550).set_index("formation_date")
    assert pd.Timestamp("2021-02-26") not in out.index
    assert out.loc["2021-03-31", "value"] == 100.0           # original filing
    assert out.loc["2021-05-31", "value"] == 110.0           # newer period (Q1)
    assert out.loc["2021-06-30", "value"] == 110.0           # restated FY20 is older period
    assert (out["filed_date"] < out.index).all()


def test_sector_neutral_zscore_centers_each_sector():
    rng = np.random.default_rng(5)
    idx = _dates(6)
    cols = [f"S{i}" for i in range(60)]
    f = pd.DataFrame(rng.normal(size=(6, 60)), idx, cols)
    f.iloc[:, :30] += 5.0
    sec = pd.Series(["A"] * 30 + ["B"] * 30, index=cols)
    z = fl.sector_neutral_zscore(f, sec)
    assert abs(z[cols[:30]].mean(axis=1)).max() < 1e-9
    assert abs(z[cols[30:]].mean(axis=1)).max() < 1e-9


def test_quintile_membership_ignores_future_returns():
    rng = np.random.default_rng(6)
    idx, n = _dates(30), 300
    cols = [f"S{i}" for i in range(n)]
    score = pd.DataFrame(rng.normal(size=(30, n)), idx, cols)
    mask = rng.random((30, n)) < 0.10
    zeros = pd.DataFrame(0.0, idx, cols)
    _, to_full = fl.quintile_portfolios(score, zeros, missing_return_policy="zero")
    _, to_nan = fl.quintile_portfolios(score, zeros.mask(mask), missing_return_policy="zero")
    pd.testing.assert_frame_equal(to_full.iloc[1:], to_nan.iloc[1:])
    _, to_strict = fl.quintile_portfolios(score, zeros.mask(mask), missing_return_policy="strict")
    assert to_strict.isna().any().any()
    fwd = pd.DataFrame(rng.normal(0, 0.05, (30, n)), idx, cols).mask(mask)
    r, _ = fl.quintile_portfolios(score, fwd, missing_return_policy="strict")
    assert 0.05 < r.attrs["missing_frac"].stack().mean() < 0.15
    assert r.attrs["missing_return_policy"] == "strict"
    assert r.isna().any().any()


def test_missing_return_policies_are_explicit_and_distinct():
    idx, n = _dates(12), 100
    cols = [f"S{i}" for i in range(n)]
    score = pd.DataFrame(np.tile(np.arange(n), (12, 1)), index=idx, columns=cols)
    fwd = pd.DataFrame(0.01, index=idx, columns=cols)
    fwd.loc[idx[3], cols[:5]] = np.nan

    strict, _ = fl.quintile_portfolios(score, fwd, missing_return_policy="strict")
    zero, _ = fl.quintile_portfolios(score, fwd, missing_return_policy="zero")
    avail, _ = fl.quintile_portfolios(score, fwd, missing_return_policy="available")

    assert np.isnan(strict.loc[idx[3], "Q1"])
    assert np.isclose(zero.loc[idx[3], "Q1"], 0.0075)
    assert np.isclose(avail.loc[idx[3], "Q1"], 0.01)
    total_loss, _ = fl.quintile_portfolios(score, fwd, missing_return_policy="total_loss")
    assert np.isclose(total_loss.loc[idx[3], "Q1"], -0.2425)
    assert strict.attrs["incomplete_bucket_frac"] > 0


def test_walk_forward_test_set_not_selected_on_target():
    panel = _wf_panel(0.0, n_months=70)
    drop = np.random.default_rng(7).random(len(panel)) < 0.10
    panel.loc[drop, "forward_return"] = np.nan
    pred = fl.walk_forward_lgbm(panel, ["f0", "f1", "f2"], initial_train_months=48,
                                params=dict(n_estimators=30, min_child_samples=50))
    n_expected = (panel["formation_date"] >= pred["formation_date"].min()).sum()
    assert len(pred) == n_expected
    assert pred["forward_return"].isna().any()


def _sh(ticker_rows):
    df = pd.DataFrame(ticker_rows, columns=["cik", "end_date", "filed_date", "shares", "priority"])
    for c in ("end_date", "filed_date"):
        df[c] = pd.to_datetime(df[c])
    return df


def test_share_scale_screen_reproduces_audited_cases():
    lo, hi = fl.SHARES_MIN, fl.SHARES_MAX
    lh = _sh([("LH", "2012-02-17", "2012-02-24", 97.2e6, 1),
              ("LH", "2012-03-31", "2012-04-27", 97.1e6, 2),
              ("LH", "2012-04-24", "2012-04-27", 96.8, 1)])
    clean, rej = fl.split_valid_range(lh, "shares", lo, hi)
    assert len(rej) == 1 and rej.iloc[0]["shares"] == 96.8
    out = fl.pit_panel(clean, pd.to_datetime(["2012-05-31"]), "shares", max_age_days=180).iloc[0]
    assert out["shares"] == 97.1e6

    crm = _sh([("CRM", "2011-01-31", "2011-03-23", 132_921_147, 1),
               ("CRM", "2011-04-30", "2011-05-31", 133.9, 1)])
    clean, _ = fl.split_valid_range(crm, "shares", lo, hi)
    p = fl.pit_panel(clean, pd.to_datetime(["2011-06-30", "2011-07-31", "2011-08-31"]),
                     "shares", max_age_days=180).set_index("formation_date")
    assert p.loc["2011-06-30", "shares"] == 132_921_147          # 150 days old: allowed
    assert pd.Timestamp("2011-08-31") not in p.index             # 212 days old: left out

    spg = _sh([("SPG", "2012-10-31", "2012-11-05", 283e6, 1),
               ("SPG", "2013-02-28", "2013-03-05", 8000, 1)])
    clean, rej = fl.split_valid_range(spg, "shares", lo, hi)
    assert len(rej) == 1
    p = fl.pit_panel(clean, pd.to_datetime(["2013-03-31", "2013-05-31"]), "shares", max_age_days=180)
    assert list(p["formation_date"]) == [pd.Timestamp("2013-03-31")]  # 2013-05-31 is >180d old


def test_multi_class_detection():
    sec = pd.DataFrame({"ticker": ["GOOG", "GOOGL", "BRK-A", "BRK-B", "FOX", "FOXA", "BAC", "BAC-PL",
                                   "AAPL", "XYZ-WT"],
                        "cik": ["g", "g", "b", "b", "f", "f", "bac", "bac", "a", "x"]})
    assert fl.multi_class_ciks(sec) == {"g", "b", "f"}   


def test_market_cap_jump_audit_flags_scale_error_not_split():
    idx = _dates(24); cols = ["A", "B"]
    price = pd.DataFrame(50.0, idx, cols)
    shares = pd.DataFrame(1e8, idx, cols)
    shares.loc[idx[10]:, "B"] = 1e8 * 1000
    mcap = shares * price
    flags = fl.market_cap_jump_audit(mcap, price)
    assert list(flags["ticker"]) == ["B"] and flags["formation_date"].iloc[0] == idx[10]


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main(["-q", "-s", __file__]))


def test_nw_mean_test_handles_empty_and_single_observation():
    empty = fl.nw_mean_test(pd.Series([], dtype=float))
    one = fl.nw_mean_test(pd.Series([0.01]))
    assert empty["months"] == 0 and np.isnan(empty["nw_p"])
    assert one["months"] == 1 and np.isnan(one["nw_p"])
    short = fl.nw_mean_test(pd.Series(np.linspace(-0.01, 0.01, 12)))
    assert short["months"] == 12 and np.isnan(short["nw_p"])
    long = fl.nw_mean_test(pd.Series(np.linspace(-0.01, 0.01, 24)))
    assert long["months"] == 24 and np.isfinite(long["nw_p"])


def _factor_model_panel(n_months=72, n_names=160, seed=101):
    rng = np.random.default_rng(seed)
    dates = _dates(n_months)
    tickers = [f"F{i:03d}" for i in range(n_names)]
    sectors = np.array([f"Sector{i % 4}" for i in range(n_names)])
    rows = []
    for j, d in enumerate(dates):
        size = rng.normal(size=n_names)
        value = rng.normal(size=n_names)
        momentum = rng.normal(size=n_names)
        beta = rng.normal(size=n_names)
        cap = np.exp(20 + size)
        sector_effect = np.array([0.001, -0.001, 0.0005, -0.0005])[[int(x[-1]) for x in sectors]]
        y = (0.001 * size + 0.002 * value + 0.0015 * momentum
             + 0.0005 * beta + sector_effect + rng.normal(0, 0.03, n_names))
        rows.append(pd.DataFrame({
            "formation_date": d, "ticker": tickers, "sector": sectors,
            "size": size, "value": value, "momentum": momentum, "beta": beta,
            "market_cap": cap, "forward_return": y,
        }))
    return pd.concat(rows, ignore_index=True)


def test_cross_sectional_wls_pure_factor_portfolios_are_orthogonal():
    p = _factor_model_panel(n_months=48, n_names=120)
    out = fl.cross_sectional_factor_model(
        p, ["size", "value", "momentum", "beta"], min_obs=50
    )
    assert len(out["factor_returns_wls"]) == 48
    assert out["diagnostics"]["max_abs_HX_minus_I"].max() < 1e-8
    d = out["factor_returns_wls"].index[-1]
    x = out["exposures"].xs(d, level=0)
    pw = out["pure_factor_weights"]
    pw = pw[pw.formation_date == d]
    H = pw.pivot(index="factor", columns="ticker", values="weight").reindex(index=x.columns, columns=x.index)
    assert np.max(np.abs(H.to_numpy() @ x.to_numpy() - np.eye(len(H)))) < 1e-8


def test_long_short_weights_are_dollar_neutral_and_gross_two():
    score = pd.Series(np.arange(100), index=[f"S{i}" for i in range(100)])
    w = fl.long_short_weights(score, n=5, min_names_per_bucket=5)
    assert abs(w.sum()) < 1e-12
    assert abs(w.abs().sum() - 2.0) < 1e-12
    assert (w > 0).sum() == 20 and (w < 0).sum() == 20


def test_portfolio_factor_risk_uses_lagged_history_and_sums_to_one():
    p = _factor_model_panel(n_months=72, n_names=160, seed=102)
    out = fl.cross_sectional_factor_model(
        p, ["size", "value", "momentum", "beta"], min_obs=50
    )
    d = out["factor_returns_wls"].index[-1]
    x = out["exposures"].xs(d, level=0)
    score = pd.Series(np.linspace(-2, 2, len(x)), index=x.index)
    h = fl.long_short_weights(score, n=5, min_names_per_bucket=5)
    risk = fl.factor_risk_decomposition(
        h, out["exposures"], out["factor_returns_wls"], out["residuals_wls"],
        formation_date=d, lookback=60, min_history=36,
    )
    assert risk["forecast_monthly_volatility"] > 0
    assert abs(risk["variance_contributions"].sum() - 1.0) < 1e-8
    changed = out["factor_returns_wls"].copy()
    changed.loc[d] = changed.loc[d] * 1000
    risk_changed = fl.factor_risk_decomposition(
        h, out["exposures"], changed, out["residuals_wls"],
        formation_date=d, lookback=60, min_history=36,
    )
    assert abs(risk_changed["forecast_monthly_volatility"] - risk["forecast_monthly_volatility"]) < 1e-12


def test_factor_exposure_universe_does_not_drop_missing_future_returns():
    p = _factor_model_panel(n_months=24, n_names=120, seed=103)
    d = sorted(p.formation_date.unique())[-1]
    missing_names = p.loc[p.formation_date == d, "ticker"].iloc[:8].tolist()
    p.loc[(p.formation_date == d) & p.ticker.isin(missing_names), "forward_return"] = np.nan
    out = fl.cross_sectional_factor_model(
        p, ["size", "value", "momentum", "beta"], min_obs=50
    )
    X = out["exposures"].xs(d, level=0)
    assert len(X) == 120
    pw = out["pure_factor_weights"]
    pw = pw[pw.formation_date == d]
    H = pw.pivot(index="factor", columns="ticker", values="weight").reindex(
        index=X.columns, columns=X.index
    ).fillna(0.0)
    assert np.max(np.abs(H.to_numpy() @ X.to_numpy() - np.eye(len(H)))) < 1e-8
