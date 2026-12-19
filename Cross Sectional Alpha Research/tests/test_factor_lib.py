import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import factor_lib as fl


def months(n):
    return pd.date_range("2010-01-31", periods=n, freq="ME")


def test_split_basis():
    idx = months(10)
    ratios = pd.DataFrame(0.0, index=idx, columns=["AAA"])
    ratios.loc[idx[5], "AAA"] = 2.0
    cum = fl.cumulative_split_factor(ratios)
    sh = pd.DataFrame({"ticker": ["AAA", "AAA"],
                       "measurement_date": [idx[2], idx[7]],
                       "shares": [100.0, 200.0]})
    out = fl.shares_on_today_split_basis(sh, cum)
    assert np.allclose(out.values, [200.0, 200.0])


def sim_splits(n=400, T=240, seed=0):
    rng = np.random.default_rng(seed)
    idx = months(T + 1)
    sh0 = np.exp(rng.normal(np.log(2e8), 0.8, n))
    p0 = np.exp(rng.normal(np.log(60), 0.5, n))
    rets = rng.normal(0.007, 0.08, (T, n))
    price = np.zeros((T + 1, n)); price[0] = p0
    shares = np.zeros_like(price); shares[0] = sh0
    split = np.zeros_like(price)
    for t in range(1, T + 1):
        price[t] = price[t - 1] * (1 + rets[t - 1])
        shares[t] = shares[t - 1]
        hit = price[t] > 150
        price[t, hit] /= 2
        shares[t, hit] *= 2
        split[t, hit] = 2.0
    cols = [f"S{i}" for i in range(n)]
    traded = pd.DataFrame(price, idx, cols)
    sh = pd.DataFrame(shares, idx, cols)
    cum = fl.cumulative_split_factor(pd.DataFrame(split, idx, cols))
    close = traded * (cum / cum.iloc[-1])
    return idx, cols, traded, sh, cum, close, close.pct_change()


def test_split_leak():
    idx, cols, traded, sh, cum, close, ret = sim_splits()
    fwd = ret.shift(-1)

    true_cap = traded * sh
    old_cap = sh * close
    long = sh.stack().rename("shares").reset_index()
    long.columns = ["measurement_date", "ticker", "shares"]
    long["basis"] = fl.shares_on_today_split_basis(long, cum).values
    basis = long.pivot(index="measurement_date", columns="ticker", values="basis")
    new_cap = (basis * close).reindex(columns=cols)

    assert np.allclose(new_cap.values, true_cap.values, rtol=1e-9)

    def mean_ic(cap):
        ics = []
        for d in idx[13:-2]:
            s = -np.log(cap.loc[d])
            r = fwd.loc[d]
            ok = s.notna() & r.notna()
            ics.append(pd.Series(s[ok]).rank().corr(pd.Series(r[ok]).rank()))
        return float(np.mean(ics)), float(np.std(ics) / np.sqrt(len(ics)))

    ic_old, se_old = mean_ic(old_cap)
    ic_new, se_new = mean_ic(new_cap)
    print(f"\nsmall-cap rank IC  old={ic_old:+.4f} (se {se_old:.4f})  "
          f"new={ic_new:+.4f} (se {se_new:.4f})")
    assert abs(ic_new) < 3 * se_new
    assert ic_old > 3 * se_old and ic_old > ic_new


def test_costs():
    ls = pd.DataFrame({"gross": 0.01, "turnover_oneway": 0.5}, index=months(24))
    assert np.allclose(fl.net_spread(ls, 10), 0.01 - 0.0010)
    be = fl.break_even_cost_bps(ls)
    assert abs(be - 100.0) < 1e-9
    assert abs(fl.net_spread(ls, be).mean()) < 1e-12


def test_turnover():
    rng = np.random.default_rng(1)
    idx, n = months(36), 500
    cols = [f"S{i}" for i in range(n)]
    static = pd.DataFrame(np.tile(rng.normal(size=n), (36, 1)), idx, cols)
    noise = pd.DataFrame(rng.normal(size=(36, n)), idx, cols)
    fwd = pd.DataFrame(rng.normal(0, 0.05, (36, n)), idx, cols)
    _, to_static = fl.quintile_portfolios(static, fwd)
    _, to_noise = fl.quintile_portfolios(noise, fwd)
    assert to_static.iloc[1:].mean().mean() < 0.10
    assert 0.7 < to_noise.iloc[1:].mean().mean() < 0.9


def test_quintile_signal():
    rng = np.random.default_rng(2)
    idx, n = months(60), 400
    cols = [f"S{i}" for i in range(n)]
    score = pd.DataFrame(rng.normal(size=(60, n)), idx, cols)
    fwd = 0.01 * score + pd.DataFrame(rng.normal(0, 0.05, (60, n)), idx, cols)
    q, to = fl.quintile_portfolios(score, fwd)
    res = fl.nw_mean_test(fl.long_short(q, to)["gross"])
    assert res["mean_monthly"] > 0.01 and res["nw_t"] > 5


def test_fama_macbeth():
    rng = np.random.default_rng(3)
    frames = []
    for d in months(80):
        x = rng.normal(size=300)
        z = rng.normal(size=300)
        y = 0.002 + 0.01 * x + rng.normal(0, 0.05, 300)
        frames.append(pd.DataFrame({"formation_date": d, "x": x, "z": z,
                                    "forward_return": y, "ticker": range(300)}))
    res, _ = fl.fama_macbeth(pd.concat(frames), ["x", "z"])
    assert abs(res.loc["x", "mean_coef"] - 0.01) < 0.002 and res.loc["x", "t_stat"] > 5
    assert abs(res.loc["z", "t_stat"]) < 3


def wf_panel(signal, seed=4, T=90, n=120):
    rng = np.random.default_rng(seed)
    frames = []
    for d in months(T):
        f = rng.normal(size=(n, 3))
        y = signal * f[:, 0] + rng.normal(0, 0.05, n)
        frames.append(pd.DataFrame({"formation_date": d,
                                    "ticker": [f"S{i}" for i in range(n)],
                                    "f0": f[:, 0], "f1": f[:, 1], "f2": f[:, 2],
                                    "forward_return": y}))
    return pd.concat(frames, ignore_index=True)


def test_walk_forward():
    feats = ["f0", "f1", "f2"]
    params = dict(n_estimators=60, min_child_samples=50)
    noise = fl.walk_forward_lgbm(wf_panel(0.0), feats, initial_train_months=48, params=params)
    sig = fl.walk_forward_lgbm(wf_panel(0.03), feats, initial_train_months=48, params=params)
    assert abs(fl.rank_ic(noise, "prediction").mean()) < 0.03
    assert fl.rank_ic(sig, "prediction").mean() > 0.2
    dates = sorted(wf_panel(0.0)["formation_date"].unique())
    assert noise["formation_date"].min() == dates[49]
    assert noise.attrs["n_train_dates_first_fit"] == 48


def test_pit():
    raw = pd.DataFrame({
        "cik": ["1"] * 3,
        "end_date": pd.to_datetime(["2020-12-31", "2020-12-31", "2021-03-31"]),
        "filed_date": pd.to_datetime(["2021-02-26", "2021-06-15", "2021-05-07"]),
        "value": [100.0, 90.0, 110.0],
    })
    dates = pd.to_datetime(["2021-02-26", "2021-03-31", "2021-05-31", "2021-06-30"])
    out = fl.pit_panel(raw, dates, "value", max_age_days=550).set_index("formation_date")
    assert pd.Timestamp("2021-02-26") not in out.index
    assert out.loc["2021-03-31", "value"] == 100.0
    assert out.loc["2021-05-31", "value"] == 110.0
    assert out.loc["2021-06-30", "value"] == 110.0
    assert (out["filed_date"] < out.index).all()


def test_sector_neutral():
    rng = np.random.default_rng(5)
    cols = [f"S{i}" for i in range(60)]
    f = pd.DataFrame(rng.normal(size=(6, 60)), months(6), cols)
    f.iloc[:, :30] += 5.0
    sector = pd.Series(["A"] * 30 + ["B"] * 30, index=cols)
    z = fl.sector_neutral_zscore(f, sector)
    assert abs(z[cols[:30]].mean(axis=1)).max() < 1e-9
    assert abs(z[cols[30:]].mean(axis=1)).max() < 1e-9


def test_membership():
    rng = np.random.default_rng(6)
    idx, n = months(30), 300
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
    q, _ = fl.quintile_portfolios(score, fwd, missing_return_policy="strict")
    assert 0.05 < q.attrs["missing_frac"].stack().mean() < 0.15
    assert q.attrs["missing_return_policy"] == "strict"
    assert q.isna().any().any()


def test_missing_policies():
    idx, n = months(12), 100
    cols = [f"S{i}" for i in range(n)]
    score = pd.DataFrame(np.tile(np.arange(n), (12, 1)), index=idx, columns=cols)
    fwd = pd.DataFrame(0.01, index=idx, columns=cols)
    fwd.loc[idx[3], cols[:5]] = np.nan

    strict, _ = fl.quintile_portfolios(score, fwd, missing_return_policy="strict")
    zero, _ = fl.quintile_portfolios(score, fwd, missing_return_policy="zero")
    avail, _ = fl.quintile_portfolios(score, fwd, missing_return_policy="available")
    loss, _ = fl.quintile_portfolios(score, fwd, missing_return_policy="total_loss")

    assert np.isnan(strict.loc[idx[3], "Q1"])
    assert np.isclose(zero.loc[idx[3], "Q1"], 0.0075)
    assert np.isclose(avail.loc[idx[3], "Q1"], 0.01)
    assert np.isclose(loss.loc[idx[3], "Q1"], -0.2425)
    assert strict.attrs["incomplete_bucket_frac"] > 0


def test_wf_test_set():
    panel = wf_panel(0.0, T=70)
    drop = np.random.default_rng(7).random(len(panel)) < 0.10
    panel.loc[drop, "forward_return"] = np.nan
    pred = fl.walk_forward_lgbm(panel, ["f0", "f1", "f2"], initial_train_months=48,
                                params=dict(n_estimators=30, min_child_samples=50))
    expected = (panel["formation_date"] >= pred["formation_date"].min()).sum()
    assert len(pred) == expected
    assert pred["forward_return"].isna().any()


def shares(rows):
    df = pd.DataFrame(rows, columns=["cik", "end_date", "filed_date", "shares", "priority"])
    for c in ("end_date", "filed_date"):
        df[c] = pd.to_datetime(df[c])
    return df


def test_share_scale():
    lo, hi = fl.SHARES_MIN, fl.SHARES_MAX

    lh = shares([("LH", "2012-02-17", "2012-02-24", 97.2e6, 1),
                 ("LH", "2012-03-31", "2012-04-27", 97.1e6, 2),
                 ("LH", "2012-04-24", "2012-04-27", 96.8, 1)])
    clean, rej = fl.split_valid_range(lh, "shares", lo, hi)
    assert len(rej) == 1 and rej.iloc[0]["shares"] == 96.8
    out = fl.pit_panel(clean, pd.to_datetime(["2012-05-31"]), "shares", max_age_days=180).iloc[0]
    assert out["shares"] == 97.1e6

    crm = shares([("CRM", "2011-01-31", "2011-03-23", 132_921_147, 1),
                  ("CRM", "2011-04-30", "2011-05-31", 133.9, 1)])
    clean, _ = fl.split_valid_range(crm, "shares", lo, hi)
    dates = pd.to_datetime(["2011-06-30", "2011-07-31", "2011-08-31"])
    p = fl.pit_panel(clean, dates, "shares", max_age_days=180).set_index("formation_date")
    assert p.loc["2011-06-30", "shares"] == 132_921_147
    assert pd.Timestamp("2011-08-31") not in p.index

    spg = shares([("SPG", "2012-10-31", "2012-11-05", 283e6, 1),
                  ("SPG", "2013-02-28", "2013-03-05", 8000, 1)])
    clean, rej = fl.split_valid_range(spg, "shares", lo, hi)
    assert len(rej) == 1
    dates = pd.to_datetime(["2013-03-31", "2013-05-31"])
    p = fl.pit_panel(clean, dates, "shares", max_age_days=180)
    assert list(p["formation_date"]) == [pd.Timestamp("2013-03-31")]


def test_multi_class():
    sec = pd.DataFrame({
        "ticker": ["GOOG", "GOOGL", "BRK-A", "BRK-B", "FOX", "FOXA", "BAC", "BAC-PL", "AAPL", "XYZ-WT"],
        "cik": ["g", "g", "b", "b", "f", "f", "bac", "bac", "a", "x"],
    })
    assert fl.multi_class_ciks(sec) == {"g", "b", "f"}


def test_jump_audit():
    idx = months(24)
    price = pd.DataFrame(50.0, idx, ["A", "B"])
    sh = pd.DataFrame(1e8, idx, ["A", "B"])
    sh.loc[idx[10]:, "B"] = 1e8 * 1000
    flags = fl.market_cap_jump_audit(sh * price, price)
    assert list(flags["ticker"]) == ["B"] and flags["formation_date"].iloc[0] == idx[10]


def test_nw_short_samples():
    empty = fl.nw_mean_test(pd.Series([], dtype=float))
    one = fl.nw_mean_test(pd.Series([0.01]))
    assert empty["months"] == 0 and np.isnan(empty["nw_p"])
    assert one["months"] == 1 and np.isnan(one["nw_p"])
    short = fl.nw_mean_test(pd.Series(np.linspace(-0.01, 0.01, 12)))
    assert short["months"] == 12 and np.isnan(short["nw_p"])
    full = fl.nw_mean_test(pd.Series(np.linspace(-0.01, 0.01, 24)))
    assert full["months"] == 24 and np.isfinite(full["nw_p"])


def fm_panel(T=72, n=160, seed=101):
    rng = np.random.default_rng(seed)
    tickers = [f"F{i:03d}" for i in range(n)]
    sectors = np.array([f"Sector{i % 4}" for i in range(n)])
    effect = np.array([0.001, -0.001, 0.0005, -0.0005])[[int(s[-1]) for s in sectors]]
    frames = []
    for d in months(T):
        size, value, mom, beta = (rng.normal(size=n) for _ in range(4))
        y = (0.001 * size + 0.002 * value + 0.0015 * mom + 0.0005 * beta
             + effect + rng.normal(0, 0.03, n))
        frames.append(pd.DataFrame({
            "formation_date": d, "ticker": tickers, "sector": sectors,
            "size": size, "value": value, "momentum": mom, "beta": beta,
            "market_cap": np.exp(20 + size), "forward_return": y,
        }))
    return pd.concat(frames, ignore_index=True)


STYLES = ["size", "value", "momentum", "beta"]


def pure_matrix(out, d, x):
    w = out["pure_factor_weights"]
    w = w[w.formation_date == d]
    return w.pivot(index="factor", columns="ticker", values="weight").reindex(
        index=x.columns, columns=x.index)


def test_wls_pure():
    out = fl.cross_sectional_factor_model(fm_panel(T=48, n=120), STYLES, min_obs=50)
    assert len(out["factor_returns_wls"]) == 48
    assert out["diagnostics"]["max_abs_HX_minus_I"].max() < 1e-8
    d = out["factor_returns_wls"].index[-1]
    x = out["exposures"].xs(d, level=0)
    H = pure_matrix(out, d, x)
    assert np.max(np.abs(H.to_numpy() @ x.to_numpy() - np.eye(len(H)))) < 1e-8


def test_ls_weights():
    score = pd.Series(np.arange(100), index=[f"S{i}" for i in range(100)])
    w = fl.long_short_weights(score, n=5, min_names_per_bucket=5)
    assert abs(w.sum()) < 1e-12
    assert abs(w.abs().sum() - 2.0) < 1e-12
    assert (w > 0).sum() == 20 and (w < 0).sum() == 20


def test_risk_lagged():
    out = fl.cross_sectional_factor_model(fm_panel(seed=102), STYLES, min_obs=50)
    d = out["factor_returns_wls"].index[-1]
    x = out["exposures"].xs(d, level=0)
    h = fl.long_short_weights(pd.Series(np.linspace(-2, 2, len(x)), index=x.index),
                              n=5, min_names_per_bucket=5)
    args = dict(formation_date=d, lookback=60, min_history=36)
    risk = fl.factor_risk_decomposition(
        h, out["exposures"], out["factor_returns_wls"], out["residuals_wls"], **args)
    assert risk["forecast_monthly_volatility"] > 0
    assert abs(risk["variance_contributions"].sum() - 1.0) < 1e-8

    bumped = out["factor_returns_wls"].copy()
    bumped.loc[d] = bumped.loc[d] * 1000
    risk2 = fl.factor_risk_decomposition(
        h, out["exposures"], bumped, out["residuals_wls"], **args)
    assert abs(risk2["forecast_monthly_volatility"] - risk["forecast_monthly_volatility"]) < 1e-12


def test_exposure_universe():
    p = fm_panel(T=24, n=120, seed=103)
    d = sorted(p.formation_date.unique())[-1]
    names = p.loc[p.formation_date == d, "ticker"].iloc[:8].tolist()
    p.loc[(p.formation_date == d) & p.ticker.isin(names), "forward_return"] = np.nan
    out = fl.cross_sectional_factor_model(p, STYLES, min_obs=50)
    x = out["exposures"].xs(d, level=0)
    assert len(x) == 120
    H = pure_matrix(out, d, x).fillna(0.0)
    assert np.max(np.abs(H.to_numpy() @ x.to_numpy() - np.eye(len(H)))) < 1e-8


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main(["-q", "-s", __file__]))
