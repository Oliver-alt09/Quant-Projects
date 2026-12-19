import shutil, sys, tempfile
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import factor_lib as fl 

def make_data(proc: Path, n=160, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2009-01-31", "2025-12-31", freq="ME"); T = len(idx)
    cols = [f"T{i:03d}" for i in range(n)]
    shares0 = np.exp(rng.normal(np.log(3e8), 0.8, n)); p0 = np.exp(rng.normal(np.log(60), 0.5, n))
    rets = rng.normal(0.007, 0.08, (T, n)); rets[0] = 0
    price = np.zeros((T, n)); shares = np.zeros((T, n)); split = np.zeros((T, n))
    price[0], shares[0] = p0, shares0
    for t in range(1, T):
        price[t] = price[t - 1] * (1 + rets[t]); shares[t] = shares[t - 1]
        hit = price[t] > 150
        price[t, hit] /= 2; shares[t, hit] *= 2; split[t, hit] = 2.0
    traded = pd.DataFrame(price, idx, cols); sh = pd.DataFrame(shares, idx, cols)
    cum = fl.cumulative_split_factor(pd.DataFrame(split, idx, cols))
    tr = pd.DataFrame(p0 * np.cumprod(1 + rets, axis=0), idx, cols)       # total-return price
    close_sa = traded * (cum / cum.iloc[-1])
    tr.index.name = close_sa.index.name = "formation_date"
    tr.to_parquet(proc / "tr_prices_monthly.parquet"); close_sa.to_parquet(proc / "close_split_adj_monthly.parquet")
    tr.pct_change().to_parquet(proc / "monthly_returns.parquet"); cum.to_parquet(proc / "cum_split_daily.parquet")
    ciks = {c: str(i + 1).zfill(10) for i, c in enumerate(cols)}
    pd.DataFrame({"cik": list(ciks.values()), "ticker": cols}).to_csv(proc / "ticker_lookup.csv", index=False)
    pd.DataFrame({"ticker": cols, "Security": cols, "GICS Sector": rng.choice(list("ABCDEFGH"), n),
                  "GICS Sub-Industry": "x"}).to_csv(proc / "constituents.csv", index=False)
    spy = pd.Series(100 * np.cumprod(1 + rng.normal(0.007, 0.04, T)), idx)
    pd.DataFrame({"spy": spy, "spy_ma200": spy.rolling(10, min_periods=10).mean(),
                  "market_regime": np.where(spy >= spy.rolling(10, min_periods=10).mean(), "Bull", "Bear")},
                 index=idx).to_csv(proc / "benchmark_spy_regime.csv")
    rows_be, rows_sh = [], []
    for d in idx:
        q = d - pd.offsets.QuarterEnd(0) if d.month % 3 else d
        meas = (d - pd.offsets.QuarterEnd(1)) if d.month % 3 == 0 else (d + pd.offsets.QuarterEnd(0)) - pd.offsets.QuarterEnd(1)
        if meas not in idx:
            continue
        for c in cols:
            mcap = traded.loc[meas, c] * sh.loc[meas, c]
            n_sh = sh.loc[meas, c] * (50.0 if (c == "T007" and pd.Timestamp("2015-01-31") <= d <= pd.Timestamp("2015-03-31")) else 1.0)  # injected scale error
            rows_sh.append((ciks[c], d, n_sh, meas, meas + pd.Timedelta(days=40)))
            rows_be.append((ciks[c], d, mcap * np.exp(rng.normal(0, 0.4)), meas, meas + pd.Timedelta(days=40)))
    cols_ = ["cik", "formation_date", None, "measurement_date", "filed_date"]
    pd.DataFrame(rows_be, columns=["cik", "formation_date", "book_equity", "measurement_date", "filed_date"]).to_parquet(proc / "monthly_book_equity_pit.parquet", index=False)
    pd.DataFrame(rows_sh, columns=["cik", "formation_date", "shares", "measurement_date", "filed_date"]).to_parquet(proc / "monthly_shares_pit.parquet", index=False)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="smoke_"))
    shutil.copytree(REPO, tmp / "repo", ignore=shutil.ignore_patterns("data", ".git", "__pycache__", ".pytest_cache"))
    repo = tmp / "repo"; proc = repo / "data" / "processed_v2"; proc.mkdir(parents=True)
    make_data(proc)
    for nb_name in sorted((repo / "notebooks").glob("0[3-8]_*.ipynb")):
        nb = nbformat.read(nb_name, as_version=4)
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(repo / "notebooks")}}).execute()
        print("OK ", nb_name.name)
    for f in ["traditional_factor_summary.csv", "fama_macbeth_results.csv", "lightgbm_transaction_costs.csv", "diagnostics_summary.csv", "final_strategy_comparison.csv"]:
        print("\n==", f); print(pd.read_csv(repo / "results_v2" / f).round(3).to_string(index=False)[:1800])
    dg = pd.read_csv(repo / "results_v2" / "diagnostics_summary.csv")
    assert dg["oos_months"].nunique() == 1 and dg["oos_stock_months"].nunique() == 1, \
        "diagnostics not on identical OOS dates and stock-date rows"
    audit = pd.read_csv(repo / "results_v2" / "market_cap_jump_audit.csv")
    assert "T007" in set(audit["ticker"]), "jump audit failed to flag the injected scale error"
    print("\njump audit flagged injected error:", sorted(set(audit["ticker"]))[:5])
    print("\nTemp repo kept at", repo)


if __name__ == "__main__":
    main()
