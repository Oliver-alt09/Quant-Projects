import shutil, sys, tempfile
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import factor_lib as fl

NBS = [
    "factor construction",
    "fama macbeth",
    "lightgbm walkforward costs",
    "final comparison",
    "lightgbm vs size",
    "wls risk attribution",
]


def fake_data(out_dir: Path, n=160, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2009-01-31", "2025-12-31", freq="ME")
    T = len(idx)
    cols = [f"T{i:03d}" for i in range(n)]
    sh0 = np.exp(rng.normal(np.log(3e8), 0.8, n))
    p0 = np.exp(rng.normal(np.log(60), 0.5, n))
    rets = rng.normal(0.007, 0.08, (T, n))
    rets[0] = 0
    price = np.zeros((T, n))
    shares = np.zeros((T, n))
    split = np.zeros((T, n))
    price[0], shares[0] = p0, sh0
    for t in range(1, T):
        price[t] = price[t - 1] * (1 + rets[t])
        shares[t] = shares[t - 1]
        hit = price[t] > 150
        price[t, hit] /= 2
        shares[t, hit] *= 2
        split[t, hit] = 2.0
    traded = pd.DataFrame(price, idx, cols)
    sh = pd.DataFrame(shares, idx, cols)
    cum = fl.cumulative_split_factor(pd.DataFrame(split, idx, cols))
    tr = pd.DataFrame(p0 * np.cumprod(1 + rets, axis=0), idx, cols)
    close_sa = traded * (cum / cum.iloc[-1])
    tr.index.name = close_sa.index.name = "formation_date"
    tr.to_parquet(out_dir / "tr_prices_monthly.parquet")
    close_sa.to_parquet(out_dir / "close_split_adj_monthly.parquet")
    tr.pct_change().to_parquet(out_dir / "monthly_returns.parquet")
    cum.to_parquet(out_dir / "cum_split_daily.parquet")
    cik_of = {c: str(i + 1).zfill(10) for i, c in enumerate(cols)}
    pd.DataFrame({"cik": list(cik_of.values()), "ticker": cols}).to_csv(out_dir / "ticker_lookup.csv", index=False)
    pd.DataFrame({"ticker": cols, "Security": cols, "GICS Sector": rng.choice(list("ABCDEFGH"), n),
                  "GICS Sub-Industry": "x"}).to_csv(out_dir / "constituents.csv", index=False)
    spy = pd.Series(100 * np.cumprod(1 + rng.normal(0.007, 0.04, T)), idx)
    pd.DataFrame({"spy": spy, "spy_ma200": spy.rolling(10, min_periods=10).mean(),
                  "market_regime": np.where(spy >= spy.rolling(10, min_periods=10).mean(), "Bull", "Bear")},
                 index=idx).to_csv(out_dir / "benchmark_spy_regime.csv")
    be_rows, sh_rows = [], []
    for d in idx:
        q = d - pd.offsets.QuarterEnd(0) if d.month % 3 else d
        meas = (d - pd.offsets.QuarterEnd(1)) if d.month % 3 == 0 else (d + pd.offsets.QuarterEnd(0)) - pd.offsets.QuarterEnd(1)
        if meas not in idx:
            continue
        for c in cols:
            cap = traded.loc[meas, c] * sh.loc[meas, c]
            new_sh = sh.loc[meas, c] * (50.0 if (c == "T007" and pd.Timestamp("2015-01-31") <= d <= pd.Timestamp("2015-03-31")) else 1.0)
            sh_rows.append((cik_of[c], d, new_sh, meas, meas + pd.Timedelta(days=40)))
            be_rows.append((cik_of[c], d, cap * np.exp(rng.normal(0, 0.4)), meas, meas + pd.Timedelta(days=40)))
    cols_pit = ["cik", "formation_date", "value", "measurement_date", "filed_date"]
    be = pd.DataFrame(be_rows, columns=cols_pit).rename(columns={"value": "book_equity"})
    sh = pd.DataFrame(sh_rows, columns=cols_pit).rename(columns={"value": "shares"})
    be.to_parquet(out_dir / "monthly_book_equity_pit.parquet", index=False)
    sh.to_parquet(out_dir / "monthly_shares_pit.parquet", index=False)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="smoke_"))
    shutil.copytree(REPO, tmp / "repo", ignore=shutil.ignore_patterns("data", ".git", "__pycache__", ".pytest_cache"))
    repo = tmp / "repo"
    out_dir = repo / "data" / "processed_v2"
    out_dir.mkdir(parents=True)
    fake_data(out_dir)
    for name in NBS:
        path = repo / "notebooks" / f"{name}.ipynb"
        if not path.exists():
            raise FileNotFoundError(f"Notebook not found: {path.name}")
        nb = nbformat.read(path, as_version=4)
        client = NotebookClient(
            nb, timeout=900, kernel_name="python3",
            resources={"metadata": {"path": str(repo / "notebooks")}},
        )
        client.execute()
        print("OK ", path.name)
    for f in ["traditional_factor_summary.csv", "fama_macbeth_results.csv", "lightgbm_transaction_costs.csv", "diagnostics_summary.csv", "final_strategy_comparison.csv"]:
        print("\n==", f)
        print(pd.read_csv(repo / "results_v2" / f).round(3).to_string(index=False)[:1800])
    diag = pd.read_csv(repo / "results_v2" / "diagnostics_summary.csv")
    assert diag["oos_months"].nunique() == 1 and diag["oos_stock_months"].nunique() == 1, \
        "diagnostics not on identical OOS dates and stock-date rows"
    jumps = pd.read_csv(repo / "results_v2" / "market_cap_jump_audit.csv")
    assert "T007" in set(jumps["ticker"]), "jump audit missed to flag the injected scale error"
    print("\njump audit flagged injected error:", sorted(set(jumps["ticker"]))[:5])
    print("\nTemp repo kept at", repo)


if __name__ == "__main__":
    main()
