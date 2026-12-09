# -*- coding: utf-8 -*-
"""稳健性 1：GRU_alpha360 vs Ridge_alpha360 的配对 bootstrap 与高波动状态分析。

- 同日 RankIC 差：连续交易日分块 bootstrap（10 日块为主、20 日敏感性，5000 次）
- 高波动状态：CSI300 近 20 日对数收益波动率（截至前一交易日），阈值=训练期 75 分位
- 扣费后相对基准日均超额：按状态分组（来自 daily_report.csv）
输出：results/robust_pairs.csv、results/robust_regime.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
RNG = np.random.default_rng(42)

PAIR = ("gru_alpha360", "ridge_alpha360")
BLOCKS = (10, 20)
N_REP = 5000


def load_ic(name):
    df = pd.read_csv(RES / name / "ic_series.csv", index_col=0, parse_dates=True)
    return df["ric"].sort_index()


def block_bootstrap_stat(values: np.ndarray, block: int, stat, rng, n_rep=N_REP):
    n = len(values)
    n_blocks = int(np.ceil(n / block))
    out = np.empty(n_rep)
    for i in range(n_rep):
        starts = rng.integers(0, n, n_blocks)
        idx = np.concatenate([(s + np.arange(block)) % n for s in starts])[:n]
        out[i] = stat(values[idx])
    out = out[~np.isnan(out)]
    return np.percentile(out, [2.5, 97.5])


def load_regime(dates: pd.DatetimeIndex) -> pd.Series:
    import qlib
    qlib.init(provider_uri=str(PROJ / "data" / "qlib_bin"), region="cn", kernels=1)
    from qlib.data import D
    df = D.features(["SH000300"], ["$close"], freq="day",
                    start_time="2008-01-01", end_time="2026-11-18")
    close = df["$close"].droplevel("instrument")
    logret = np.log(close).diff()
    vol20 = logret.rolling(20).std().shift(1)  # 截至前一交易日
    train = vol20.loc["2009-01-01":"2019-12-31"].dropna()
    thr = float(train.quantile(0.75))
    regime = (vol20.reindex(dates) >= thr).astype(int)
    return regime, thr


def main():
    ic_a = load_ic(PAIR[0])  # gru
    ic_b = load_ic(PAIR[1])  # ridge
    joined = pd.concat([ic_a, ic_b], axis=1, join="inner")
    joined.columns = ["gru", "ridge"]
    diff = (joined["gru"] - joined["ridge"]).to_numpy()
    dates = joined.index

    rows = []
    ci_a = block_bootstrap_stat(joined["gru"].to_numpy(), 10, np.mean, RNG)
    ci_b = block_bootstrap_stat(joined["ridge"].to_numpy(), 10, np.mean, RNG)
    ci_d10 = block_bootstrap_stat(diff, 10, np.mean, RNG)
    ci_d20 = block_bootstrap_stat(diff, 20, np.mean, RNG)
    rows.append({"metric": "mean_rankic_gru", "point": joined["gru"].mean(),
                 "ci_lo": ci_a[0], "ci_hi": ci_a[1], "block": 10})
    rows.append({"metric": "mean_rankic_ridge", "point": joined["ridge"].mean(),
                 "ci_lo": ci_b[0], "ci_hi": ci_b[1], "block": 10})
    rows.append({"metric": "rankic_diff_gru_minus_ridge", "point": diff.mean(),
                 "ci_lo": ci_d10[0], "ci_hi": ci_d10[1], "block": 10})
    rows.append({"metric": "rankic_diff_gru_minus_ridge", "point": diff.mean(),
                 "ci_lo": ci_d20[0], "ci_hi": ci_d20[1], "block": 20})

    regime, thr = load_regime(dates)
    ok = regime.notna().to_numpy()
    diff_ok = diff[ok]
    regime_ok = regime.to_numpy()[ok]
    n_hi = int((regime_ok == 1).sum())
    n_lo = int((regime_ok == 0).sum())

    gru_hi = joined["gru"].to_numpy()[ok][regime_ok == 1]
    gru_lo = joined["gru"].to_numpy()[ok][regime_ok == 0]
    ridge_hi = joined["ridge"].to_numpy()[ok][regime_ok == 1]
    ridge_lo = joined["ridge"].to_numpy()[ok][regime_ok == 0]

    state_change = diff_ok[regime_ok == 1].mean() - diff_ok[regime_ok == 0].mean()

    def stat_state(values):
        idx = np.asarray(values, dtype=int)
        r = regime_ok[idx]
        d = diff_ok[idx]
        if (r == 1).sum() == 0 or (r == 0).sum() == 0:
            return np.nan
        return d[r == 1].mean() - d[r == 0].mean()

    ci_state = block_bootstrap_stat(np.arange(len(diff_ok)), 10, stat_state, RNG)

    # 扣费后相对基准日均超额（按状态）
    def daily_excess(name):
        rep = pd.read_csv(RES / name / "daily_report.csv", index_col=0, parse_dates=True)
        return (rep["return"] - rep.get("cost", 0) - rep["bench"])

    exc_rows = []
    for name in PAIR:
        ex = daily_excess(name)
        ex = ex.reindex(dates)
        mask = regime.notna()
        ex_ok = ex[mask]
        reg_ok = regime[mask]
        exc_rows.append({"model": name, "regime": "normal", "n_days": int((reg_ok == 0).sum()),
                         "mean_daily_excess_bp": float(ex_ok[reg_ok == 0].mean() * 1e4)})
        exc_rows.append({"model": name, "regime": "high_vol", "n_days": int((reg_ok == 1).sum()),
                         "mean_daily_excess_bp": float(ex_ok[reg_ok == 1].mean() * 1e4)})

    reg_rows = [
        {"item": "threshold_75pct_train", "value": thr},
        {"item": "n_days_total", "value": int(len(diff_ok))},
        {"item": "n_days_normal", "value": n_lo},
        {"item": "n_days_high_vol", "value": n_hi},
        {"item": "mean_rankic_gru_normal", "value": float(gru_lo.mean())},
        {"item": "mean_rankic_gru_high_vol", "value": float(gru_hi.mean())},
        {"item": "mean_rankic_ridge_normal", "value": float(ridge_lo.mean())},
        {"item": "mean_rankic_ridge_high_vol", "value": float(ridge_hi.mean())},
        {"item": "mean_diff_normal", "value": float(diff_ok[regime_ok == 0].mean())},
        {"item": "mean_diff_high_vol", "value": float(diff_ok[regime_ok == 1].mean())},
        {"item": "state_change_point", "value": float(state_change)},
        {"item": "state_change_ci_lo", "value": float(ci_state[0])},
        {"item": "state_change_ci_hi", "value": float(ci_state[1])},
        *exc_rows,
    ]

    pd.DataFrame(rows).to_csv(RES / "robust_pairs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(reg_rows).to_csv(RES / "robust_regime.csv", index=False, encoding="utf-8-sig")

    print(pd.DataFrame(rows).to_string(index=False))
    print()
    print(pd.DataFrame(reg_rows).to_string(index=False))


if __name__ == "__main__":
    main()
