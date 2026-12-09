# -*- coding: utf-8 -*-
"""生成汇总图表：净值曲线（分特征集）、IC/RankIC 对比、组合指标对比。

读取 results/<name>/ 下 evaluate.py 产出的 ic_series.csv 与 daily_report.csv；
仅覆盖已完成的实验（缺文件自动跳过）。输出 figures/*.png。
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
FIG = PROJ / "figures"
FIG.mkdir(exist_ok=True)

MODELS = ["ridge", "lightgbm", "gru", "tcn", "transformer"]
LABELS = {"ridge": "Ridge", "lightgbm": "LightGBM", "gru": "GRU", "tcn": "TCN", "transformer": "Transformer"}


def load(name):
    d = RES / name
    ic = daily = None
    p = d / "ic_series.csv"
    if p.exists():
        ic = pd.read_csv(p, index_col=0, parse_dates=True)
    p = d / "daily_report.csv"
    if p.exists():
        daily = pd.read_csv(p, index_col=0, parse_dates=True)
    return ic, daily


def main():
    available = {}
    for name in [f"{m}_{fs}" for fs in ("alpha158", "alpha360") for m in MODELS]:
        ic, daily = load(name)
        if ic is not None or daily is not None:
            available[name] = (ic, daily)

    # 1) 净值曲线（按特征集分图）
    for fs in ("alpha158", "alpha360"):
        plt.figure(figsize=(10, 5.5))
        any_line = False
        for m in MODELS:
            name = f"{m}_{fs}"
            if name not in available or available[name][1] is None:
                continue
            r = available[name][1]
            net = r["return"] - r.get("cost", 0)
            nav = (1 + net).cumprod()
            plt.plot(nav.index, nav.values, label=LABELS[m], linewidth=1.4)
            if "bench" in r.columns:
                bench_nav = (1 + r["bench"]).cumprod()
            any_line = True
        if any_line:
            plt.plot(bench_nav.index, bench_nav.values, "--", color="gray", label="CSI300", linewidth=1.0)
            plt.title(f"Net NAV - {fs} (2023-2026, TopkDropout 50/5, cost included)")
            plt.ylabel("NAV (start=1)")
            plt.legend(loc="best", fontsize=8)
            plt.tight_layout()
            plt.savefig(FIG / f"nav_{fs}.png", dpi=150)
            plt.close()

    # 2) IC / RankIC 对比
    rows = []
    for name, (ic, _) in available.items():
        if ic is None or ic.empty:
            continue
        rows.append({"model": name, "ic": ic["ic"].mean(), "rank_ic": ic["ric"].mean()})
    if rows:
        df = pd.DataFrame(rows).set_index("model").reindex(
            [f"{m}_{fs}" for fs in ("alpha158", "alpha360") for m in MODELS]).dropna(how="all")
        ax = df.plot(kind="bar", figsize=(11, 5))
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title("Mean daily IC and Rank IC (test 2023-2026)")
        ax.set_ylabel("mean daily correlation")
        plt.xticks(rotation=30, ha="right", fontsize=8)
        plt.tight_layout()
        plt.savefig(FIG / "bar_ic_rankic.png", dpi=150)
        plt.close()

    # 3) 组合指标（ARR/Sharpe）
    master = RES / "master_metrics.csv"
    if master.exists():
        mm = pd.read_csv(master)
        done = mm[mm["status"] == "done"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        done.plot(x="experiment", y="arr", kind="bar", ax=axes[0], legend=False)
        axes[0].axhline(0, color="black", linewidth=0.6)
        axes[0].set_title("ARR (net, 2023-2026)")
        axes[0].tick_params(axis="x", rotation=30, labelsize=8)
        done.plot(x="experiment", y="sharpe", kind="bar", ax=axes[1], legend=False, color="tab:orange")
        axes[1].axhline(0, color="black", linewidth=0.6)
        axes[1].set_title("Sharpe (net)")
        axes[1].tick_params(axis="x", rotation=30, labelsize=8)
        plt.tight_layout()
        plt.savefig(FIG / "bar_portfolio.png", dpi=150)
        plt.close()

    print("figures written to", FIG)


if __name__ == "__main__":
    main()
