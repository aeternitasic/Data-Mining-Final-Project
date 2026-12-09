# -*- coding: utf-8 -*-
"""稳健性 2（信号层）：Top50 头部选股的超额毛收益。

对 Alpha360 板的 GRU / Ridge / Transformer：
按预测分数每日取 Top50，匹配原始收益标签；报告 Top50 均值减当日股票池均值（bp/信号日）、
有效标签覆盖与有效天数。输出 results/robust_head.csv。
"""
import glob
import pickle
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
MODELS = ["gru_alpha360", "ridge_alpha360", "transformer_alpha360"]
TOPK = 50


def find_artifacts(name):
    pattern = str(PROJ / "runs" / name / "attempts" / "*")
    for a in reversed(sorted(glob.glob(pattern))):
        att = Path(a)
        if not (att / "DONE").exists():
            continue
        hits = list((att / "mlruns").glob("*/*/artifacts/pred.pkl"))
        if hits:
            return hits[0].parent
    raise FileNotFoundError(name)


def load_pred_label(art):
    with open(art / "pred.pkl", "rb") as f:
        pred = pickle.load(f)
    with open(art / "label.pkl", "rb") as f:
        label = pickle.load(f)
    pred = pred.iloc[:, [0]].copy()
    pred.columns = ["pred"]
    label = label.iloc[:, [0]].copy()
    label.columns = ["label"]
    return pred, label


def main():
    rows = []
    for name in MODELS:
        art = find_artifacts(name)
        pred, label = load_pred_label(art)
        df = pd.concat([pred, label], axis=1, join="inner")
        daily = []
        for dt, g in df.groupby(level="datetime"):
            g = g.sort_values("pred", ascending=False)
            top = g.iloc[:TOPK]
            top_valid = top.dropna(subset=["label"])
            pool = g.dropna(subset=["label"])
            if len(top_valid) < 30 or len(pool) < 100:
                continue
            excess = top_valid["label"].mean() - pool["label"].mean()
            daily.append({"date": dt, "excess": excess,
                          "coverage": len(top_valid) / TOPK, "pool": len(pool)})
        d = pd.DataFrame(daily)
        rows.append({
            "experiment": name,
            "n_days": len(d),
            "excess_bp_per_signal_day": d["excess"].mean() * 1e4,
            "excess_std_bp": d["excess"].std() * 1e4,
            "avg_top50_label_coverage": d["coverage"].mean(),
            "avg_pool_size": d["pool"].mean(),
        })
        d.to_csv(RES / f"head_daily_{name}.csv", index=False, encoding="utf-8-sig")
    out = pd.DataFrame(rows)
    out.to_csv(RES / "robust_head.csv", index=False, encoding="utf-8-sig")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
