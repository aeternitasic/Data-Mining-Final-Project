# -*- coding: utf-8 -*-
"""汇总已完成实验的指标，生成 results/master_metrics.csv 与 markdown 主表。

规则：每个实验取"最新一个 DONE 存在且 eval_summary.json 齐全"的 attempt；
缺失的实验标记 pending。供报告直接引用（方案 §9 交付物）。
"""
import glob
import json
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
ORDER = [
    "ridge_alpha158", "lightgbm_alpha158", "gru_alpha158", "tcn_alpha158", "transformer_alpha158",
    "ridge_alpha360", "lightgbm_alpha360", "gru_alpha360", "tcn_alpha360", "transformer_alpha360",
]


def pick_attempt(name: str):
    pattern = str(PROJ / "runs" / name / "attempts" / "*")
    for a in reversed(sorted(glob.glob(pattern))):
        p = Path(a)
        if (p / "DONE").exists() and (p / "eval_summary.json").exists():
            return p
    return None


def main():
    rows = []
    for name in ORDER:
        att = pick_attempt(name)
        if att is None:
            rows.append({"experiment": name, "status": "pending"})
            continue
        s = json.loads((att / "eval_summary.json").read_text(encoding="utf-8"))
        pm, po = s["pred_metrics"], s.get("port_metrics", {})
        rows.append({
            "experiment": name, "status": "done",
            "n_samples": pm["n_samples"], "n_days": pm["n_days"],
            "ic": pm["ic_mean"], "rank_ic": pm["rank_ic_mean"],
            "icir": pm["icir"], "rank_icir": pm["rank_icir"],
            "mae_pp": pm["mae_pp"], "rmse_pp": pm["rmse_pp"],
            "arr": po.get("arr"), "vol": po.get("vol"), "sharpe": po.get("sharpe"),
            "mdd": po.get("mdd"), "ir": po.get("ir"), "turnover": po.get("turnover_mean"),
            "attempt": str(att),
        })
    df = pd.DataFrame(rows)
    out = PROJ / "results"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "master_metrics.csv", index=False, encoding="utf-8-sig")

    done = df[df["status"] == "done"].copy()
    if not done.empty:
        md = done[["experiment", "ic", "rank_ic", "icir", "rank_icir",
                   "mae_pp", "rmse_pp", "arr", "vol", "sharpe", "mdd", "ir", "turnover"]]
        md = md.round({"ic": 4, "rank_ic": 4, "icir": 3, "rank_icir": 3,
                       "mae_pp": 2, "rmse_pp": 2, "arr": 4, "vol": 4,
                       "sharpe": 3, "mdd": 4, "ir": 3, "turnover": 3})
        (out / "master_metrics.md").write_text(
            md.to_markdown(index=False), encoding="utf-8")
        print(md.to_string(index=False))
    pending = df[df["status"] != "done"]["experiment"].tolist()
    print("\n已完成:", len(done), "/10", "| 待完成:", pending)


if __name__ == "__main__":
    main()
