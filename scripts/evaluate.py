# -*- coding: utf-8 -*-
"""独立评估进程：对某个训练 attempt 的 recorder 执行 SigAnaRecord + PortAnaRecord，
并按定稿口径计算预测/组合指标，写入 attempt/eval_summary.json 与 results/<name>/。

指标口径（2026-12-02 定稿）：
- 预测：pred.pkl 与 label.pkl（DK_R 原始收益）按唯一 (datetime, instrument) 交集配对；
  逐日 Pearson IC / Spearman RankIC，均值与均值/标准差（未年化 ICIR）；
  MAE/RMSE 以收益率百分点（×100）报告；剔除无效标签并把数量记入样本统计。
- 组合：qlib report_normal_1day；净收益 = return - cost；
  复利 ARR、样本标准差年化波动、零无风险 Sharpe、含初始净值 1 的最大回撤、
  相对基准超额的年化 IR、日均换手。同时保留 qlib 原始 risk 表。
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import qlib
from qlib.workflow import R
from qlib.workflow.record_temp import SigAnaRecord, PortAnaRecord

PROJ = Path(__file__).resolve().parents[1]
ANN = 252


def load_pred_label(recorder):
    pred = recorder.load_object("pred.pkl")
    label = recorder.load_object("label.pkl")
    if isinstance(pred, pd.Series):
        pred = pred.to_frame("pred")
    else:
        pred = pred.iloc[:, [0]].copy()
        pred.columns = ["pred"]
    if isinstance(label, pd.Series):
        label = label.to_frame("label")
    else:
        label = label.iloc[:, [0]].copy()
        label.columns = ["label"]
    return pred, label


def compute_pred_metrics(pred: pd.DataFrame, label: pd.DataFrame):
    df = pd.concat([pred, label], axis=1, join="inner")
    n_raw = len(df)
    df = df[df["label"].notna() & df["pred"].notna()]
    n_invalid = n_raw - len(df)
    dup = int(df.index.duplicated().sum())
    if dup:
        raise ValueError(f"(datetime, instrument) 索引存在 {dup} 个重复")

    def day_ic(g):
        if len(g) < 3 or g["pred"].nunique() < 2 or g["label"].nunique() < 2:
            return pd.Series({"ic": np.nan, "ric": np.nan})
        return pd.Series({
            "ic": g["pred"].corr(g["label"]),
            "ric": g["pred"].corr(g["label"], method="spearman"),
        })

    ic = df.groupby(level="datetime")[["pred", "label"]].apply(day_ic).dropna()
    err = df["pred"] - df["label"]
    ic_std = ic["ic"].std(ddof=1)
    ric_std = ic["ric"].std(ddof=1)
    metrics = {
        "n_samples": int(len(df)),
        "n_days": int(df.index.get_level_values("datetime").nunique()),
        "n_days_ic_valid": int(len(ic)),
        "n_invalid_labels": int(n_invalid),
        "ic_mean": float(ic["ic"].mean()),
        "ic_std": float(ic_std),
        "icir": float(ic["ic"].mean() / ic_std) if ic_std else None,
        "rank_ic_mean": float(ic["ric"].mean()),
        "rank_ic_std": float(ric_std),
        "rank_icir": float(ic["ric"].mean() / ric_std) if ric_std else None,
        "mae_pp": float(err.abs().mean() * 100),
        "rmse_pp": float(np.sqrt((err ** 2).mean()) * 100),
    }
    return metrics, ic


def compute_port_metrics(report: pd.DataFrame) -> dict:
    if report is None or len(report) == 0:
        return {}
    r = report.copy()
    net = r["return"] - r.get("cost", 0.0)
    n = len(net)
    nav = (1.0 + net).cumprod()
    bench = r["bench"] if "bench" in r.columns else None
    excess = net - bench if bench is not None else None
    metrics = {
        "bt_days": int(n),
        "arr": float(nav.iloc[-1] ** (ANN / n) - 1) if n else None,
        "vol": float(net.std(ddof=1) * np.sqrt(ANN)) if n > 1 else None,
        "sharpe": float(net.mean() / net.std(ddof=1) * np.sqrt(ANN)) if n > 1 and net.std(ddof=1) else None,
        "mdd": float((1 - nav / nav.cummax()).max()),
        "mean_daily_net": float(net.mean()),
    }
    if excess is not None and excess.std(ddof=1):
        metrics["ir"] = float(excess.mean() / excess.std(ddof=1) * np.sqrt(ANN))
    if "turnover" in r.columns:
        metrics["turnover_mean"] = float(r["turnover"].mean())
    return metrics


def try_load(recorder, names):
    """qlib 记录器的产物带 artifact_path 前缀（如 portfolio_analysis/），按候选名依次尝试。"""
    for n in names:
        try:
            return recorder.load_object(n)
        except Exception:
            continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--attempt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--recorder-id", required=True)
    a = ap.parse_args()

    attempt = Path(a.attempt)
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    qi = cfg["qlib_init"]

    qlib.init(
        provider_uri=str((PROJ / qi["provider_uri"]).resolve()),
        region=qi.get("region", "cn"),
        kernels=1,
        expression_cache="DiskExpressionCache",
        redis_host="127.0.0.1",
        redis_port=int(qi.get("redis_port", 6379)),
        redis_task_db=1,
        exp_manager={
            "class": "MLflowExpManager",
            "module_path": "qlib.workflow.expm",
            "kwargs": {"uri": "file:" + str((attempt / "mlruns").resolve()),
                        "default_exp_name": "workflow"},
        },
    )
    recorder = R.get_recorder(recorder_id=a.recorder_id, experiment_name="workflow")

    import os
    if os.environ.get("SMOKE_INJECT") == "eval_fail":
        print("SMOKE_INJECT=eval_fail：人为制造评估失败（用于验证训练产物复用）", flush=True)
        sys.exit(3)

    SigAnaRecord(recorder, ana_long_short=False, ann_scaler=ANN).generate()
    porta = PortAnaRecord(recorder, config=cfg["port_analysis_config"], risk_analysis_freq="day")
    porta.generate()

    pred, label = load_pred_label(recorder)
    pred_metrics, ic_series = compute_pred_metrics(pred, label)

    report = try_load(recorder, ["portfolio_analysis/report_normal_1day.pkl",
                                 "report_normal_1day.pkl"])
    if report is None:
        print("[warn] 未找到 report_normal_1day.pkl，组合指标缺失", flush=True)
    port_metrics = compute_port_metrics(report)

    is_smoke = "smoke" in attempt.parts
    out_root = (PROJ / "smoke" / "results" if is_smoke else PROJ / "results") / a.name
    out_root.mkdir(parents=True, exist_ok=True)
    ic_series.to_csv(out_root / "ic_series.csv")
    if report is not None:
        report.to_csv(out_root / "daily_report.csv")
    risk_tbl = try_load(recorder, ["portfolio_analysis/port_analysis_1day.pkl",
                                   "port_analysis_1day.pkl"])
    if risk_tbl is not None:
        risk_tbl.to_csv(out_root / "qlib_risk_table.csv")

    headline = {k: pred_metrics.get(k) for k in
                ("ic_mean", "rank_ic_mean", "icir", "rank_icir", "mae_pp", "rmse_pp")}
    headline.update({k: port_metrics.get(k) for k in ("arr", "sharpe", "mdd", "ir", "turnover_mean")})

    summary = {
        "name": a.name,
        "attempt": str(attempt),
        "recorder_id": a.recorder_id,
        "config": str(a.config),
        "pred_metrics": pred_metrics,
        "port_metrics": port_metrics,
        "headline": headline,
    }
    (attempt / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("EVAL OK", json.dumps(headline, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
