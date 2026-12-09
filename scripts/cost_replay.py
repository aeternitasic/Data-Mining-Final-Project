# -*- coding: utf-8 -*-
"""稳健性 2（组合层）：成本回放（baseline 与 2 倍成本）。

对 Alpha360 板的 GRU / Ridge / Transformer，复用同一份预测序列，
用 qlib.contrib.evaluate.backtest_daily 各重放一次（不经 recorder，产物仅入 CSV）。
2 倍情景：买卖费率与最低费用同比例放大。
输出 results/robust_cost.csv。
"""
import copy
import glob
import pickle
import sys
from pathlib import Path

import pandas as pd
import yaml

import qlib
from qlib.contrib.evaluate import backtest_daily

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "scripts"))
from evaluate import compute_port_metrics  # noqa: E402

RES = PROJ / "results"
MODELS = ["gru_alpha360", "ridge_alpha360", "transformer_alpha360"]


def find_attempt(name):
    for a in reversed(sorted(glob.glob(str(PROJ / "runs" / name / "attempts" / "*")))):
        att = Path(a)
        if (att / "DONE").exists():
            return att
    raise FileNotFoundError(name)


def load_pred_series(att):
    hits = list((att / "mlruns").glob("*/*/artifacts/pred.pkl"))
    with open(hits[-1], "rb") as f:
        pred = pickle.load(f)
    return pred.iloc[:, 0] if hasattr(pred, "iloc") and getattr(pred, "ndim", 1) == 2 else pred


def main():
    qi = yaml.safe_load((PROJ / "configs" / "gru_alpha360.yaml").read_text(encoding="utf-8"))["qlib_init"]
    qlib.init(provider_uri=str((PROJ / qi["provider_uri"]).resolve()), region="cn", kernels=1)

    rows = []
    for name in MODELS:
        att = find_attempt(name)
        cfg = yaml.safe_load((PROJ / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))
        bt = cfg["port_analysis_config"]["backtest"]
        base_ek = bt["exchange_kwargs"]
        pred = load_pred_series(att)
        strategy = {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy",
            "kwargs": {"signal": pred, "topk": 50, "n_drop": 5},
        }
        for scenario, mult in (("base", 1.0), ("cost2x", 2.0)):
            ek = copy.deepcopy(base_ek)
            ek["open_cost"] = base_ek["open_cost"] * mult
            ek["close_cost"] = base_ek["close_cost"] * mult
            ek["min_cost"] = base_ek["min_cost"] * mult
            report, positions = backtest_daily(
                start_time=bt["start_time"], end_time=bt["end_time"],
                strategy=strategy, account=bt["account"], benchmark=bt["benchmark"],
                exchange_kwargs=ek,
            )
            m = compute_port_metrics(report)
            rows.append({"experiment": name, "scenario": scenario,
                         **{k: m.get(k) for k in ("arr", "vol", "sharpe", "mdd", "ir",
                                                   "turnover_mean", "bt_days")}})
            print(name, scenario,
                  {k: round(m.get(k), 4) if isinstance(m.get(k), float) else m.get(k)
                   for k in ("arr", "ir", "mdd", "turnover_mean")}, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "robust_cost.csv", index=False, encoding="utf-8-sig")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
