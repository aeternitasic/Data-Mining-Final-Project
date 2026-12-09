import hashlib
import json
from pathlib import Path

import yaml

PROJ = Path(__file__).resolve().parents[1]
DATA_URI = "data/qlib_bin"

FILTER_COLS = [
    "RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10", "CORR5", "CORD5", "CORR10",
    "ROC60", "RESI10", "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5",
    "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW",
]
assert len(FILTER_COLS) == 20 and len(set(FILTER_COLS)) == 20, "FilterCol 必须为 20 个唯一因子"

LABEL_EXPR = "Ref($close, -2) / Ref($close, -1) - 1"
LABEL_CFG = [[LABEL_EXPR], ["LABEL0"]]

DATES = {
    "formal": {
        "handler_start": "2008-01-01",
        "handler_end": "2026-11-18",
        "fit_start": "2009-01-01",
        "fit_end": "2019-12-31",
        "train": ["2009-01-01", "2019-12-31"],
        "valid": ["2020-01-01", "2022-12-31"],
        "test": ["2023-01-01", "2026-11-18"],
        "bt": ["2023-01-01", "2026-11-18"],
    },
    "smoke": {
        "handler_start": "2018-09-01",
        "handler_end": "2019-10-31",
        "fit_start": "2019-01-01",
        "fit_end": "2019-06-30",
        "train": ["2019-01-01", "2019-06-30"],
        "valid": ["2019-07-01", "2019-08-31"],
        "test": ["2019-09-01", "2019-09-30"],
        "bt": ["2019-09-01", "2019-09-30"],
    },
}

ORDER = [
    "ridge_alpha158", "lightgbm_alpha158", "gru_alpha158", "tcn_alpha158", "transformer_alpha158",
    "ridge_alpha360", "lightgbm_alpha360", "gru_alpha360", "tcn_alpha360", "transformer_alpha360",
]


def model_entry(name: str) -> dict:
    """返回 (class, module_path, kwargs)。全部为 qlib 0.9.7 官方基准参数。"""
    if name.startswith("ridge"):
        return {
            "class": "RidgeLSQR",
            "module_path": "ridge_lsqr",
            "kwargs": {"alpha": 1.0, "fit_intercept": False, "include_valid": False},
        }
    if name.startswith("lightgbm"):
        lr = 0.2 if name.endswith("alpha158") else 0.0421
        return {
            "class": "LGBModel",
            "module_path": "qlib.contrib.model.gbdt",
            "kwargs": {
                "loss": "mse",
                "colsample_bytree": 0.8879,
                "learning_rate": lr,
                "subsample": 0.8789,
                "lambda_l1": 205.6999,
                "lambda_l2": 580.9768,
                "max_depth": 8,
                "num_leaves": 210,
                "num_threads": 8,
            },
        }
    if name == "gru_alpha158":
        return {
            "class": "GRU",
            "module_path": "qlib.contrib.model.pytorch_gru_ts",
            "kwargs": {
                "d_feat": 20, "hidden_size": 64, "num_layers": 2, "dropout": 0.0,
                "n_epochs": 200, "lr": 2e-4, "early_stop": 10, "batch_size": 800,
                "metric": "loss", "loss": "mse", "n_jobs": 0, "GPU": 0,
            },
        }
    if name == "gru_alpha360":
        return {
            "class": "GRU",
            "module_path": "qlib.contrib.model.pytorch_gru",
            "kwargs": {
                "d_feat": 6, "hidden_size": 64, "num_layers": 2, "dropout": 0.0,
                "n_epochs": 200, "lr": 1e-3, "early_stop": 20, "batch_size": 800,
                "metric": "loss", "loss": "mse", "GPU": 0,
            },
        }
    if name == "tcn_alpha158":
        return {
            "class": "TCN",
            "module_path": "qlib.contrib.model.pytorch_tcn_ts",
            "kwargs": {
                "d_feat": 20, "num_layers": 5, "n_chans": 32, "kernel_size": 7, "dropout": 0.5,
                "n_epochs": 200, "lr": 1e-4, "early_stop": 20, "batch_size": 2000,
                "metric": "loss", "loss": "mse", "optimizer": "adam", "n_jobs": 0, "GPU": 0,
            },
        }
    if name == "tcn_alpha360":
        return {
            "class": "TCN",
            "module_path": "qlib.contrib.model.pytorch_tcn",
            "kwargs": {
                "d_feat": 6, "num_layers": 5, "n_chans": 128, "kernel_size": 3, "dropout": 0.5,
                "n_epochs": 200, "lr": 1e-3, "early_stop": 20, "batch_size": 2000,
                "metric": "loss", "loss": "mse", "optimizer": "adam", "GPU": 0,
            },
        }
    if name == "transformer_alpha158":
        return {
            "class": "TransformerModel",
            "module_path": "qlib.contrib.model.pytorch_transformer_ts",
            "kwargs": {"seed": 0, "n_jobs": 0, "batch_size": 4096},
        }
    if name == "transformer_alpha360":
        return {
            "class": "TransformerModel",
            "module_path": "qlib.contrib.model.pytorch_transformer",
            "kwargs": {"d_feat": 6, "seed": 0, "batch_size": 4096},
        }
    raise KeyError(name)


def build_config(name: str, profile: str) -> dict:
    d = DATES[profile]
    feats = "alpha158" if name.endswith("alpha158") else "alpha360"
    is_dl = name.split("_")[0] in ("gru", "tcn", "transformer")

    infer_processors = []
    if feats == "alpha158" and is_dl:
        infer_processors.append({"class": "FilterCol", "kwargs": {"fields_group": "feature", "col_list": list(FILTER_COLS)}})
    infer_processors.extend([
        {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True}},
        {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
    ])

    handler_kwargs = {
        "start_time": d["handler_start"],
        "end_time": d["handler_end"],
        "fit_start_time": d["fit_start"],
        "fit_end_time": d["fit_end"],
        "instruments": "csi300",
        "infer_processors": infer_processors,
        "learn_processors": [{"class": "DropnaLabel"}],
        "label": [list(LABEL_CFG[0]), list(LABEL_CFG[1])],
    }

    dataset_cls = "TSDatasetH" if (is_dl and feats == "alpha158") else "DatasetH"
    dataset_kwargs = {
        "handler": {
            "class": "Alpha158" if feats == "alpha158" else "Alpha360",
            "module_path": "qlib.contrib.data.handler",
            "kwargs": handler_kwargs,
        },
        "segments": {
            "train": list(d["train"]),
            "valid": list(d["valid"]),
            "test": list(d["test"]),
        },
    }
    if dataset_cls == "TSDatasetH":
        dataset_kwargs["step_len"] = 20

    port_cfg = {
        "strategy": {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy",
            "kwargs": {"signal": "<PRED>", "topk": 50, "n_drop": 5},
        },
        "backtest": {
            "start_time": d["bt"][0],
            "end_time": d["bt"][1],
            "account": 100000000,
            "benchmark": "SH000300",
            "exchange_kwargs": {
                "limit_threshold": 0.095,
                "deal_price": "close",
                "open_cost": 0.0005,
                "close_cost": 0.0015,
                "min_cost": 5,
            },
        },
    }

    model = model_entry(name)
    return {
        "qlib_init": {
            "provider_uri": DATA_URI,
            "region": "cn",
            "kernels": 1,
            "expression_cache": "DiskExpressionCache",
            "redis_host": "127.0.0.1",
            "redis_port": 6379,
            "redis_task_db": 1,
        },
        "port_analysis_config": port_cfg,
        "task": {
            "model": model,
            "dataset": {
                "class": dataset_cls,
                "module_path": "qlib.data.dataset",
                "kwargs": dataset_kwargs,
            },
            "record": [
                {
                    "class": "SignalRecord",
                    "module_path": "qlib.workflow.record_temp",
                    "kwargs": {"model": "<MODEL>", "dataset": "<DATASET>"},
                }
            ],
        },
    }


def validate(cfg: dict, name: str, profile: str):
    d = DATES[profile]
    feats = "alpha158" if name.endswith("alpha158") else "alpha360"
    is_dl = name.split("_")[0] in ("gru", "tcn", "transformer")

    qi = cfg["qlib_init"]
    assert qi["provider_uri"] == DATA_URI
    assert qi["kernels"] == 1, "kernels 必须为 1"
    assert qi["expression_cache"] == "DiskExpressionCache"
    assert "dataset_cache" not in qi or qi["dataset_cache"] is None

    handler = cfg["task"]["dataset"]["kwargs"]["handler"]
    hkw = handler["kwargs"]
    assert handler["class"] == ("Alpha158" if feats == "alpha158" else "Alpha360")
    assert hkw["instruments"] == "csi300"
    assert hkw["start_time"] == d["handler_start"]
    assert hkw["end_time"] == d["handler_end"]
    assert hkw["fit_start_time"] == d["fit_start"]
    assert hkw["fit_end_time"] == d["fit_end"]
    assert hkw["label"] == [["Ref($close, -2) / Ref($close, -1) - 1"], ["LABEL0"]], "标签必须为原始收益且命名 LABEL0"
    assert hkw["learn_processors"] == [{"class": "DropnaLabel"}], "学习处理器只允许 DropnaLabel（原始收益口径）"
    classes = [p["class"] for p in hkw["infer_processors"]]
    expect = ["FilterCol", "RobustZScoreNorm", "Fillna"] if (feats == "alpha158" and is_dl) else ["RobustZScoreNorm", "Fillna"]
    assert classes == expect, f"infer 处理器序列不符：{classes}"
    if "FilterCol" in classes:
        fc = hkw["infer_processors"][0]["kwargs"]
        assert fc["fields_group"] == "feature"
        assert sorted(fc["col_list"]) == sorted(FILTER_COLS), "FilterCol 20 因子清单不符"

    seg = cfg["task"]["dataset"]["kwargs"]["segments"]
    assert seg["train"] == d["train"] and seg["valid"] == d["valid"] and seg["test"] == d["test"]

    model = cfg["task"]["model"]
    expect_model = model_entry(name)
    assert model["class"] == expect_model["class"]
    assert model["module_path"] == expect_model["module_path"]
    assert model["kwargs"] == expect_model["kwargs"], f"模型参数与冻结清单不符：{model['kwargs']}"

    assert [r["class"] for r in cfg["task"]["record"]] == ["SignalRecord"], "训练配置只允许 SignalRecord"

    bt = cfg["port_analysis_config"]["backtest"]
    assert bt["start_time"] == d["bt"][0] and bt["end_time"] == d["bt"][1]
    assert bt["benchmark"] == "SH000300"
    assert bt["exchange_kwargs"]["open_cost"] == 0.0005
    assert bt["exchange_kwargs"]["close_cost"] == 0.0015
    assert cfg["port_analysis_config"]["strategy"]["kwargs"]["topk"] == 50
    return True


def dump_and_snapshot(profile: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot = {}
    for name in ORDER:
        cfg = build_config(name, profile)
        validate(cfg, name, profile)
        text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        (out_dir / f"{name}.yaml").write_text(text, encoding="utf-8")
        snapshot[name] = {
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "profile": profile,
            "model": cfg["task"]["model"],
            "agent": "make_configs.py v2",
        }
        print("wrote", out_dir / f"{name}.yaml")
    (out_dir / "_snapshot.json").write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote", out_dir / "_snapshot.json")
    return snapshot


def main():
    dump_and_snapshot("formal", PROJ / "configs")
    dump_and_snapshot("smoke", PROJ / "smoke" / "configs")


if __name__ == "__main__":
    main()
