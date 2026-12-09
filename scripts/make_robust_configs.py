# -*- coding: utf-8 -*-
"""稳健性 3：生成 gru_alpha360 的种子变体配置（seed=0/1/2）。

基于 make_configs 的结构化构建器，仅覆写 task.model.kwargs.seed；
其余字段与正式配置完全一致（不做快照断言，因 model kwargs 与冻结清单不同）。
"""
from pathlib import Path

import yaml

import make_configs as mc

SEEDS = (0, 1, 2)


def main():
    base = mc.build_config("gru_alpha360", "formal")
    out_dir = mc.PROJ / "configs"
    for s in SEEDS:
        cfg = mc.build_config("gru_alpha360", "formal")
        kwargs = dict(cfg["task"]["model"]["kwargs"])
        kwargs["seed"] = s
        cfg["task"]["model"] = dict(cfg["task"]["model"])
        cfg["task"]["model"]["kwargs"] = kwargs
        name = f"gru_alpha360_seed{s}"
        text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        (out_dir / f"{name}.yaml").write_text(text, encoding="utf-8")
        print("wrote", out_dir / f"{name}.yaml")
    assert base["task"]["model"]["kwargs"].get("seed") is None


if __name__ == "__main__":
    main()
