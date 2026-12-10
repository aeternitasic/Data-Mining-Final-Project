# A 股个股一日持有期收益预测的模型比较

在沪深 300 历史成分股上，比较 Ridge、LightGBM、GRU、TCN 和 Transformer 对个股次日持有期收益的预测表现。各模型分别使用 Alpha158 与 Alpha360 特征，按照同一时间切分评估预测误差、横截面排序和扣费后的组合表现。

| 用途 | 日期区间 |
| --- | --- |
| 训练 | 2009-01-01 至 2019-12-31 |
| 验证 | 2020-01-01 至 2022-12-31 |
| 测试 | 2023-01-01 至 2026-11-18 |

标签取预测日后第一个交易日收盘至第二个交易日收盘的收益。训练使用原始收益标签。测试期有 936 个有效标签日，组合回测覆盖 938 个交易日。

## 文件

- `configs/` 包含十组主实验和三组 GRU-Alpha360 随机种子复验的配置。
- `scripts/` 包含配置生成、训练、预测评价、组合回测和稳健性分析脚本。
- `results/` 包含主实验汇总、各模型的指标和日度 IC 序列，以及稳健性分析结果。
- `figures/` 包含组合净值、模型表现和代表性模型的训练与验证曲线。
- `notes/` 包含主实验与稳健性分析的设计说明。

主结果见 [汇总表](results/master_metrics.md) 和 [CSV](results/master_metrics.csv)。CSV 中的 `mae_pp` 与 `rmse_pp` 以收益率百分点记录，除以 100 可换算为收益率小数。`attempt` 保存原实验的运行路径作为追溯信息。

## 复现

原实验运行于 Windows 和 Python 3.12。主要依赖为 PyQLib 0.9.7、MLflow 3.18.0、pandas 3.0.5、NumPy 2.2.6、SciPy 1.18.1、scikit-learn 1.9.1、LightGBM 4.7.0 和 PyTorch 2.14.1。深度模型使用 GPU，原环境的 PyTorch 构建为 `2.14.1+cu130`。安装与显卡驱动匹配的 PyTorch 构建，并在仓库根目录下创建 `.venv`。

实验数据为 [2026-11-18 Qlib 格式 A 股行情快照](https://github.com/chenditc/investment_data/releases/tag/2026-11-18)。按数据源说明获取后，将 `calendars/`、`features/` 和 `instruments/` 置于 `data/qlib_bin/`。磁盘表达式缓存使用本机 Redis。可预先启动监听 `127.0.0.1:6379` 的 Redis，或将 `redis-server` 加入 `PATH`，由运行脚本启动。

配置与依赖准备好后，在仓库根目录运行下列命令。第一条命令复跑主实验，第二条重新汇总结果。

```powershell
.\.venv\Scripts\python.exe -u scripts\run_all.py
.\.venv\Scripts\python.exe scripts\collect_results.py
```

可在 `run_all.py` 后指定一个或多个配置名。复跑三组随机种子时，使用 `gru_alpha360_seed0`、`gru_alpha360_seed1`、`gru_alpha360_seed2`。训练预测与回测明细由运行脚本在本地生成。
