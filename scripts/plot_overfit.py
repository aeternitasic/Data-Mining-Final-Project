# -*- coding: utf-8 -*-
"""绘制 GRU-Alpha360 与 Transformer-Alpha360 的训练/验证损失曲线与早停选择。

数据来自各 run.log 中的逐轮 "train X, valid Y" 早停分数（Qlib metric=loss，
分数为负 MSE）；图中换算为正的 MSE 损失。输出 figures/overfit_train_valid.png。
中文使用仿宋_GB2312，英文使用Times New Roman；图例、标注与轴标签中文在上、英文在下。
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PROJ = Path(__file__).resolve().parents[1]
FIG = PROJ / "figures"
FIG.mkdir(exist_ok=True)

RUNS = {
    "GRU-Alpha360": PROJ / "runs/gru_alpha360/attempts/20261202_172212/run.log",
    "Transformer-Alpha360": PROJ / "runs/transformer_alpha360/attempts/20261203_073017/run.log",
}
PAIR = re.compile(r"train\s+(-?\d+\.\d+),\s+valid\s+(-?\d+\.\d+)")
BEST = re.compile(r"best score:\s*(-?\d+\.\d+)\s*@\s*(\d+)")

# Times New Roman 在前负责拉丁字符，找不到的汉字回退到仿宋_GB2312。
plt.rcParams["font.family"] = ["Times New Roman", "FangSong_GB2312"]
plt.rcParams["axes.unicode_minus"] = False


def load(path):
    text = path.read_text(encoding="utf-8", errors="ignore")
    pairs = [(float(a), float(b)) for a, b in PAIR.findall(text)]
    m = BEST.search(text)
    best_epoch = int(m.group(2)) if m else None
    return pairs, best_epoch


fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), sharey=True)
colors = {"GRU-Alpha360": "#1f77b4", "Transformer-Alpha360": "#d2691e"}

for ax, (name, path) in zip(axes, RUNS.items()):
    pairs, best_epoch = load(path)
    train = [-a for a, _ in pairs]
    valid = [-b for _, b in pairs]
    epochs = list(range(len(pairs)))
    if best_epoch is None:
        best_epoch = min(range(len(valid)), key=lambda i: valid[i])
    last = len(pairs) - 1
    color = colors[name]

    ax.plot(epochs, [v * 1e3 for v in train], color=color, lw=1.6)
    ax.plot(epochs, [v * 1e3 for v in valid], color=color, lw=1.6, ls="--")
    ax.scatter([best_epoch], [valid[best_epoch] * 1e3], s=60,
               facecolor="white", edgecolor="black", zorder=5)
    ax.axvline(last, color="0.45", ls=":", lw=1.1)
    ax.scatter([last], [valid[last] * 1e3], marker="x", s=60, color="black", zorder=6)

    ax.annotate(f"验证最优 @{best_epoch}\nBest @{best_epoch}",
                xy=(best_epoch, valid[best_epoch] * 1e3),
                xytext=(best_epoch + 1.0, valid[best_epoch] * 1e3 + 0.035),
                fontsize=8.5, linespacing=1.15,
                arrowprops=dict(arrowstyle="-", lw=0.7, color="0.3"))
    ax.annotate(f"早停 @{last}\nEarly stop @{last}",
                xy=(last, valid[last] * 1e3),
                xytext=(last - 8.0, valid[last] * 1e3 - 0.055),
                fontsize=8.5, linespacing=1.15,
                arrowprops=dict(arrowstyle="-", lw=0.7, color="0.3"))

    ax.set_title(f"({chr(97 + list(RUNS).index(name))}) {name}", fontsize=11)
    ax.set_xlabel("训练轮次\nTraining epoch", fontsize=9.5, linespacing=1.15)
    ax.set_xlim(-1, 31)
    ax.grid(alpha=0.25, lw=0.6)

    gap_b = valid[best_epoch] - train[best_epoch]
    gap_l = valid[last] - train[last]
    print(f"{name}: epochs={len(pairs)}, best_epoch={best_epoch}, "
          f"best_valid={valid[best_epoch]:.6f}, train@best={train[best_epoch]:.6f}, "
          f"last_epoch={last}, last_train={train[last]:.6f}, last_valid={valid[last]:.6f}, "
          f"gap_best={gap_b:.6f}, gap_last={gap_l:.6f}")

axes[0].set_ylabel("MSE 损失（×10⁻³）\nMSE loss (×10⁻³)",
                   fontsize=9.5, linespacing=1.15)
handles = [
    Line2D([0], [0], color="0.2", lw=1.6, label="训练损失\nTrain loss"),
    Line2D([0], [0], color="0.2", lw=1.6, ls="--", label="验证损失\nValidation loss"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
           markeredgecolor="black", markersize=7,
           label="验证最优轮次\nBest validation epoch"),
    Line2D([0], [0], marker="x", color="black", lw=0, markersize=7,
           label="早停轮次\nEarly stopping"),
]
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.2,
           frameon=False, bbox_to_anchor=(0.5, -0.05),
           columnspacing=1.6, handletextpad=0.5)
fig.tight_layout(rect=(0, 0.12, 1, 1))
out = FIG / "overfit_train_valid.png"
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
print("saved:", out)
