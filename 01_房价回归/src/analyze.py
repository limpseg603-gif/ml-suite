# -*- coding: utf-8 -*-
"""误差来源分析：按价格区间与区县切分，定位主模型的系统性偏差。

输出: results/segment_error.md, figures/fig_1_10_segment.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from custom_models import ScaledMLP  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
TARGET = "总价(元)"

pre = joblib.load(ROOT / "models" / "preprocessor.joblib")
bundle = joblib.load(ROOT / "models" / "models.joblib")
df = pd.read_csv(ROOT / "data" / "clean.csv")
sp = np.load(ROOT / "data" / "split.npz")
te = df.iloc[sp["test"]].copy()
X = pre.transform(te[bundle["features"]["cat"] + bundle["features"]["num"]])
name = bundle["display"][bundle["best"]]
te["pred"] = np.exp(bundle["models"][bundle["best"]].predict(X))
te["ape"] = (te["pred"] - te[TARGET]).abs() / te[TARGET]
te["err"] = te["pred"] - te[TARGET]

bins = [0, 1.5e6, 2.5e6, 4e6, 1e12]
labels = ["<150 万", "150–250 万", "250–400 万", ">400 万"]
te["段"] = pd.cut(te[TARGET], bins=bins, labels=labels)
g = te.groupby("段", observed=True).agg(
    样本数=("pred", "size"), MAE万元=("err", lambda s: (s.abs().mean() / 1e4)),
    MAPE=("ape", lambda s: s.mean() * 100), 偏差万元=("err", lambda s: s.median() / 1e4)).round(2)

d = te.groupby("所在区县", observed=True).agg(
    样本数=("pred", "size"), MAPE=("ape", lambda s: s.mean() * 100),
    偏差万元=("err", lambda s: s.median() / 1e4)).round(2).sort_values("样本数", ascending=False)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
x = np.arange(len(g))
ax[0].bar(x, g["MAPE"], color="#B8651A")
ax[0].set_xticks(x); ax[0].set_xticklabels(g.index, fontsize=8)
ax[0].set_ylabel("MAPE（%）"); ax[0].set_title("分价格区间平均绝对百分比误差")
for i, v in enumerate(g["MAPE"]):
    ax[0].text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
dd = d[d["样本数"] >= 20]
ax[1].bar(range(len(dd)), dd["偏差万元"], color=["#3E7C59" if v < 0 else "#B8651A" for v in dd["偏差万元"]])
ax[1].axhline(0, c="#1B133C", lw=0.8)
ax[1].set_xticks(range(len(dd))); ax[1].set_xticklabels(dd.index, rotation=30, ha="right", fontsize=8)
ax[1].set_ylabel("残差中位数（万元）"); ax[1].set_title("分区县系统性偏差（样本≥20）")
fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig_1_10_segment.png"); plt.close(fig)

md = [f"**主模型：{name}**", "", "表 1-6 分价格区间误差", "",
      "| 价格区间 | 样本数 | MAE（万元） | MAPE | 残差中位数（万元） |", "|---|---|---|---|---|"]
for k, r in g.iterrows():
    md.append(f"| {k} | {int(r['样本数'])} | {r['MAE万元']:.1f} | {r['MAPE']:.2f}% | {r['偏差万元']:+.1f} |")
md += ["", "表 1-7 分区县误差（样本≥20）", "",
       "| 区县 | 样本数 | MAPE | 残差中位数（万元） |", "|---|---|---|---|"]
for k, r in dd.iterrows():
    md.append(f"| {k} | {int(r['样本数'])} | {r['MAPE']:.2f}% | {r['偏差万元']:+.1f} |")
(ROOT / "results" / "segment_error.md").write_text("\n".join(md), encoding="utf-8")
print("ok\n" + "\n".join(md))
