# -*- coding: utf-8 -*-
"""邮编检测补充评估：mAP@0.5、阈值扫描、字符混淆矩阵

输出: results/analyze.json, figures/fig_3_4_map.png, fig_3_5_threshold.png, fig_3_6_digit_confusion.png
运行: python src/analyze.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from detect import decode, iou, preprocess, read_code
from train import load_split

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150


def ap_11(rec, prec):
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        m = rec >= t
        ap += (prec[m].max() if m.any() else 0.0) / 11
    return float(ap)


def main():
    model = __import__("detect").load_model()
    paths, gts, codes = load_split("test")
    per_class = {c: [] for c in range(10)}       # 每类收集 (score, tp)
    digit_pairs = np.zeros((10, 10), np.int32)   # 匹配上的 真值类 x 预测类
    thr_rows = []

    # 700 张图只前向一次并缓存输出：阈值扫描若逐阈值重跑模型会多花 10 倍时间
    print("缓存模型输出……", flush=True)
    cache = []
    for p in paths:
        out = model(preprocess(Image.open(p)), training=False)
        cache.append({k: v.numpy() for k, v in out.items()})

    for k, (p, g, code) in enumerate(zip(paths, gts, codes)):
        dets_low = decode(cache[k], thr=0.05)
        gt = [b for b in g if b[0] >= 0]
        used = set()
        for d in dets_low:                       # 已按 score 降序
            best, best_iou = -1, 0.0
            for j, b in enumerate(gt):
                if j in used:
                    continue
                v = iou(d[2:], b[1:])
                if v > best_iou:
                    best_iou, best = v, j
            hit = best_iou >= 0.5 and best >= 0 and int(gt[best][0]) == d[0]
            if hit:
                used.add(best)
                digit_pairs[int(gt[best][0]), d[0]] += 1
            else:
                # 框对但类别错，记入混淆
                if best_iou >= 0.5 and best >= 0:
                    digit_pairs[int(gt[best][0]), d[0]] += 1
            per_class[d[0]].append((d[1], hit))

    AP = {}
    for c, lst in per_class.items():
        if not lst:
            AP[c] = 0.0
            continue
        lst.sort(key=lambda x: -x[0])
        tp = np.cumsum([1 if h else 0 for _, h in lst])
        fp = np.cumsum([0 if h else 1 for _, h in lst])
        rec = tp / max(len([1 for b in gts for v in b if int(v[0]) == c]), 1)
        prec = tp / np.maximum(tp + fp, 1)
        AP[c] = ap_11(rec, prec)
    mAP = float(np.mean(list(AP.values())))

    for thr in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7]:
        ok = 0
        for k, code in enumerate(codes):
            d = decode(cache[k], thr=thr)
            pc, sel = read_code(d)
            if pc == code and len(sel) == 6:
                ok += 1
        thr_rows.append({"thr": thr, "string_acc": ok / len(paths)})
        print(f"thr={thr:.2f}  整串准确率={ok/len(paths)*100:.2f}%", flush=True)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar([str(c) for c in range(10)], [AP[c] for c in range(10)], color="#B8651A")
    ax.axhline(mAP, ls="--", c="#1B133C", lw=1)
    ax.text(0, mAP + 0.01, f"mAP@0.5 = {mAP:.4f}", fontsize=8, color="#1B133C")
    ax.set_ylim(0, 1.05); ax.set_xlabel("数字类别"); ax.set_ylabel("AP@0.5")
    ax.set_title("各类别 AP 与总体 mAP@0.5")
    fig.tight_layout(); fig.savefig(FIG / "fig_3_4_map.png"); plt.close(fig)

    df = pd.DataFrame(thr_rows)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(df["thr"], df["string_acc"], "o-", c="#B8651A")
    ax.set_xlabel("字符置信度阈值"); ax.set_ylabel("整串邮编准确率")
    ax.set_title("阈值对整串识别准确率的影响"); ax.grid(alpha=0.25)
    best = df.loc[df["string_acc"].idxmax()]
    ax.scatter([best["thr"]], [best["string_acc"]], s=60, c="#1B133C", zorder=5)
    ax.annotate(f"{best['thr']:.2f} → {best['string_acc']*100:.1f}%",
                (best["thr"], best["string_acc"]), textcoords="offset points",
                xytext=(6, -14), fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_3_5_threshold.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(digit_pairs, cmap="YlOrBr")
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xlabel("预测数字"); ax.set_ylabel("真实数字"); ax.set_title("匹配框上的数字分类混淆矩阵")
    for i in range(10):
        for j in range(10):
            v = digit_pairs[i, j]
            if v:
                ax.text(j, i, v, ha="center", va="center", fontsize=7,
                        color="#FFFFFF" if v > digit_pairs.max() * 0.5 else "#1B133C")
    fig.tight_layout(); fig.savefig(FIG / "fig_3_6_digit_confusion.png"); plt.close(fig)

    res = {"mAP50": mAP, "AP": {str(k): round(v, 4) for k, v in AP.items()},
           "threshold_sweep": thr_rows, "best_thr": float(best["thr"])}
    (ROOT / "results" / "analyze.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("mAP@0.5 =", round(mAP, 4), " 最佳阈值", best["thr"], f"{best['string_acc']*100:.2f}%")


if __name__ == "__main__":
    main()
