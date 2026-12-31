# -*- coding: utf-8 -*-
"""邮编检测模型训练与评估

运行: python src/train.py --epochs 10
输出: models/detector.weights.h5, results/metrics.json, figures/fig_3_*.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageDraw

from detect import decode, iou, load_model, preprocess, read_code
from model import IN_H, IN_W, LEVELS, build_model, loss_fn

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
AUTOTUNE = tf.data.AUTOTUNE


def load_split(split: str):
    # code 必须按字符串读：前导 0 的邮编（如 012345）被推断成整数会丢位
    index = pd.read_csv(ROOT / "data" / f"index_{split}.csv", encoding="utf-8-sig",
                        dtype={"code": str, "name": str})
    paths, gts, codes = [], [], []
    for _, r in index.iterrows():
        xml = ROOT / "data" / split / "annotations" / f"{r['name']}.xml"
        root = ET.parse(xml).getroot()
        boxes = []
        for ob in root.findall("object"):
            b = ob.find("bndbox")
            # XML 标注是 480x360 原图坐标，模型输入缩放到 IN_W x IN_H（384x288），
            # 必须同步换算，否则框整体放大、标签落在错误格子上
            boxes.append([int(ob.find("name").text),
                          float(b.find("xmin").text) * IN_W / 480.0,
                          float(b.find("ymin").text) * IN_H / 360.0,
                          float(b.find("xmax").text) * IN_W / 480.0,
                          float(b.find("ymax").text) * IN_H / 360.0])
        boxes.sort(key=lambda x: x[1])
        boxes = boxes[:6]
        while len(boxes) < 6:                       # 补齐到 6 个（缺失位补 -1）
            boxes.append([-1, 0, 0, 0, 0])
        paths.append(str(ROOT / "data" / split / "images" / f"{r['name']}.jpg"))
        gts.append(boxes)
        codes.append(str(r["code"]).zfill(6))
    return paths, np.array(gts, dtype=np.float32), codes


def make_ds(paths, gts, batch=16, training=True):
    def gen():
        for p, g in zip(paths, gts):
            yield p, g

    def _load(p, g):
        img = tf.io.read_file(p)
        img = tf.io.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, (IN_H, IN_W))
        # 注意：不要在 dataset 里除 255。模型首层已内置 Rescaling(1/255)，
        # 与 detect.preprocess 一样只保留 0~255 浮点输入；多除一次会导致训练/推理 BN 错位。
        img = tf.cast(img, tf.float32)
        if training:
            # 光度增强：亮度/对比度抖动 + 高斯噪声，逼近真实手机拍摄与光照变化
            img = tf.image.random_brightness(img, max_delta=25.0)
            img = tf.image.random_contrast(img, 0.85, 1.15)
            img = img + tf.random.normal(tf.shape(img), 0.0, 4.0)
            img = tf.clip_by_value(img, 0.0, 255.0)
        return img, g

    ds = tf.data.Dataset.from_generator(
        gen, output_signature=(tf.TensorSpec((), tf.string), tf.TensorSpec((6, 5), tf.float32)))
    ds = ds.map(_load, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.shuffle(1000, reshuffle_each_iteration=True)
    return ds.batch(batch).prefetch(AUTOTUNE)


def evaluate(model, paths, gts, codes):
    n_exact = 0
    pos_ok = np.zeros(6)
    pos_tot = np.zeros(6)
    tp = fp = fn = 0
    preds_all = []
    for p, g, code in zip(paths, gts, codes):
        img = Image.open(p)
        x = preprocess(img)
        out = model(x, training=False)
        dets = decode({k: v.numpy() for k, v in out.items()})
        pred_code, sel = read_code(dets)
        preds_all.append((p, code, pred_code, sel))
        gt_valid = [b for b in g if b[0] >= 0]
        if pred_code == code and len(sel) == 6:
            n_exact += 1
        for i in range(min(6, len(sel))):
            pos_tot[i] += 1
            if code[i] == str(sel[i][0]):
                pos_ok[i] += 1
        # 检测级匹配：IoU>=0.5 且类别一致
        used = set()
        for d in sel:
            hit = -1
            for j, b in enumerate(gt_valid):
                if j in used:
                    continue
                if int(b[0]) == d[0] and iou(d[2:], b[1:]) >= 0.5:
                    hit = j
                    break
            if hit >= 0:
                used.add(hit)
                tp += 1
            else:
                fp += 1
        fn += len(gt_valid) - len(used)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {
        "n": len(paths),
        "string_accuracy": n_exact / len(paths),
        "position_accuracy": [float(a / max(b, 1)) for a, b in zip(pos_ok, pos_tot)],
        "det_precision": prec, "det_recall": rec,
        "det_f1": 2 * prec * rec / max(prec + rec, 1e-6),
        "tp": tp, "fp": fp, "fn": fn,
    }, preds_all


def plot_samples(preds, name="fig_3_3_samples.png"):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.4))
    for ax, (p, code, pc, sel) in zip(axes.ravel(), preds[:6]):
        img = Image.open(p).convert("RGB").resize((IN_W, IN_H))
        d = ImageDraw.Draw(img)
        for digit, score, x0, y0, x1, y1 in sel:
            d.rectangle([x0, y0, x1, y1], outline=(184, 101, 26), width=2)
            d.text((x0 + 2, max(0, y0 - 12)), str(digit), fill=(27, 19, 60))
        ax.imshow(img)
        ax.set_title(f"真实 {code} / 预测 {pc}", fontsize=9)
        ax.axis("off")
    fig.tight_layout(); fig.savefig(FIG / name); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval-only", action="store_true", help="复用已有权重，只做评估")
    ap.add_argument("--n-train", type=int, default=0, help=">0 时只用前 N 张训练（冒烟测试）")
    args = ap.parse_args()

    tr_p, tr_g, _ = load_split("train")
    if args.n_train > 0:
        tr_p, tr_g = tr_p[:args.n_train], tr_g[:args.n_train]
    va_p, va_g, va_c = load_split("val")
    te_p, te_g, te_c = load_split("test")
    print(f"train={len(tr_p)} val={len(va_p)} test={len(te_p)}")

    train_ds = make_ds(tr_p, tr_g, args.batch, True)
    val_ds = make_ds(va_p, va_g, args.batch, False)

    model = build_model()
    if args.eval_only:
        model.load_weights(str(ROOT / "models" / "detector.weights.h5"))
        args.epochs = 0
    steps = max(1, -(-len(tr_p) // args.batch) * args.epochs)   # from_generator 无静态长度
    sched = tf.keras.optimizers.schedules.CosineDecay(args.lr, decay_steps=steps, alpha=0.05)
    opt = tf.keras.optimizers.Adam(sched)

    @tf.function
    def step(x, g):
        with tf.GradientTape() as tape:
            out = model(x, training=True)
            loss, parts = loss_fn(g, out)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss, parts

    hist = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        losses, comp = [], {"obj": [], "cls": [], "box": []}
        for x, g in train_ds:
            l, parts = step(x, g)
            losses.append(float(l))
            for k in comp:
                comp[k].append(float(parts[k]))
        # 快速验证：batch 级 loss，同时记录三项分项便于定位
        vl, vcomp = [], {"obj": [], "cls": [], "box": []}
        for x, g in val_ds:
            out = model(x, training=False)
            l, parts = loss_fn(g, out)
            vl.append(float(l))
            for k in vcomp:
                vcomp[k].append(float(parts[k]))
        rec = {"epoch": ep, "train_loss": float(np.mean(losses)),
               "val_loss": float(np.mean(vl)), "sec": round(time.time() - t0, 1),
               "train_parts": {k: round(float(np.mean(v)), 4) for k, v in comp.items()},
               "val_parts": {k: round(float(np.mean(v)), 4) for k, v in vcomp.items()}}
        hist.append(rec)
        print(f"epoch {ep:02d}  train {rec['train_loss']:.4f}  val {rec['val_loss']:.4f}  "
              f"{rec['sec']}s  "
              f"train[obj {rec['train_parts']['obj']:.3f} cls {rec['train_parts']['cls']:.3f} "
              f"box {rec['train_parts']['box']:.3f}]  "
              f"val[obj {rec['val_parts']['obj']:.3f} cls {rec['val_parts']['cls']:.3f} "
              f"box {rec['val_parts']['box']:.3f}]")
        model.save_weights(str(ROOT / "models" / "detector.weights.h5"))

    (ROOT / "results" / "train_history.json").write_text(
        json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")

    model = load_model(ROOT / "models" / "detector.weights.h5")
    m_val, _ = evaluate(model, va_p, va_g, va_c)
    m_test, preds = evaluate(model, te_p, te_g, te_c)
    print("验证集:", json.dumps({k: v for k, v in m_val.items() if k != "position_accuracy"},
                             ensure_ascii=False))
    print("测试集:", json.dumps({k: v for k, v in m_test.items() if k != "position_accuracy"},
                             ensure_ascii=False))
    print("逐位准确率:", [round(x, 4) for x in m_test["position_accuracy"]])

    # 旧版（混合 8x8 手写字形）测试集：与 v2 的 94.57% 做同集对照
    m_old = None
    if (ROOT / "data" / "index_test_old.csv").exists():
        old_p, old_g, old_c = load_split("test_old")
        m_old, _ = evaluate(model, old_p, old_g, old_c)
        print("旧测试集(混手写):", json.dumps({k: v for k, v in m_old.items()
                                            if k != "position_accuracy"}, ensure_ascii=False))

    plot_samples(preds)
    (ROOT / "results" / "metrics.json").write_text(
        json.dumps({"val": m_val, "test": m_test, "test_old": m_old,
                    "params": int(model.count_params()),
                    "epochs": args.epochs, "history": hist},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    # 训练曲线
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot([h["epoch"] for h in hist], [h["train_loss"] for h in hist], "o-", c="#B8651A", label="训练")
    ax.plot([h["epoch"] for h in hist], [h["val_loss"] for h in hist], "s-", c="#1B133C", label="验证")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_title("检测模型训练曲线"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "fig_3_2_loss.png"); plt.close(fig)


if __name__ == "__main__":
    main()
