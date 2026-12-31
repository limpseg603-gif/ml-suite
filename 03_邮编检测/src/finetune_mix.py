# -*- coding: utf-8 -*-
"""v3 混合数据微调：在含 8x8 手写字形的混合训练集上继续训练，让模型同时覆盖印刷体与手写体。

从 models/backup/detector_v3_clean.weights.h5（纯字体训练）出发，3 epoch、lr 4e-4；
评估 clean test（印刷体为主）与 test_old（混手写，v2 同分布）两套测试集。

运行: python src/finetune_mix.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import tensorflow as tf

from detect import load_model
from model import build_model, loss_fn
from train import evaluate, load_split, make_ds, plot_samples

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--init", default=str(ROOT / "models" / "backup" / "detector_v3_clean.weights.h5"))
    ap.add_argument("--out", default=str(ROOT / "models" / "detector_mix.weights.h5"))
    args = ap.parse_args()

    tr_p, tr_g, _ = load_split("train_mix")
    va_p, va_g, va_c = load_split("val")
    te_p, te_g, te_c = load_split("test")
    old_p, old_g, old_c = load_split("test_old")
    print(f"train_mix={len(tr_p)} val={len(va_p)} test={len(te_p)} test_old={len(old_p)}")

    train_ds = make_ds(tr_p, tr_g, args.batch, True)
    model = build_model()
    model.load_weights(args.init)
    steps = max(1, -(-len(tr_p) // args.batch) * args.epochs)
    sched = tf.keras.optimizers.schedules.CosineDecay(args.lr, decay_steps=steps, alpha=0.1)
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
        comp = {"obj": [], "cls": [], "box": []}
        ls = []
        for x, g in train_ds:
            l, parts = step(x, g)
            ls.append(float(l))
            for k in comp:
                comp[k].append(float(parts[k]))
        print(f"epoch {ep:02d} train {np.mean(ls):.4f}  "
              f"obj {np.mean(comp['obj']):.3f} cls {np.mean(comp['cls']):.3f} "
              f"box {np.mean(comp['box']):.3f}  {time.time()-t0:.0f}s", flush=True)
        hist.append({"epoch": ep, "loss": float(np.mean(ls)), "sec": round(time.time() - t0, 1)})
        model.save_weights(args.out)

    model = build_model()
    model.load_weights(args.out)
    res = {}
    for name, (p, g, c) in {"val": (va_p, va_g, va_c), "test": (te_p, te_g, te_c),
                            "test_old": (old_p, old_g, old_c)}.items():
        m, _ = evaluate(model, p, g, c)
        res[name] = m
        print(f"{name}: 整串 {m['string_accuracy']*100:.2f}%  检测F1 {m['det_f1']:.4f}", flush=True)
    (ROOT / "results" / "metrics_mix.json").write_text(
        json.dumps({"epochs": args.epochs, "history": hist, **res},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
