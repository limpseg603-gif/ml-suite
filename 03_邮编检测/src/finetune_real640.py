# -*- coding: utf-8 -*-
"""高分辨率实拍模型（640×480 输入）：解决「照片里信封小、字细」的尺度问题

发现：新一批真实样张 1706×1280（4:3），邮编框仅占画宽 4.9%，直接缩到 320×240
后每个字框只有 ~16px，模型（训练时字框 ~30px）检测不到；把同一张照片缩到
640×480 后字框回到 ~31px，定位立刻恢复（6/6），但数字笔迹仍未认对。
因此单独训练一个 640×480 的同构模型（权重形状相同，可继承 320 模型权重），
训练集 = 5 张真实样张的增广（每张 --n-real-aug 份）+ realstyle/干净回放。
推理端会同时跑 320 主模型（干净合成/摄像头）与 640 实拍模型，按得分选优。

运行：
  python src/finetune_real640.py --epochs 4 --lr 3e-4 --n-real-aug 120 \
      --init models/detector_realstyle.weights.h5 --out models/detector_real640.weights.h5
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import finetune_real as F  # noqa: E402


def eval_reals_640(model, reals, decode, read_code, thr=0.30):
    out = {"ok": 0, "items": [], "rot_ok": 0, "rot_total": 0}
    size = (F.IN_W, F.IN_H)
    for it in reals:
        im = ImageOps.exif_transpose(Image.open(it["img"])).convert("RGB")
        rec = {}
        for tag, img_k in (("正向", im),
                           ("左转90°", im.transpose(Image.Transpose.ROTATE_90)),
                           ("右转90°", im.transpose(Image.Transpose.ROTATE_270)),
                           ("倒置", im.transpose(Image.Transpose.ROTATE_180))):
            lb = F.letterbox(img_k)[0]
            o = model(tf.constant(np.asarray(lb, np.float32)[None]), training=False)
            dets = decode({k: v.numpy() for k, v in o.items()}, thr=thr, size=size)
            code, sel = read_code(dets)
            conf = float(np.mean([d[1] for d in sel])) if sel else 0.0
            ok = (code == it["code"] and len(sel) == 6)
            rec[tag] = {"code": code, "n": len(sel), "conf": round(conf, 3), "ok": ok}
            if tag == "正向":
                out["ok"] += int(ok)
            else:
                out["rot_ok"] += int(ok)
            out["rot_total"] += 1
        out["items"].append({"name": Path(it["img"]).stem, "gt": it["code"], **rec})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n-real-aug", type=int, default=120)
    ap.add_argument("--n-realstyle", type=int, default=300)
    ap.add_argument("--n-replay", type=int, default=200)
    ap.add_argument("--init", default=str(ROOT / "models" / "detector_realstyle.weights.h5"))
    ap.add_argument("--out", default=str(ROOT / "models" / "detector_real640.weights.h5"))
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    F.IN_W, F.IN_H = 640, 480
    DATA = ROOT / "data"

    import model as M
    from detect import decode, read_code
    M.IN_H, M.IN_W = 480, 640        # loss_fn 里的网格尺寸读取模块全局，必须同步
    from model import loss_fn

    def eval_items_640(model, items):
        n_ok, wrong = 0, []
        for it in items:
            arr, _ = F.load_one(it, False)
            o = model(tf.constant(arr[None, ...]), training=False)
            dets = decode({k: v.numpy() for k, v in o.items()}, thr=0.30, size=size)
            code, sel = read_code(dets)
            if code == it["code"] and len(sel) == 6:
                n_ok += 1
            else:
                wrong.append({"name": Path(it["img"]).stem, "gt": it["code"], "pred": code, "n": len(sel)})
        return n_ok / max(1, len(items)), len(wrong), wrong

    random.seed(args.seed); np.random.seed(args.seed); tf.random.set_seed(args.seed)
    size = (640, 480)

    rs = DATA / "realstyle"
    train_rs = F.index_items(rs / "train", (rs / "train" / "index.csv").read_text(encoding="utf-8"))
    val_rs = F.index_items(rs / "val", (rs / "val" / "index.csv").read_text(encoding="utf-8"))
    cl_tr = F.index_items(DATA / "train", (DATA / "index_train.csv").read_text(encoding="utf-8"), "replay")
    cl_va = F.index_items(DATA / "val", (DATA / "index_val.csv").read_text(encoding="utf-8"), "replay")
    rng = random.Random(args.seed)
    val_clean = rng.sample(cl_va, 120)
    reals = F.real_items()

    train_items = (rng.sample(train_rs, args.n_realstyle)
                   + rng.sample(cl_tr, args.n_replay))
    for r in reals:
        for _ in range(args.n_real_aug):
            train_items.append({"kind": "real_aug", "img": r["img"], "boxes": r["boxes"],
                                "code": r["code"], "xml": r["xml"]})
    random.Random(args.seed).shuffle(train_items)

    model = M.build_model(input_h=480, input_w=640)
    model.load_weights(args.init)
    print(f"real640 train={len(train_items)} (real_aug{len(reals)*args.n_real_aug}+realstyle{args.n_realstyle}"
          f"+replay{args.n_replay}) val_rs={len(val_rs)} val_clean={len(val_clean)} reals={len(reals)} "
          f"| init {Path(args.init).name}", flush=True)

    init = eval_reals_640(model, reals, decode, read_code)
    print("初始(640) 真实", init["ok"], "/", len(reals),
          [(i["name"][-2:], i["正向"]["code"]) for i in init["items"]], flush=True)

    steps = math.ceil(len(train_items) / args.batch) * args.epochs
    opt = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(args.lr, steps, alpha=0.08))

    @tf.function
    def step(x, gt):
        with tf.GradientTape() as tape:
            out = model(x, training=True)
            loss, parts = loss_fn(gt, out)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss, parts

    hist = []
    best_key = None
    for ep in range(args.epochs):
        t0 = time.time()
        losses = []
        for x, gt in F.make_ds(train_items, args.batch, True, seed=args.seed + ep * 13):
            l, _ = step(x, gt)
            losses.append(float(l))
        # 评估（当前分辨率）
        acc_rs, err_rs, w_rs = eval_items_640(model, val_rs)
        acc_cl, err_cl, w_cl = eval_items_640(model, val_clean)
        rr = eval_reals_640(model, reals, decode, read_code)
        row = {"epoch": ep + 1, "loss": round(float(np.mean(losses)), 4),
               "val_realstyle_acc": round(acc_rs, 4), "val_realstyle_err": err_rs,
               "val_clean_acc": round(acc_cl, 4), "val_clean_err": err_cl,
               "reals_ok": rr["ok"], "reals_rot_ok": rr["rot_ok"], "reals_rot_total": rr["rot_total"],
               "reals": rr["items"], "sec": round(time.time() - t0, 1)}
        hist.append(row)
        print(f"epoch {ep+1:02d} loss {row['loss']:.3f} 写真@640 {acc_rs*100:.2f}%(错{err_rs}) "
              f"干净@640 {acc_cl*100:.2f}%(错{err_cl}) 真实 {rr['ok']}/{len(reals)} "
              f"旋转 {rr['rot_ok']}/{rr['rot_total']} "
              f"[{', '.join(i['name'][-2:] + ':' + i['正向']['code'] for i in rr['items'])}] {row['sec']}s",
              flush=True)
        key = (rr["ok"], rr["rot_ok"], acc_rs, acc_cl)
        if best_key is None or key > best_key:
            best_key = key
            model.save_weights(args.out)
            print("  saved →", Path(args.out).name, flush=True)

    (ROOT / "results" / "real640_ft.json").write_text(
        json.dumps({"init": args.init, "out": args.out, "n_train": len(train_items),
                    "init_reals": init["items"], "history": hist}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("done. best:", best_key)


if __name__ == "__main__":
    main()
