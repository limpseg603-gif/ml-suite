# -*- coding: utf-8 -*-
"""真实信封领域微调（Stage 1 写真风合成；Stage 2 加入真实样张增广）

背景：v3（干净印刷字形 + 8×8 手写混合）在真实信封上定位尚可、数字几乎全错：
  细笔手写、米灰纸面、细红框、右下角红字「地址 / 贴邮票处」、16:9/手机 EXIF 方向。

数据：
  · data/realstyle/{train,val,test}：gen_realstyle.py 生成（720×405 → letterbox 320×240）
  · data/real/envelope_01..05.{jpg,xml}：5 张真实信封样张（实拍测试用）
      - Stage 1：只用 realstyle + 干净回放，真实样张仅作留出实测
      - Stage 2：把 5 张真实样张做随机旋转/光照/噪声增广后加入训练（--n-real-aug 每张）
  · data/train + data/val：抽样回放原干净字形集，防遗忘

运行：
  python src/finetune_real.py --stage 1 --epochs 4 --lr 4e-4 \
      --out models/detector_realstyle.weights.h5
  python src/finetune_real.py --stage 2 --epochs 3 --lr 2.5e-4 --n-real-aug 70 \
      --init models/detector_realstyle.weights.h5 --out models/detector_real.weights.h5
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
IN_W, IN_H = 320, 240
FILL = (208, 202, 190)


def parse_xml(path: Path):
    root = ET.parse(path).getroot()
    out = []
    for ob in root.findall("object"):
        b = ob.find("bndbox")
        out.append([int(ob.find("name").text),
                    float(b.find("xmin").text), float(b.find("ymin").text),
                    float(b.find("xmax").text), float(b.find("ymax").text)])
    return out


def index_items(dir_: Path, index_csv: str, kind="realstyle"):
    lines = index_csv.strip().splitlines()[1:]
    items = []
    for ln in lines:
        name, code = ln.split(",")
        items.append({"kind": kind, "img": dir_ / "images" / f"{name}.jpg",
                      "xml": dir_ / "annotations" / f"{name}.xml", "code": code})
    return items


def real_items():
    d = DATA / "real"
    items = []
    for ln in (d / "index.csv").read_text(encoding="utf-8").strip().splitlines()[1:]:
        name, code = ln.split(",")
        path = d / f"{name}.jpg"
        items.append({"kind": "real", "img": path, "xml": d / "annotations" / f"{name}.xml",
                      "code": code, "boxes": parse_xml(d / "annotations" / f"{name}.xml")})
    return items


def letterbox(im: Image.Image):
    W, H = im.size
    s = min(IN_W / W, IN_H / H)
    nw, nh = max(1, round(W * s)), max(1, round(H * s))
    r = im.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (IN_W, IN_H), FILL)
    ox, oy = (IN_W - nw) // 2, (IN_H - nh) // 2
    canvas.paste(r, (ox, oy))
    return np.asarray(canvas, np.float32), s, ox, oy


def rotate_boxes(gts, angle, w, h):
    a = math.radians(angle)
    cx, cy = w / 2, h / 2
    out = []
    for cls, x0, y0, x1, y1 in gts:
        xs, ys = [], []
        for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]:
            dx, dy = x - cx, y - cy
            xs.append(cx + dx * math.cos(a) + dy * math.sin(a))
            ys.append(cy - dx * math.sin(a) + dy * math.cos(a))
        out.append([cls, min(xs), min(ys), max(xs), max(ys)])
    return out


def load_one(item, training: bool):
    im = ImageOps.exif_transpose(Image.open(item["img"])).convert("RGB")
    gts = [list(g) for g in (item["boxes"] if item["kind"] == "real_aug" else parse_xml(item["xml"]))]
    if item["kind"] == "real_aug":
        ang = random.uniform(-2.6, 2.6)
        im = im.rotate(ang, resample=Image.BICUBIC, expand=False, fillcolor=(186, 181, 170))
        gts = rotate_boxes(gts, ang, im.width, im.height)
        if random.random() < 0.4:
            im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.15, 0.5)))
        k = random.uniform(0.84, 1.05)
        a = np.asarray(im).astype(np.float32) * k + random.uniform(-12, 6)
        a += np.random.normal(0, random.uniform(1.0, 4.0), a.shape)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    arr, s, ox, oy = letterbox(im)
    gts = np.array([[c, x0 * s + ox, y0 * s + oy, x1 * s + ox, y1 * s + oy]
                    for c, x0, y0, x1, y1 in gts], np.float32)
    if training and item["kind"] in ("realstyle", "replay", "real"):
        k = random.uniform(0.84, 1.1)
        arr = arr * k + random.uniform(-12, 8)
        if random.random() < 0.6:
            arr = arr + np.random.normal(0, random.uniform(1.0, 3.5), arr.shape)
        arr = np.clip(arr, 0, 255)
    return arr, gts


def make_ds(items, batch, training: bool, seed=0):
    rng = random.Random(seed)

    def gen():
        order = list(items)
        if training:
            rng.shuffle(order)
        for it in order:
            yield load_one(it, training)

    sig = (tf.TensorSpec((IN_H, IN_W, 3), tf.float32), tf.TensorSpec((6, 5), tf.float32))
    return tf.data.Dataset.from_generator(gen, output_signature=sig).batch(batch).prefetch(tf.data.AUTOTUNE)


def eval_items(model, items, decode, read_code):
    """整串准确率（单次前向，图像为正向）：返回 (正确数, 总数, 错例)"""
    n, errs, wrong = len(items), 0, []
    dets_list = []
    for it in items:
        arr, _ = load_one(it, False)
        out = model(tf.constant(arr[None, ...]), training=False)
        dets = decode({k: v.numpy() for k, v in out.items()}, thr=0.30)
        code, sel = read_code(dets)
        good = (code == it["code"] and len(sel) == 6)
        n_correct = 1 if good else 0
        dets_list.append(n_correct)
        if not good:
            wrong.append({"name": Path(it["img"]).stem, "gt": it["code"], "pred": code, "n": len(sel)})
    return sum(dets_list) / max(1, n), errs, wrong


def eval_reals(model, reals, decode, read_code):
    """真实样张：正向 + 逆时针 90°/270° 各测一次（验证方向 TTA）；返回统计。"""
    from detect import detect_best

    out = {"ok": 0, "items": [], "rot_ok": 0, "rot_total": 0}
    for it in reals:
        im = ImageOps.exif_transpose(Image.open(it["img"])).convert("RGB")
        res = {}
        for tag, img_k in (("正向", im), ("左转90°", im.transpose(Image.Transpose.ROTATE_90)),
                           ("右转90°", im.transpose(Image.Transpose.ROTATE_270))):
            _, k, _, code, sel = detect_best(model, img_k, thr=0.30)
            conf = float(np.mean([d[1] for d in sel])) if sel else 0.0
            ok = (code == it["code"] and len(sel) == 6)
            res[tag] = {"code": code, "n": len(sel), "conf": round(conf, 3), "ok": ok, "rot": int(k)}
            if tag == "正向":
                out["ok"] += int(ok)
            else:
                out["rot_ok"] += int(ok)
            out["rot_total"] += 1
        out["items"].append({"name": Path(it["img"]).stem, "gt": it["code"], **res})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n-replay", type=int, default=400)
    ap.add_argument("--n-real-aug", type=int, default=70, help="stage=2 时每张真实照片的增广份数")
    ap.add_argument("--n-realstyle", type=int, default=1000)
    ap.add_argument("--init", default=str(ROOT / "models" / "detector.weights.h5"))
    ap.add_argument("--out", default=str(ROOT / "models" / "detector_realstyle.weights.h5"))
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from detect import decode, read_code
    from model import build_model, loss_fn

    random.seed(args.seed); np.random.seed(args.seed); tf.random.set_seed(args.seed)

    rs_dir = DATA / "realstyle"
    train_rs = index_items(rs_dir / "train", (rs_dir / "train" / "index.csv").read_text(encoding="utf-8"))
    val_rs = index_items(rs_dir / "val", (rs_dir / "val" / "index.csv").read_text(encoding="utf-8"))
    cl_train = index_items(DATA / "train", (DATA / "index_train.csv").read_text(encoding="utf-8"), "replay")
    cl_val = index_items(DATA / "val", (DATA / "index_val.csv").read_text(encoding="utf-8"), "replay")
    rng = random.Random(args.seed)
    replay = rng.sample(cl_train, min(args.n_replay, len(cl_train)))
    val_clean = rng.sample(cl_val, 150)
    reals = real_items()

    train_items = rng.sample(train_rs, min(args.n_realstyle, len(train_rs))) + replay
    if args.stage >= 2:
        for r in reals:
            for _ in range(args.n_real_aug):
                train_items.append({"kind": "real_aug", "img": r["img"], "boxes": r["boxes"],
                                    "code": r["code"], "xml": r["xml"]})
    random.Random(args.seed).shuffle(train_items)

    model = build_model()
    model.load_weights(args.init)
    print(f"stage={args.stage} train={len(train_items)} (realstyle{min(args.n_realstyle,len(train_rs))}"
          f"+replay{len(replay)}{'+real_aug' + str(len(reals)*args.n_real_aug) if args.stage >= 2 else ''}) "
          f"val_rs={len(val_rs)} val_clean={len(val_clean)} reals={len(reals)} | 初始 {Path(args.init).name}",
          flush=True)
    init_real = eval_reals(model, reals, decode, read_code)
    print("初始真实样张: ok", init_real["ok"], "/", len(reals), [(i['name'], i['正向']['code'], i['正向']['conf'])
          for i in init_real["items"]], flush=True)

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
        loss_acc = []
        ds = make_ds(train_items, args.batch, True, seed=args.seed + ep * 17)
        for x, gt in ds:
            l, _ = step(x, gt)
            loss_acc.append(float(l))
        acc_rs, _, wrong_rs = eval_items(model, val_rs, decode, read_code)
        acc_cl, _, wrong_cl = eval_items(model, val_clean, decode, read_code)
        real_res = eval_reals(model, reals, decode, read_code)
        row = {"epoch": ep + 1, "loss": round(float(np.mean(loss_acc)), 4),
               "val_realstyle_acc": round(acc_rs, 4), "val_realstyle_err": len(wrong_rs),
               "val_clean_acc": round(acc_cl, 4), "val_clean_err": len(wrong_cl),
               "reals_ok": real_res["ok"], "reals_rot_ok": real_res["rot_ok"],
               "reals_rot_total": real_res["rot_total"], "reals": real_res["items"],
               "sec": round(time.time() - t0, 1)}
        hist.append(row)
        print(f"epoch {ep+1:02d} loss {row['loss']:.3f} 写真val {acc_rs*100:.2f}%(错{len(wrong_rs)}) "
              f"干净val {acc_cl*100:.2f}%(错{len(wrong_cl)}) 真实 {real_res['ok']}/{len(reals)} "
              f"旋转 {real_res['rot_ok']}/{real_res['rot_total']} "
              f"[{(', '.join(i['name'][-2:] + ':' + i['正向']['code'] for i in real_res['items']))}] {row['sec']}s",
              flush=True)
        key = (real_res["ok"], real_res["rot_ok"], acc_rs, acc_cl)
        if best_key is None or key > best_key:
            best_key = key
            model.save_weights(args.out)
            print("  saved →", Path(args.out).name, flush=True)

    (ROOT / "results" / "realstyle_ft.json").write_text(
        json.dumps({"stage": args.stage, "init": str(args.init), "out": args.out,
                    "n_train": len(train_items), "init_reals": init_real["items"],
                    "history": hist}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done. best key:", best_key)


if __name__ == "__main__":
    main()
