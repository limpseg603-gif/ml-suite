# -*- coding: utf-8 -*-
"""检测推理与解码（v3：双尺度 P2/P3 + 类无关 NMS）

三支路输出：obj（中心度，sigmoid）、cls（10 类数字）、box（l,t,r,b，各自 stride 归一化）。
解码：sig(obj) 与 cls 概率合成打分 -> 阈值过滤 -> 跨尺度合并 -> 类无关 NMS
      （同一字形不同类别只留最高分框，修 v2「一个数字出两个框」）-> top6 -> 按 x 排序成串。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LEVELS = (("p2", 4), ("p3", 8))
IN_W, IN_H = 320, 240


def load_model(weights: str | Path | None = None):
    from model import build_model
    m = build_model()
    w = Path(weights) if weights else ROOT / "models" / "detector.weights.h5"
    m.load_weights(str(w))
    return m


def letterbox(img: Image.Image, size=(IN_W, IN_H), fill=(208, 202, 190)):
    """保持宽高比缩放并居中填充到目标尺寸（4:3 图正好无填充，与旧预处理等价）。

    真实照片常为 16:9 等非 4:3 画幅；直接拉伸会把邮编框压扁，字形失真。
    返回 (填充后的 PIL 图, (scale, pad_x, pad_y))，坐标换算：x' = x*scale+pad_x。
    """
    W, H = img.size
    tw, th = size
    s = min(tw / W, th / H)
    nw, nh = max(1, round(W * s)), max(1, round(H * s))
    res = img.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (tw, th), fill)
    ox, oy = (tw - nw) // 2, (th - nh) // 2
    canvas.paste(res, (ox, oy))
    return canvas, (s, ox, oy)


def preprocess(img: Image.Image, size=(IN_W, IN_H)) -> np.ndarray:
    img = img.convert("RGB")
    lb, _ = letterbox(img, size)
    return np.asarray(lb, dtype=np.float32)[None, ...]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def decode(preds: dict, thr=0.3, nms_iou=0.45, size=(IN_W, IN_H), topk=12,
           obj_w=1.0, cls_w=0.5, agnostic=True):
    """preds: {name_cls / name_reg} 的 numpy 数组（带 batch 维，取第 0 个）

    返回 [[digit, score, x0,y0,x1,y1], ...]，按框中心 x 从左到右。
    score = obj^obj_w * cls_prob^cls_w（task-aligned 式打分：定位与分类都自信才留）。
    """
    W, H = size
    dets = []
    for name, stride in LEVELS:
        reg = preds[f"{name}_reg"][0]          # (gh,gw,5)
        cls_l = preds[f"{name}_cls"][0]        # (gh,gw,10)
        obj = sigmoid(reg[..., 0])
        prob = softmax(cls_l)
        cls = prob.argmax(-1)
        score = obj ** obj_w * np.power(prob.max(-1), cls_w)
        ys, xs = np.where(score >= thr)
        for y, x in zip(ys, xs):
            cx = (x + 0.5) * stride
            cy = (y + 0.5) * stride
            l, t, r, b = reg[y, x, 1:5] * stride
            x0 = float(np.clip(cx - l, 0, W - 1))
            y0 = float(np.clip(cy - t, 0, H - 1))
            x1 = float(np.clip(cx + r, x0 + 1, W))
            y1 = float(np.clip(cy + b, y0 + 1, H))
            dets.append([int(cls[y, x]), float(score[y, x]), x0, y0, x1, y1])
    if not dets:
        return []

    dets.sort(key=lambda d: -d[1])
    keep = []
    for d in dets:
        if all(iou(d[2:], k[2:]) < nms_iou for k in keep if (agnostic or k[0] == d[0])):
            keep.append(d)
        if len(keep) >= topk:
            break
    keep.sort(key=lambda d: (d[2] + d[4]) / 2)
    return keep


def read_code(dets, n: int = 6):
    """取同一水平行里分数最高的 n 个字符，按 x 排序拼成邮编字符串。

    六个邮编数字总在一行；全图其他位置（纸张角、贴邮票处）偶尔会有 0.3–0.4 分的
    假框，若直接取全局前 6 会被它顶掉一个真数字。这里先按框中心 y 聚类，
    优先取「包含最高分框且数量足够」的行簇，再在该行内取前 n。
    """
    if len(dets) <= n:
        sel = list(dets)
    else:
        top = max(dets, key=lambda d: d[1])
        cy0 = (top[3] + top[5]) / 2
        bh = max(top[5] - top[3], 8.0)
        tol = bh * 0.9
        row = [d for d in dets if abs((d[3] + d[5]) / 2 - cy0) <= tol]
        if len(row) < n:
            # 最高分框所在行不够 6 个：在所有候选里找最大的行簇（数量多者优先）
            clusters = []
            for d in sorted(dets, key=lambda d: -d[1]):
                cy = (d[3] + d[5]) / 2
                hh = max(d[5] - d[3], 8.0)
                for c in clusters:
                    if abs(cy - c["cy"]) <= hh * 0.9:
                        c["items"].append(d)
                        c["cy"] = float(np.mean([(i[3] + i[5]) / 2 for i in c["items"]]))
                        break
                else:
                    clusters.append({"cy": cy, "items": [d]})
            big = max(clusters, key=lambda c: (len(c["items"]), c["items"][0][1]))
            if len(big["items"]) >= len(row):
                row = big["items"]
        pool = row if len(row) >= n else dets
        sel = sorted(pool, key=lambda d: -d[1])[:n]
    sel = sorted(sel, key=lambda d: (d[2] + d[4]) / 2)
    return "".join(str(d[0]) for d in sel), sel


def rotate_any(img: Image.Image, k: int) -> Image.Image:
    """k×90° 逆时针旋转（k=0..3），用于方向 TTA。"""
    k %= 4
    if k == 0:
        return img
    if k == 1:
        return img.transpose(Image.Transpose.ROTATE_90)
    if k == 2:
        return img.transpose(Image.Transpose.ROTATE_180)
    return img.transpose(Image.Transpose.ROTATE_270)


def detect_best(model, img: Image.Image, thr: float = 0.30):
    """四方向 TTA：竖拍 / 倒置也能自动摆正。

    对 0/90/180/270 各推理一次，按「留下字符的得分之和」选方向
    （数量与置信度都算进去；平票时保留靠前方向）。
    返回 (rank_key, k, 该方向的 letterbox 图, code, sel)。
    """
    best = None
    for k in range(4):
        im_k = rotate_any(img, k)
        lb, _ = letterbox(im_k)
        out = model(preprocess(im_k), training=False)
        dets = decode({kk: v.numpy() for kk, v in out.items()}, thr=thr)
        code, sel = read_code(dets)
        key = (float(sum(d[1] for d in sel)), len(sel))
        if best is None or key > best[0]:
            best = (key, k, lb, code, sel)
    return best
