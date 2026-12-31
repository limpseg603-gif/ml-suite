# -*- coding: utf-8 -*-
"""生成「写真风」合成信封（面向真实手机拍摄分布的领域微调数据）

与 v3 主训练集（白底、粗体印刷字、框占满宽度）的差别，来自真实信封照片
data/real/envelope_01.jpg（1280×720，手写数字 512034）：
  · 16:9 画幅，720×405 生成，训练/推理时按比例缩放 + 上下留边（letterbox）
  · 米灰色纸面（偏暗、有渐变与噪声），不是纯白
  · 红色邮编框细（2px）、略偏粉红、只占画幅约 60% 宽、位于上半部
  · 数字为手写/行楷风格（STXINGKA、simkai、STKAITI），细笔、约占框高一半，略倾斜
  · 右下角有红色「地址」+ 虚点线干扰
  · 成像：轻微旋转、偏暗、对比下降、轻微模糊与噪声（模拟室内手机拍摄）

产物：data/realstyle/{train,val,test}/images|annotations + index_{split}.csv
运行：python src/gen_realstyle.py --n 1000 --split train --seed 61
"""
from __future__ import annotations

import argparse
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WIN = Path("C:/Windows/Fonts")
HAND_FONTS = [WIN / "STXINGKA.TTF", WIN / "simkai.ttf", WIN / "STKAITI.TTF"]
ADDR_FONTS = [WIN / "simhei.ttf", WIN / "msyhbd.ttc", WIN / "STSONG.TTF"]
W, H = 720, 405          # 先按 16:9 生成；送入模型前 letterbox 到 320×240（内容 320×180 + 上下留边）
BOX_W, BOX_H = 62, 72


def _elastic(g: Image.Image, alpha=1.1, sigma=2.2) -> Image.Image:
    a = np.asarray(g).astype(np.float32)
    h, w = a.shape[:2]
    dx = gaussian_filter(np.random.randn(h, w) * alpha, sigma)
    dy = gaussian_filter(np.random.randn(h, w) * alpha, sigma)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    coords = [yy + dy, xx + dx]
    if a.ndim == 2:
        w_ = map_coordinates(a, coords, order=1, mode="constant", cval=0.0)
    else:
        w_ = np.stack([map_coordinates(a[..., c], coords, order=1, mode="constant", cval=0.0)
                       for c in range(a.shape[2])], axis=-1)
    return Image.fromarray(np.clip(w_, 0, 255).astype(np.uint8), g.mode)


def digit_sprite(ch: str, size: int, ink: tuple[int, int, int]) -> Image.Image:
    fp = random.choices(HAND_FONTS, weights=[0.45, 0.35, 0.20])[0]
    font = ImageFont.truetype(str(fp), size)
    l, t, r, b = font.getbbox(ch)
    pad = 8
    sp = Image.new("RGBA", (r - l + pad * 2, b - t + pad * 2), (0, 0, 0, 0))
    ImageDraw.Draw(sp).text((pad - l, pad - t), ch, font=font, fill=ink + (255,))
    if random.random() < 0.6:
        sp = _elastic(sp, random.uniform(0.5, 1.2), 2.0)
    ang = random.uniform(-8, 8)
    return sp.rotate(ang, expand=True, resample=Image.BICUBIC)


def paper() -> Image.Image:
    base = np.array([random.uniform(190, 218), random.uniform(184, 211), random.uniform(170, 196)], np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # 室内光线：一侧稍亮、一侧稍暗 + 轻微竖向渐变
    gx = (xx / W - 0.5) * random.uniform(-22, 22)
    gy = (yy / H - 0.5) * random.uniform(-16, 16)
    arr = np.empty((H, W, 3), np.float32)
    for c in range(3):
        arr[..., c] = base[c] + gx * random.uniform(0.6, 1.4) + gy + np.random.normal(0, 2.2, (H, W))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    # 偶发左缘蓝色背景边（真实照片左侧有一道蓝灰边）
    if random.random() < 0.45:
        ew = random.randint(18, 42)
        strip = np.asarray(img).astype(np.float32)
        tint = np.array([random.uniform(120, 160), random.uniform(130, 165), random.uniform(150, 185)], np.float32)
        xr = np.linspace(1.0, 0.0, ew)[None, :, None]
        strip[:, :ew, :] = strip[:, :ew, :] * (1 - 0.55 * xr) + tint * 0.55 * xr
        img = Image.fromarray(np.clip(strip, 0, 255).astype(np.uint8))
    return img


def draw_envelope(code: str):
    img = paper()
    d = ImageDraw.Draw(img)
    n = 6
    bw = random.randint(BOX_W - 6, BOX_W + 6)
    bh = random.randint(BOX_H - 6, BOX_H + 6)
    gap = random.randint(8, 16)
    left = random.randint(106, 142)
    top = random.randint(58, 104)
    red = random.choice([(176, 52, 62), (188, 48, 56), (160, 58, 64)])
    width = random.choice([2, 2, 2, 3])
    boxes = []
    for i in range(n):
        x0 = left + i * (bw + gap)
        y0 = top
        d.rectangle([x0, y0, x0 + bw, y0 + bh], outline=red, width=width)
        boxes.append([x0, y0, x0 + bw, y0 + bh])

    # 干扰：右下角红色「地址」+ 虚点线（真实信封同款）
    if random.random() < 0.88:
        af = ImageFont.truetype(str(random.choice(ADDR_FONTS)), random.randint(22, 30))
        ax = random.randint(int(W * 0.70), int(W * 0.80))
        ay = random.randint(int(H * 0.68), int(H * 0.78))
        d.text((ax, ay), "地址", font=af, fill=random.choice([(180, 70, 74), (168, 62, 66)]))
        yl = ay + random.randint(34, 42)
        xd = ax - random.randint(2, 10)
        while xd < W - 4:
            d.line([xd, yl, xd + 2, yl], fill=(172, 96, 98), width=2)
            xd += random.randint(5, 8)

    # 手写数字
    ink = random.choice([(42, 40, 48), (50, 48, 58), (34, 36, 46)])
    gts = []
    for i, ch in enumerate(code):
        size = random.randint(int(bh * 0.46), int(bh * 0.64))
        sp = digit_sprite(ch, size, ink)
        x0, y0, x1, y1 = boxes[i]
        if sp.width > (x1 - x0) - 8:
            sp = sp.resize(((x1 - x0) - 8, int(sp.height * ((x1 - x0) - 8) / sp.width)), Image.BICUBIC)
        if sp.height > (y1 - y0) - 8:
            sp = sp.resize((int(sp.width * ((y1 - y0) - 8) / sp.height), (y1 - y0) - 8), Image.BICUBIC)
        gx = int(x0 + (x1 - x0 - sp.width) / 2 + random.randint(-3, 3))
        gy = int(y0 + (y1 - y0 - sp.height) / 2 + random.randint(-3, 3))
        img.paste(sp, (gx, gy), sp)
        gts.append([int(ch), x0, y0, x1, y1])
    return img, gts


def _rotate_boxes(gts, angle, w, h):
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


def photo_effect(img: Image.Image, gts):
    """室内手机拍摄效果：小角度旋转、偏暗、低对比、轻模糊、噪声"""
    if random.random() < 0.85:
        ang = random.uniform(-2.4, 2.4)
        img = img.rotate(ang, resample=Image.BICUBIC, expand=False, fillcolor=(176, 170, 158))
        gts = _rotate_boxes(gts, ang, img.width, img.height)
    if random.random() < 0.45:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 0.6)))
    arr = np.asarray(img).astype(np.float32)
    arr *= random.uniform(0.82, 1.04)
    arr += random.uniform(-14, 4)
    arr = np.clip(arr, 0, 255)
    arr += np.random.normal(0, random.uniform(1.5, 4.5), arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), gts


def write_voc(img: Image.Image, gts, path_img: Path, path_xml: Path):
    img.save(path_img, quality=88)
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = path_img.name
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(img.width)
    ET.SubElement(size, "height").text = str(img.height)
    for cls, x0, y0, x1, y1 in gts:
        ob = ET.SubElement(root, "object")
        ET.SubElement(ob, "name").text = str(cls)
        b = ET.SubElement(ob, "bndbox")
        for k, v in (("xmin", x0), ("ymin", y0), ("xmax", x1), ("ymax", y1)):
            ET.SubElement(b, k).text = f"{v:.1f}"
    ET.ElementTree(root).write(path_xml, encoding="utf-8", xml_declaration=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=61)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed)
    out = DATA / "realstyle" / args.split
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    lines = ["name,code"]
    for i in range(args.n):
        code = str(random.randint(1, 8)) + "".join(str(random.randint(0, 9)) for _ in range(5))
        img, gts = draw_envelope(code)
        img, gts = photo_effect(img, gts)
        name = f"{args.split}_{i:05d}"
        write_voc(img, gts, out / "images" / f"{name}.jpg", out / "annotations" / f"{name}.xml")
        lines.append(f"{name},{code}")
    (out / "index.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{args.split}: {args.n} 张 → {out}")


if __name__ == "__main__":
    main()
