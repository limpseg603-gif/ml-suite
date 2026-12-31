# -*- coding: utf-8 -*-
"""邮编数据集合成器

生成「信封 + 6 位邮政编码框」图像及标注（Pascal VOC 风格 XML + 一份索引 csv）。

设计要点
1. 信封版式随机：邮编框可在左上/右上，框体数量固定 6 个，间距、框形、边框粗细随机；
2. 数字字形混合两种来源——本机五种字体渲染（印刷体）与 digits.csv 手写体，
   使模型同时适应老师发放的真实信封（多为手写或邮局打印）；
3. 干扰元素：地址文字行、邮票、邮戳、折痕、污渍、纸张纹理；
4. 成像退化：透视、旋转、亮度/对比度、模糊、噪声、JPEG 压缩。

用法:
    python src/gen_dataset.py --n 5000 --split train
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FONTS = ["C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc",
         "C:/Windows/Fonts/simkai.ttf", "C:/Windows/Fonts/simfang.ttf",
         "C:/Windows/Fonts/msyh.ttc"]
INK = [(190, 30, 30), (30, 30, 30), (25, 45, 140), (150, 20, 20), (60, 60, 60)]
W, H = 480, 360           # 合成原图尺寸，训练时再缩放
BOX_W, BOX_H = 46, 58
MNIST_PROB = 0.0          # 8x8 手写数字占比：块状上采样后字形歧义大（4/9、8/9 易混），默认纯字体+形变


def load_mnist() -> tuple[np.ndarray, np.ndarray]:
    """digits.csv 为 sklearn 的 8x8 手写数字，用作字形多样性补充"""
    df = pd.read_csv(DATA / "digits.csv")
    y = df["label"].values
    px = df.drop(columns=["label"]).values.astype(np.uint8)
    return px.reshape(-1, 8, 8), y.astype(int)


def paper() -> Image.Image:
    base = random.choice([(252, 250, 244), (246, 242, 232), (240, 236, 226), (255, 255, 252)])
    arr = np.full((H, W, 3), base, dtype=np.int16)
    noise = np.random.normal(0, 6, (H, W, 3))
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    # 折痕
    for _ in range(random.randint(0, 2)):
        if random.random() < 0.5:
            y0 = random.randint(30, H - 30)
            d.line([(0, y0), (W, y0 + random.randint(-6, 6))], fill=(228, 224, 214), width=random.randint(1, 2))
        else:
            x0 = random.randint(30, W - 30)
            d.line([(x0, 0), (x0 + random.randint(-6, 6), H)], fill=(228, 224, 214), width=1)
    # 污渍
    for _ in range(random.randint(0, 3)):
        cx, cy = random.randint(0, W), random.randint(0, H)
        r = random.randint(8, 40)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(238, 232, 220))
    return img


def glyph_from_font(digit: int, size: int) -> Image.Image:
    font = ImageFont.truetype(random.choice(FONTS), size)
    canvas = Image.new("L", (size * 2, size * 2), 0)
    ImageDraw.Draw(canvas).text((size // 2, size // 3), str(digit), font=font, fill=255)
    return canvas.crop(canvas.getbbox() or (0, 0, size, size))


def glyph_from_mnist(digit: int, mn: tuple[np.ndarray, np.ndarray]) -> Image.Image | None:
    imgs, labels = mn
    idx = np.where(labels == digit)[0]
    if len(idx) == 0:
        return None
    a = imgs[random.choice(idx)]
    im = Image.fromarray(a).resize((40, 40), Image.BICUBIC).filter(ImageFilter.GaussianBlur(0.8))
    return im


def elastic(g: Image.Image, alpha=1.6, sigma=4.0) -> Image.Image:
    """对字形做随机弹性形变，模拟手写笔画的粗细与位置抖动"""
    from scipy.ndimage import gaussian_filter, map_coordinates
    a = np.asarray(g).astype(np.float32)
    dx = gaussian_filter(np.random.randn(*a.shape) * alpha, sigma)
    dy = gaussian_filter(np.random.randn(*a.shape) * alpha, sigma)
    yy, xx = np.meshgrid(np.arange(a.shape[0]), np.arange(a.shape[1]), indexing="ij")
    warped = map_coordinates(a, [yy + dy, xx + dx], order=1, mode="constant", cval=0)
    return Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8))


def paint(glyph: Image.Image, ink, size: int) -> Image.Image:
    g = glyph.resize((size, int(glyph.height * size / glyph.width)), Image.BICUBIC)
    if random.random() < 0.8:
        g = elastic(g)
    # 对比度归一化：8x8 手写数字上采样后偏灰，直接当 alpha 会墨色发虚
    a = np.asarray(g).astype(np.float32)
    lo, hi = np.percentile(a, 5), np.percentile(a, 98)
    a = np.clip((a - lo) / max(hi - lo, 1e-3), 0, 1) * 255
    a[a < 25] = 0
    if random.random() < 0.35:                 # 笔画粗细抖动：模拟不同笔压/笔尖
        from scipy.ndimage import grey_dilation
        a = grey_dilation(a, size=(2, 2))
    g = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    canvas = Image.new("RGBA", (g.width + 6, g.height + 6), (0, 0, 0, 0))
    alpha = g.point(lambda v: min(255, int(v * 1.6)))
    layer = Image.new("RGBA", g.size, ink + (255,))
    canvas.paste(layer, (3, 3), alpha)
    ang = random.uniform(-7, 7)
    return canvas.rotate(ang, expand=True, resample=Image.BICUBIC)


def draw_envelope(img: Image.Image, code: str, mn):
    d = ImageDraw.Draw(img)
    n = 6
    top = random.randint(28, 70)
    left = random.choice([random.randint(28, 60), W - 60 - n * (BOX_W + 8)])
    bw = random.randint(BOX_W - 8, BOX_W + 6)
    bh = random.randint(BOX_H - 8, BOX_H + 10)
    gap = random.randint(4, 12)
    border = random.choice([(200, 40, 40), (170, 30, 30), (120, 120, 120)])
    boxes = []
    for i in range(n):
        x0 = left + i * (bw + gap)
        y0 = top
        d.rectangle([x0, y0, x0 + bw, y0 + bh], outline=border, width=random.choice([2, 2, 3]))
        boxes.append([x0, y0, x0 + bw, y0 + bh])

    # 干扰：地址文字行
    for _ in range(random.randint(1, 3)):
        y = random.randint(top + bh + 30, H - 40)
        x = random.randint(20, 80)
        font = ImageFont.truetype(random.choice(FONTS), random.randint(14, 22))
        txt = "".join(random.choice("浙江省宁波市鄞州区学府路某某小区某某号") for _ in range(random.randint(6, 12)))
        d.text((x, y), txt, font=font, fill=(70, 70, 70))

    # 干扰：邮票
    if random.random() < 0.6:
        sx, sy = W - random.randint(70, 110), random.randint(20, H - 120)
        d.rectangle([sx, sy, sx + 56, sy + 68], fill=(240, 200, 120), outline=(200, 120, 60), width=2)

    # 干扰：邮戳
    if random.random() < 0.35:
        cx, cy = random.randint(100, W - 100), random.randint(60, H - 60)
        r = random.randint(30, 50)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(120, 90, 90), width=2)

    # 写数字
    ink = random.choice(INK)
    gts = []
    for i, ch in enumerate(code):
        use_mnist = random.random() < MNIST_PROB and mn is not None
        glyph = None
        if use_mnist:
            glyph = glyph_from_mnist(int(ch), mn)
        if glyph is None:
            glyph = glyph_from_font(int(ch), random.randint(38, 52))
        size = random.randint(int(bh * 0.58), int(bh * 0.86))
        g = paint(glyph, ink, size)
        if g.width > bw - 8:                       # 字宽不得溢出邮编框
            g = g.resize((bw - 8, int(g.height * (bw - 8) / g.width)), Image.BICUBIC)
        if g.height > bh - 8:
            g = g.resize((int(g.width * (bh - 8) / g.height), bh - 8), Image.BICUBIC)
        x0, y0, x1, y1 = boxes[i]
        gx = int(x0 + (x1 - x0 - g.width) / 2 + random.randint(-2, 2))
        gy = int(y0 + (y1 - y0 - g.height) / 2 + random.randint(-2, 2))
        img.paste(g, (gx, gy), g)
        gts.append([int(ch), x0, y0, x1, y1])
    return gts


def _rotate_boxes(gts, angle, w, h):
    """随图像一并旋转标注框，取旋转后四角的外接轴对齐框"""
    import math
    a = math.radians(angle)
    cx, cy = w / 2, h / 2
    out = []
    for cls, x0, y0, x1, y1 in gts:
        xs, ys = [], []
        for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]:
            dx, dy = x - cx, y - cy
            # PIL rotate(angle) 在屏幕坐标系（y 轴向下）里是视觉逆时针，
            # 这里必须同向映射，否则标注框与图像旋转方向相反
            xs.append(cx + dx * math.cos(a) + dy * math.sin(a))
            ys.append(cy - dx * math.sin(a) + dy * math.cos(a))
        out.append([cls, min(xs), min(ys), max(xs), max(ys)])
    return out


def degrade(img: Image.Image, gts):
    """成像退化：旋转（同步变换标注）、模糊、亮度对比度、噪声"""
    if random.random() < 0.75:
        ang = random.uniform(-6, 6)
        img = img.rotate(ang, resample=Image.BICUBIC, expand=False, fillcolor=(242, 240, 232))
        gts = _rotate_boxes(gts, ang, img.width, img.height)
    if random.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 1.0)))
    arr = np.asarray(img).astype(np.float32)
    arr *= random.uniform(0.72, 1.18)
    arr += random.uniform(-18, 18)
    arr = np.clip(arr, 0, 255)
    arr += np.random.normal(0, random.uniform(1, 7), arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), gts


def write_voc(img: Image.Image, gts, path_img: Path, path_xml: Path):
    img.save(path_img, quality=92)
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = path_img.name
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(img.width)
    ET.SubElement(size, "height").text = str(img.height)
    for cls, x0, y0, x1, y1 in gts:
        ob = ET.SubElement(root, "object")
        ET.SubElement(ob, "name").text = str(cls)
        b = ET.SubElement(ob, "bndbox")
        ET.SubElement(b, "xmin").text = str(int(x0))
        ET.SubElement(b, "ymin").text = str(int(y0))
        ET.SubElement(b, "xmax").text = str(int(x1))
        ET.SubElement(b, "ymax").text = str(int(y1))
    ET.ElementTree(root).write(path_xml, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mnist-prob", type=float, default=0.0,
                    help="字形中 8x8 手写数字的占比（0=纯字体+弹性形变，旧版 0.45 歧义大）")
    args = ap.parse_args()
    global MNIST_PROB
    MNIST_PROB = args.mnist_prob
    random.seed(args.seed)
    np.random.seed(args.seed)

    out = DATA / args.split
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    mn = load_mnist()
    index = []
    for i in range(args.n):
        code = "".join(str(random.randint(0, 9)) for _ in range(6))
        img = paper()
        gts = draw_envelope(img, code, mn)
        img, gts = degrade(img, gts)
        name = f"{args.split}_{i:05d}"
        write_voc(img, gts, out / "images" / f"{name}.jpg", out / "annotations" / f"{name}.xml")
        index.append({"name": name, "code": code})
        if (i + 1) % 200 == 0:
            print(f"  {args.split}: {i+1}/{args.n}")
    pd.DataFrame(index).to_csv(DATA / f"index_{args.split}.csv", index=False, encoding="utf-8-sig")
    print("完成:", out)


if __name__ == "__main__":
    main()
