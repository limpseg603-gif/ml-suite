# -*- coding: utf-8 -*-
"""生成第 3 章图 3-1：合成信封数据集样例（干净字形 + 混合手写字形，叠加 GT 框）"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

items = [
    ("data/test", "test_00000", "干净字形（印刷体+弹性形变）"),
    ("data/test", "test_00001", ""),
    ("data/test", "test_00002", ""),
    ("data/test_old", "test_00000", "旧版混合字形（含 8×8 块状手写数字）"),
    ("data/test_old", "test_00001", ""),
    ("data/test_old", "test_00002", ""),
]

fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
for ax, (split, name, tag) in zip(axes.ravel(), items):
    img = Image.open(ROOT / split / "images" / f"{name}.jpg").convert("RGB")
    d = ImageDraw.Draw(img)
    root = ET.parse(ROOT / split / "annotations" / f"{name}.xml").getroot()
    for ob in root.findall("object"):
        b = ob.find("bndbox")
        d.rectangle([float(b.find("xmin").text), float(b.find("ymin").text),
                     float(b.find("xmax").text), float(b.find("ymax").text)],
                    outline=(0, 170, 110), width=3)
        d.text((float(b.find("xmin").text) + 4, max(0, float(b.find("ymin").text) - 16)),
               ob.find("name").text, fill=(0, 120, 80))
    ax.imshow(img)
    ax.set_title(tag or name, fontsize=9)
    ax.axis("off")
fig.suptitle("合成信封样例：上排干净字形（训练/测试主分布），下排混合字形（鲁棒性测试集 test_old）",
             fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "fig_3_1_samples.png")
print("saved fig_3_1_samples.png")
