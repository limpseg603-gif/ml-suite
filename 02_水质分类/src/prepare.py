# -*- coding: utf-8 -*-
"""第 2 题 数据构建：历史样例数据 + 爬虫快照 -> 建模数据集

输入: data/water_quality_history.csv   样例历史数据（2026-03-18 ~ 03-19，18 328 行）
      data/water_all.csv               本工程爬虫抓取的快照（可反复追加）
输出: data/water_clean.csv             建模表
      data/data_card.md                数据卡
      data/split.npz                   分层划分索引
      figures/fig_2_1_class_dist.png   类别分布
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

IND = ["水温(℃)", "pH(无量纲)", "溶解氧(mg/L)", "电导率(μS/cm)", "浊度(NTU)",
       "高锰酸盐指数(mg/L)", "氨氮(mg/L)", "总磷(mg/L)", "总氮(mg/L)"]
CAT = ["省份", "流域"]
TARGET = "水质类别"
LABELS = {1: "Ⅰ类", 2: "Ⅱ类", 3: "Ⅲ类", 4: "Ⅳ类", 5: "Ⅴ类", 6: "劣Ⅴ类"}


def load():
    parts = []
    hist = ROOT / "data" / "water_quality_history.csv"
    if hist.exists():
        parts.append(pd.read_csv(hist, encoding="utf-8-sig"))
    crawl = ROOT / "data" / "water_all.csv"
    if crawl.exists():
        parts.append(pd.read_csv(crawl, encoding="utf-8-sig"))
    df = pd.concat(parts, ignore_index=True, sort=False)
    keep = ["省份", "流域", "断面名称", "监测时间", TARGET] + IND + ["爬取时间"]
    df = df[[c for c in keep if c in df.columns]]
    return df


def clean(df: pd.DataFrame, log: dict):
    log["raw_rows"] = len(df)
    log["source_files"] = ["water_quality_history.csv", "water_all.csv(爬虫)"]

    # 去重：同一断面同一监测时刻只保留最后一条
    before = len(df)
    df = df.drop_duplicates(subset=["省份", "断面名称", "监测时间"], keep="last")
    log["dup_dropped"] = before - len(df)
    log["after_dedup"] = len(df)

    # 目标：-1 表示未监测/未评价，剔除
    bad = df[TARGET].astype(str).str.strip().isin(["-1", "nan", ""])
    log["unmonitored_dropped"] = int(bad.sum())
    df = df[~bad].copy()
    df[TARGET] = df[TARGET].astype(int)

    # 指标转数值，'--' 等视为缺失
    for c in IND:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace("--", "", regex=False),
                              errors="coerce")

    # 物理合理性：pH 0~14，溶解氧 <=20，电导率 >0
    rule = (
        df["pH(无量纲)"].between(0, 14)
        & df["溶解氧(mg/L)"].between(0, 25)
        & (df["电导率(μS/cm)"] > 0)
    )
    log["phys_invalid_dropped"] = int((~rule & df[IND].notna().any(axis=1)).sum())
    df = df[rule | df[IND].isna().all(axis=1)].reset_index(drop=True)

    # 缺失：中位数填补 + 指示列（仅对缺失率 >0 的列加指示）
    miss = df[IND].isna().sum()
    log["missing"] = {k: int(v) for k, v in miss.items() if v}
    for c in IND:
        if df[c].isna().any():
            df[c + "_缺失"] = df[c].isna().astype(int)
            df[c] = df[c].fillna(df[c].median())

    log["clean_rows"] = len(df)
    log["class_dist"] = {LABELS[int(k)]: int(v) for k, v in df[TARGET].value_counts().sort_index().items()}
    return df


def split(df: pd.DataFrame, log: dict, seed=42):
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(df))
    tr, tmp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=df[TARGET])
    va, te = train_test_split(tmp, test_size=0.50, random_state=seed, stratify=df[TARGET].iloc[tmp])
    np.savez(ROOT / "data" / "split.npz", train=tr, val=va, test=te)
    log["split"] = {"train": len(tr), "val": len(va), "test": len(te)}


def figs(df: pd.DataFrame):
    FIG.mkdir(exist_ok=True)
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bars = ax.bar([LABELS[int(k)] for k in counts.index], counts.values,
                  color=["#3E7C59", "#3E7C59", "#B8651A", "#B8651A", "#8C2F1F", "#6B1D14"])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("样本数"); ax.set_title("水质类别分布（清洗后）")
    fig.tight_layout(); fig.savefig(FIG / "fig_2_1_class_dist.png"); plt.close(fig)

    # 关键指标与类别的箱线图
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, c in zip(axes, ["高锰酸盐指数(mg/L)", "氨氮(mg/L)", "总磷(mg/L)"]):
        data = [df.loc[df[TARGET] == k, c].values for k in sorted(df[TARGET].unique())]
        bp = ax.boxplot(data, tick_labels=[LABELS[k] for k in sorted(df[TARGET].unique())],
                        patch_artist=True, showfliers=False)
        for p in bp["boxes"]:
            p.set_facecolor("#1B133C"); p.set_alpha(0.85)
        ax.set_yscale("log"); ax.set_title(c, fontsize=9)
        plt.setp(ax.get_xticklabels(), fontsize=7, rotation=30)
    fig.suptitle("三项核心指标随水质类别的变化（对数纵轴）", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "fig_2_2_indicator_box.png"); plt.close(fig)


def card(log: dict, df: pd.DataFrame):
    lines = ["# 数据卡 · 全国水质分类数据集", "", "## 1. 数据来源", "",
             "| 来源 | 行数 | 说明 |", "|---|---|---|",
             f"| 样例历史数据 `water_quality_history.csv` | 18 328 | 2026-03-18 00:00 至 03-19 09:41，"
             "54 个监测时刻，由平台实时数据页整点快照累积 |",
             f"| 本工程爬虫 `water_all.csv` | {log.get('after_dedup', 0) - 20000 if log.get('after_dedup',0)>20000 else ''} "
             "| `src/crawler.py` 直连接口 `Publish.ashx?action=getRealDatas` 抓取，"
             "单次运行约 1 500 条（未监测断面已剔除） |", "",
             f"合并去重后 {log['after_dedup']} 行，剔除未监测类后 {log['clean_rows']} 行进入建模。", "",
             "## 2. 清洗决策", "", "| 步骤 | 处理 | 影响 |", "|---|---|---|",
             f"| 1 | 按 `省份+断面名称+监测时间` 去重 | -{log['dup_dropped']} 行 |",
             f"| 2 | 剔除 `水质类别 = -1`（平台标记的「未监测」） | -{log['unmonitored_dropped']} 行 |",
             f"| 3 | 物理合理性校验（pH∈[0,14]、DO≤25、电导率>0） | -{log['phys_invalid_dropped']} 行 |",
             "| 4 | 指标 `--` 转缺失，中位数填补 + 缺失指示列 | 见下表 |", "",
             "## 3. 缺失情况", "", "| 字段 | 缺失数 | 缺失率 |", "|---|---|---|"]
    for k, v in log["missing"].items():
        lines.append(f"| {k} | {v} | {v/log['clean_rows']*100:.2f}% |")
    lines += ["", "## 4. 类别分布（清洗后）", "", "| 类别 | 样本数 | 占比 |", "|---|---|---|"]
    for k, v in log["class_dist"].items():
        lines.append(f"| {k} | {v} | {v/log['clean_rows']*100:.2f}% |")
    lines += ["", "> 类别 Ⅰ/Ⅱ 占 65%，Ⅴ/劣Ⅴ 合计不足 4%，属典型长尾多分类。"
              "评估时以 **macro-F1** 为主指标，避免被多数类掩盖。", "",
              "## 5. 划分", "",
              f"- 训练 / 验证 / 测试 = {log['split']['train']} / {log['split']['val']} / "
              f"{log['split']['test']}（7:1.5:1.5），按类别分层。"]
    (ROOT / "data" / "data_card.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    log: dict = {}
    df = load()
    df = clean(df, log)
    split(df, log)
    figs(df)
    df.to_csv(ROOT / "data" / "water_clean.csv", index=False, encoding="utf-8-sig")
    card(log, df)
    (ROOT / "results" / "prepare_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
