# -*- coding: utf-8 -*-
"""
第 1 题 宁波二手房房价预测 —— 数据清洗与预处理

输入: data/lianjia_features.xlsx  (2817 x 21)
输出:
    data/clean.csv        清洗后的建模表（保留原始语义字段，未编码）
    data/data_card.md     数据卡（清洗前后对比、字段说明、异常处理记录）
    data/split.npz        train / val / test 行索引（可复现）
    figures/fig_1_*.png   数据分布类图

运行: python src/prepare.py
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
RAW = ROOT / "data" / "lianjia_features.xlsx"
FIG = ROOT / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

TARGET = "总价(元)"
# 单价、计算单价 = 总价 / 建筑面积，作为特征即为标签泄漏，必须剔除
LEAK_COLS = ["单价(元/平米)", "计算单价(元/平米)"]


def parse_area(x):
    """'87㎡' / '133.15㎡' -> float；无法解析返回 NaN"""
    if pd.isna(x):
        return np.nan
    m = re.search(r"(\d+(?:\.\d+)?)", str(x))
    return float(m.group(1)) if m else np.nan


def load_raw() -> pd.DataFrame:
    df = pd.read_excel(RAW)
    df.columns = [c.strip() for c in df.columns]
    return df


def clean(df: pd.DataFrame, log: dict) -> pd.DataFrame:
    log["raw_rows"] = int(len(df))
    log["raw_cols"] = int(df.shape[1])

    df = df.copy()
    # 1. 完全重复行
    dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    log["duplicate_dropped"] = dup

    # 2. 套内面积：带单位字符串 -> 数值。缺失率 74.8%，无法可靠填补，
    #    仅统计缺失率后整列剔除（得房率随之删除），避免用中位数填补制造伪信号
    df["套内面积"] = df["套内面积"].map(parse_area)
    log["inner_area_missing"] = int(df["套内面积"].isna().sum())
    log["inner_area_missing_rate"] = round(float(df["套内面积"].isna().mean()), 4)
    df = df.drop(columns=["套内面积"])

    # 3. 泄漏字段
    df = df.drop(columns=[c for c in LEAK_COLS if c in df.columns])
    log["leak_dropped"] = LEAK_COLS

    # 4. 明显录入错误：室数=0 但建筑面积>50，或 总价<=0
    bad_room = (df["室数"] == 0) & (df["建筑面积(㎡)"] > 50)
    bad_price = df[TARGET] <= 0
    df = df[~(bad_room | bad_price)].reset_index(drop=True)
    log["rule_dropped_bad_room"] = int(bad_room.sum())
    log["rule_dropped_bad_price"] = int(bad_price.sum())

    # 5. 价格极端值：对 log(总价) 用 3*IQR 双侧截断
    lp = np.log10(df[TARGET])
    q1, q3 = lp.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
    keep = lp.between(lo, hi)
    log["outlier_price_dropped"] = int((~keep).sum())
    log["outlier_rule"] = f"log10(总价) 3*IQR 区间 [{lo:.3f},{hi:.3f}]"
    df = df[keep].reset_index(drop=True)

    # 6. 面积下限：住宅最小 15 ㎡
    keep_area = df["建筑面积(㎡)"] >= 15
    log["rule_dropped_small_area"] = int((~keep_area).sum())
    df = df[keep_area].reset_index(drop=True)

    # 7. 缺失值：数值中位数填补（留指示列），类别填"未知"
    num_cols = ["梯数", "户数", "总楼层数"]
    for c in num_cols:
        if df[c].isna().any():
            df[c + "_缺失"] = df[c].isna().astype(int)
            df[c] = df[c].fillna(df[c].median())

    cat_cols = ["户型结构", "建筑类型", "房屋朝向", "建筑结构", "装修情况",
                "配备电梯", "所在区县", "所在街道", "楼层类别"]
    for c in cat_cols:
        df[c] = df[c].fillna("未知").astype(str).str.strip().replace("", "未知")

    # 8. 低频街道合并（<10 套）—— 街道基数 95，直接 one-hot 会稀释样本
    vc = df["所在街道"].value_counts()
    rare = vc[vc < 10].index
    df["所在街道"] = df["所在街道"].where(~df["所在街道"].isin(rare), "其他街道")
    log["rare_street_merged"] = int(len(rare))

    # 9. 衍生特征
    df["房间总数"] = df["室数"] + df["厅数"] + df["厨数"] + df["卫数"]
    df["卫浴比"] = df["卫数"] / df["房间总数"].replace(0, np.nan)
    df["单间面积"] = df["建筑面积(㎡)"] / df["室数"].clip(lower=1)
    df["是否复式"] = (df["户型结构"].isin(["复式", "跃层", "错层"])).astype(int)
    df["有电梯"] = df["配备电梯"].map({"有": 1, "无": 0}).fillna(-1).astype(int)
    df["梯户比"] = (df["梯数"] / df["户数"].replace(0, np.nan)).round(4)

    log["clean_rows"] = int(len(df))
    log["clean_cols"] = int(df.shape[1])
    return df


def split(df: pd.DataFrame, log: dict, seed=42):
    """按总价分位箱分层划分 7:1.5:1.5，保证三段价格分布一致"""
    from sklearn.model_selection import train_test_split

    bins = pd.qcut(df[TARGET], 6, labels=False, duplicates="drop")
    idx = np.arange(len(df))
    tr, tmp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=bins)
    va, te = train_test_split(tmp, test_size=0.50, random_state=seed, stratify=bins[tmp])
    log["split"] = {"train": len(tr), "val": len(va), "test": len(te)}
    np.savez(ROOT / "data" / "split.npz", train=tr, val=va, test=te)


def make_figs(df: pd.DataFrame):
    FIG.mkdir(exist_ok=True)
    # 图 1-1 总价与单价分布
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(df[TARGET] / 1e4, bins=50, color="#B8651A", alpha=0.85)
    ax[0].set_xlabel("总价（万元）"); ax[0].set_ylabel("房源数"); ax[0].set_title("总价分布")
    ax[1].hist(np.log10(df[TARGET]), bins=50, color="#1B133C", alpha=0.85)
    ax[1].set_xlabel("log10(总价/元)"); ax[1].set_title("总价对数分布")
    fig.tight_layout(); fig.savefig(FIG / "fig_1_1_price_dist.png"); plt.close(fig)

    # 图 1-2 各区县单价箱线图（用 总价/面积 现算，仅用于可视化，不进模型）
    df = df.assign(单价=df[TARGET] / df["建筑面积(㎡)"])
    order = df.groupby("所在区县")["单价"].median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(10, 4.2))
    data = [df.loc[df["所在区县"] == k, "单价"].values for k in order]
    bp = ax.boxplot(data, tick_labels=order, patch_artist=True, showfliers=False,
                    medianprops=dict(color="#FFFFFF", lw=1.4))
    for p in bp["boxes"]:
        p.set_facecolor("#1B133C"); p.set_alpha(0.85)
    ax.set_ylabel("单价（元/㎡）"); ax.set_title("宁波各区县二手房单价分布")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout(); fig.savefig(FIG / "fig_1_2_district_price.png"); plt.close(fig)

    # 图 1-3 建筑面积-总价散点
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.scatter(df["建筑面积(㎡)"], df[TARGET] / 1e4, s=8, alpha=0.45, c="#B8651A")
    ax.set_xlabel("建筑面积（㎡）"); ax.set_ylabel("总价（万元）"); ax.set_title("面积-总价关系")
    fig.tight_layout(); fig.savefig(FIG / "fig_1_3_area_price.png"); plt.close(fig)

    # 图 1-4 数值特征相关性
    num = df.select_dtypes(include=[np.number])
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    im = ax.imshow(corr, cmap="RdYlBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=6)
    ax.set_yticklabels(corr.columns, fontsize=6)
    fig.colorbar(im, shrink=0.8)
    ax.set_title("数值特征相关系数矩阵")
    fig.tight_layout(); fig.savefig(FIG / "fig_1_4_corr.png"); plt.close(fig)


def write_card(raw: pd.DataFrame, df: pd.DataFrame, log: dict):
    lines = ["# 数据卡 · 宁波二手房房价数据集", "",
             "## 1. 来源与规模", "",
             f"- 原始文件：`data/lianjia_features.xlsx`，{log['raw_rows']} 行 × {log['raw_cols']} 列，"
             "链家宁波二手房挂牌数据（已由采集端完成字段抽取与结构化）。",
             f"- 清洗后：{log['clean_rows']} 行 × {log['clean_cols']} 列，预测目标为 `{TARGET}`。", "",
             "## 2. 字段说明", "",
             "| 字段 | 类型 | 说明 |", "|---|---|---|"]
    desc = {
        "户型结构": ("类别", "平层/复式/跃层/错层/未知"),
        "套内面积": ("数值", "原始值为『87㎡』字符串；**缺失率 74.8%，整列剔除**，详见决策表第 2 条"),
        "建筑类型": ("类别", "板楼/塔楼/板塔结合/平房"),
        "房屋朝向": ("类别", "33 种朝向组合，按原文保留"),
        "建筑结构": ("类别", "钢混/砖混/框架/钢/砖木/混合"),
        "装修情况": ("类别", "精装/简装/毛坯/其他"),
        "配备电梯": ("类别", "有/无/未知，另编码为有电梯∈{1,0,-1}"),
        "所在区县": ("类别", "宁波 10 个区县"),
        "所在街道": ("类别", "95 个街道，样本<10 的合并为『其他街道』"),
        "室数": ("数值", "卧室数"), "厅数": ("数值", "厅数"),
        "厨数": ("数值", "厨数"), "卫数": ("数值", "卫数"),
        "梯数": ("数值", "每单元电梯数，22 行缺失"), "户数": ("数值", "每层户数，22 行缺失"),
        "楼层类别": ("类别", "低/中/高楼层"),
        "总楼层数": ("数值", "楼栋总层数"),
        TARGET: ("数值", "预测目标，单位：元"),
    }
    for c, (t, d) in desc.items():
        lines.append(f"| `{c}` | {t} | {d} |")
    lines += ["", "## 3. 清洗与预处理决策（逐条可追溯）", "",
              "| 步骤 | 处理 | 影响行/列 |", "|---|---|---|"]
    lines += [
        f"| 1 | 删除完全重复行 | -{log['duplicate_dropped']} 行 |",
        f"| 2 | **剔除泄漏字段** `单价(元/平米)`、`计算单价(元/平米)` | -2 列 |",
        f"| 2b | 剔除 `套内面积`（缺失率 {log['inner_area_missing_rate']:.1%}）及其衍生的得房率 | -2 列 |",
        "| 3 | 剔除录入错误（室数=0 且面积>50㎡；总价≤0） | "
        f"-{log['rule_dropped_bad_room']} / -{log['rule_dropped_bad_price']} 行 |",
        f"| 4 | 价格极端值截断（{log['outlier_rule']}） | -{log['outlier_price_dropped']} 行 |",
        f"| 5 | 剔除面积<15㎡的非住宅记录 | -{log['rule_dropped_small_area']} 行 |",
        f"| 6 | 缺失填补 + 缺失指示列；低频街道合并（{log['rare_street_merged']} 个） | 新增 3 列指示 |",
        "| 7 | 衍生特征：房间总数、卫浴比、单间面积、是否复式、有电梯、梯户比 | +6 列 |",
        "", "> **泄漏说明**：`单价 = 总价 / 建筑面积`、`计算单价 = 总价 / 建筑面积`，"
        "二者与目标存在确定性函数关系。若作为特征，模型可在训练集上得到接近完美的拟合，"
        "但对新上架房源毫无预测价值（真实场景中单价同样未知）。因此二者必须剔除。", "",
        "## 4. 数据集划分", "",
        f"- 训练 / 验证 / 测试 = {log['split']['train']} / {log['split']['val']} / {log['split']['test']}"
        "（7:1.5:1.5），按总价 6 分位箱分层抽样，`random_state=42`，索引存于 `data/split.npz`。",
        "- 预处理（One-Hot、标准化）在 **训练集上 fit**，再 transform 验证/测试集，避免信息泄漏。", "",
        "## 5. 描述统计（清洗后）", ""]
    stat = df[["总价(元)", "建筑面积(㎡)", "室数", "总楼层数"]].describe().T
    lines.append("| 字段 | 均值 | 标准差 | 最小 | 中位数 | 最大 |")
    lines.append("|---|---|---|---|---|---|")
    for k, r in stat.iterrows():
        lines.append(f"| {k} | {r['mean']:.2f} | {r['std']:.2f} | {r['min']:.2f} | "
                     f"{r['50%']:.2f} | {r['max']:.2f} |")
    lines += ["", "## 6. 已知局限", "",
              "- 数据为**挂牌价**而非成交价，存在卖方预期溢价；",
              "- 无经纬度、无房龄、无学区、无楼层具体层号，空间与品质信息只能靠区县/街道粗粒度表达；",
              "- 象山县仅 2 套样本，该区县预测结果不可信；",
              "- 时间跨度为单次快照，无法建模市场时序波动。"]
    (ROOT / "data" / "data_card.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    raw = load_raw()
    log: dict = {}
    df = clean(raw, log)
    split(df, log)
    make_figs(df)
    df.to_csv(ROOT / "data" / "clean.csv", index=False, encoding="utf-8-sig")
    write_card(raw, df, log)
    (ROOT / "results" / "prepare_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))
    print("\n特征列:", len(df.columns))


if __name__ == "__main__":
    main()
