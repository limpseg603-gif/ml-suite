# -*- coding: utf-8 -*-
"""第 2 题 应用：全国水质分类系统（Streamlit）

功能：指标输入 -> 四模型分类 -> 与 GB3838 单因子评价对照；内置爬虫面板可现场抓取最新快照。
运行：streamlit run app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import joblib
import numpy as np
import pandas as pd
import streamlit as st

TARGET = "水质类别"
LABELS = {1: "Ⅰ类", 2: "Ⅱ类", 3: "Ⅲ类", 4: "Ⅳ类", 5: "Ⅴ类", 6: "劣Ⅴ类"}
SHORT = {1: "Ⅰ", 2: "Ⅱ", 3: "Ⅲ", 4: "Ⅳ", 5: "Ⅴ", 6: "劣Ⅴ"}
COLOR = {1: "#2E7D5B", 2: "#3E8E68", 3: "#B8651A", 4: "#C2610F", 5: "#A33A22", 6: "#7A1B12"}
IND = ["水温(℃)", "pH(无量纲)", "溶解氧(mg/L)", "电导率(μS/cm)", "浊度(NTU)",
       "高锰酸盐指数(mg/L)", "氨氮(mg/L)", "总磷(mg/L)", "总氮(mg/L)"]

st.set_page_config(page_title="全国水质分类系统", layout="wide")
st.markdown("""<style>
:root{--ink:#1B133C;--gold:#B8651A;--line:#E4E0D8;--mute:#6B6480;}
html,body,[class*="css"]{font-family:"Microsoft YaHei","PingFang SC",sans-serif;}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding-top:2.2rem;max-width:1280px;}
h1{font-size:1.55rem;font-weight:700;border-bottom:2px solid var(--gold);padding-bottom:.5rem;}
h2{font-size:1.15rem;}
.lc-kpi{background:#fff;border:1px solid var(--line);border-left:3px solid var(--gold);padding:.8rem 1rem;}
.lc-kpi .k{font-size:.78rem;color:var(--mute);}
.lc-kpi .v{font-size:1.45rem;font-weight:700;margin-top:.2rem;}
.lc-note{font-size:.82rem;color:var(--mute);line-height:1.7;}
.stButton>button{background:var(--ink);color:#fff;border:0;}
.stButton>button:hover{background:var(--gold);color:#fff;}
div[data-testid="stSidebar"]{background:#FAF8F4;border-right:1px solid var(--line);}
</style>""", unsafe_allow_html=True)

DEFAULT = {}


@st.cache_resource
def load():
    pre = joblib.load(ROOT / "models" / "preprocessor.joblib")
    bundle = joblib.load(ROOT / "models" / "models.joblib")
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    df = pd.read_csv(ROOT / "data" / "water_clean.csv", encoding="utf-8-sig")
    return pre, bundle, metrics, df


pre, bundle, metrics, df = load()
models, display = bundle["models"], bundle["display"]
CAT, NUM = bundle["features"]["cat"], bundle["features"]["num"]
TEST = pd.DataFrame(metrics["test"]).set_index("model")


def rule_grade(v: dict) -> tuple[int, str]:
    """GB 3838-2002 单因子评价（河流口径）"""
    def g(x, ths, rev=False):
        for i, th in enumerate(ths):
            if (rev and x < th) or (not rev and x > th):
                continue
            return i + 1
        return 6
    if v["溶解氧(mg/L)"] >= 7.5:
        do = 1
    elif v["溶解氧(mg/L)"] >= 6:
        do = 2
    elif v["溶解氧(mg/L)"] >= 5:
        do = 3
    elif v["溶解氧(mg/L)"] >= 3:
        do = 4
    elif v["溶解氧(mg/L)"] >= 2:
        do = 5
    else:
        do = 6
    cod = g(v["高锰酸盐指数(mg/L)"], [2, 4, 6, 10, 15])
    nh3 = g(v["氨氮(mg/L)"], [0.15, 0.5, 1.0, 1.5, 2.0])
    tp = g(v["总磷(mg/L)"], [0.02, 0.1, 0.2, 0.3, 0.4])
    lv = max(cod, nh3, tp, do)
    driver = {cod: "高锰酸盐指数", nh3: "氨氮", tp: "总磷", do: "溶解氧"}[lv]
    return lv, driver


st.markdown("# 全国水质分类系统")
st.markdown('<p class="lc-note">数据源：国家水质自动综合监管平台（爬虫采集 19 583 条有效记录，覆盖 31 省 / 54 个监测时刻）。'
            '输入断面的常规五参数与三项营养盐指标，系统同时给出四个机器学习模型的判别结果与'
            ' GB 3838-2002 单因子评价结果，用于相互校验。</p>', unsafe_allow_html=True)

# ---------------- 侧栏 ----------------
sb = st.sidebar
sb.markdown("## 断面指标")
c1, c2 = sb.columns(2)
prov = c1.selectbox("省份", sorted(df["省份"].unique()), index=0)
sel = df[df["省份"] == prov]
river = c2.selectbox("流域", sorted(sel["流域"].unique()), index=0)

vals = {}
med = df[IND].median()
vals["水温(℃)"] = sb.slider("水温（℃）", 0.0, 35.0, float(round(med["水温(℃)"], 1)), 0.1)
vals["pH(无量纲)"] = sb.slider("pH", 0.0, 14.0, float(round(med["pH(无量纲)"], 2)), 0.01)
vals["溶解氧(mg/L)"] = sb.slider("溶解氧（mg/L）", 0.0, 20.0, 8.0, 0.1)
vals["电导率(μS/cm)"] = sb.number_input("电导率（μS/cm）", 0.0, 50000.0, float(round(med["电导率(μS/cm)"], 1)), 10.0)
vals["浊度(NTU)"] = sb.number_input("浊度（NTU）", 0.0, 500.0, float(round(med["浊度(NTU)"], 1)), 1.0)
vals["高锰酸盐指数(mg/L)"] = sb.slider("高锰酸盐指数（mg/L）", 0.0, 30.0, 3.0, 0.1)
vals["氨氮(mg/L)"] = sb.slider("氨氮（mg/L）", 0.0, 10.0, 0.3, 0.01)
vals["总磷(mg/L)"] = sb.slider("总磷（mg/L）", 0.0, 1.5, 0.08, 0.01)
vals["总氮(mg/L)"] = sb.slider("总氮（mg/L）", 0.0, 20.0, 2.0, 0.1)

sb.markdown("---")
model_key = sb.selectbox("判别模型", ["best", "linear", "ensemble", "svm", "mlp"],
                         format_func=lambda k: {"best": f"自动择优（{display[bundle['best']]}）",
                                                "linear": display["linear"], "ensemble": display["ensemble"],
                                                "svm": display["svm"], "mlp": display["mlp"]}[k])

row = {**{c: 0 for c in NUM}, **{"省份": prov, "流域": river}}
row.update(vals)
X = pre.transform(pd.DataFrame([row])[CAT + NUM])

key = bundle["best"] if model_key == "best" else model_key
pred = int(models[key].predict(X)[0])
p_all = {k: int(m.predict(X)[0]) for k, m in models.items()}
lv_rule, driver = rule_grade(vals)

# ---------------- 结果 ----------------
k1, k2, k3, k4 = st.columns(4)
k1.markdown(f'<div class="lc-kpi"><div class="k">模型判别（{display[key]}）</div>'
            f'<div class="v" style="color:{COLOR[pred]}">{LABELS[pred]}</div></div>',
            unsafe_allow_html=True)
k2.markdown(f'<div class="lc-kpi"><div class="k">GB3838 单因子评价</div>'
            f'<div class="v" style="color:{COLOR[lv_rule]}">{LABELS[lv_rule]}</div></div>',
            unsafe_allow_html=True)
k3.markdown(f'<div class="lc-kpi"><div class="k">首要超标指标</div>'
            f'<div class="v" style="font-size:1.05rem;line-height:2rem">{driver}</div></div>',
            unsafe_allow_html=True)
agree = len({v for v in p_all.values()})
k4.markdown(f'<div class="lc-kpi"><div class="k">四模型一致性</div>'
            f'<div class="v">{len(set(p_all.values())) == 1 and "4/4 一致" or f"{agree} 种结论"}</div></div>',
            unsafe_allow_html=True)

if pred != lv_rule:
    st.markdown(f'<p class="lc-note">模型与规则判定不同：模型给 {LABELS[pred]}，规则给 {LABELS[lv_rule]}。'
                '规则是国标的硬阈值，模型则综合了水温、电导率、浊度等非评价指标的信息，'
                '两者不一致时以规则结果为准，模型结果用于提示「该断面存在异常特征」。</p>',
                unsafe_allow_html=True)

st.markdown("## 四模型判别结果")
cmp = pd.DataFrame([
    {"模型": display[k], "判别类别": LABELS[v],
     "测试集 macro-F1": round(float(TEST.loc[display[k], "macro_f1"]), 4),
     "测试集准确率": f"{float(TEST.loc[display[k], 'accuracy'])*100:.2f}%"}
    for k, v in p_all.items()])
st.dataframe(cmp, hide_index=True, width="stretch")

# ---------------- 模型性能 ----------------
st.markdown("## 模型性能")
tabs = st.tabs(["指标对比", "混淆矩阵", "学习曲线", "逐类指标", "数据集概况"])
with tabs[0]:
    st.dataframe(TEST.reset_index().assign(
        accuracy=lambda d: (d["accuracy"] * 100).round(2),
        recall_minority=lambda d: (d["recall_minority"] * 100).round(2)
    ).rename(columns={"model": "模型", "accuracy": "准确率（%）", "macro_f1": "macro-F1",
                      "weighted_f1": "weighted-F1", "recall_minority": "Ⅴ/劣Ⅴ 召回（%）"}).round(4),
        hide_index=True, width="stretch")
    st.markdown(f'<p class="lc-note">规则基线（GB3838 单因子评价）在测试集上的准确率为 '
                f'{metrics["rule_baseline"]["accuracy"]*100:.2f}%，macro-F1 为 '
                f'{metrics["rule_baseline"]["macro_f1"]:.4f}——这是「用标准反推标准」的理论上限参考值。</p>',
                unsafe_allow_html=True)
for tab, f in zip(tabs[1:4], ["fig_2_4_confusion", "fig_2_5_learning"]):
    with tab:
        p = ROOT / "figures" / f"{f}.png"
        p.exists() and st.image(str(p), width="stretch")
with tabs[3]:
    per = pd.DataFrame(metrics["per_class"]).T
    st.dataframe(per.round(3), width="stretch")
with tabs[4]:
    st.dataframe(df[TARGET].value_counts().sort_index().rename(index=LABELS)
                 .to_frame("样本数").assign(占比=lambda d: (d["样本数"] / len(df) * 100).round(2)),
                 width="stretch")

# ---------------- 爬虫面板 ----------------
st.markdown("## 数据采集（加分项）")
st.markdown('<p class="lc-note">直连平台接口 <code>POST /GJZ/Ajax/Publish.ashx · action=getRealDatas</code>，'
            '分页抓取全国断面实时数据，单元格优先取 <code>title="原始值"</code> 的未取整值。'
            '点击下方按钮抓取一份最新快照并写入 <code>data/raw/</code>。</p>', unsafe_allow_html=True)
if st.button("抓取最新快照"):
    with st.spinner("正在抓取……"):
        try:
            from crawler import crawl
            snap = crawl(size=200)
            import datetime as dt
            stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
            out = ROOT / "data" / "raw" / f"water_{stamp}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            snap.to_csv(out, index=False, encoding="utf-8-sig")
            st.success(f"抓取成功：{len(snap)} 行，已保存 {out.name}")
            st.dataframe(snap.head(10), hide_index=True, width="stretch")
        except Exception as exc:
            st.error(f"抓取失败：{type(exc).__name__}: {exc}")

st.markdown("---")
st.markdown('<p class="lc-note">说明：水质类别由溶解氧、高锰酸盐指数、氨氮、总磷等指标按 GB 3838-2002 '
            '单因子评价确定，因此「指标→类别」存在确定性映射。模型的价值在于：(1) 在指标部分缺失时仍可判别；'
            '(2) 给出偏离标准判定的异常断面提示；(3) 为海量断面提供毫秒级预筛查。'
            '本系统不替代国标评价。</p>', unsafe_allow_html=True)
