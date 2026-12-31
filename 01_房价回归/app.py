# -*- coding: utf-8 -*-
"""
第 1 题 应用：宁波二手房房价预测系统（Streamlit）

运行: streamlit run app.py
数据与模型均为本地文件，零外网依赖，可断网演示。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from custom_models import ScaledMLP  # noqa: F401  反序列化 MLP 模型时必需

ROOT = Path(__file__).resolve().parent
TARGET = "总价(元)"
CAT = ["户型结构", "建筑类型", "房屋朝向", "建筑结构", "装修情况", "配备电梯",
       "所在区县", "所在街道", "楼层类别"]
NUM = ["建筑面积(㎡)", "室数", "厅数", "厨数", "卫数", "梯数", "户数", "总楼层数",
       "梯数_缺失", "户数_缺失", "房间总数", "卫浴比", "单间面积", "是否复式",
       "有电梯", "梯户比"]

st.set_page_config(page_title="宁波二手房房价预测", layout="wide",
                   initial_sidebar_state="expanded")

CSS = """
<style>
:root{--ink:#1B133C;--gold:#B8651A;--line:#E4E0D8;--bg:#FFFFFF;--mute:#6B6480;}
html,body,[class*="css"]{font-family:"Microsoft YaHei","PingFang SC",sans-serif;}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding-top:2.2rem;max-width:1280px;}
h1,h2,h3{color:var(--ink);letter-spacing:.2px;}
h1{font-size:1.55rem;font-weight:700;border-bottom:2px solid var(--gold);
   padding-bottom:.55rem;margin-bottom:1.1rem;}
h2{font-size:1.15rem;font-weight:600;}
h3{font-size:1.0rem;font-weight:600;}
p,label,span,div{color:var(--ink);}
.lc-kpi{background:var(--bg);border:1px solid var(--line);border-left:3px solid var(--gold);
        padding:.85rem 1rem;border-radius:2px;}
.lc-kpi .k{font-size:.78rem;color:var(--mute);letter-spacing:.4px;}
.lc-kpi .v{font-size:1.5rem;font-weight:700;color:var(--ink);margin-top:.15rem;}
.lc-kpi .u{font-size:.8rem;color:var(--mute);margin-left:.25rem;font-weight:400;}
.lc-note{font-size:.82rem;color:var(--mute);line-height:1.7;}
.lc-tag{display:inline-block;border:1px solid var(--line);padding:.12rem .55rem;
        font-size:.75rem;color:var(--mute);margin-right:.4rem;}
div[data-testid="stSidebar"]{background:#FAF8F4;border-right:1px solid var(--line);}
.stButton>button{background:var(--ink);color:#fff;border:0;border-radius:2px;
                 padding:.55rem 1.4rem;font-weight:600;}
.stButton>button:hover{background:var(--gold);color:#fff;}
.stDataFrame{border:1px solid var(--line);}
hr{border-color:var(--line);}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def load_assets():
    pre = joblib.load(ROOT / "models" / "preprocessor.joblib")
    bundle = joblib.load(ROOT / "models" / "models.joblib")
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    df = pd.read_csv(ROOT / "data" / "clean.csv")
    return pre, bundle, metrics, df


pre, bundle, metrics, df = load_assets()
models, display = bundle["models"], bundle["display"]
TEST = pd.DataFrame(metrics["test"]).set_index("model")


def derive(inp: dict) -> pd.DataFrame:
    """按 prepare.py 同一口径派生特征，保证线上线下一致"""
    d = dict(inp)
    d["房间总数"] = d["室数"] + d["厅数"] + d["厨数"] + d["卫数"]
    d["卫浴比"] = d["卫数"] / d["房间总数"] if d["房间总数"] else 0.0
    d["单间面积"] = d["建筑面积(㎡)"] / max(d["室数"], 1)
    d["是否复式"] = 1 if d["户型结构"] in ("复式", "跃层", "错层") else 0
    d["有电梯"] = {"有": 1, "无": 0}.get(d["配备电梯"], -1)
    d["梯户比"] = round(d["梯数"] / d["户数"], 4) if d["户数"] else 0.0
    d.setdefault("梯数_缺失", 0)
    d.setdefault("户数_缺失", 0)
    return pd.DataFrame([d])[CAT + NUM]


st.markdown("# 宁波二手房房价预测系统")
st.markdown(
    '<p class="lc-note">基于链家宁波挂牌数据（清洗后 2,814 条）训练的四模型集成对比系统：'
    '线性回归 · 集成学习 · 支持向量机 · 神经网络。输入房源属性，输出总价预测与价格区间。</p>',
    unsafe_allow_html=True)

# ---------------- 侧栏输入 ----------------
sb = st.sidebar
sb.markdown("## 房源信息")

districts = df["所在区县"].value_counts().index.tolist()
c1, c2 = sb.columns(2)
district = c1.selectbox("区县", districts, index=0)
streets = df.loc[df["所在区县"] == district, "所在街道"].value_counts().index.tolist()
street = c2.selectbox("街道", streets, index=0)

area = sb.number_input("建筑面积（㎡）", 15.0, 800.0, 100.0, 5.0)
c1, c2 = sb.columns(2)
rooms = c1.number_input("室", 0, 9, 3, 1)
halls = c2.number_input("厅", 0, 4, 2, 1)
c1, c2 = sb.columns(2)
kitchens = c1.number_input("厨", 0, 3, 1, 1)
baths = c2.number_input("卫", 0, 7, 1, 1)

c1, c2 = sb.columns(2)
floor_cat = c1.selectbox("楼层", ["低楼层", "中楼层", "高楼层"], index=1)
total_floor = c2.number_input("总层数", 1, 60, 18, 1)

c1, c2 = sb.columns(2)
decoration = c1.selectbox("装修", ["精装", "简装", "毛坯", "其他"], index=0)
elevator = c2.selectbox("电梯", ["有", "无", "未知"], index=0)

c1, c2 = sb.columns(2)
btype = c1.selectbox("建筑类型", ["板楼", "塔楼", "板塔结合", "平房", "未知"], index=0)
structure = c2.selectbox("建筑结构", ["钢混结构", "砖混结构", "框架结构", "混合结构",
                                      "钢结构", "砖木结构", "未知结构"], index=0)

c1, c2 = sb.columns(2)
layout = c1.selectbox("户型结构", ["平层", "复式", "跃层", "错层", "未知"], index=0)
face = c2.selectbox("朝向", df["房屋朝向"].value_counts().index.tolist(), index=0)

c1, c2 = sb.columns(2)
n_elev = c1.number_input("梯数", 1, 10, 2, 1)
n_house = c2.number_input("每层户数", 1, 60, 4, 1)

sb.markdown("---")
model_key = sb.selectbox(
    "预测模型", ["best", "linear", "ensemble", "svm", "mlp"],
    format_func=lambda k: {"best": f"自动择优（{display[bundle['best']]}）",
                           "linear": display["linear"], "ensemble": display["ensemble"],
                           "svm": display["svm"], "mlp": display["mlp"]}[k])

inp = dict(zip(CAT, [layout, btype, face, structure, decoration, elevator,
                     district, street, floor_cat]))
inp.update({"建筑面积(㎡)": area, "室数": rooms, "厅数": halls, "厨数": kitchens,
            "卫数": baths, "梯数": n_elev, "户数": n_house, "总楼层数": total_floor})
row = derive(inp)
X = pre.transform(row)

key = bundle["best"] if model_key == "best" else model_key
pred = float(np.exp(models[key].predict(X)[0]))
name = display[key]
rmse = float(TEST.loc[name, "RMSE"])

# ---------------- 结果区 ----------------
k1, k2, k3, k4 = st.columns(4)
k1.markdown(f'<div class="lc-kpi"><div class="k">预测总价</div>'
            f'<div class="v">{pred/1e4:,.0f}<span class="u">万元</span></div></div>',
            unsafe_allow_html=True)
k2.markdown(f'<div class="lc-kpi"><div class="k">预测单价</div>'
            f'<div class="v">{pred/area:,.0f}<span class="u">元/㎡</span></div></div>',
            unsafe_allow_html=True)
k3.markdown(f'<div class="lc-kpi"><div class="k">价格区间（±1 RMSE）</div>'
            f'<div class="v">{(pred-rmse)/1e4:,.0f}–{(pred+rmse)/1e4:,.0f}'
            f'<span class="u">万元</span></div></div>', unsafe_allow_html=True)
k4.markdown(f'<div class="lc-kpi"><div class="k">使用模型</div>'
            f'<div class="v" style="font-size:1.0rem;line-height:2.1rem">{name}</div></div>',
            unsafe_allow_html=True)

st.markdown(f'<p class="lc-note">模型测试集 R² = {TEST.loc[name, "R2"]:.4f}，'
            f'RMSE = {rmse/1e4:.2f} 万元，MAPE = {TEST.loc[name, "MAPE"]*100:.2f}%。'
            '区间取测试集 RMSE 的 1 倍，为经验估计而非统计置信区间。</p>',
            unsafe_allow_html=True)

# ---------------- 四模型横向对比 ----------------
st.markdown("## 四模型预测对比")
rows = []
for k in ["linear", "ensemble", "svm", "mlp"]:
    p = float(np.exp(models[k].predict(X)[0]))
    rows.append({"模型": display[k], "预测总价（万元）": round(p / 1e4, 1),
                 "测试集 R²": round(float(TEST.loc[display[k], "R2"]), 4),
                 "测试集 RMSE（万元）": round(float(TEST.loc[display[k], "RMSE"]) / 1e4, 2),
                 "与均值偏差": f"{(p - pred) / pred * 100:+.1f}%"})
cmp = pd.DataFrame(rows)
st.dataframe(cmp, hide_index=True, width="stretch")

# ---------------- 相似房源参考 ----------------
st.markdown("## 同区县相似房源参考")
ref = df[(df["所在区县"] == district) &
         (df["建筑面积(㎡)"].between(area * 0.85, area * 1.15))]
if len(ref) == 0:
    ref = df[df["所在区县"] == district]
ref = ref.assign(单价=ref[TARGET] / ref["建筑面积(㎡)"])
show = ref.head(8)
st.dataframe(
    show[["所在街道", "建筑面积(㎡)", "室数", "厅数", "装修情况", "楼层类别",
          TARGET, "单价"]].rename(columns={TARGET: "挂牌总价（元）", "单价": "挂牌单价（元/㎡）"})
    .round(0).astype({"挂牌总价（元）": int, "挂牌单价（元/㎡）": int}),
    hide_index=True, width="stretch")
st.markdown(f'<p class="lc-note">同区县、面积 ±15% 范围内共 {len(ref)} 套挂牌房源，'
            f'挂牌单价中位数 {ref["单价"].median():,.0f} 元/㎡，'
            f'与模型预测单价 {pred/area:,.0f} 元/㎡ 相差 '
            f'{(pred/area/ref["单价"].median()-1)*100:+.1f}%。</p>', unsafe_allow_html=True)

# ---------------- 模型性能与图表 ----------------
st.markdown("## 模型性能")
tabs = st.tabs(["四模型指标", "预测-真实对比", "指标对比图", "特征重要性", "残差分析", "学习曲线"])
with tabs[0]:
    st.dataframe(TEST.reset_index().assign(
        RMSE=lambda d: (d["RMSE"] / 1e4).round(2), MAE=lambda d: (d["MAE"] / 1e4).round(2),
        MAPE=lambda d: (d["MAPE"] * 100).round(2), within10pct=lambda d: (d["within10pct"] * 100).round(1),
        bias_median=lambda d: (d["bias_median"] / 1e4).round(2)).rename(columns={
        "RMSE": "RMSE（万元）", "MAE": "MAE（万元）", "MAPE": "MAPE（%）",
        "within10pct": "误差≤10%（%）", "bias_median": "残差中位数（万元）",
        "MedAE": "中位绝对误差（元）"}).round(4),
        hide_index=True, width="stretch")
for tab, f in zip(tabs[1:], ["fig_1_5_pred_vs_true", "fig_1_6_metrics",
                             "fig_1_7_importance", "fig_1_8_residual", "fig_1_9_learning_curve"]):
    p = ROOT / "figures" / f"{f}.png"
    with tab:
        if p.exists():
            st.image(str(p), width="stretch")
        else:
            st.markdown('<p class="lc-note">该图尚未生成，请先运行 src/train.py。</p>',
                        unsafe_allow_html=True)

st.markdown("---")
st.markdown('<p class="lc-note">数据来源：链家宁波二手房挂牌数据 · 目标为挂牌总价，'
            '非成交价；不支持象山县等样本量不足的区县结论外推。</p>', unsafe_allow_html=True)
