# -*- coding: utf-8 -*-
"""第 3 题 应用：邮政编码自动识别与地区查询系统（Streamlit）

流程：上传信封照片 -> ShadowNet 检测 6 位邮编 -> 省份/城市查询 -> 写入 SQLite -> 历史记录检索
运行: streamlit run app.py
"""
from __future__ import annotations

import io
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from db import query as db_query, save as db_save, stats as db_stats
from detect import decode, preprocess, read_code
from lookup import city_of, province_of

st.set_page_config(page_title="邮政编码识别系统", layout="wide")
st.markdown("""<style>
:root{--ink:#1B133C;--gold:#B8651A;--line:#E4E0D8;--mute:#6B6480;}
html,body,[class*="css"]{font-family:"Microsoft YaHei","PingFang SC",sans-serif;}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding-top:2.2rem;max-width:1280px;}
h1{font-size:1.55rem;font-weight:700;border-bottom:2px solid var(--gold);padding-bottom:.5rem;}
h2{font-size:1.15rem;}
.lc-kpi{background:#fff;border:1px solid var(--line);border-left:3px solid var(--gold);padding:.8rem 1rem;}
.lc-kpi .k{font-size:.78rem;color:var(--mute);}
.lc-kpi .v{font-size:1.5rem;font-weight:700;margin-top:.2rem;letter-spacing:2px;}
.lc-note{font-size:.82rem;color:var(--mute);line-height:1.7;}
.stButton>button{background:var(--ink);color:#fff;border:0;}
.stButton>button:hover{background:var(--gold);color:#fff;}
div[data-testid="stSidebar"]{background:#FAF8F4;border-right:1px solid var(--line);}
</style>""", unsafe_allow_html=True)

UPLOAD = ROOT / "data" / "uploads"
UPLOAD.mkdir(parents=True, exist_ok=True)


@st.cache_resource
def load_detector():
    import tensorflow as tf
    from model import build_model
    m = build_model()
    m.load_weights(str(ROOT / "models" / "detector.weights.h5"))
    return m


@st.cache_data
def load_metrics():
    p = ROOT / "results" / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def draw(img: Image.Image, dets) -> Image.Image:
    canvas = img.convert("RGB").copy()
    d = ImageDraw.Draw(canvas)
    for digit, score, x0, y0, x1, y1 in dets:
        d.rectangle([x0, y0, x1, y1], outline=(184, 101, 26), width=3)
        d.text((x0 + 3, max(0, y0 - 12)), str(digit), fill=(27, 19, 60))
    return canvas


st.markdown("# 邮政编码自动识别系统")
st.markdown('<p class="lc-note">上传信封照片，模型定位 6 个邮政编码字符框并逐位识别，'
            '按邮编前缀查询省级行政区，全部检测记录写入 SQLite 并可回溯。</p>',
            unsafe_allow_html=True)

weights_ready = (ROOT / "models" / "detector.weights.h5").exists()
if not weights_ready:
    st.warning("模型权重尚未生成：请先运行 `python src/train.py --epochs 10`。"
               "页面其余部分（历史记录）仍可使用。")

tab_det, tab_hist, tab_perf = st.tabs(["邮编识别", "检测历史", "模型性能"])

with tab_det:
    col_up, col_set = st.columns([2, 1])
    with col_up:
        mode = st.radio("输入方式", ["上传照片", "摄像头拍照"], horizontal=True,
                        label_visibility="collapsed")
        if mode == "上传照片":
            up = st.file_uploader("信封照片（jpg / png）", type=["jpg", "jpeg", "png"])
        else:
            up = st.camera_input("将 6 个邮编框对准摄像头，清晰后点击拍照")
            st.markdown('<p class="lc-note">摄像头由浏览器直接调用，画面不上传任何服务器；'
                        '保持光线均匀、信封平展，让邮编框占画面宽度一半以上，识别更稳。'
                        '若未弹出授权，请在浏览器地址栏左侧允许摄像头后刷新页面。</p>',
                        unsafe_allow_html=True)
    thr = col_set.slider("字符置信度阈值", 0.15, 0.90, 0.30, 0.05)
    keep = col_set.checkbox("识别后自动入库", value=True)

    if up is not None:
        raw = up.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        if not weights_ready:
            st.info("缺少权重文件，无法推理。")
        else:
            model = load_detector()
            out = model(preprocess(img), training=False)
            dets = decode({k: v.numpy() for k, v in out.items()}, thr=thr)
            code, sel = read_code(dets)

            c1, c2 = st.columns([1.25, 1])
            c1.image(draw(img.resize((320, 240), Image.BICUBIC), sel), caption="检测结果", width="stretch")
            with c2:
                prov, city = province_of(code), city_of(code)
                conf = float(np.mean([d[1] for d in sel])) if sel else 0.0
                a, b = st.columns(2)
                a.markdown(f'<div class="lc-kpi"><div class="k">识别邮编</div>'
                           f'<div class="v">{code or "——"}</div></div>', unsafe_allow_html=True)
                b.markdown(f'<div class="lc-kpi"><div class="k">检测字符数</div>'
                           f'<div class="v">{len(sel)}</div></div>', unsafe_allow_html=True)
                a, b = st.columns(2)
                a.markdown(f'<div class="lc-kpi"><div class="k">所属省份</div>'
                           f'<div class="v" style="font-size:1.1rem;letter-spacing:0">'
                           f'{prov}</div></div>', unsafe_allow_html=True)
                b.markdown(f'<div class="lc-kpi"><div class="k">邮区中心</div>'
                           f'<div class="v" style="font-size:1.1rem;letter-spacing:0">'
                           f'{city or "—"}</div></div>', unsafe_allow_html=True)
                st.markdown(f'<p class="lc-note">平均置信度 {conf*100:.1f}%。'
                            f'{"邮编前两位用于省级判定，前三位对应邮区中心局。" if code else "未检出足够字符，可下调阈值重试。"}</p>',
                            unsafe_allow_html=True)
                if keep and code and len(sel) == 6 and st.button("写入检测记录"):
                    name = f"{uuid.uuid4().hex[:12]}.jpg"
                    path = UPLOAD / name
                    img.save(path, quality=95)
                    rid = db_save(str(path), code, prov, city, conf, sel)
                    st.success(f"已入库，记录号 {rid}：{code} / {prov}")

            if len(sel) != 6:
                st.info(f"检测到 {len(sel)} 个字符（应为 6）。合成数据每张信封固定 6 位，"
                        "真实照片若为手写模糊或遮挡，可降低阈值并检查框是否重叠。")

with tab_hist:
    st.markdown("## 检测历史")
    s = db_stats()
    a, b, c = st.columns(3)
    a.markdown(f'<div class="lc-kpi"><div class="k">累计识别次数</div>'
               f'<div class="v">{s["total"]}</div></div>', unsafe_allow_html=True)
    b.markdown(f'<div class="lc-kpi"><div class="k">平均置信度</div>'
               f'<div class="v">{s["avg_conf"]*100:.1f}<span style="font-size:.9rem">%</span></div></div>',
               unsafe_allow_html=True)
    top = s["by_province"][0] if s["by_province"] else ("—", 0)
    c.markdown(f'<div class="lc-kpi"><div class="k">最常出现省份</div>'
               f'<div class="v" style="font-size:1.1rem;letter-spacing:0">{top[0]}（{top[1]}）</div></div>',
               unsafe_allow_html=True)

    f1, f2 = st.columns([1, 1])
    kw = f1.text_input("按邮编筛选（模糊匹配）", "")
    provs = ["全部"] + [p for p, _ in s["by_province"]]
    pv = f2.selectbox("按省份筛选", provs)
    rows = db_query(kw, "" if pv == "全部" else pv)
    if rows:
        df = pd.DataFrame(rows).rename(columns={
            "id": "记录号", "created_at": "时间", "code": "邮编", "province": "省份",
            "city": "邮区中心", "confidence": "置信度", "n_digits": "字符数", "image_path": "图片"})
        df["置信度"] = (df["置信度"] * 100).round(1).astype(str) + "%"
        st.dataframe(df, hide_index=True, width="stretch")
        st.markdown(f'<p class="lc-note">共 {len(rows)} 条（最多展示 200 条）。'
                    '原始图片保存在 data/uploads/。</p>', unsafe_allow_html=True)
    else:
        st.markdown('<p class="lc-note">暂无记录。先在「邮编识别」页上传信封并入库。</p>',
                    unsafe_allow_html=True)

with tab_perf:
    st.markdown("## 模型性能")
    M = load_metrics()
    if not M:
        st.markdown('<p class="lc-note">尚未生成 results/metrics.json。</p>', unsafe_allow_html=True)
    else:
        t, v = M["test"], M["val"]
        a, b, c, d = st.columns(4)
        for col, k, val, unit in [
            (a, "整串准确率", f"{t['string_accuracy']*100:.2f}", "%"),
            (b, "检测 F1@IoU0.5", f"{t['det_f1']*100:.2f}", "%"),
            (c, "字符级准确率", f"{np.mean(t['position_accuracy'])*100:.2f}", "%"),
            (d, "参数量", f"{M['params']/1e3:.0f}", "k")]:
            col.markdown(f'<div class="lc-kpi"><div class="k">{k}</div>'
                         f'<div class="v">{val}<span style="font-size:.9rem">{unit}</span></div></div>',
                         unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([
            {"指标": "整串邮编准确率", "验证集": f"{v['string_accuracy']*100:.2f}%",
             "测试集": f"{t['string_accuracy']*100:.2f}%"},
            {"指标": "检测精确率", "验证集": f"{v['det_precision']*100:.2f}%",
             "测试集": f"{t['det_precision']*100:.2f}%"},
            {"指标": "检测召回率", "验证集": f"{v['det_recall']*100:.2f}%",
             "测试集": f"{t['det_recall']*100:.2f}%"},
            {"指标": "检测 F1", "验证集": f"{v['det_f1']*100:.2f}%", "测试集": f"{t['det_f1']*100:.2f}%"},
            {"指标": "逐位准确率", "验证集": " / ".join(f"{x*100:.1f}" for x in v["position_accuracy"]),
             "测试集": " / ".join(f"{x*100:.1f}" for x in t["position_accuracy"])},
        ]), hide_index=True, width="stretch")
        st.markdown('<p class="lc-note">逐位准确率按从左到右 6 位分别统计；检测指标按预测框与真值框 '
                    'IoU≥0.5 且数字类别一致记为命中。</p>', unsafe_allow_html=True)
    for f in ["fig_3_3_samples", "fig_3_2_loss"]:
        p = ROOT / "figures" / f"{f}.png"
        if p.exists():
            st.image(str(p), width="stretch")

st.markdown("---")
st.markdown('<p class="lc-note">模型：ShadowNet（自建 backbone + LightFPN neck + 无锚框 head，'
            '约 30 万参数，CPU 可推理）。训练数据为程序合成信封（字体渲染 + 手写数字 + 弹性形变），'
            '真实信封若版式差异较大，可用少量样张微调。</p>', unsafe_allow_html=True)
