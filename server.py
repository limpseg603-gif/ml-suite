# -*- coding: utf-8 -*-
"""机器学习三系统 · 房价回归 / 水质分类 / 信封邮编检测 的统一本机后端

单一 FastAPI 进程，提供：
  /api/house/*   房价回归 · 宁波二手房总价预测（四模型回归）
  /api/water/*   水质分类 · 全国地表水（四模型 + GB3838 单因子评价 + 爬虫快照）
  /api/postal/*  邮编检测 · 信封邮政编码识别（自研检测器推理 + SQLite 历史）
  /figures/*     三题已有的评估图（只读静态）
  /              React 生产构建（web/dist）

运行：
  python server.py                 # 0.0.0.0:8520（本机请用 127.0.0.1）
  uvicorn server:app --port 8520
所有依赖均为本地文件，运行期零外网请求。
"""
from __future__ import annotations

import base64
import datetime as dt
import io
import json
import sys
import threading
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
HOUSE = ROOT / "01_房价回归"
WATER = ROOT / "02_水质分类"
POSTAL = ROOT / "03_邮编检测"
DIST = ROOT / "web" / "dist"

# 模型反序列化时需要的自定义类所在目录
for p in (HOUSE / "src", WATER / "src", POSTAL / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

app = FastAPI(title="机器学习三系统 · 应用系统", docs_url="/api/docs", openapi_url="/api/openapi.json")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# =====================================================================
# 第 1 题 · 房价回归
# =====================================================================
HOUSE_CAT = ["户型结构", "建筑类型", "房屋朝向", "建筑结构", "装修情况", "配备电梯",
             "所在区县", "所在街道", "楼层类别"]
HOUSE_NUM = ["建筑面积(㎡)", "室数", "厅数", "厨数", "卫数", "梯数", "户数", "总楼层数",
             "梯数_缺失", "户数_缺失", "房间总数", "卫浴比", "单间面积", "是否复式",
             "有电梯", "梯户比"]
HOUSE_KEYS = ["linear", "ensemble", "svm", "mlp"]


@lru_cache(maxsize=1)
def house_assets():
    import joblib
    from custom_models import ScaledMLP  # noqa: F401  反序列化必需

    pre = joblib.load(HOUSE / "models" / "preprocessor.joblib")
    bundle = joblib.load(HOUSE / "models" / "models.joblib")
    metrics = _read_json(HOUSE / "results" / "metrics.json")
    df = pd.read_csv(HOUSE / "data" / "clean.csv")
    return pre, bundle, metrics, df


def house_derive(inp: dict) -> pd.DataFrame:
    """与 01_房价回归/app.py 完全同口径的衍生特征，保证线上线下一致。"""
    d = dict(inp)
    d["房间总数"] = d["室数"] + d["厅数"] + d["厨数"] + d["卫数"]
    d["卫浴比"] = d["卫数"] / d["房间总数"] if d["房间总数"] else 0.0
    d["单间面积"] = d["建筑面积(㎡)"] / max(d["室数"], 1)
    d["是否复式"] = 1 if d["户型结构"] in ("复式", "跃层", "错层") else 0
    d["有电梯"] = {"有": 1, "无": 0}.get(d["配备电梯"], -1)
    d["梯户比"] = round(d["梯数"] / d["户数"], 4) if d["户数"] else 0.0
    d.setdefault("梯数_缺失", 0)
    d.setdefault("户数_缺失", 0)
    return pd.DataFrame([d])[HOUSE_CAT + HOUSE_NUM]


@app.get("/api/house/meta")
def house_meta():
    _, bundle, metrics, df = house_assets()
    districts = df["所在区县"].value_counts().index.tolist()
    streets = {d: df.loc[df["所在区县"] == d, "所在街道"].value_counts().index.tolist()
               for d in districts}
    test = pd.DataFrame(metrics["test"])
    figs = [("fig_1_6_metrics.png", "图 1-4  四模型测试集指标对比"),
            ("fig_1_5_pred_vs_true.png", "图 1-5  测试集预测值与真实值散点"),
            ("fig_1_8_residual.png", "图 1-6  主模型残差分布与残差-预测值关系"),
            ("fig_1_7_importance.png", "图 1-8  集成模型特征排列重要性（Top 18）"),
            ("fig_1_9_learning_curve.png", "图 1-9  主模型学习曲线")]
    eda = [("fig_1_1_price_dist.png", "图 1-1  清洗后总价分布"),
           ("fig_1_2_district_price.png", "图 1-2  各区县单价分布"),
           ("fig_1_3_area_price.png", "图 1-3  建筑面积与总价"),
           ("fig_1_4_corr.png", "图 1-7  数值特征相关性矩阵")]
    return {
        "districts": districts,
        "streets": streets,
        "faces": df["房屋朝向"].value_counts().index.tolist(),
        "options": {
            "floor_cat": ["低楼层", "中楼层", "高楼层"],
            "decoration": ["精装", "简装", "毛坯", "其他"],
            "elevator": ["有", "无", "未知"],
            "btype": ["板楼", "塔楼", "板塔结合", "平房", "未知"],
            "structure": ["钢混结构", "砖混结构", "框架结构", "混合结构", "钢结构",
                          "砖木结构", "未知结构"],
            "layout": ["平层", "复式", "跃层", "错层", "未知"],
        },
        "defaults": {
            "district": districts[0], "street": streets[districts[0]][0],
            "area": 100.0, "rooms": 3, "halls": 2, "kitchens": 1, "baths": 1,
            "floor_cat": "中楼层", "total_floor": 18, "decoration": "精装",
            "elevator": "有", "btype": "板楼", "structure": "钢混结构", "layout": "平层",
            "face": df["房屋朝向"].value_counts().index[0], "n_elev": 2, "n_house": 4,
            "model_key": "best",
        },
        "model_options": [{"key": k, "name": bundle["display"][k]} for k in HOUSE_KEYS],
        "best_key": bundle["best"],
        "best_name": bundle["display"][bundle["best"]],
        "metrics": {"rows": test.to_dict(orient="records"),
                    "best_model": metrics.get("best_model"),
                    "splits": metrics.get("splits"),
                    "n_features": metrics.get("n_features"),
                    "ablation_leak": metrics.get("ablation_leak")},
        "figures": [dict(file=f, title=t) for f, t in figs if (HOUSE / "figures" / f).exists()],
        "figures_eda": [dict(file=f, title=t) for f, t in eda if (HOUSE / "figures" / f).exists()],
        "dataset": {"n": int(len(df)), "n_districts": int(df["所在区县"].nunique()),
                    "price_median": float(df["总价(元)"].median())},
    }


@app.post("/api/house/predict")
def house_predict(payload: dict = Body(...)):
    pre, bundle, metrics, df = house_assets()
    models, display = bundle["models"], bundle["display"]
    test = pd.DataFrame(metrics["test"]).set_index("model")

    inp = {
        "户型结构": payload["layout"], "建筑类型": payload["btype"],
        "房屋朝向": payload["face"], "建筑结构": payload["structure"],
        "装修情况": payload["decoration"], "配备电梯": payload["elevator"],
        "所在区县": payload["district"], "所在街道": payload["street"],
        "楼层类别": payload["floor_cat"],
        "建筑面积(㎡)": float(payload["area"]), "室数": int(payload["rooms"]),
        "厅数": int(payload["halls"]), "厨数": int(payload["kitchens"]),
        "卫数": int(payload["baths"]), "梯数": int(payload["n_elev"]),
        "户数": int(payload["n_house"]), "总楼层数": int(payload["total_floor"]),
    }
    X = pre.transform(house_derive(inp))
    all_preds = {k: float(np.exp(models[k].predict(X)[0])) for k in HOUSE_KEYS}
    key = bundle["best"] if payload.get("model_key", "best") == "best" else payload["model_key"]
    pred = all_preds[key]
    name = display[key]
    rmse = float(test.loc[name, "RMSE"])
    area = inp["建筑面积(㎡)"]

    rows = [{
        "key": k, "name": display[k], "pred": round(all_preds[k], 0),
        "diff_pct": round((all_preds[k] - pred) / pred * 100, 1),
        "r2": float(test.loc[display[k], "R2"]),
        "rmse": float(test.loc[display[k], "RMSE"]),
        "mape": float(test.loc[display[k], "MAPE"]),
    } for k in HOUSE_KEYS]

    dist, district = inp["所在区县"], df["所在区县"]
    ref = df[(df["所在区县"] == dist) & (df["建筑面积(㎡)"].between(area * 0.85, area * 1.15))].copy()
    if len(ref) == 0:
        ref = df[df["所在区县"] == dist].copy()
    ref["单价"] = ref["总价(元)"] / ref["建筑面积(㎡)"]
    med_unit = float(ref["单价"].median()) if len(ref) else None
    show = ref.head(8)
    similar = [{
        "street": r["所在街道"], "area": float(r["建筑面积(㎡)"]),
        "layout": f'{int(r["室数"])}室{int(r["厅数"])}厅', "decoration": r["装修情况"],
        "floor": r["楼层类别"], "total": int(r["总价(元)"]),
        "unit": int(r["总价(元)"] / r["建筑面积(㎡)"]),
    } for _, r in show.iterrows()]

    return {
        "model_key": key, "model_name": name,
        "pred": round(pred, 0), "unit_price": round(pred / area, 0),
        "rmse": rmse, "r2": float(test.loc[name, "R2"]),
        "mape": float(test.loc[name, "MAPE"]),
        "band": [max(0.0, pred - rmse), pred + rmse],
        "all": rows,
        "similar": {
            "count": int(len(ref)), "total_in_district": int(district.eq(dist).sum()),
            "rows": similar,
            "median_unit": round(med_unit, 0) if med_unit else None,
            "diff_pct": round((pred / area / med_unit - 1) * 100, 1) if med_unit else None,
        },
    }


# =====================================================================
# 第 2 题 · 水质分类
# =====================================================================
WATER_LABELS = {1: "Ⅰ类", 2: "Ⅱ类", 3: "Ⅲ类", 4: "Ⅳ类", 5: "Ⅴ类", 6: "劣Ⅴ类"}
WATER_SHORT = {1: "Ⅰ", 2: "Ⅱ", 3: "Ⅲ", 4: "Ⅳ", 5: "Ⅴ", 6: "劣Ⅴ"}
# (字段, 显示名, 单位, 区间, 步长, 默认值, GB3838 河流阈值, 是否反向(越大越好))
WATER_IND = [
    ("水温(℃)", "水温", "℃", 0.0, 35.0, 0.1, None, None, False),
    ("pH(无量纲)", "pH", "无量纲", 0.0, 14.0, 0.01, 7.0, None, False),
    ("溶解氧(mg/L)", "溶解氧", "mg/L", 0.0, 20.0, 0.1, 8.0, [7.5, 6.0, 5.0, 3.0, 2.0], True),
    ("电导率(μS/cm)", "电导率", "μS/cm", 0.0, 50000.0, 10.0, None, None, False),
    ("浊度(NTU)", "浊度", "NTU", 0.0, 500.0, 1.0, None, None, False),
    ("高锰酸盐指数(mg/L)", "高锰酸盐指数", "mg/L", 0.0, 30.0, 0.1, 3.0, [2.0, 4.0, 6.0, 10.0, 15.0], False),
    ("氨氮(mg/L)", "氨氮", "mg/L", 0.0, 10.0, 0.01, 0.3, [0.15, 0.5, 1.0, 1.5, 2.0], False),
    ("总磷(mg/L)", "总磷", "mg/L", 0.0, 1.5, 0.01, 0.08, [0.02, 0.1, 0.2, 0.3, 0.4], False),
    ("总氮(mg/L)", "总氮", "mg/L", 0.0, 20.0, 0.1, 2.0, None, False),
]
# 与 02_水质分类/app.py 的 rule_grade 保持一致的指标顺序（同级别时后写覆盖前写）
WATER_RULE_ORDER = ["高锰酸盐指数", "氨氮", "总磷", "溶解氧"]


@lru_cache(maxsize=1)
def water_assets():
    import joblib

    pre = joblib.load(WATER / "models" / "preprocessor.joblib")
    bundle = joblib.load(WATER / "models" / "models.joblib")
    metrics = _read_json(WATER / "results" / "metrics.json")
    df = pd.read_csv(WATER / "data" / "water_clean.csv", encoding="utf-8-sig")
    return pre, bundle, metrics, df


def _grade_from_thresholds(x: float, ths: list[float], reverse: bool) -> int:
    for i, th in enumerate(ths):
        if (reverse and x >= th) or (not reverse and x <= th):
            return i + 1
    return 6


def _water_rule(vals: dict) -> tuple[int, str, dict]:
    g = {
        "高锰酸盐指数": _grade_from_thresholds(vals["高锰酸盐指数(mg/L)"],
                                         [2.0, 4.0, 6.0, 10.0, 15.0], False),
        "氨氮": _grade_from_thresholds(vals["氨氮(mg/L)"], [0.15, 0.5, 1.0, 1.5, 2.0], False),
        "总磷": _grade_from_thresholds(vals["总磷(mg/L)"], [0.02, 0.1, 0.2, 0.3, 0.4], False),
        "溶解氧": _grade_from_thresholds(vals["溶解氧(mg/L)"], [7.5, 6.0, 5.0, 3.0, 2.0], True),
    }
    lv = max(g.values())
    driver = {g["高锰酸盐指数"]: "高锰酸盐指数", g["氨氮"]: "氨氮",
              g["总磷"]: "总磷", g["溶解氧"]: "溶解氧"}[lv]
    return lv, driver, g


@app.get("/api/water/meta")
def water_meta():
    _, bundle, metrics, df = water_assets()
    provinces = sorted(df["省份"].unique())
    rivers = {p: sorted(df.loc[df["省份"] == p, "流域"].unique()) for p in provinces}
    med = df[[c[0] for c in WATER_IND]].median()
    indicators = []
    for key, label, unit, lo, hi, step, default, ths, rev in WATER_IND:
        dflt = default if default is not None else float(round(med[key], 2 if step < 0.1 else 1))
        indicators.append({
            "key": key, "label": label, "unit": unit, "min": lo, "max": hi,
            "step": step, "default": dflt, "thresholds": ths, "reverse": rev,
        })
    test = pd.DataFrame(metrics["test"])
    figs = [("fig_2_3_metrics.png", "图 2-3  四模型与规则基线的准确率 / macro-F1 对比"),
            ("fig_2_4_confusion.png", "图 2-4  随机森林在测试集上的混淆矩阵"),
            ("fig_2_5_learning.png", "图 2-5  随机森林学习曲线（macro-F1）")]
    fig_data = [("fig_2_1_class_dist.png", "图 2-1  清洗后水质类别分布（n = 19 583）"),
                ("fig_2_2_indicator_box.png", "图 2-2  三项核心指标随水质类别的变化")]
    # 各省九项指标的中位数：供前端在切换省份时载入为起点（可继续手改）
    keys = [i["key"] for i in indicators]
    med = df.groupby("省份")[keys].median()
    province_medians = {
        str(p): {k: round(float(v), 2) for k, v in row.items()}
        for p, row in med.iterrows()
    }
    # 「省 + 流域」级中位数：同一省内不同流域差异很大（浙江：太湖流域浊度中位数 33.6 NTU、
    # 浙闽片河流 7.1 NTU、长江流域 2.9 NTU），切流域若仍用全省中位数就会「选了没反应」。
    pair = df.groupby(["省份", "流域"])[keys].median()
    pair_n = df.groupby(["省份", "流域"]).size()
    river_medians = {
        f"{p0}|{r0}": {k: round(float(v), 2) for k, v in row.items()}
        for (p0, r0), row in pair.iterrows()
    }
    river_counts = {f"{p0}|{r0}": int(n) for (p0, r0), n in pair_n.items()}
    return {
        "indicators": indicators,
        "provinces": provinces,
        "rivers": rivers,
        "province_medians": province_medians,
        "river_medians": river_medians,
        "river_counts": river_counts,
        "defaults": {"province": provinces[0], "river": rivers[provinces[0]][0],
                     "model_key": "best",
                     "values": {i["key"]: i["default"] for i in indicators}},
        "model_options": [{"key": k, "name": bundle["display"][k]} for k in
                          ["linear", "ensemble", "svm", "mlp"]],
        "best_key": bundle["best"], "best_name": bundle["display"][bundle["best"]],
        "metrics": {"rows": test.to_dict(orient="records"),
                    "rule_baseline": metrics["rule_baseline"],
                    "per_class": metrics["per_class"],
                    "cv_macro_f1": metrics.get("cv_macro_f1")},
        "figures": [dict(file=f, title=t) for f, t in figs if (WATER / "figures" / f).exists()],
        "figures_data": [dict(file=f, title=t) for f, t in fig_data if (WATER / "figures" / f).exists()],
        "dataset": {"n": int(len(df)),
                    "by_class": {WATER_LABELS[int(k)]: int(v) for k, v in
                                 df["水质类别"].value_counts().sort_index().items()}},
    }


@app.post("/api/water/predict")
def water_predict(payload: dict = Body(...)):
    pre, bundle, metrics, _ = water_assets()
    models, display = bundle["models"], bundle["display"]
    CAT, NUM = bundle["features"]["cat"], bundle["features"]["num"]
    test = pd.DataFrame(metrics["test"]).set_index("model")

    vals = {k: float(v) for k, v in payload["values"].items()}
    row = {**{c: 0 for c in NUM}, "省份": payload["province"], "流域": payload["river"]}
    row.update(vals)
    X = pre.transform(pd.DataFrame([row])[CAT + NUM])
    preds = {k: int(models[k].predict(X)[0]) for k in ["linear", "ensemble", "svm", "mlp"]}
    key = bundle["best"] if payload.get("model_key", "best") == "best" else payload["model_key"]
    pred = preds[key]
    lv, driver, grades = _water_rule(vals)

    checks = []
    for key_i, label_i, unit, lo, hi, step, default, ths, rev in WATER_IND:
        if ths is None:
            continue
        x = vals[key_i]
        checks.append({"key": key_i, "label": label_i, "unit": unit, "value": x,
                       "thresholds": ths, "reverse": rev,
                       "grade": _grade_from_thresholds(x, ths, rev),
                       "scale_max": (max(ths) * 1.6) if not rev else 10.0})
    checks.sort(key=lambda c: WATER_RULE_ORDER.index(c["label"]))

    return {
        "model_key": key, "model_name": display[key],
        "pred": pred, "label": WATER_LABELS[pred],
        "rule": {"grade": lv, "label": WATER_LABELS[lv], "driver": driver,
                 "grades": grades},
        "agree": pred == lv,
        "distinct": len(set(preds.values())),
        "models": [{"key": k, "name": display[k], "grade": preds[k],
                    "label": WATER_LABELS[preds[k]],
                    "accuracy": float(test.loc[display[k], "accuracy"]),
                    "macro_f1": float(test.loc[display[k], "macro_f1"])}
                   for k in ["linear", "ensemble", "svm", "mlp"]],
        "checks": checks,
    }


@app.post("/api/water/crawl")
def water_crawl():
    try:
        from crawler import crawl

        snap = crawl(size=200)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
        out = WATER / "data" / "raw" / f"water_{stamp}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        snap.to_csv(out, index=False, encoding="utf-8-sig")
        head = json.loads(snap.head(10).to_json(orient="records", force_ascii=False))
        return {"ok": True, "count": int(len(snap)), "file": out.name,
                "columns": [str(c) for c in snap.columns], "rows": head}
    except Exception as exc:  # 网络/平台异常如实透传
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# =====================================================================
# 第 3 题 · 邮政编码检测
# =====================================================================
POSTAL_UPLOAD = POSTAL / "data" / "uploads"
POSTAL_UPLOAD.mkdir(parents=True, exist_ok=True)
_tf_lock = threading.Lock()
_detector = None
_model_mod = None
_detect_mod = None


def _load_detector():
    """加载两档模型：320 主模型（干净合成/摄像头）+ 640 实拍模型（手机照片，2026-12-25 增）。

    两模型结构相同（权重形状一致），区别只在输入分辨率；推理时四方向 × 两分辨率
    共 8 次前向，按「留下字符得分之和」取最优。
    """
    global _detector, _model_mod, _detect_mod
    if _detector is None:
        import tensorflow as tf  # noqa: F401  TF 首次导入较慢，延迟到首次识别
        import detect as detect_mod
        import model as model_mod

        models = []
        w320 = POSTAL / "models" / "detector.weights.h5"
        m320 = model_mod.build_model(240, 320)
        m320.load_weights(str(w320))
        models.append((m320, (320, 240), "320"))
        w640 = POSTAL / "models" / "detector_real640.weights.h5"
        if w640.exists():
            m640 = model_mod.build_model(480, 640)
            m640.load_weights(str(w640))
            models.append((m640, (640, 480), "640"))
        _detector, _model_mod, _detect_mod = models, model_mod, detect_mod
    return _detector, _model_mod, _detect_mod


@app.get("/api/postal/meta")
def postal_meta():
    M = _read_json(POSTAL / "results" / "metrics.json")
    figs = [("fig_3_3_samples.png", "图 3-2  测试集检测结果示例"),
            ("fig_3_4_map.png", "图 3-3  各数字类别的 AP@0.5 与总体 mAP"),
            ("fig_3_5_threshold.png", "图 3-4  置信度阈值对整串识别准确率的影响"),
            ("fig_3_6_digit_confusion.png", "图 3-5  匹配框上的数字分类混淆矩阵"),
            ("fig_3_2_loss.png", "训练过程损失曲线")]
    data_figs = [("fig_3_1_samples.png", "图 3-1  合成信封样例")]
    return {
        "params": int(M["params"]), "mAP50": float(M["mAP50"]),
        "best_thr": float(M["best_thr"]), "final_model": M.get("final_model", ""),
        "val": M["val"], "test": M["test"], "test_old": M.get("test_old"),
        "figures": [dict(file=f, title=t) for f, t in figs if (POSTAL / "figures" / f).exists()],
        "figures_data": [dict(file=f, title=t) for f, t in data_figs
                         if (POSTAL / "figures" / f).exists()],
    }


def _annotate(lb_img, sel, scale: int | None = None):
    """lb_img 已是 letterbox 后的输入图（320×240 或 640×480）；检测框坐标与之同一坐标系。

    统一放大到约 640 宽便于查看（320 输入 ×2；640 输入 ×1），返回 JPEG data URL 与逐位信息。
    """
    from PIL import Image, ImageDraw
    if scale is None:
        scale = 2 if lb_img.width <= 320 else 1
    base = lb_img.resize((lb_img.width * scale, lb_img.height * scale), Image.BICUBIC)
    d = ImageDraw.Draw(base)
    digits = []
    for digit, score, x0, y0, x1, y1 in sel:
        d.rectangle([x0 * scale, y0 * scale, x1 * scale, y1 * scale],
                    outline=(184, 101, 26), width=2)
        d.text((x0 * scale + 2, max(0, y0 * scale - 12)), str(digit), fill=(27, 19, 60))
        digits.append({"digit": str(digit), "score": round(float(score), 4),
                       "box": [round(float(v), 1) for v in (x0, y0, x1, y1)]})
    buf = io.BytesIO()
    base.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), digits


@app.post("/api/postal/detect")
async def postal_detect(file: UploadFile = File(...),
                        thr: float = Form(0.30), keep: bool = Form(True)):
    from PIL import Image, ImageOps
    from db import save as db_save
    from lookup import city_of, province_of

    weights = POSTAL / "models" / "detector.weights.h5"
    if not weights.exists():
        raise HTTPException(503, "模型权重不存在，请先训练 models/detector.weights.h5")
    raw = await file.read()
    try:
        # 手机照片常带 EXIF 方向（如竖着拍但像素是横向存储）：浏览器会按 EXIF 摆正，
        # 后端 PIL 不会——必须统一 exif_transpose，否则标注图“横着进去竖着出来”。
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception:
        raise HTTPException(400, "无法解析上传的图片，请使用 jpg / png")
    thr = float(np.clip(thr, 0.05, 0.95))

    with _tf_lock:
        models, _, detect_mod = _load_detector()
        # 方向×分辨率联合 TTA：竖拍/倒置（含 EXIF 已摆正）与「照片里信封很小」都能覆盖
        best = None
        for model, (iw, ih), tag in models:
            for k in range(4):
                im_k = detect_mod.rotate_any(img, k)
                lb_k, _ = detect_mod.letterbox(im_k, (iw, ih))
                out = model(detect_mod.preprocess(im_k, (iw, ih)), training=False)
                dets = detect_mod.decode({kk: v.numpy() for kk, v in out.items()},
                                         thr=thr, size=(iw, ih))
                code_k, sel_k = detect_mod.read_code(dets)
                # 版式先验：信封的 6 个邮编框位于画面左上方区域（5 张真实样张都满足：
                # 归一化中心 x≈0.16–0.48、y≈0.08–0.24）。倒置/侧转时这组框会落到
                # 右半或下方；仅按数字置信度选方向会把「倒字读成别的号码」误判
                # （实测 04 图倒 180° 得分 3.55 > 正向 3.43），故用版式位置加权。
                if sel_k:
                    nx = float(np.mean([(d[2] + d[4]) / 2 for d in sel_k])) / iw
                    ny = float(np.mean([(d[3] + d[5]) / 2 for d in sel_k])) / ih
                else:
                    nx = ny = 0.5
                w = 1.0 if (nx <= 0.65 and ny <= 0.50) else (
                    0.82 if (nx <= 0.80 and ny <= 0.65) else 0.66)
                key = (round(float(sum(d[1] for d in sel_k)) * w, 4), len(sel_k))
                if best is None or key > best[0]:
                    best = (key, k, lb_k, code_k, sel_k, tag)
        _, rot, lb, code, sel, mtag = best

    prov, city = province_of(code), city_of(code)
    conf = float(np.mean([d[1] for d in sel])) if sel else 0.0
    annotated, digits = _annotate(lb, sel)
    rid = None
    if keep and len(sel) == 6 and code:
        name = f"{uuid.uuid4().hex[:12]}.jpg"
        path = POSTAL_UPLOAD / name
        img.save(path, quality=95)
        rid = db_save(str(path), code, prov, city, conf, sel)
    return {
        "code": code, "n_digits": len(sel), "province": prov, "city": city,
        "confidence": round(conf, 4), "digits": digits,
        "annotated": annotated, "saved_id": rid, "thr": thr,
        "thr_default": 0.30, "rotated_k": int(rot), "model_size": mtag,
    }


@app.get("/api/postal/history")
def postal_history(kw: str = Query(""), province: str = Query("")):
    from db import query, stats

    rows = query(kw.strip(), province.strip())
    return {"stats": stats(), "rows": rows}


# =====================================================================
# 静态资源与 SPA
# =====================================================================
app.mount("/figures/house", StaticFiles(directory=str(HOUSE / "figures")), name="fig-house")
app.mount("/figures/water", StaticFiles(directory=str(WATER / "figures")), name="fig-water")
app.mount("/figures/postal", StaticFiles(directory=str(POSTAL / "figures")), name="fig-postal")
app.mount("/uploads", StaticFiles(directory=str(POSTAL_UPLOAD)), name="uploads")


@app.get("/api/health")
def health():
    return {"ok": True, "time": dt.datetime.now().isoformat(timespec="seconds")}


if DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(DIST / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        cand = (DIST / full_path).resolve()
        if full_path and cand.is_file() and DIST.resolve() in cand.parents:
            return FileResponse(cand)
        return FileResponse(DIST / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8520, log_level="info")
