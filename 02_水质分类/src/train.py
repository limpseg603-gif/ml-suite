# -*- coding: utf-8 -*-
"""第 2 题 四模型训练 + 单因子评价规则基线对照

模型：集成学习(HistGB/随机森林) / 逻辑回归 / 支持向量机(RBF-SVC) / 神经网络(MLP)
主指标：macro-F1（类别长尾，accuracy 会被 Ⅱ 类掩盖）

输出: models/*.joblib, results/metrics.json, results/model_table.md, figures/fig_2_3~2_6
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, recall_score)
from sklearn.model_selection import RandomizedSearchCV, learning_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

TARGET = "水质类别"
LABELS = {1: "Ⅰ", 2: "Ⅱ", 3: "Ⅲ", 4: "Ⅳ", 5: "Ⅴ", 6: "劣Ⅴ"}
IND = ["水温(℃)", "pH(无量纲)", "溶解氧(mg/L)", "电导率(μS/cm)", "浊度(NTU)",
       "高锰酸盐指数(mg/L)", "氨氮(mg/L)", "总磷(mg/L)", "总氮(mg/L)"]
CAT = ["省份", "流域"]
SEED = 42


def rul_baseline(df: pd.DataFrame) -> np.ndarray:
    """GB 3838-2002 单因子评价（河流口径）：类别 = 各指标类别最大值"""
    def grade(series, thresholds, reverse=False):
        """按阈值把浓度映射为类别；从最宽到最严逐级覆盖，最终留下最严命中的那一级"""
        out = np.full(len(series), 6)
        for i in reversed(range(len(thresholds))):
            th = thresholds[i]
            hit = series >= th if reverse else series <= th
            out = np.where(hit, i + 1, out)
        return out

    cod = grade(df["高锰酸盐指数(mg/L)"], [2, 4, 6, 10, 15])
    nh3 = grade(df["氨氮(mg/L)"], [0.15, 0.5, 1.0, 1.5, 2.0])
    tp = grade(df["总磷(mg/L)"], [0.02, 0.1, 0.2, 0.3, 0.4])
    do = grade(df["溶解氧(mg/L)"], [7.5, 6, 5, 3, 2], reverse=True)
    pred = np.maximum.reduce([cod, nh3, tp, do])
    # 关键指标缺失时无法评价，退化为 Ⅱ 类（多数类）
    miss = df[["高锰酸盐指数(mg/L)", "氨氮(mg/L)", "总磷(mg/L)", "溶解氧(mg/L)"]].isna().any(axis=1)
    pred = np.where(miss, 2, pred)
    return pred


def metrics(y, p, name):
    return {
        "model": name,
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro")),
        "weighted_f1": float(f1_score(y, p, average="weighted")),
        "recall_minority": float(recall_score(y, p, labels=[5, 6], average="macro")),
    }


def main():
    df = pd.read_csv(ROOT / "data" / "water_clean.csv", encoding="utf-8-sig")
    sp = np.load(ROOT / "data" / "split.npz")
    tr, va, te = sp["train"], sp["val"], sp["test"]
    num = IND + [c for c in df.columns if c.endswith("_缺失")]
    X, y = df[CAT + num], df[TARGET]
    print("样本:", len(X), "特征(编码前):", len(CAT + num))

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ("num", StandardScaler(), num)], remainder="drop", verbose_feature_names_out=False).fit(X.iloc[tr])
    Xtr, Xva, Xte = pre.transform(X.iloc[tr]), pre.transform(X.iloc[va]), pre.transform(X.iloc[te])
    ytr, yva, yte = y.iloc[tr].values, y.iloc[va].values, y.iloc[te].values
    print("编码后维度:", Xtr.shape[1])

    def search(name, est, space, n_iter, cv=3):
        t0 = time.time()
        rs = RandomizedSearchCV(est, space, n_iter=n_iter, cv=cv, scoring="f1_macro",
                                n_jobs=-1, random_state=SEED, refit=True)
        rs.fit(Xtr, ytr)
        print(f"[{name}] CV macro-F1={rs.best_score_:.4f}  {time.time()-t0:.0f}s  {rs.best_params_}")
        return rs.best_estimator_, rs.best_params_, float(rs.best_score_)

    lr, lr_p, lr_cv = search("逻辑回归", LogisticRegression(max_iter=3000, class_weight="balanced",
                                                       random_state=SEED),
                             {"C": loguniform(1e-3, 1e2), "solver": ["lbfgs", "saga"]}, 10)
    hgb, hgb_p, hgb_cv = search("直方图梯度提升", HistGradientBoostingClassifier(random_state=SEED),
                                {"learning_rate": loguniform(0.03, 0.3), "max_iter": randint(150, 500),
                                 "max_leaf_nodes": randint(15, 63), "l2_regularization": loguniform(1e-3, 10)}, 8)
    rf, rf_p, rf_cv = search("随机森林", RandomForestClassifier(random_state=SEED, n_jobs=1,
                                                          class_weight="balanced_subsample"),
                             {"n_estimators": randint(200, 500), "max_depth": randint(10, 30),
                              "min_samples_leaf": randint(1, 4), "max_features": uniform(0.3, 0.6)}, 8)
    svc, svc_p, svc_cv = search("支持向量机", SVC(kernel="rbf", class_weight="balanced", cache_size=800,
                                             random_state=SEED),
                                {"C": loguniform(1e0, 1e3), "gamma": loguniform(1e-4, 1e-1)}, 6)
    mlp, mlp_p, mlp_cv = search("神经网络", MLPClassifier(random_state=SEED, max_iter=400,
                                                     early_stopping=True, n_iter_no_change=20),
                                {"hidden_layer_sizes": [(64,), (128,), (128, 64), (256, 128)],
                                 "alpha": loguniform(1e-6, 1e-2)}, 8)

    if hgb_cv >= rf_cv:
        ens, ens_name, ens_cv, ens_p = hgb, "集成学习(HistGB)", hgb_cv, hgb_p
    else:
        ens, ens_name, ens_cv, ens_p = rf, "集成学习(随机森林)", rf_cv, rf_p

    models = {"linear": lr, "ensemble": ens, "svm": svc, "mlp": mlp}
    display = {"linear": "逻辑回归", "ensemble": ens_name, "svm": "支持向量机(RBF)", "mlp": "神经网络(MLP)"}

    rows_test, rows_val, preds = [], [], {}
    for k, m in models.items():
        pv, pt = m.predict(Xva), m.predict(Xte)
        rows_val.append(metrics(yva, pv, display[k]))
        rows_test.append(metrics(yte, pt, display[k]))
        preds[display[k]] = pt

    # 规则基线
    rule_pred = rul_baseline(df.iloc[te])
    rule_row = metrics(yte, rule_pred, "单因子评价(GB3838)")
    print("规则基线:", rule_row)

    # 图 2-3 四模型 + 基线指标对比
    tb = pd.DataFrame(rows_test + [rule_row])
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    x = np.arange(len(tb))
    ax.bar(x - 0.2, tb["accuracy"], 0.4, label="准确率", color="#1B133C")
    ax.bar(x + 0.2, tb["macro_f1"], 0.4, label="macro-F1", color="#B8651A")
    ax.set_xticks(x); ax.set_xticklabels(tb["model"], rotation=12, fontsize=8)
    ax.set_ylim(0, 1.05); ax.legend(); ax.set_title("四模型与规则基线对比（测试集）")
    fig.tight_layout(); fig.savefig(FIG / "fig_2_3_metrics.png"); plt.close(fig)

    # 图 2-4 最优模型混淆矩阵
    best_key = max(models, key=lambda k: f1_score(yte, preds[display[k]], average="macro"))
    cm = confusion_matrix(yte, preds[display[best_key]], labels=[1, 2, 3, 4, 5, 6])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="YlOrBr")
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels([LABELS[i] for i in range(1, 7)])
    ax.set_yticklabels([LABELS[i] for i in range(1, 7)])
    ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
    for i in range(6):
        for j in range(6):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="#FFFFFF" if cm[i, j] > cm.max() * 0.5 else "#1B133C")
    ax.set_title(f"混淆矩阵：{display[best_key]}")
    fig.colorbar(im, shrink=0.8)
    fig.tight_layout(); fig.savefig(FIG / "fig_2_4_confusion.png"); plt.close(fig)

    # 图 2-5 学习曲线
    sizes, tr_sc, va_sc = learning_curve(models[best_key], Xtr, ytr, cv=3, scoring="f1_macro",
                                         train_sizes=np.linspace(0.1, 1.0, 6), n_jobs=-1)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(sizes, tr_sc.mean(1), "o-", c="#B8651A", label="训练集")
    ax.plot(sizes, va_sc.mean(1), "s-", c="#1B133C", label="交叉验证")
    ax.fill_between(sizes, va_sc.mean(1) - va_sc.std(1), va_sc.mean(1) + va_sc.std(1), alpha=0.15, color="#1B133C")
    ax.set_xlabel("训练样本数"); ax.set_ylabel("macro-F1"); ax.set_title(f"学习曲线：{display[best_key]}")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "fig_2_5_learning.png"); plt.close(fig)

    # 逐类召回（最优模型）
    per_class = classification_report(yte, preds[display[best_key]],
                                      labels=[1, 2, 3, 4, 5, 6],
                                      target_names=[LABELS[i] for i in range(1, 7)],
                                      output_dict=True, zero_division=0)

    joblib.dump(pre, ROOT / "models" / "preprocessor.joblib")
    joblib.dump({"models": models, "display": display, "best": best_key,
                 "features": {"cat": CAT, "num": num}},
                ROOT / "models" / "models.joblib", compress=3)

    M = {
        "splits": {"train": len(tr), "val": len(va), "test": len(te)},
        "n_features": int(Xtr.shape[1]),
        "val": rows_val, "test": rows_test, "rule_baseline": rule_row,
        "cv_macro_f1": {"linear": lr_cv, "ensemble": ens_cv, "svm": svc_cv, "mlp": mlp_cv,
                        "histgb": hgb_cv, "rf": rf_cv},
        "best_params": {"lr": lr_p, "histgb": hgb_p, "rf": rf_p, "svc": svc_p, "mlp": mlp_p},
        "best_model": display[best_key],
        "per_class": per_class,
    }
    (ROOT / "results" / "metrics.json").write_text(
        json.dumps(M, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    md = ["| 模型 | 准确率 | macro-F1 | weighted-F1 | Ⅴ/劣Ⅴ 平均召回 |", "|---|---|---|---|---|"]
    for r in rows_test + [rule_row]:
        md.append(f"| {r['model']} | {r['accuracy']*100:.2f}% | {r['macro_f1']:.4f} | "
                  f"{r['weighted_f1']:.4f} | {r['recall_minority']*100:.2f}% |")
    (ROOT / "results" / "model_table.md").write_text("\n".join(md), encoding="utf-8")

    print(pd.DataFrame(rows_test + [rule_row]).to_string(index=False))
    print("\n逐类（最优模型）:")
    print(pd.DataFrame(per_class).T.round(3).to_string())


if __name__ == "__main__":
    main()
