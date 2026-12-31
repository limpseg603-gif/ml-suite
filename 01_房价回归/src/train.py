# -*- coding: utf-8 -*-
"""
第 1 题 宁波二手房房价预测 —— 四模型训练、超参数搜索与评估

模型：线性回归(Ridge/ElasticNet) / 集成学习(RandomForest、HistGB) / 支持向量机(SVR) / 神经网络(MLP)
目标：log(总价)，评估时反变换回元，保证 4 个模型在同一尺度下可比。

输出:
    models/preprocessor.joblib   训练集上 fit 的预处理管道
    models/models.joblib         4 个已调参模型 + 元信息
    results/metrics.json         验证集/测试集全部指标、最优超参数
    results/model_table.md       四模型对比表（报告直接用）
    figures/fig_1_5 ... 1_9      评估图

运行: python src/train.py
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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import RandomizedSearchCV, learning_curve
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from scipy.stats import loguniform, randint, uniform

from custom_models import ScaledMLP  # 自定义估计器独立成模块，保证 joblib 可反序列化


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

TARGET = "总价(元)"
CAT = ["户型结构", "建筑类型", "房屋朝向", "建筑结构", "装修情况", "配备电梯",
       "所在区县", "所在街道", "楼层类别"]
NUM = ["建筑面积(㎡)", "室数", "厅数", "厨数", "卫数", "梯数", "户数", "总楼层数",
       "梯数_缺失", "户数_缺失", "房间总数", "卫浴比", "单间面积", "是否复式",
       "有电梯", "梯户比"]
SEED = 42


def load():
    df = pd.read_csv(ROOT / "data" / "clean.csv")
    sp = np.load(ROOT / "data" / "split.npz")
    tr, va, te = sp["train"], sp["val"], sp["test"]
    X, y = df[CAT + NUM], df[TARGET]
    return (X.iloc[tr], y.iloc[tr]), (X.iloc[va], y.iloc[va]), (X.iloc[te], y.iloc[te])


def build_preprocessor(dense: bool = True) -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ("num", StandardScaler(), NUM),
    ], remainder="drop", verbose_feature_names_out=False)


def evaluate(y_true, y_pred, name):
    """y 单位：元"""
    err = y_pred - y_true
    return {
        "model": name,
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred)),
        "MedAE": float(np.median(np.abs(err))),
        "within10pct": float(np.mean(np.abs(err) / y_true <= 0.10)),
        "bias_median": float(np.median(err)),
    }


def search(name, estimator, space, Xtr, ylog, n_iter):
    t0 = time.time()
    rs = RandomizedSearchCV(estimator, space, n_iter=n_iter, cv=5, scoring="neg_root_mean_squared_error",
                            n_jobs=-1, random_state=SEED, refit=True, verbose=0)
    rs.fit(Xtr, ylog)
    print(f"[{name}] best CV-RMSE(log)={-rs.best_score_:.4f} 用时 {time.time()-t0:.1f}s")
    print(f"        params={rs.best_params_}")
    return rs.best_estimator_, rs.best_params_, float(-rs.best_score_)


def main():
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load()
    print("训练/验证/测试:", len(Xtr), len(Xva), len(Xte))

    pre = build_preprocessor().fit(Xtr)
    Xtr_t, Xva_t, Xte_t = pre.transform(Xtr), pre.transform(Xva), pre.transform(Xte)
    feat_names = list(pre.get_feature_names_out())
    ylog = np.log(ytr.values)
    print("编码后特征维度:", Xtr_t.shape[1])

    # ---------------- 1. 线性回归 ----------------
    lin, lin_p, lin_cv = search(
        "线性回归", Ridge(random_state=SEED),
        {"alpha": loguniform(1e-3, 1e2)}, Xtr_t, ylog, n_iter=25)
    # 附：ElasticNet 作为线性族对照
    enet, enet_p, enet_cv = search(
        "ElasticNet", ElasticNet(max_iter=20000, random_state=SEED),
        {"alpha": loguniform(1e-3, 1e1), "l1_ratio": uniform(0.05, 0.95)}, Xtr_t, ylog, n_iter=25)

    # ---------------- 2. 集成学习 ----------------
    rf, rf_p, rf_cv = search(
        "随机森林", RandomForestRegressor(random_state=SEED, n_jobs=1),
        {"n_estimators": randint(300, 700), "max_depth": randint(8, 26),
         "min_samples_leaf": randint(1, 6), "max_features": uniform(0.2, 0.7)},
        Xtr_t, ylog, n_iter=25)
    hgb, hgb_p, hgb_cv = search(
        "直方图梯度提升", HistGradientBoostingRegressor(random_state=SEED),
        {"learning_rate": loguniform(0.02, 0.3), "max_iter": randint(200, 700),
         "max_leaf_nodes": randint(15, 63), "l2_regularization": loguniform(1e-3, 10)},
        Xtr_t, ylog, n_iter=25)

    # ---------------- 3. 支持向量机 ----------------
    svr, svr_p, svr_cv = search(
        "支持向量机", SVR(kernel="rbf"),
        {"C": loguniform(1e0, 1e3), "epsilon": loguniform(1e-3, 0.2),
         "gamma": loguniform(1e-4, 1e-1)}, Xtr_t, ylog, n_iter=30)

    # ---------------- 4. 神经网络 ----------------
    mlp, mlp_p, mlp_cv = search(
        "神经网络", ScaledMLP(),
        {"hidden_layer_sizes": [(64, 32), (128,), (128, 64), (256, 128), (128, 64, 32)],
         "alpha": loguniform(1e-6, 1e-2), "tol": [1e-5, 1e-4]},
        Xtr_t, ylog, n_iter=20)

    # 集成学习择优：RF 与 HGB 取 CV 更好者上表，另一个进附录
    if hgb_cv < rf_cv:
        ens, ens_name, ens_p, ens_cv = hgb, "集成学习(HistGB)", hgb_p, hgb_cv
        ens_alt = ("随机森林", rf_cv)
    else:
        ens, ens_name, ens_p, ens_cv = rf, "集成学习(随机森林)", rf_p, rf_cv
        ens_alt = ("HistGB", hgb_cv)

    models = {
        "linear": (lin, {}), "linear_alt": (enet, {}),
        "ensemble": (ens, {}), "ensemble_alt": (hgb if ens is rf else rf, {}),
        "svm": (svr, {}), "mlp": (mlp, {}),
    }
    display = {"linear": "线性回归(Ridge)", "ensemble": ens_name, "svm": "支持向量机(SVR)",
               "mlp": "神经网络(MLP)"}

    rows_val, rows_test, preds = [], [], {}
    for k in ["linear", "ensemble", "svm", "mlp"]:
        m = models[k][0]
        pv = np.exp(m.predict(Xva_t))
        pt = np.exp(m.predict(Xte_t))
        rows_val.append(evaluate(yva.values, pv, display[k]))
        rows_test.append(evaluate(yte.values, pt, display[k]))
        preds[display[k]] = pt

    # 线性族对照（ElasticNet）
    alt_rows = [
        dict(model="ElasticNet(线性族对照)", **{k: v for k, v in evaluate(
            yte.values, np.exp(enet.predict(Xte_t)), "").items() if k != "model"}),
        dict(model="HistGB(集成族对照)", **{k: v for k, v in evaluate(
            yte.values, np.exp(hgb.predict(Xte_t)), "").items() if k != "model"}),
    ]

    # ---------------- 消融：泄漏字段的影响 ----------------
    # 在对数空间，总价 = 单价 x 建筑面积 是精确线性关系：
    #   log(总价) = log(单价) + log(建筑面积)
    # 因此把 单价 放进特征后模型可 100% 反解标签，R² 逼近 1.0 —— 这就是"泄漏"的数学本质。
    from sklearn.model_selection import train_test_split
    cl = pd.read_csv(ROOT / "data" / "clean.csv")
    cl["单价"] = cl[TARGET] / cl["建筑面积(㎡)"]
    ylog_all = np.log(cl[TARGET].values)

    def r2_leak(cols):
        Xa = cl[cols].copy()
        for c in cols:
            Xa[c] = np.log(Xa[c])                     # 对数特征
        Xa = StandardScaler().fit_transform(Xa)
        Xa_tr, Xa_te, ya_tr, ya_te = train_test_split(
            Xa, ylog_all, test_size=0.3, random_state=SEED)
        m = Ridge(alpha=0.4).fit(Xa_tr, ya_tr)
        return float(r2_score(ya_te, m.predict(Xa_te)))

    ablation = {
        "仅 log(建筑面积)": r2_leak(["建筑面积(㎡)"]),
        "log(建筑面积)+log(单价)（含泄漏）": r2_leak(["建筑面积(㎡)", "单价"]),
        "本方案主模型（无泄漏）": max(r["R2"] for r in rows_test),
    }
    print("泄漏消融 R²:", ablation)

    # ---------------- 图 1-5 预测 vs 真实 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, (k, name) in zip(axes.ravel(), display.items()):
        pt = preds[name] / 1e4
        ax.scatter(yte / 1e4, pt, s=8, alpha=0.5, c="#B8651A")
        lim = [0, max(yte.max(), pt.max()) / 1e4 * 1.02]
        ax.plot(lim, lim, "--", c="#1B133C", lw=1)
        ax.set_xlim(lim); ax.set_ylim(lim)
        r2 = r2_score(yte, preds[name])
        ax.set_title(f"{name}  R²={r2:.3f}")
        ax.set_xlabel("真实总价（万元）"); ax.set_ylabel("预测总价（万元）")
    fig.suptitle("测试集：预测值与真实值对比")
    fig.tight_layout(); fig.savefig(FIG / "fig_1_5_pred_vs_true.png"); plt.close(fig)

    # ---------------- 图 1-6 指标对比 ----------------
    tb = pd.DataFrame(rows_test)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, col, title, label in zip(
            axes, ["R2", "RMSE", "MAE"],
            ["R²（越高越好）", "RMSE（越低越好）", "MAE（越低越好）"],
            ["R²", "RMSE（万元）", "MAE（万元）"]):
        vals = tb[col].values / (1 if col == "R2" else 1e4)
        bars = ax.bar(tb["model"], vals, color=["#8C8C8C", "#B8651A", "#1B133C", "#3E7C59"])
        ax.set_title(title)
        ax.set_ylabel(label)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}" if col == "R2" else f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7)
        plt.setp(ax.get_xticklabels(), rotation=18, ha="right", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_1_6_metrics.png"); plt.close(fig)

    # ---------------- 图 1-7 特征重要性（排列重要性，适用于任意模型） ----------------
    pi = permutation_importance(ens, Xte_t, np.log(yte.values), n_repeats=10,
                               random_state=SEED, scoring="neg_root_mean_squared_error",
                               n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=feat_names).sort_values(ascending=False)
    top = imp[:18][::-1]
    fig, ax = plt.subplots(figsize=(7, 5.4))
    ax.barh(top.index, top.values, color="#B8651A")
    ax.set_xlabel("排列重要性（RMSE 增量）"); ax.set_title("集成模型特征重要性 Top 18")
    fig.tight_layout(); fig.savefig(FIG / "fig_1_7_importance.png"); plt.close(fig)
    importance = imp[:20].round(5).to_dict()

    # ---------------- 图 1-8 残差 ----------------
    best_key = max(["linear", "ensemble", "svm", "mlp"], key=lambda k: r2_score(yte, preds[display[k]]))
    best_pred = preds[display[best_key]]
    resid = (best_pred - yte.values) / 1e4
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(resid, bins=40, color="#1B133C", alpha=0.85)
    ax[0].axvline(0, c="#B8651A", ls="--")
    ax[0].set_xlabel("残差（万元）"); ax[0].set_title(f"{display[best_key]} 残差分布")
    ax[1].scatter(best_pred / 1e4, resid, s=8, alpha=0.5, c="#B8651A")
    ax[1].axhline(0, c="#1B133C", ls="--")
    ax[1].set_xlabel("预测总价（万元）"); ax[1].set_ylabel("残差（万元）"); ax[1].set_title("残差-预测值")
    fig.tight_layout(); fig.savefig(FIG / "fig_1_8_residual.png"); plt.close(fig)

    # ---------------- 图 1-9 学习曲线 ----------------
    est = {"linear": lin, "ensemble": ens, "svm": svr, "mlp": mlp}[best_key]
    sizes, tr_sc, va_sc = learning_curve(
        est, Xtr_t, ylog, cv=5, scoring="neg_root_mean_squared_error",
        train_sizes=np.linspace(0.15, 1.0, 7), n_jobs=-1, random_state=SEED)
    fig, ax = plt.subplots(figsize=(6.2, 4))
    ax.plot(sizes, -tr_sc.mean(1), "o-", c="#B8651A", label="训练集")
    ax.fill_between(sizes, -tr_sc.mean(1) - tr_sc.std(1), -tr_sc.mean(1) + tr_sc.std(1), alpha=0.15, color="#B8651A")
    ax.plot(sizes, -va_sc.mean(1), "s-", c="#1B133C", label="交叉验证")
    ax.fill_between(sizes, -va_sc.mean(1) - va_sc.std(1), -va_sc.mean(1) + va_sc.std(1), alpha=0.15, color="#1B133C")
    ax.set_xlabel("训练样本数"); ax.set_ylabel("RMSE(log 总价)"); ax.set_title(f"学习曲线：{display[best_key]}")
    ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "fig_1_9_learning_curve.png"); plt.close(fig)

    # ---------------- 保存 ----------------
    joblib.dump(pre, ROOT / "models" / "preprocessor.joblib")
    joblib.dump({"models": {k: v[0] for k, v in models.items()},
                 "display": display, "best": best_key,
                 "features": {"cat": CAT, "num": NUM}},
                ROOT / "models" / "models.joblib", compress=3)

    metrics = {
        "n_features": int(Xtr_t.shape[1]),
        "splits": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)},
        "val": rows_val, "test": rows_test, "test_alt": alt_rows,
        "cv_rmse_log": {"linear": lin_cv, "ensemble": ens_cv, "svm": svr_cv, "mlp": mlp_cv,
                        "elasticnet": enet_cv, "histgb": hgb_cv, "rf": rf_cv},
        "best_params": {"linear_ridge": lin_p, "elasticnet": enet_p,
                        "random_forest": rf_p, "histgb": hgb_p, "svr": svr_p,
                        "mlp": mlp_p},
        "best_model": display[best_key],
        "ablation_leak": ablation,
        "importance_top": importance,
    }
    (ROOT / "results" / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # ---------------- 报告用 Markdown 表 ----------------
    def fmt(r):
        return (f"| {r['model']} | {r['R2']:.4f} | {r['RMSE']/1e4:.2f} | {r['MAE']/1e4:.2f} | "
                f"{r['MAPE']*100:.2f}% | {r['within10pct']*100:.1f}% |")
    md = ["| 模型 | R² | RMSE（万元） | MAE（万元） | MAPE | 误差≤10% 占比 |",
          "|---|---|---|---|---|---|"]
    md += [fmt(r) for r in rows_test]
    md += ["", "**线性族/集成族对照（测试集）**", "",
           "| 模型 | R² | RMSE（万元） | MAE（万元） | MAPE | 误差≤10% 占比 |", "|---|---|---|---|---|---|"]
    md += [fmt(r) for r in alt_rows]
    md += ["", "**泄漏消融实验（同一 7:3 划分，R²）**", "",
           "| 特征组合 | R² |", "|---|---|"]
    for k, v in ablation.items():
        md.append(f"| {k} | {v:.4f} |")
    md += ["", "> 加入 `单价` 后 R² 逼近 1.0，说明其与目标存在确定性函数关系；"
               "真实业务中新上架房源的单价同样未知，故必须剔除。"]
    (ROOT / "results" / "model_table.md").write_text("\n".join(md), encoding="utf-8")

    print("\n=== 测试集结果 ===")
    print(pd.DataFrame(rows_test).to_string(index=False))
    print("\n泄漏消融:", ablation)


if __name__ == "__main__":
    main()
