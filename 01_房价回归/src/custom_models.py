# -*- coding: utf-8 -*-
"""自定义估计器（独立模块，保证 joblib 反序列化时类可定位）。

若把类定义在 train.py 的 __main__ 中，pickle 会记录为 __main__.ScaledMLP，
应用端加载模型时会报 AttributeError，因此单独成模块。
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.neural_network import MLPRegressor


class ScaledMLP(BaseEstimator, RegressorMixin):
    """对目标做标准化的 MLP 回归器。

    MLPRegressor 直接用原始 log 总价（均值≈14.8）训练时，输出层偏置要从 0 学到 14.8，
    在小样本 + L2 正则下容易收敛到高方差解（实测测试集 R² = -2.95）。先标准化目标，
    网络只拟合零均值、单位方差的残差结构，配合 L-BFGS 二阶优化即可稳定收敛。
    """

    def __init__(self, hidden_layer_sizes=(128, 64), alpha=1e-4, max_iter=1500,
                 tol=1e-4, random_state=42):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X, y):
        self.mu_, self.sd_ = float(np.mean(y)), float(np.std(y))
        self.net_ = MLPRegressor(hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha,
                                 solver="lbfgs", max_iter=self.max_iter, tol=self.tol,
                                 random_state=self.random_state)
        self.net_.fit(X, (np.asarray(y) - self.mu_) / self.sd_)
        return self

    def predict(self, X):
        return self.net_.predict(X) * self.sd_ + self.mu_
