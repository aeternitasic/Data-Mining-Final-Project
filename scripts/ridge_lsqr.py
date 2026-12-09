# -*- coding: utf-8 -*-
"""低内存岭回归：qlib LinearModel 的扩展，用 lsqr 迭代解替代 SVD 分解。

sklearn Ridge 默认解法的 SVD 在 77 万×158 的矩阵上需要额外约 1GB 内存，
16GB 机器上会 OOM；lsqr 为迭代解法，内存需求低一个数量级。
"""
from sklearn.linear_model import Ridge

from qlib.contrib.model.linear import LinearModel


class RidgeLSQR(LinearModel):
    def __init__(self, alpha=1.0, fit_intercept=False, include_valid=False):
        super().__init__(estimator="ridge", alpha=alpha, fit_intercept=fit_intercept, include_valid=include_valid)

    def _fit(self, X, y, w):
        model = Ridge(alpha=self.alpha, fit_intercept=self.fit_intercept, copy_X=False, solver="lsqr")
        model.fit(X, y, sample_weight=w)
        self.coef_ = model.coef_
        self.intercept_ = model.intercept_
