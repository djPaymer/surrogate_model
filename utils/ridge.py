"""Polynomial ridge regressor for filter surrogates."""
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures


def polynomial(degree, alpha):
    return make_pipeline(PolynomialFeatures(degree, include_bias=False), Ridge(alpha=alpha, solver="cholesky"))
