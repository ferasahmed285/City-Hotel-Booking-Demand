"""Regression model factories for ADR (Member 2)."""

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

from src.preprocessing.pipeline import build_preprocessing_pipeline
from src.regression.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES


def make_pipeline(estimator, *, scale_numeric):
    """Wrap one regressor with Member 1's preprocessing."""
    preprocess = build_preprocessing_pipeline(
        NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=scale_numeric
    )
    return Pipeline(steps=[("preprocess", preprocess), ("regressor", estimator)])


def get_regression_models():
    """Return name -> unfitted pipeline, default (untuned) settings."""
    return {
        "Linear Regression": make_pipeline(LinearRegression(), scale_numeric=True),
        "Ridge": make_pipeline(Ridge(), scale_numeric=True),
        "Random Forest": make_pipeline(RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1), scale_numeric=False),
        "Gradient Boosting": make_pipeline(HistGradientBoostingRegressor(random_state=42), scale_numeric=False),
    }