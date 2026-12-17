"""The four ADR regression models.

Each model = Member 1's preprocessing + one scikit-learn regressor,
joined in a Pipeline so both are fitted together on the training rows only.
"""

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline

from src.preprocessing.pipeline import build_preprocessing_pipeline
from src.regression.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def make_pipeline(model, scale_numeric):
    """Put Member 1's preprocessing in front of a model."""
    preprocess = build_preprocessing_pipeline(
        NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=scale_numeric
    )
    return Pipeline([("preprocess", preprocess), ("regressor", model)])


def get_regression_models():
    """Return {name: untrained pipeline} with default (baseline) settings.

    Linear models need scaled numbers; tree models do not.
    """
    return {
        "Linear Regression": make_pipeline(LinearRegression(), scale_numeric=True),
        "Ridge": make_pipeline(Ridge(), scale_numeric=True),
        "Random Forest": make_pipeline(
            RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            scale_numeric=False,
        ),
        "Gradient Boosting": make_pipeline(
            HistGradientBoostingRegressor(random_state=42), scale_numeric=False
        ),
    }
