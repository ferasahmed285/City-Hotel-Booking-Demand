
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge

from src.tuning.cv import get_cv
from src.tuning.search import tune


def test_classification_tuning():

    # Load toy classification dataset
    X, y = load_breast_cancer(return_X_y=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Build pipeline
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000))
    ])

    # Hyperparameter search space
    search_space = {
        "model__C": [0.1, 1, 10]
    }

    best_model, best_params, results = tune(
        pipeline=pipeline,
        search_space=search_space,
        task="classification",
        X_train=X_train,
        y_train=y_train,
        random_state=42,
        n_splits=5
    )

    assert best_model is not None
    assert "model__C" in best_params
    assert len(results) == 3

    print("\nCLASSIFICATION RESULTS")
    print("Best parameters:", best_params)
    print(results)


def test_regression_tuning():

    # Load toy regression dataset
    X, y = load_diabetes(return_X_y=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Build pipeline
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge())
    ])

    # Hyperparameter search space
    search_space = {
        "model__alpha": [0.01, 0.1, 1, 10]
    }

    best_model, best_params, results = tune(
        pipeline=pipeline,
        search_space=search_space,
        task="regression",
        X_train=X_train,
        y_train=y_train,
        random_state=42,
        n_splits=5
    )

    assert best_model is not None
    assert "model__alpha" in best_params
    assert len(results) == 4

    print("\nREGRESSION RESULTS")
    print("Best parameters:", best_params)
    print(results)


def test_cv_selection():

    classification_cv = get_cv("classification")

    regression_cv = get_cv("regression")

    from sklearn.model_selection import StratifiedKFold, KFold

    assert isinstance(classification_cv, StratifiedKFold)
    assert isinstance(regression_cv, KFold)
