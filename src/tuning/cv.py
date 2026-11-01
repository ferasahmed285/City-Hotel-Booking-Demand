
from sklearn.model_selection import KFold, StratifiedKFold


def get_cv(task, random_state=42, n_splits=5):
    """
    Return the appropriate cross-validation strategy.

    Parameters
    ----------
    task : str
        Either 'classification' or 'regression'.

    random_state : int
        Seed for reproducibility.

    n_splits : int
        Number of cross-validation folds.

    Returns
    -------
    sklearn CV splitter
    """

    task = task.lower()

    if task == "classification":
        return StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state
        )

    elif task == "regression":
        return KFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state
        )

    else:
        raise ValueError(
            "Task must be 'classification' or 'regression'."
        )
