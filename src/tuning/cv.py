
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
#.lower() converts all letters to lowercase.
    task = task.lower()

    if task == "classification":
        #divides the dataset while trying to preserve the proportion of each class.
        #needed because the dataset is imbalanced, and we want each fold to have a similar distribution of canceled and non-canceled bookings.
        return StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state
        )

    elif task == "regression":
        #divides the dataset into k folds without considering the target variable's distribution.
        #proportions won't affect results.
        return KFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state
        )

    else:
        raise ValueError(
            "Task must be 'classification' or 'regression'."
        )
