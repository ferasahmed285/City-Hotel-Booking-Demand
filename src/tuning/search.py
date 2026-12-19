
import pandas as pd

from sklearn.model_selection import GridSearchCV

from src.tuning.cv import get_cv


def tune(
    #A pipeline puts these steps together so preprocessing is fitted correctly inside each CV training fold. 
    #This helps prevent data leakage.
    pipeline,
    search_space,
    task,
    X_train,
    y_train,
    random_state=42,
    n_splits=5,
    scoring=None,
    n_jobs=1
):
    """
    Perform hyperparameter tuning using GridSearchCV.

    Parameters
    ----------
    pipeline : sklearn Pipeline
        Complete preprocessing and model pipeline.

    search_space : dict
        Hyperparameter combinations to evaluate.

    task : str
        'classification' or 'regression'.

    X_train : array-like or DataFrame
        Training features only.

    y_train : array-like or Series
        Training targets only.

    Returns
    -------
    best_pipeline
    best_params
    results_table
    """

    task = task.lower()

    if task not in ["classification", "regression"]:
        raise ValueError(
            "Task must be 'classification' or 'regression'."
        )

    # Select the appropriate CV strategy
    cv = get_cv(
        task=task,
        random_state=random_state,
        n_splits=n_splits
    )

    # Select default optimization metric
    if scoring is None:
        if task == "classification":
            scoring = "f1"
        else:
            scoring = "neg_root_mean_squared_error"

    # Configure GridSearchCV
    grid_search = GridSearchCV(
        #pipeline that will be trained
        estimator=pipeline,
        #hyperparameter combinations to evaluate
        param_grid=search_space,
        scoring=scoring,
        cv=cv,
        #jobs that can be run in parallel; -1 uses all available cores
        n_jobs=n_jobs,
        #Limits how many jobs are dispatched ahead of execution, helping control resource usage.
        pre_dispatch=1,
        #Retrains the best configuration on all the supplied training data.
        refit=True,
        #Also records training scores, allowing us to compare training and validation performance.
        return_train_score=True
    )

    # Fit using training data only
    grid_search.fit(X_train, y_train)

    # Extract results
    results_table = pd.DataFrame(
        grid_search.cv_results_
    )

    results_table = results_table[
        [
            "params",
            "mean_test_score",
            "std_test_score",
            "rank_test_score",
            "mean_fit_time"
        ]
    ]

    results_table = results_table.sort_values(
        by="rank_test_score"
    ).reset_index(drop=True)

    return (
        grid_search.best_estimator_,
        grid_search.best_params_,
        results_table
    )
