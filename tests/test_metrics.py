"""
"Regression Evaluation Metrics Example"
from src.evaluation.metrics import regression_metrics

y_true = [100, 150, 200, 120, 180]
y_pred = [110, 140, 180, 130, 190]

print(regression_metrics(y_true, y_pred))

"""
"""
"Classification Evaluation Metrics Example"
from src.evaluation.metrics import classification_metrics

y_true = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0]
y_pred = [1, 0, 0, 1, 1, 0, 1, 0, 0, 0]

y_proba = [0.9, 0.1, 0.4, 0.8, 0.7,
           0.2, 0.85, 0.1, 0.3, 0.2]

results = classification_metrics(y_true, y_pred, y_proba)

for metric, value in results.items():
    print(f"{metric}: {value}")
"""


"Cluster Evaluation Metrics Example"
from src.evaluation.metrics import clustering_metrics

# Two groups of observations
X = [
    [0, 0],
    [0, 1],
    [1, 0],
    [10, 10],
    [10, 11],
    [11, 10]
]

# Clustering algorithm assignments
labels = [0, 0, 0, 1, 1, 1]

results = clustering_metrics(X, labels)

for metric, value in results.items():
    print(f"{metric}: {value}")
