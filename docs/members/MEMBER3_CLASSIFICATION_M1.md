# Member 3 — Classification (M1)

## Prediction point and leakage audit

The prediction is made **when the hotel receives the booking**, using only
information available at that time. `IsCanceled` is the binary target (`1` =
canceled, `0` = not canceled). The experiment uses the City Hotel H2 data and
the team's persisted seed-42 split.

The input list is recorded in `src/classification/features.py`. It contains
booking lead time, arrival date, stay length, party size, meal, country, market
segment, distribution channel, repeat-guest history, prior cancellation and
booking counts, reserved room type, deposit type, agent, and customer type.
Missing numeric values are median-imputed; missing categories are assigned an
explicit missing category. Categorical fields are one-hot encoded, unknown
validation categories are ignored, and numeric fields are standardized. Every
data-dependent transform sits inside each model pipeline and is fitted on the
training rows only.

The following columns are excluded from this booking-time prediction:

| Column | Reason |
|---|---|
| `ReservationStatus` | Direct target leakage: the data confirms `IsCanceled = 1` exactly for `Canceled` or `No-Show` status. |
| `ReservationStatusDate` | Date of the final status event; unavailable when the booking is created. |
| `AssignedRoomType` | Room assignment can happen after reservation. |
| `BookingChanges` | Counts changes made after the initial reservation. |
| `DaysInWaitingList` | Measures time spent waiting after the request. |
| `ADR` | Excluded conservatively because the recorded rate may be finalized or updated later. |
| `RequiredCarParkingSpaces`, `TotalOfSpecialRequests` | May be added or changed after the initial booking. |
| `Company` | 75,641 of 79,330 values are missing (95.3%); omitted from this first baseline. |

`Agent` is retained because it is a booking channel identifier available at
creation; missing values are represented explicitly. Duplicate rows are
reported by the data loader and are not dropped. The shared seed-42 split is
group-aware: exact duplicate rows are assigned to the same partition,
preserving all source records while preventing duplicate overlap between
training, validation, and test.

## Data overview

H2 has 79,330 bookings. The target has 46,228 non-canceled records (58.27%)
and 33,102 canceled records (41.73%), so the classes are moderately imbalanced
but neither class is rare. The input categorical fields have varied
cardinality; `Country` and `Agent` are the highest-cardinality retained
categories and are handled by one-hot encoding. The selected features include
missing values in `Children`, `Country`, and `Agent`; the pipeline handles
these without removing rows. (The data summary reports 4, 24, and 8,131 missing
values respectively.)

Retained categorical cardinalities are:

| Feature | Distinct values |
|---|---:|
| `ArrivalDateMonth` | 12 |
| `Meal` | 4 |
| `Country` | 166 |
| `MarketSegment` | 8 |
| `DistributionChannel` | 5 |
| `ReservedRoomType` | 8 |
| `DepositType` | 3 |
| `Agent` | 223 |
| `CustomerType` | 4 |

## M1 baseline protocol

The implementation compares three untuned models: 5-nearest neighbors,
Random Forest (200 trees), and a linear Support Vector Machine. These are
initial baseline settings, not hyperparameter-search results. All use the
same feature set, train rows, validation rows, and preprocessing contract.
The 70/15/15 split is loaded from `artifacts/splits/split_seed42.npz`; this M1
runner fits on train, reports validation accuracy, precision, recall, F1,
ROC-AUC, and the confusion matrix, and does not read the test indices.

Run from the project root after installing `requirements.txt` and creating the
shared split:

```powershell
python -m src.classification.baseline
```

The command saves `outputs/classification/m1_validation_metrics.csv` and
`outputs/classification/m1_eda_and_matrices.json`. The M2 tuned comparison,
model selection, one-time test evaluation, and inference artifact are reported
in [`MEMBER3_CLASSIFICATION_M2.md`](MEMBER3_CLASSIFICATION_M2.md).

## Results

The grouped-split rerun completed on the 11,735-row validation set. The table reports
the measured results; fit times are from the recorded run and may vary by
machine. This successful run used the existing `.venv` environment (Python
3.14.10); the separate Python 3.15.2 environment is currently blocked from
loading SciPy's `_propack` binary by Windows Application Control.

| Model | Fit time (s) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 16.62 | 0.8190 | 0.8162 | 0.7289 | **0.7701** | **0.9037** |
| KNN | 0.27 | 0.7519 | 0.7218 | 0.6564 | 0.6876 | 0.8111 |
| Linear SVM | 1.34 | 0.7722 | 0.8026 | 0.5999 | 0.6866 | 0.8628 |

Random Forest had the highest validation F1 and ROC-AUC among these three
untuned baselines, so it is the provisional M1 leader. KNN achieved higher
recall than Linear SVM, while Linear SVM had higher precision. This comparison
is preliminary: no hyperparameter search was run, and the held-out test set
was not evaluated.

Confusion matrices use rows for actual labels `[0, 1]` and columns for
predicted labels `[0, 1]` (1 = canceled):

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Random Forest | 5,969 | 885 | 1,205 | 3,676 |
| KNN | 5,619 | 1,235 | 1,677 | 3,204 |
| Linear SVM | 6,134 | 720 | 1,953 | 2,928 |
