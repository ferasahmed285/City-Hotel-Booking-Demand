# Member 3 — Classification (M2)

## Objective and prediction point

The task predicts `IsCanceled` (`1` = canceled, `0` = not canceled) when the
hotel receives a booking. The point-in-time feature list and leakage decisions
are the same as the M1 analysis in
[`MEMBER3_CLASSIFICATION_M1.md`](MEMBER3_CLASSIFICATION_M1.md). `ReservationStatus`
and `ReservationStatusDate`, along with fields that can change after booking,
are excluded. All imputing, encoding, and scaling are fitted inside model
pipelines on training folds only.

## Experiment protocol

All experiments use the shared seed-42 70/15/15 split. Hyperparameters are
selected using positive-class F1 with three-fold stratified cross-validation
on training rows. The validation partition is used to compare tuned models
and select the provisional classifier by validation F1 (validation ROC-AUC is
the tie-break). The test partition is held until model selection is recorded,
then evaluated once for the final comparison. The runner refuses to overwrite
an existing final test-results file.

The four model families are KNN, Random Forest, Linear SVM, and an RBF-kernel
SVM experiment. Random Forest and Linear SVM use the full training partition
for CV and refitting. KNN's search uses a reproducible, stratified sample of
10,000 training rows, then refits its best configuration on all training rows.
RBF SVM uses a reproducible stratified sample of 4,000 rows for both search
and refitting because kernel SVM training scales quadratically.

Search spaces are defined in `src/classification/tuning.py` and are also
written to `outputs/classification/m2_search_spaces.json`. CV candidate
results, validation comparisons, and final test metrics are written under
`outputs/classification/`. The selected fitted pipeline is saved under
`artifacts/classification/` and in the shared application location
`artifacts/models/classification_random_forest_tuned.joblib`, with a sidecar
that records the feature contract and selection metadata. Generated models
and outputs are excluded from Git/ZIP.

The shared CLI accepts `python main.py tune --task classification --model all`
to run this four-model protocol. The selected pipeline is then available to
`python main.py predict --task classification`, and the shared app surfaces
read the saved CV and comparison tables. Once final test metrics exist, both
the M2 tuner and the shared evaluation command refuse to re-open test rows;
the latter displays the saved comparison instead.

| Model | Parameters searched | CV budget |
|---|---|---:|
| KNN | `n_neighbors`: 3, 5, 9, 15; `weights`: uniform, distance | 6 candidates × 3 folds |
| Random Forest | `n_estimators`: 100, 200; `max_depth`: None, 20; `min_samples_leaf`: 1, 3; `max_features`: sqrt, 0.7 | 4 candidates × 3 folds |
| Linear SVM | `C`: 0.05, 0.2, 1, 5; `class_weight`: None, balanced | 6 candidates × 3 folds |
| RBF SVM | `C`: 0.5, 1, 5; `gamma`: scale, 0.01, 0.001; `class_weight`: None, balanced | 4 candidates × 3 folds |

## Results

The experiment ran in the existing `.venv` (Python 3.14.10), using the team's
shared 79,330-row H2 dataset and seed-42 70/15/15 split. All reported
validation and test metrics below came from the generated experiment files.
The held-out test partition was evaluated once, after validation-based model
selection. The Python 3.15.2 environment could not load SciPy's `_propack`
binary because of the machine's Windows Application Control policy, so the
measured run used the working Python 3.14.10 environment. The team should
confirm the shared application runtime on the project-standard Python version.

### Cross-validation and validation comparison

Source: `outputs/classification/m2_validation_comparison.csv` and
`outputs/classification/m2_cv_results.csv`.

| Stage | Model | Best CV F1 ± SD | Validation accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | KNN | — | 0.8000 | 0.7847 | 0.7243 | 0.7533 | 0.8752 | 0.8359 |
| Tuned | KNN | 0.7162 ± 0.0073 | 0.8299 | 0.8367 | 0.7413 | 0.7861 | 0.9087 | 0.9001 |
| Baseline | Random Forest | — | 0.8530 | 0.8636 | 0.7736 | 0.8161 | 0.9351 | 0.9257 |
| Tuned | Random Forest | 0.8113 ± 0.0019 | 0.8536 | 0.8527 | 0.7891 | **0.8197** | **0.9381** | **0.9283** |
| Baseline | Linear SVM | — | 0.7786 | 0.8156 | 0.6135 | 0.7003 | 0.8762 | 0.8574 |
| Tuned | Linear SVM | 0.7345 ± 0.0016 | 0.7809 | 0.7529 | 0.7150 | 0.7335 | 0.8771 | 0.8558 |
| Baseline | RBF SVM | — | 0.7842 | 0.8967 | 0.5517 | 0.6831 | 0.8694 | 0.8612 |
| Tuned | RBF SVM | 0.6491 ± 0.0195 | 0.7734 | 0.9476 | 0.4897 | 0.6457 | 0.8651 | 0.8570 |

The tuned Random Forest gave the highest validation F1 and ROC-AUC. Tuning
improved validation F1 for KNN, Random Forest, and Linear SVM; the sampled RBF
SVM result was lower than its baseline, so it is retained as a documented
kernel comparison and is not selected. Fit/search times and the full candidate
CV scores are in the CSV outputs.

Best configurations selected by CV F1:

| Model | Best configuration |
|---|---|
| KNN | `n_neighbors=15`, `weights=distance` |
| Random Forest | `n_estimators=200`, `max_features=0.7`, `max_depth=None`, `min_samples_leaf=1` |
| Linear SVM | `C=1.0`, `class_weight=balanced` |
| RBF SVM | `C=0.5`, `gamma=scale`, `class_weight=None` |

Training and search times from this run (seconds):

| Model | Baseline fit | Tuning search | Tuned fit |
|---|---:|---:|---:|
| KNN | 0.25 | 9.15 | 0.17 |
| Random Forest | 15.32 | 131.99 | 91.70 |
| Linear SVM | 1.50 | 29.29 | 3.24 |
| RBF SVM | 0.49 | 5.25 | 0.49 |

### Final test comparison

Source: `outputs/classification/m2_final_test_metrics.csv`. The selected model
was chosen before this one-time test evaluation using validation F1.

| Stage | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | KNN | 0.7923 | 0.7676 | 0.7203 | 0.7432 | 0.8724 | 0.8310 | 5,851 | 1,083 | 1,389 | 3,577 |
| Tuned | KNN | 0.8250 | 0.8244 | 0.7376 | 0.7786 | 0.9085 | 0.8964 | 6,154 | 780 | 1,303 | 3,663 |
| Baseline | Random Forest | 0.8490 | 0.8520 | 0.7723 | 0.8102 | 0.9351 | 0.9238 | 6,268 | 666 | 1,131 | 3,835 |
| Tuned | Random Forest | **0.8529** | 0.8436 | **0.7948** | **0.8185** | **0.9389** | **0.9279** | 6,202 | 732 | **1,019** | **3,947** |
| Baseline | Linear SVM | 0.7792 | 0.8085 | 0.6172 | 0.7000 | 0.8741 | 0.8494 | 6,208 | 726 | 1,901 | 3,065 |
| Tuned | Linear SVM | 0.7783 | 0.7432 | 0.7163 | 0.7295 | 0.8746 | 0.8479 | 5,705 | 1,229 | 1,409 | 3,557 |
| Baseline | RBF SVM | 0.7851 | 0.8969 | 0.5481 | 0.6804 | 0.8654 | 0.8569 | 6,621 | 313 | 2,244 | 2,722 |
| Tuned | RBF SVM | 0.7727 | **0.9421** | 0.4851 | 0.6404 | 0.8618 | 0.8533 | 6,786 | **148** | 2,557 | 2,409 |

### Model selection and interpretation

The selected classifier is the tuned Random Forest, chosen by validation F1
(0.8197; ROC-AUC 0.9381). On the one-time test evaluation it achieved F1
0.8185, ROC-AUC 0.9389, and recall 0.7948. Its test confusion matrix is
TN=6,202, FP=732, FN=1,019, TP=3,947. F1 balances cancellation precision and
recall; recall is also important because false negatives are canceled
bookings missed by the model. The test results are final and were not used to
change the selected model or parameters. Compared with the baseline Random
Forest, tuning raised test F1 from 0.8102 to 0.8185 and recall from 0.7723 to
0.7948, with precision decreasing from 0.8520 to 0.8436. The tuned RBF SVM
had higher precision (0.9421) but lower recall (0.4851), so it missed many
more canceled bookings at the default decision rule.

## Saved model and prediction interface

After tuning, `artifacts/classification/cancellation_model.joblib` contains the
selected fitted preprocessing/model pipeline. `src/classification/predict.py`
loads this artifact for a new booking and does not retrain. The command-line
interface accepts one JSON booking containing the feature columns documented
in `src/classification/features.py`:

```powershell
python -m src.classification.predict --input docs\examples\classification_booking_input.json
```

The classification inference function is ready for the application shell to
call. The example command was smoke-run with the synthetic JSON in
`docs/examples/classification_booking_input.json`; it loaded the saved Random
Forest and returned a `Not canceled` label with score 0.47. This synthetic
prediction is only an inference smoke check, not an evaluation result. The
team application owner can call `predict_booking` from the shared prediction
page. The same module also prompts for the 21 booking fields interactively
when run without `--input`, providing a standalone CLI prediction interface.
