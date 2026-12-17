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

All experiments use the shared seed-42 **grouped** split (55,243 train,
11,735 validation, 12,352 test). Rows with identical full-record hashes are
kept in the same partition, so exact duplicate bookings cannot cross between
train, validation, and test; all 79,330 source rows remain in use.
Hyperparameters are selected using positive-class F1 with three-fold
stratified cross-validation on training rows. The validation partition is
used to compare tuned models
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

The experiment was rerun on 17 December 2026 in `.venv` (Python 3.14.10),
using the shared 79,330-row H2 dataset and the grouped seed-42 split. All
reported values below are from the regenerated experiment files. The held-out
test partition was evaluated once, after validation-based model selection.
The previous random-split results are preserved locally under
`outputs/classification/pre_grouped_split_20261217/` and are not used in these
tables.

### Cross-validation and validation comparison

Source: `outputs/classification/m2_validation_comparison.csv` and
`outputs/classification/m2_cv_results.csv`.

| Stage | Model | Best CV F1 ± SD | Validation accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | KNN | — | 0.7519 | 0.7218 | 0.6564 | 0.6876 | 0.8111 | 0.7678 |
| Tuned | KNN | 0.7255 ± 0.0098 | 0.7720 | 0.7568 | 0.6656 | 0.7083 | 0.8297 | 0.8097 |
| Baseline | Random Forest | — | 0.8190 | 0.8162 | 0.7289 | 0.7701 | 0.9037 | 0.8857 |
| Tuned | Random Forest | 0.8137 ± 0.0029 | 0.8219 | 0.8060 | 0.7531 | **0.7786** | **0.9113** | **0.8945** |
| Baseline | Linear SVM | — | 0.7722 | 0.8026 | 0.5999 | 0.6866 | 0.8628 | 0.8446 |
| Tuned | Linear SVM | 0.7316 ± 0.0014 | 0.7693 | 0.7291 | 0.7087 | 0.7188 | 0.8641 | 0.8439 |
| Baseline | RBF SVM | — | 0.7809 | 0.8782 | 0.5495 | 0.6760 | 0.8617 | 0.8500 |
| Tuned | RBF SVM | 0.6366 ± 0.0341 | 0.7775 | 0.9406 | 0.4964 | 0.6499 | 0.8591 | 0.8494 |

The tuned Random Forest gave the highest validation F1 and ROC-AUC. Tuning
improved validation F1 for KNN, Random Forest, and Linear SVM; the sampled RBF
SVM result was lower than its baseline, so it is retained as a documented
kernel comparison and is not selected. Fit/search times and the full candidate
CV scores are in the CSV outputs.

Best configurations selected by CV F1:

| Model | Best configuration |
|---|---|
| KNN | `n_neighbors=9`, `weights=distance` |
| Random Forest | `n_estimators=200`, `max_features=0.7`, `max_depth=None`, `min_samples_leaf=1` |
| Linear SVM | `C=1.0`, `class_weight=balanced` |
| RBF SVM | `C=0.5`, `gamma=scale`, `class_weight=None` |

Training and search times from this run (seconds):

| Model | Baseline fit | Tuning search | Tuned fit |
|---|---:|---:|---:|
| KNN | 0.27 | 10.29 | 0.18 |
| Random Forest | 16.62 | 111.10 | 36.73 |
| Linear SVM | 1.34 | 11.33 | 1.27 |
| RBF SVM | 0.53 | 5.23 | 0.53 |

### Final test comparison

Source: `outputs/classification/m2_final_test_metrics.csv`. The selected model
was chosen before this one-time test evaluation using validation F1.

| Stage | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | KNN | 0.7712 | 0.7502 | 0.6970 | 0.7226 | 0.8486 | 0.8030 | 5,845 | 1,226 | 1,600 | 3,681 |
| Tuned | KNN | 0.7923 | 0.7779 | 0.7198 | 0.7477 | 0.8609 | 0.8344 | 5,986 | 1,085 | 1,480 | 3,801 |
| Baseline | Random Forest | 0.8192 | 0.8175 | 0.7430 | 0.7785 | 0.9083 | 0.8840 | 6,195 | 876 | 1,357 | 3,924 |
| Tuned | Random Forest | **0.8235** | 0.8065 | **0.7726** | **0.7892** | **0.9157** | **0.8998** | 6,092 | 979 | **1,201** | **4,080** |
| Baseline | Linear SVM | 0.7876 | 0.8215 | 0.6431 | 0.7214 | 0.8844 | 0.8693 | 6,333 | 738 | 1,885 | 3,396 |
| Tuned | Linear SVM | 0.7905 | 0.7578 | 0.7495 | 0.7536 | 0.8857 | 0.8680 | 5,806 | 1,265 | 1,323 | 3,958 |
| Baseline | RBF SVM | 0.7923 | 0.8929 | 0.5844 | 0.7064 | 0.8769 | 0.8723 | 6,701 | 370 | 2,195 | 3,086 |
| Tuned | RBF SVM | 0.7866 | **0.9528** | 0.5270 | 0.6786 | 0.8725 | 0.8695 | 6,933 | **138** | 2,498 | 2,783 |

### Model selection and interpretation

The selected classifier is the tuned Random Forest, chosen by validation F1
(0.7786; ROC-AUC 0.9113). On the one-time test evaluation it achieved F1
0.7892, ROC-AUC 0.9157, and recall 0.7726. Its test confusion matrix is
TN=6,092, FP=979, FN=1,201, TP=4,080. F1 balances cancellation precision and
recall; recall is also important because false negatives are canceled
bookings missed by the model. The test results are final and were not used to
change the selected model or parameters. Compared with the baseline Random
Forest, tuning raised test F1 from 0.7785 to 0.7892 and recall from 0.7430 to
0.7726, with precision decreasing from 0.8175 to 0.8065. The tuned RBF SVM
had higher precision (0.9528) but lower recall (0.5270), so it missed many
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
Forest and returned a `Not canceled` label with cancellation probability
0.345. This synthetic
prediction is only an inference smoke check, not an evaluation result. The
team application owner can call `predict_booking` from the shared prediction
page. The same module also prompts for the 21 booking fields interactively
when run without `--input`, providing a standalone CLI prediction interface.
