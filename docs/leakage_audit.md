# Data Leakage Audit — City Hotel Booking Demand

**Project:** City Hotel Booking Demand  
**Dataset:** `data/H2.csv` (H2 / City Hotel)  
**Audit responsibility:** Member 5 — Testing and Evaluation  
**Review date:** 17 December 2026  
**Status:** Main identified leakage risk resolved; other potential risks reviewed.

## 1. Purpose

This audit documents the data leakage investigation conducted as part of Member 5's testing and evaluation responsibilities.

The main issue identified was the presence of identical records across the original training, validation, and test partitions. This could allow models to encounter records during evaluation that they had already seen during training, making the evaluation results less independent.

The audit also summarizes other potential leakage risks examined in the project's regression, classification, and clustering workflows.

**Contribution clarification:** Member 5 investigated and documented the leakage risks and their evaluation implications. Member 6 implemented the group-aware split that resolved the exact-duplicate overlap. The audit includes subsequent team updates and verification results.

## 2. Main Finding: Exact-Duplicate Leakage

The dataset contains **25,902 exact duplicate rows**.

Keeping duplicate rows in the dataset is not automatically incorrect. Identical records may represent distinct bookings, including simultaneous or multi-room bookings. However, allowing identical records to appear in different partitions creates a risk of overly optimistic evaluation.

### Original random-split results

An exact-row comparison of the original random split found:

| Measurement | Rows with a training match | Percentage |
|---|---:|---:|
| Validation | 4,359 / 11,899 | 36.63% |
| Test | 4,386 / 11,900 | 36.86% |

Additionally, 3,085 test rows also matched validation rows.

These are **historical measurements from the original random split**, not the current grouped split.

The overlap was significant: more than one-third of the original test rows had an identical record in the training partition. This created a memorization risk and weakened the independence of the evaluation.

## 3. Solution: Group-Aware Data Splitting

Member 6 addressed the issue by changing the shared split strategy from random splitting to **group-aware splitting**.

The new strategy groups identical full rows together before assigning them to training, validation, or test. Consequently, copies of an identical record are assigned to the same partition rather than being distributed across different partitions.

The current shared split uses:

- Strategy: `grouped`
- Random seed: `42`
- Training: 70%
- Validation: 15%
- Test: 15%

The change preserves the dataset's duplicate rows rather than deleting them, while preventing exact duplicates from crossing partition boundaries.

### Verification results

After regenerating the shared split, the duplicate-overlap check reported:

<badge color="success">Resolved</badge>

**0% cross-split exact-duplicate overlap**

The current partition sizes are:

| Partition | Rows |
|---|---:|
| Training | 55,243 |
| Validation | 11,735 |
| Test | 12,352 |
| **Total** | **79,330** |

This confirms that the identified exact-duplicate overlap was addressed in the current split.

**Important distinction:** Exact duplicate rows do not necessarily prove that two records represent the same real-world booking. The finding is therefore described as an exact-duplicate cross-split leakage risk.

## 4. Other Potential Leakage Checks

Besides the duplicate issue, other feature and evaluation risks were reviewed.

### 4.1 Classification

The classification task predicts `IsCanceled`.

- `IsCanceled` is the target and is excluded from the input features.
- `ReservationStatus` and `ReservationStatusDate` are excluded because they contain final booking-outcome information.
- Preprocessing is included in the model pipeline, so transformations are fitted as part of model training.

These exclusions help prevent direct target leakage and the use of information that would not be available at the intended prediction point.

### 4.2 ADR Regression

The regression task predicts `ADR`.

- `ADR` is excluded from the input features because it is the prediction target.
- Final reservation-status fields are excluded.
- Imputation, scaling, and categorical encoding are performed within the model pipeline.
- Cross-validation uses training data rather than validation or test data.

`RequiredCarParkingSpaces` and `TotalOfSpecialRequests` are intentionally included based on Member 2's confirmation that they are treated as available at booking creation. Their actual source-system recording times were not independently verified in this audit.

### 4.3 Clustering

The clustering task is unsupervised.

- `IsCanceled`, `ReservationStatus`, and `ReservationStatusDate` are excluded.
- `ADR` is intentionally included for price-aware customer segmentation, as confirmed by Member 4.
- Clustering preprocessing is fitted on training data before being applied to other partitions.

Including ADR is an intentional modelling choice, not direct leakage of the cancellation target.

## 5. Remaining Evaluation Limitation

The current shared split is group-aware but still random rather than chronological.

The dataset covers arrival years 2015–2017. Therefore, the current evaluation measures performance on randomly held-out data, not necessarily performance on future, unseen years.

This is a limitation of the evaluation methodology, rather than the exact-duplicate leakage identified earlier.

A chronological holdout would be needed to evaluate future-period generalization.

## 6. Conclusion

The main leakage risk identified during the investigation was exact-duplicate overlap across the original random training, validation, and test partitions.

The original measurements showed that 36.63% of validation rows and 36.86% of test rows had exact matches in training. This was a substantial risk to the reliability of model evaluation.

Member 6 implemented the group-aware splitting strategy, and subsequent verification showed **0% cross-split exact-duplicate overlap** in the current shared split.

Other potential leakage sources were also reviewed. The classification feature contract excludes final reservation-status information, the regression workflow excludes its target and uses training-based preprocessing, and clustering intentionally uses ADR while excluding cancellation outcomes.

Overall, the identified exact-duplicate leakage risk has been addressed. The remaining documented limitation is that the evaluation uses a random split rather than a chronological future-period holdout.

---

**Key references:**
- `src/data/split.py` — shared split implementation.
- `config.yaml` — split configuration.
- `src/features/run_pca_lda.py` — duplicate-overlap measurement helper.
- `docs/reviews/2026-12-15-duplicate-leakage.md` — duplicate-leakage investigation and resolution evidence.
- `src/classification/features.py` — classification feature exclusions.
- `src/regression/features.py` — regression feature definitions and exclusions.
- `src/clustering/clustering.py` — clustering preprocessing and feature handling.