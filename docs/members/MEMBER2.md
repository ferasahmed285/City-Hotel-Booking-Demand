# MEMBER2.md — Member 2 Operating Guide

**Member:** Ahmed Ayman · GitHub [`AhmedAymanID300`](https://github.com/asuexams)
**Role:** Regression (ADR) — Task A
**Load:** 16 h M1, 31 h M2 (plus ~4 h teach-back before the discussion)
**Branch:** _to be recorded_ · **Reviewer:** Member 1 · **You review:** Member 3
**Status date:** Tuesday, 3 November 2026

> **Scope:** this file covers only Member 2's regression workstream. The
> authoritative documents are the three files in `docs/reference/` and
> `AGENT.md`. If this guide conflicts with them, those documents win.
>
> **Course:** CSE382 — Introduction to Machine Learning ·
> **Dataset:** City Hotel (H2) Booking Demand (79,330 rows × 31 columns) ·
> **Task:** predict Average Daily Rate (ADR) with regression models.

---

## Overview

This project uses the **H2.csv** dataset (bookings from a City Hotel in Lisbon, Portugal) to predict the **Average Daily Rate (ADR)** — the revenue per occupied room per night.

**Stated Prediction Point:** The moment a booking enters the Property Management System (PMS) at **booking creation time**. Any variable that is recorded, assigned, or updated after booking creation is excluded to prevent data leakage.

---

## Data Cleaning Summary

Based on domain analysis, 4 justified filtering rules were applied:

| Rule | Description / Rationale | Rows Flagged |
|:---:|---|:---:|
| **1** | Extreme data-entry typo: ADR ≥ €5,000 (Row 8455: Room A, March 2016) | 1 |
| **2** | Ghost bookings: 0 adults AND 0 children AND 0 babies (maintenance / admin blocks) | 167 |
| **3** | Online TA micro-rates: \$0 < ADR < €10 (room supplements & test bookings) | 26 |
| **4** | Room-type extreme spikes: Room A/D/E > €300; Room C > €200 | 8 |
| | **Total Unique Rows Filtered** | **198** |

* **Initial Rows:** 79,330  
* **Rows Removed:** 198  
* **Remaining Clean Dataset:** **79,132 rows**

---

## Feature Selection & Leakage Audit

### Dropped Columns (9 columns):
* **Target:** `ADR`
* **Direct Post-Stay Leakage:** `ReservationStatus`, `ReservationStatusDate`
* **Future Leakage:** `IsCanceled` (unknown at booking creation)
* **Check-in Leakage:** `AssignedRoomType` (upgrades given at front desk; pricing is based on `ReservedRoomType`)
* **Temporal / Evolution Leakage:** `BookingChanges`, `DaysInWaitingList`
* **High-Noise Identifiers:** `Company` (>94% missing), `Agent` (330+ categorical IDs without pricing logic)

### Retained Features: **22 Predictors**
* **Numeric (14):** `LeadTime`, `ArrivalDateYear`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`
* **Categorical (8):** `ArrivalDateMonth`, `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `CustomerType`

**Matrix Dimensions:**
* **$X$ (Features):** `(79,132, 22)`
* **$y$ (Target):** `(79,132,)`

---

## Data Splitting Strategy (§5, §18)

We apply a reproducible **70% Train / 15% Validation / 15% Test** partition (`random_state=42`):

```python
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)
```

| Partition | Proportion | Sample Count | Usage |
|---|:---:|:---:|---|
| **Training Set** | 70% | **55,392** | Fitting preprocessing pipeline and training models |
| **Validation Set** | 15% | **11,870** | Model evaluation and Milestone 1 baseline metrics |
| **Test Set** | 15% | **11,870** | **100% Untouched holdout** reserved for Milestone 2 final evaluation |

> **⚠️ Integration note (added by Member 6, 3 November 2026 — needs Member 2's review):**
> The split above was produced standalone in the Colab notebook: it downloads
> `H2.csv` with `wget`, drops 198 rows *before* splitting (79,330 → 79,132),
> then calls `train_test_split`, giving 55,392 / 11,870 / 11,870. This diverges
> from the project's **binding shared split** (`AGENT.md` §3, §9.2), which is
> 55,531 / 11,899 / 11,900 on the full 79,330-row frame, seed 42, with indices
> persisted at `artifacts/splits/split_seed42.npz`. `AGENT.md` requires one
> split for all tasks, forbids per-task splits, and says row filtering must
> happen **after** the split, not before. The numbers here are from the
> standalone notebook and are kept as-is for traceability; the regression
> pipeline must be re-pointed at `src.data.load.load_h2` +
> `src.data.split.load_split` (filtering applied post-split inside the task)
> before Milestone 2. Member 2 owns this change; Member 6 flagged it. The full
> rationale and the agreed order of operations are in
> [`docs/decisions/data-handling-and-split.md`](../decisions/data-handling-and-split.md).

---

## Preprocessing Pipeline

To prevent data leakage during preprocessing, all transformers are **fitted strictly on `X_train`** and only `.transform()` is applied to validation and test sets:

* **Numerical Pipeline:** `SimpleImputer(strategy="median")` ➔ `StandardScaler()`
* **Categorical Pipeline:** `SimpleImputer(strategy="most_frequent")` ➔ `OneHotEncoder(handle_unknown="ignore")`
* Combined via `ColumnTransformer` into a single modular pipeline.

---

## Milestone 1 Baseline Results

**Model:** Linear Regression (Ordinary Least Squares - OLS, default hyperparameters, untuned)

| Metric | Validation Set Performance | Interpretation |
|---|:---:|---|
| **MAE** | **€17.15** | Predictions are off by ~€17 on average across bookings |
| **RMSE** | **€24.29** | Penalizes larger pricing deviations |
| **$R^2$** | **0.6185** | Booking-time attributes explain **61.85%** of rate variance |

---

## Milestone 2 Next Steps

1. **Additional Model Families (≥ 3 models per §7):** Random Forest Regressor and XGBoost Regressor.
2. **Hyperparameter Optimization (§11):** Systematically tune tree depth, learning rate, and regularization using `GridSearchCV`.
3. **Target Transformation:** Experiment with `log1p(ADR)` to handle right-skewed pricing distribution.
4. **Dimensionality Reduction Integration (§9):** Assess PCA features in coordination with Member 1.
5. **Saved Artifact & Inference (§5, §13):** Export fitted pipeline as `.joblib` for application deployment.
