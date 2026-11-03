# Hotel Booking Demand — ADR Regression (Member 2)

**Course:** CSE382 — Introduction to Machine Learning  
**Dataset:** City Hotel (H2) Booking Demand (79,330 rows × 31 columns)  
**Task:** Predict Average Daily Rate (ADR) using Regression Models  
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
