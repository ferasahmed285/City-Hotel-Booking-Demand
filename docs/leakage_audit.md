
# Leakage Audit — Team Question Assignment

**Project:** City Hotel Booking Demand  
**Dataset:** H2.csv  
**Purpose:** Identify and document possible data leakage across all project tasks.

## Instructions

Each member must:
- Answer every question assigned to their role.
- Mark each answer as **Yes**, **No**, or **Needs review**.
- Briefly explain the answer.
- Include evidence from the relevant code file, function, notebook, or experiment.
- Never answer Yes without supporting evidence.


---

## Member 1 — Data, Preprocessing, PCA/LDA

1. Were missing-value imputation values calculated using training data only?
2. Were scaling and normalization fitted using training data only?
3. Were categorical encoders fitted using training data only?
4. Were PCA and LDA fitted without using the test set?
5. Were preprocessing steps fitted separately inside each cross-validation training fold?
6. Were any features removed because they could reveal the target or future information?
7. Are the same fitted preprocessing transformations applied consistently to validation, test, and inference data?

**Notes / concerns:**

---

## Member 2 — Regression (ADR)

1. What is the exact point in the booking process at which ADR is intended to be predicted?
2. Which features are used to predict ADR?
3. Is ADR excluded from the input features?
4. Are any input features recorded only after the ADR value would have been determined?
5. Could any feature directly or indirectly reveal the actual ADR?
6. Are any features derived from the target or calculated using information unavailable at the chosen prediction point?
7. Was the test set kept separate from feature selection, model selection, and hyperparameter tuning?

**Notes / concerns:**

---

## Member 3 — Classification (IsCanceled)

1. What is the exact point in the booking lifecycle at which cancellation is being predicted?
2. Which features are used to predict IsCanceled?
3. Is IsCanceled excluded from the input features?
4. Are `reservation_status` and `reservation_status_date` excluded, or is there a clear justification for retaining them?
5. Are there other features that reveal whether a booking was eventually canceled or provide information recorded after cancellation?
6. Are all selected features available at the chosen prediction point?
7. Was the test set kept separate from feature selection, model selection, and hyperparameter tuning?

**Notes / concerns:**

---

## Member 4 — Clustering

1. Which features are used to create the clusters?
2. Are target variables such as IsCanceled excluded from the clustering inputs?
3. Are other outcome-related or post-outcome features excluded?
4. Were features selected without using target labels to form or optimize the clusters?
5. Were scaling and dimensionality-reduction transformations fitted without using held-out test data, if a holdout evaluation was used?
6. How was the number of clusters or clustering configuration selected?
7. Were clustering metrics and decisions made without using target labels to optimize the clusters?

**Important:** Excluding ADR or another variable is not automatically required in every clustering task. Explain the clustering objective and justify which variables are included.

**Notes / concerns:**

---

## Member 6 — Infrastructure, Application, and Quality

1. Does the application load the correct saved model and its corresponding preprocessing pipeline?
2. Is exactly the same fitted preprocessing applied during inference as during training?
3. Does the application request only features that would be available at the model's intended prediction point?
4. Are target variables and post-outcome fields prevented from being used as prediction inputs?
5. Are the saved models and preprocessing artifacts from the intended training run?
6. Are there tests confirming that inference works without requiring target labels?
7. Are application predictions and outputs consistent with the documented model pipeline and evaluation results?

**Notes / concerns:**

---

## Final Review — Member 5

### Issues identified

| Issue | Task / Member | Severity | Required action | Status |
|---|---|---|---|---|
| | | High / Medium / Low | | |

### Final checklist

- [ ] All six members completed their assigned questions.
- [ ] Answers include code or experiment evidence.
- [ ] All items marked Needs review have been investigated.
- [ ] High-risk leakage issues have been fixed or documented.
- [ ] Train/test separation has been checked.
- [ ] Cross-validation and preprocessing pipelines have been checked.
- [ ] The final application uses the correct saved pipelines.
- [ ] The final audit has been reviewed by the team.

### Overall conclusion

**Overall leakage status:** Needs review / No known leakage identified / Leakage identified and fixed

**Summary of findings:**

Write a short summary of the main checks, issues found, fixes made, and any remaining limitations.
