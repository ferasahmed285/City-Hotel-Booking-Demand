# Decision note: data loading, splitting, and row filtering

**Status:** Proposed (Member 6, 3 November 2026) — needs Member 1 + Member 2 sign-off
**Applies to:** all three tasks (regression, classification, clustering)
**Governs:** how every task loads the dataset, uses the split, and filters rows
**Authority:** `AGENT.md` §3, §6, §9.2, §11; `docs/reference/CSE382_Project_Description_Milestones.md`

> This note resolves the inconsistency found on 3 November 2026 between the
> shared infrastructure (Member 6) and the standalone regression notebook
> (Member 2). See the Integration note in `docs/members/MEMBER2.md`.

---

## 1. What happened

Member 2's Milestone 1 regression work was built as a standalone Colab
notebook, independent of the shared infrastructure. It:

1. downloads `H2.csv` with `wget` instead of reading `data/H2.csv` through
   `src.data.load.load_h2`;
2. drops 198 rows **before** splitting (79,330 → 79,132) using four filter
   rules, some of them derived from the data distribution;
3. calls `sklearn.train_test_split` directly, producing its own
   55,392 / 11,870 / 11,870 split instead of loading the shared split
   (55,531 / 11,899 / 11,900) from `artifacts/splits/split_seed42.npz`.

This diverges from the binding contract in two ways: a per-task split, and
data-dependent filtering before the split.

## 2. Two decisions, kept separate

The notebook bundled two independent choices. Evaluate them separately.

| Decision | Options | Ruling |
|---|---|---|
| Where the split comes from | shared persisted indices vs. per-task `train_test_split` | **Shared indices.** Not negotiable. |
| When row filtering happens | before the split vs. after | **After the split**, with a rule about *which* rows. |

## 3. Choice 1 — one shared split (settled)

Every task uses the single persisted split. This is required, not a preference:

- Model comparison across regression, classification, clustering, and final
  selection must use a **consistent protocol**; per-task splits make the
  results incomparable.
- The test set must be touched **once**, by evaluation only. One auditable
  split file enforces this; six independent splits do not.
- `AGENT.md` states it directly: one split for all tasks; never create
  per-task splits.

**Action:** load through `src.data.load.load_h2` (full 79,330 rows, original
order), then `src.data.split.load_split("artifacts/splits/split_seed42.npz")`.
Do not re-download the CSV and do not call `train_test_split`.

## 4. Choice 2 — row filtering (the real design question)

Filtering has three sub-questions. The leakage-critical one is *when*.

### 4.1 The litmus test

> **If I deleted the test set, would this filtering decision change?**
> - **No** → the rule is a fixed domain constant. It may be applied globally,
>   but it is still owned by preprocessing and must be documented.
> - **Yes** → the rule is **data-dependent**. It must be derived from the
>   training rows only and applied to the training rows only. Applying it
>   before the split, or to the test set, is leakage (`AGENT.md` §11).

### 4.2 Classify the four notebook rules

| Rule | What it drops | Data-dependent? | Verdict |
|---|---|---|---|
| 1. ADR ≥ €5,000 (1 row) | a clear data-entry typo | No (fixed sentinel) | Keep; apply as a global domain rule |
| 2. 0 adults + 0 children + 0 babies (167) | "ghost"/admin bookings | No (fixed rule) | Defensible global domain rule; document rationale |
| 3. Online TA, €0 < ADR < €10 (26) | micro-rate anomalies | Borderline | Reconsider; if kept, train-only |
| 4. Room-type spikes (A/D/E > €300, C > €200) (8) | expensive bookings | **Yes** (thresholds from the data) | **Do not apply globally.** Dropping legitimately expensive rows teaches the model that high rates do not exist. If kept at all, train-only |

Rules 1–2 are defensible domain filters. Rules 3–4 are outlier *trimming*
driven by the observed distribution — exactly the kind of thing that must not
cross the split boundary, and that risks discarding valid signal. Whether 3–4
survive at all is a modeling judgment for Member 2 and Member 1; this note only
fixes *where* they may run.

### 4.3 Who owns it

Preprocessing and cleaning belong to **Member 1**, fitted inside the pipeline.
A task owner must not hard-filter rows in their own notebook, because that
silently gives classification and clustering a different row population than
regression.

## 5. The agreed order of operations

```text
1. load_h2("data/H2.csv")            # full 79,330 rows, original order, read-only
2. load_split(".../split_seed42.npz") # shared train/val/test indices; test now frozen
3. row filtering:
     - domain-invalid rules (fixed)   -> may apply to all splits; documented
     - distribution-based trims       -> derive from TRAIN only, apply to TRAIN only
4. fit preprocessing on TRAIN only    # imputers, encoders, scaler inside a Pipeline
5. transform val/test with the fitted pipeline (never refit)
6. evaluate on the test set exactly once (Milestone 2)
```

Nothing data-dependent — thresholds, quantiles, imputation statistics,
encoders, scalers, PCA/LDA — may be computed using validation or test rows.

## 6. Consequences

- The regression pipeline must be re-pointed at the shared loader and split;
  the `wget` download and the standalone `train_test_split` are removed.
- Row-filtering logic moves into Member 1's preprocessing layer, split into
  "domain-invalid" (global) and "outlier-trim" (train-only, rules 3–4
  reconsidered).
- The Milestone 1 baseline metrics (currently MAE €17.15, RMSE €24.29,
  R² 0.6185) will change when recomputed on the shared split. That is expected
  and correct; report the recomputed numbers, not the standalone ones.

## 7. Open items

- [ ] Member 1 + Member 2 confirm which of rules 1–4 to keep, and move the kept
      rules into the preprocessing pipeline with the ordering in §5.
- [ ] Member 2 re-points the regression baseline at `load_h2` + `load_split`
      and recomputes the baseline metrics on the shared split.
- [ ] Member 5 records the result in the leakage audit.
