# Finding: exact-duplicate leakage across the shared split

**Author:** Member 6 (infrastructure/quality) · **Date:** 15 December 2026
**Scope:** the shared seed-42 train/validation/test split and the group-aware
split option added to remove duplicate leakage.

---

## The finding

H2 contains 25,902 exact duplicate rows (31,748 rows belong to a duplicate
group; 53,428 distinct bookings). The current shared split
(`artifacts/splits/split_seed42.npz`, `strategy: random`) assigns row positions
at random, blind to row content. Measured on the committed split:

- **36.9% of test rows have an exact copy in the training set** (4,386 of 11,900).
- **36.6% of validation rows have an exact copy in training** (4,359 of 11,899).

A model can memorize those duplicated rows and score well on them without
generalizing, which inflates test metrics. This is indirect data leakage.

The duplicates are a mix of adjacent blocks and dispersed copies (≈62% of extra
copies sit next to an identical neighbour; 73% of duplicate *groups* are
dispersed, median within-group index span 7, max 41,195), so the random split
scatters them across all three parts regardless of their position in the file.

Member 1's `src/features/run_pca_lda.py::measure_duplicate_overlap` already
*measures* this overlap and it is noted in the leakage audit, but nothing in the
pipeline currently *removes* it.

## The fix (implemented, opt-in)

`src/data/split.py::make_split` now accepts a `groups` argument. When supplied,
the split is **group-aware**: all rows sharing a group label are assigned to the
same part. `src/data/prepare.py` supports `split.strategy: grouped`, which keys
the groups on a full-row hash (`pd.util.hash_pandas_object`), so every copy of a
duplicate booking lands in the same split.

Verified on H2 with `strategy: grouped`, seed 42:

- **Cross-split exact-duplicate overlap: 0.00%** (was 36.9% test, 36.6% val).
- All 79,330 rows retained — no booking discarded.
- Sizes ≈ 70/15/15 (55,243 / 11,735 / 12,352; whole groups move together, so
  the split is not exactly 70/15/15).
- Deterministic across runs.

Covered by tests in `tests/test_split.py`
(`test_grouped_split_*`).

## Status / decision pending

The capability is in place but **dormant**: `config.yaml` still has
`strategy: random` and the committed `split_seed42.npz` is unchanged, because
switching the shared split would invalidate every teammate's pinned seed-42
results (regression, classification, clustering metrics and saved artifacts)
three days before the 18 December discussion.

To adopt the leak-free split, the team must agree to regenerate and re-run:

```bash
# set split.strategy: grouped in config.yaml, then
python -m src.data.prepare --commit <sha>
# every task owner re-runs train/evaluate so results use the new split
```

Until then, the leakage is documented here and in the leakage audit, with the
measured overlap numbers, so it is disclosed rather than hidden.
