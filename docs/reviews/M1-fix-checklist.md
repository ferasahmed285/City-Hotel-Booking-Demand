# Milestone 1 fix checklist

**Owner of this file:** Member 6 · **Created:** 3 November 2026
**Source:** verified against merged commits on `origin/main` plus the decision
and review notes in this repository.

> Scope note: this checklist lists only issues confirmed by review of merged
> work (clustering PR #1, classification PR #3, the regression section) and the
> shared-process items. Members 1 and 5 have work on branches that have not been
> reviewed yet, so their items are intentionally omitted here; add them after
> those branches are reviewed. Do not treat an omission as "nothing to do."
>
> References: `docs/reviews/2026-11-03-main-pr1-pr3-review.md`,
> `docs/decisions/data-handling-and-split.md`, `docs/members/MEMBER2.md`.

---

## Member 4 — Clustering (blocking: hard-rule violations)

- [ ] Delete the root `H2.csv` duplicate; read `data/H2.csv` instead. (AGENT.md §5)
- [ ] Remove the ~55 generated `.png`/`.csv` artifacts committed at the repo root. (AGENT.md §5/§10)
- [ ] `git rm --cached` the 24 force-added files under `outputs/clustering/`; keep only `.gitkeep`. (AGENT.md §5)
- [ ] Restore the shared `config.yaml`; move clustering settings to a scoped file or namespaced block; coordinate shared-config changes with Member 6. (shared infrastructure)
- [ ] Re-point `src/clustering/clustering.py` at `load_h2` (+ `load_split`); apply any row filtering after loading/splitting and document it (currently runs on 79,163 rows, not 79,330). (AGENT.md §3/§9.2; decision note)
- [ ] Remove `src/clustering/.gitkeep` now that real module files exist. (AGENT.md §5)
- [ ] Re-run; confirm outputs land under `outputs/clustering/` and are git-ignored.
- [ ] Member 3 reviews the clustering fix (review ring 3 → 4) before re-merge.

## Member 2 — Regression (shared-split reconciliation)

- [ ] Re-point the regression pipeline at `src.data.load.load_h2` + `src.data.split.load_split`; remove the `wget` download and the standalone `train_test_split`.
- [ ] Move row filtering to after the split; derive distribution-based trims from training rows only, and reconsider whether cleaning rules 3–4 should survive. (decision note)
- [ ] Recompute and re-report the baseline metrics on the shared split (current MAE €17.15 / RMSE €24.29 / R² 0.6185 will change).

## Member 3 — Classification (accepted; tidy-up only)

- [ ] Delete `src/classification/.gitkeep` now that real module files exist. (AGENT.md §5; non-blocking)

## Member 6 — Infrastructure / quality

- [ ] Review Member 1's pull request when it opens (review ring 6 → 1).
- [ ] Re-verify repo hygiene after Member 4's cleanup: no root `H2.csv`, no force-added outputs, shared `config.yaml` intact, `pytest` green.
- [ ] Collect the pending report sections into `docs/report/` and update the contributions table.
- [ ] (Scheduled 5 Nov) Build the submission ZIP excluding trained models/fitted pipelines; run the clean-extraction smoke test.

## Cross-cutting / process

- [ ] Use the shared-split contract as the PR acceptance gate for remaining task PRs (classification PR #3 is the template; regression and clustering are the counter-examples).
- [ ] Clean already-merged files from `main` (remove committed artifacts, restore `config.yaml`) only with the authoring member and owner approval, via revert commits — not a unilateral history rewrite.
