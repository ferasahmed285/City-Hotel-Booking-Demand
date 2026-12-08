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

> Update (3 Nov, after merging `origin/main` into `feras`): the cleanup PRs #5–#8
> **moved** the junk rather than removing it — the root `H2.csv` and ~90 generated
> artifacts were relocated under `outputs/clustering_results/` and force-committed
> via a `.gitignore` override. Member 6 has now restored hygiene on `feras`
> (see the checked items); the remaining unchecked items are Member 4's code/config
> responsibilities.
>
> Update (3 Nov, after PRs #11/#12 — "Refactor clustering pipeline for main
> integration" / "Update clustering implementation"): Member 4 addressed the
> code items. `src/clustering/clustering.py` now imports `load_h2` + `load_split`,
> loads the full 79,330 rows, asserts the shared split is full-size, disjoint, and
> complete, then cleans rows **after** loading and maps the shared split's
> train/validation/test indices onto the cleaned positions (lines ~789–999),
> raising if any cleaned row falls outside the split. Generated files go to a
> per-run folder under `outputs/clustering/` with a `summary.json` manifest and
> are git-ignored; no clustering outputs are tracked. Only the config-separation
> item remains.

- [x] Remove the root `H2.csv` duplicate and the stray generated artifacts from tracking. (done by Member 6: `git rm --cached outputs/clustering_results`; now git-ignored)
- [x] `git rm --cached` the force-added clustering outputs; keep generated files on disk only. (done by Member 6)
- [x] Restore the shared `config.yaml` identity (name, remove `member`/`milestone`/`data_file` rebrand; keep `tuning`). (done by Member 6; clustering sections retained so `clustering.py` keeps running)
- [x] Revert the `.gitignore` override that un-ignored `outputs/clustering_results/*`. (done by Member 6)
- [ ] **Member 4:** move the clustering-specific sections out of the shared `config.yaml` into a clustering-scoped config (e.g. `src/clustering/clustering_config.yaml`) and point `clustering.py` at it. (still open — `kmeans`/`gmm`/`dendrogram`/`feature_decisions`/etc. remain in the shared file)
- [x] **Member 4 (PRs #11/#12):** re-point `src/clustering/clustering.py` at `load_h2` (+ `load_split`); apply any row filtering after loading/splitting and document it. Now loads the full 79,330 rows, filters after the split, and maps the shared split onto cleaned positions.
- [x] **Member 4 (PRs #11/#12):** stop writing generated outputs into Git; outputs land under `outputs/clustering/run_*/` with a `summary.json` manifest and are git-ignored.
- [ ] Member 3 reviews the clustering fix (review ring 3 → 4) before re-merge. (PRs #11/#12 are already merged to `main`; a retrospective review is still worth recording.)

## Member 2 — Regression (shared-split reconciliation)

- [ ] Re-point the regression pipeline at `src.data.load.load_h2` + `src.data.split.load_split`; remove the `wget` download and the standalone `train_test_split`.
- [ ] Move row filtering to after the split; derive distribution-based trims from training rows only, and reconsider whether cleaning rules 3–4 should survive. (decision note)
- [ ] Recompute and re-report the baseline metrics on the shared split (current MAE €17.15 / RMSE €24.29 / R² 0.6185 will change).

## Member 3 — Classification (accepted; tidy-up only)

- [ ] Delete `src/classification/.gitkeep` now that real module files exist. (AGENT.md §5; non-blocking)

## Member 6 — Infrastructure / quality

- [ ] Review Member 1's pull request when it opens (review ring 6 → 1).
- [x] Re-verify repo hygiene after Member 4's cleanup: no root `H2.csv`, no force-added outputs, shared `config.yaml` intact, `pytest` green. (re-verified 3 Nov after PRs #11/#12: no tracked clustering outputs, `outputs/*`/`artifacts/*` git-ignored, 51 tests pass)
- [x] Build the M2 interface deliverables: `train`/`tune`/`evaluate`/`predict`/`cluster` CLI commands and the application shell (`src/app/`, `main.py`). (commit `a79146d`; real-time `predict` from saved artifacts; dependency-free app shell renders the eight §13 surfaces)
- [ ] Collect the pending report sections into `docs/report/` and update the contributions table.
- [ ] (Scheduled 5 Nov) Build the submission ZIP excluding trained models/fitted pipelines; run the clean-extraction smoke test.

## Cross-cutting / process

- [ ] Use the shared-split contract as the PR acceptance gate for remaining task PRs (classification PR #3 is the template; regression and clustering are the counter-examples).
- [ ] Clean already-merged files from `main` (remove committed artifacts, restore `config.yaml`) only with the authoring member and owner approval, via revert commits — not a unilateral history rewrite.
