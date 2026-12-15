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
>
> Update (after PR #13 — "Update clustering algorithms and optimization"):
> PR #13 renamed the entry point `main()` → `run_clustering(CONFIG)`, added a
> `paths.output_dir` dependency not present in the shared `config.yaml`, imports
> `matplotlib`/`scipy` (not pinned in `requirements.txt`), and force-committed a
> raw run dump (~89k lines, incl. a 79,164-row assignments CSV) via a
> `.gitignore` override. Member 6 repaired the integration: fixed the CLI
> dispatch (`src/app/commands.py`), added `paths.output_dir: outputs/clustering`,
> pinned `matplotlib`/`scipy`, made `.gitignore` recurse (`outputs/**`) while
> keeping the curated `final_clustering/` shared, and untracked the raw root
> dump (kept on disk). Verified: a full run (KMeans K=4, Agglomerative K=7 ward,
> GMM 9 spherical) fits on training rows only and writes
> `outputs/clustering/summary.json`. The config-separation item still remains.

- [x] Remove the root `H2.csv` duplicate and the stray generated artifacts from tracking. (done by Member 6: `git rm --cached outputs/clustering_results`; now git-ignored)
- [x] `git rm --cached` the force-added clustering outputs; keep generated files on disk only. (done by Member 6)
- [x] Restore the shared `config.yaml` identity (name, remove `member`/`milestone`/`data_file` rebrand; keep `tuning`). (done by Member 6; clustering sections retained so `clustering.py` keeps running)
- [x] Revert the `.gitignore` override that un-ignored `outputs/clustering_results/*`. (done by Member 6)
- [x] **Member 4 / Member 6:** move the clustering-specific sections out of the shared `config.yaml` into a clustering-scoped config. Done 5 Nov (Member 6): sections moved to `src/clustering/clustering_config.yaml`; the module `__main__` and the `cluster` CLI command merge it on top of the shared config (shared keys win). Shared `config.yaml` now holds only `project`/`data`/`split`/`paths`/`tuning`; covered by `tests/test_cli_m2.py`.
- [x] **Member 4 (PRs #11/#12):** re-point `src/clustering/clustering.py` at `load_h2` (+ `load_split`); apply any row filtering after loading/splitting and document it. Now loads the full 79,330 rows, filters after the split, and maps the shared split onto cleaned positions.
- [x] **Member 4 (PRs #11/#12):** stop writing generated outputs into Git; outputs land under `outputs/clustering/run_*/` with a `summary.json` manifest and are git-ignored.
- [x] Member 3 reviews the clustering fix (review ring 3 → 4) before re-merge. Recorded retrospectively 5 Nov in `docs/reviews/2026-11-05-clustering-fix-retrospective.md` (PRs #11/#12/#13 were already merged; the review history is now complete).

## Member 2 — Regression (shared-split reconciliation)

- [x] Re-point the regression pipeline at the shared loader/split. Member 2's experiments and ablation runners use `src.app.dataio.load_data_and_split` + `get_train_validation_xy` (which call `load_h2`/`load_split`); no `wget`, no standalone `train_test_split`. (verified via PR #14)
- [x] Move row filtering to after the split; derive distribution-based trims from training rows only. (`src/regression/cleaning.py`; regression trains on 55,394 of the 55,531 shared-split training rows, i.e. cleaning applied post-split)
- [x] Recompute and re-report the baseline metrics on the shared split. Member 2 logged baseline-vs-tuned experiments to `results/`; the Member 2 report section reflects the shared-split numbers (e.g. Ridge test RMSE ~22.5, R² ~0.66).

## Member 3 — Classification (accepted; tidy-up only)

- [x] Delete `src/classification/.gitkeep` now that real module files exist. (removed in the Member 3 M2 PR #15)

## Member 6 — Infrastructure / quality

- [x] Review Member 1's pull request (review ring 6 → 1). Member 1's work is already merged to `main` (preprocessing/PCA/LDA pipeline and the serialized inference artifacts; `docs/report/sections/member1.tex` authored), so the pre-merge review slot is moot; no open PR remains.
- [x] Re-verify repo hygiene after Member 4's cleanup: no root `H2.csv`, no force-added outputs, shared `config.yaml` intact, `pytest` green. (re-verified 3 Nov after PRs #11/#12: no tracked clustering outputs, `outputs/*`/`artifacts/*` git-ignored, 51 tests pass)
- [x] Build the M2 interface deliverables: `train`/`tune`/`evaluate`/`predict`/`cluster` CLI commands and the application shell (`src/app/`, `main.py`). (commit `a79146d`; real-time `predict` from saved artifacts; dependency-free app shell renders the eight §13 surfaces)
- [x] Collect the pending report sections into `docs/report/` and update the contributions table. Members 1/2/3/5/6 sections authored and wired into `report.tex`; contributions table rewritten to committed M1–M2 work; only `sections/member4.tex` remains a placeholder (Member 4 to author).
- [x] (Scheduled 5 Nov) Build the submission ZIP excluding trained models/fitted pipelines; run the clean-extraction smoke test. Tooling added: `python tools/make_submission.py` packs `HEAD` via `git archive` (so `.gitignore`'d models/pipelines/split arrays are absent), verifies no `*.joblib`/`*.pkl`/`*.npz` slipped in, stamps a manifest with the repo URL + commit SHA, and smoke-tests a clean extraction (import + pytest). Verified: 147 files, no excluded artifacts, 58 passed / 1 skipped (the skipped test needs the regenerated split, correctly absent from the archive).

## Cross-cutting / process

- [x] Use the shared-split contract as the PR acceptance gate for task PRs. Classification (PR #15) and regression (PR #14) now both consume the shared split via `src.app.dataio`; clustering uses `load_split` directly. The earlier regression/clustering counter-examples are resolved.
- [ ] Clean already-merged files from `main` (remove committed artifacts, restore `config.yaml`) only with the authoring member and owner approval, via revert commits — not a unilateral history rewrite.
