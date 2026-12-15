# Retrospective review: clustering integration fix (PRs #11/#12/#13)

**Reviewer:** Member 6 (infrastructure/quality), recording on behalf of the
review ring 3 -> 4 · **Date:** 5 November 2026
**Scope:** the clustering pipeline as it stands on `main` after PRs #11, #12,
#13 and the Member 6 integration repair (commit `edb7070`).

> This is a retrospective review note, not a code change. PRs #11/#12/#13 are
> already merged to `main`; this record exists because the M1 fix checklist
> called for a 3 -> 4 review of the clustering fix "before re-merge," which did
> not happen pre-merge. It is recorded now so the review history is complete.
> Member 4 owns the clustering code.

---

## Verdict at a glance

| Item | Verdict |
|---|---|
| Shared loader + split usage | **Accepted** — uses `load_h2` + `load_split`, cleans after the split. |
| Output hygiene | **Accepted** — per-run folders under `outputs/clustering/`, git-ignored. |
| Config separation | **Resolved** — clustering sections moved to `src/clustering/clustering_config.yaml` (Member 6, 5 Nov). |
| Integration regressions from PR #13 | **Repaired** (Member 6, commit `edb7070`) — dispatch, config key, pinned deps. |

---

## What the clustering pipeline does right

Verified against `src/clustering/clustering.py` on `main`:

- **Uses the shared contract.** `run_clustering(CONFIG)` reads
  `CONFIG["data"]["path"]` and `CONFIG["split"]["path"]`, loads the full 79,330
  rows via `load_h2`, and loads the persisted seed-42 split via `load_split`.
  It asserts the split is full-size, disjoint, and complete.
- **Cleans after the split.** Row filtering (no-guest bookings, ADR validation)
  is applied after loading, and the shared split's train/validation/test indices
  are mapped onto the cleaned positions, raising if any cleaned row falls outside
  the split. This is the correct order and matches the regression pattern.
- **No leakage.** The feature subset excludes `IsCanceled`, `ReservationStatus`,
  `ReservationStatusDate`, and other post-booking fields; no supervised target is
  used to select features or parameters.
- **Output hygiene.** Generated files land in a per-run folder under
  `outputs/clustering/run_*/` with a `summary.json` manifest; `outputs/**` is
  git-ignored, so no run artifacts are tracked.
- **Verified end to end.** A full run produced KMeans fixed K=4, Agglomerative
  K=7 (ward), and GMM 9-component spherical, fitting on training rows only, and
  wrote `outputs/clustering/summary.json`.

## Regressions introduced by PR #13 and their repair

PR #13 ("Update clustering algorithms and optimization") broke integration;
Member 6 repaired it in commit `edb7070`:

- Renamed the entry point `main()` -> `run_clustering(CONFIG)`. Repair: fixed the
  CLI dispatch in `src/app/commands.py` to call `run_clustering(config)`.
- Introduced a `paths.output_dir` dependency not present in the shared config.
  Repair: added `paths.output_dir: outputs/clustering`.
- Imported `matplotlib`/`scipy`, not pinned in `requirements.txt`. Repair: pinned
  `matplotlib==3.11.2` and `scipy==1.18.1`.
- Force-committed a raw run dump (~89k lines, incl. a 79,164-row assignments
  CSV) via a `.gitignore` override. Repair: made `.gitignore` recurse
  (`outputs/**`/`artifacts/**`) with a whitelist re-including the curated
  `final_clustering/` directory, and untracked the raw dump (files kept on disk).

## Follow-up resolved after this review

- **Config separation (was the last open checklist item).** The clustering
  sections (`random`, `cleaning`, `feature_engineering`, `features`,
  `preprocessing`, `outliers`, `analysis`, `plots`, `kmeans`, `stability`,
  `gmm`, `dendrogram`, `feature_decisions`) were moved out of the shared
  `config.yaml` into `src/clustering/clustering_config.yaml`. Both the module's
  `__main__` block and the `cluster` CLI command merge that file on top of the
  shared config (shared keys win). The shared `config.yaml` now carries only the
  cross-task contract (`project`/`data`/`split`/`paths`/`tuning`). Covered by
  tests in `tests/test_cli_m2.py`.

## Outstanding

- **Report section.** `docs/report/sections/member4.tex` is still a placeholder;
  Member 4 should author it (justified feature subset, EDA, leakage notes, and
  the K-Means baseline with silhouette/Davies--Bouldin and a 2D PCA view).
