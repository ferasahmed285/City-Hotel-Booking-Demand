# Post-merge review: PR #1 (clustering) and PR #3 (classification)

**Reviewer:** Member 6 (infrastructure/quality) · **Date:** 3 November 2026
**Branch reviewed:** `origin/main` (20 commits ahead of `feras` at review time)
**Scope:** the two pull requests merged into `main` — #1 (clustering, Member 4,
`mariamnabil3`) and #3 (classification M1, Member 3, `hendbadawy01`).

> This is a review note, not a code change. Nothing in the flagged files was
> modified. Member 4 owns the clustering fixes; Member 3's work is accepted.
> Authoritative rules cited below are in `AGENT.md` and
> `docs/reference/CSE382_Project_Description_Milestones.md`.

---

## Verdict at a glance

| PR | Owner | Verdict |
|---|---|---|
| #3 Classification M1 | Member 3 (`hendbadawy01`) | **Accepted** — follows the shared contract; see one minor nit. |
| #1 Clustering | Member 4 (`mariamnabil3`) | **Needs remediation before M1 freeze** — multiple hard-rule violations. |

---

## PR #3 — Classification M1 (Member 3) — accepted

Files: `src/classification/{baseline,classification,evaluation,features}.py`,
`docs/members/MEMBER3_CLASSIFICATION_M1.md`, README additions.

What it does right (use this as the reference pattern for the other tasks):

- **Uses the shared contract.** `baseline.py` loads `data/H2.csv` via
  `src.data.load.load_h2` and the persisted split via
  `src.data.split.load_split`, then selects rows with
  `X.iloc[split.train_idx]` / `split.validation_idx`. It even asserts
  `len(data) == split.n_rows`.
- **Protects the test set.** Only train/validation are used; the output JSON
  records `"test_set_used": false`.
- **Respects leakage rules.** Features are booking-time; the target proxies are
  excluded.
- **Clean placement.** Code under `src/classification/`; results written at
  runtime under `outputs/classification/`, which is git-ignored (not committed).

### Minor nit (non-blocking)

- `src/classification/.gitkeep` is still present alongside real module files.
  `AGENT.md` §5 says to remove a directory's `.gitkeep` once real files land.
  Delete `src/classification/.gitkeep`.

---

## PR #1 — Clustering (Member 4) — remediation required

The clustering analysis itself (K-Means, agglomerative, silhouette/DB, PCA 2D,
dendrogram, cluster profiling) is substantial and on-topic. The problem is how
it was committed and how it handles the shared data contract. The following
each violate a rule the whole team depends on.

### 1. Duplicate dataset committed at the repo root — hard stop

`H2.csv` (15,983,819 bytes) was committed at the repository root, byte-identical
to `data/H2.csv`.

- `AGENT.md` §5: "The dataset lives at `data/H2.csv`. Do not keep duplicate
  copies elsewhere in the repository."
- **Fix:** delete root `H2.csv`; read `data/H2.csv` instead.

### 2. ~55 generated artifacts committed at the repo root — hard stop

50+ `.png` and `.csv` outputs (dendrograms, `cluster_assignments_K2.csv` /
`_K3.csv` at ~79k rows each, PCA plots, comparison tables) were dumped in the
top-level directory.

- `AGENT.md` §5 and §10: generated outputs belong in `outputs/` and are excluded
  from Git; "do not force-add generated files."
- **Fix:** remove all generated `.png`/`.csv` files from the repo root; write
  them under `outputs/clustering/` at runtime (git-ignored).

### 3. 24 files force-added under `outputs/clustering/` — hard stop

24 files were committed under `outputs/clustering/`, even though `.gitignore`
has `outputs/*` (keeping only `.gitkeep`). Committing them required an explicit
`git add -f`.

- `AGENT.md` §5: "Do not force-add generated files."
- **Fix:** `git rm --cached` these; let them regenerate locally. They do not
  belong in the repo or the submission ZIP.

### 4. Shared `config.yaml` overwritten — hard stop (most damaging)

The shared project configuration was replaced with a clustering-only file
titled "Member 4 - Clustering Analysis". It renamed `project.name`, added a
`project.member`/`milestone`, injected ~300 lines of clustering settings, and
added `paths.data_file: "H2.csv"` pointing at the root duplicate.

- `config.yaml` is shared infrastructure (owned by Member 6) that the loader,
  split, `prepare`, and `analyze` all read. Rebranding it to one task breaks the
  contract for every other member, even though the core keys
  (`data.path`, `split.*`, `paths.*`) happen to still resolve.
- **Fix:** restore the shared `config.yaml`. Put clustering-specific settings in
  a clustering-scoped file (for example `src/clustering/clustering_config.yaml`)
  or under a clearly namespaced `clustering:` block that does not change the
  shared top-level fields. Coordinate any shared-config change with Member 6.

### 5. Clustering bypasses the shared loader and split — correctness/leakage

`src/clustering/clustering.py` calls `pd.read_csv(DATA_FILE)` (the root
duplicate), applies `remove_no_guest_bookings` and `dropna`/`drop`, and never
calls `load_h2` or `load_split`. The committed `cluster_assignments_K2.csv` has
79,163 data rows, not 79,330 — confirming clustering ran on a **pre-filtered**
dataset with its own pipeline.

- This repeats the pattern already flagged for Member 2: filtering rows **before**
  using the shared split, and not consuming the persisted indices.
  `AGENT.md` §3/§9.2: one split for all tasks; no per-task data paths; row
  filtering happens after the split.
- Clustering is unsupervised, so the test-set concern is weaker, but the team
  still needs a consistent row population across tasks, and distribution-based
  trimming must not be derived from the whole dataset.
- **Fix:** load via `load_h2("data/H2.csv")`; if clustering uses a row subset,
  derive it transparently and document it. Follow
  `docs/decisions/data-handling-and-split.md`.

### Clustering remediation checklist (Member 4)

- [ ] Delete root `H2.csv`; read `data/H2.csv`.
- [ ] Remove the ~55 generated `.png`/`.csv` files from the repo root.
- [ ] `git rm --cached` the 24 `outputs/clustering/*` files; keep only `.gitkeep`.
- [ ] Restore the shared `config.yaml`; move clustering settings to a scoped file.
- [ ] Re-point `clustering.py` at `load_h2` (+ `load_split` if a row alignment is
      needed); apply any filtering after loading and document it.
- [ ] Re-run; confirm outputs land under `outputs/clustering/` and are git-ignored.
- [ ] Remove `src/clustering/.gitkeep` now that real module files exist.

---

## Systemic observation

Three task owners (Members 2, 3, 4) built their M1 work independently. Member 3
integrated with the shared loader/split correctly; Members 2 and 4 each wrote
standalone pipelines that download/re-read the CSV and filter rows before
splitting. The shared-split contract and the data-handling decision note
(`docs/decisions/data-handling-and-split.md`) exist precisely to prevent this;
they should be the acceptance gate for the remaining task PRs.

## Follow-up

- Member 4: work through the checklist above; Member 3 reviews the clustering
  fix per the review ring (3 → 4). Member 6 re-checks the repo hygiene
  (no root duplicates, no force-added outputs, shared config intact) before the
  Tuesday freeze.
- Cleaning already-merged files from `main` (removing committed artifacts,
  restoring `config.yaml`) rewrites shared history or adds revert commits;
  do it with Member 4 and with owner approval, not unilaterally.
