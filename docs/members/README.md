# Member operating guides

This directory holds one operating guide per team member. Each guide is a
personal, scope-limited companion to the three authoritative reference
documents in [`docs/reference/`](../reference/). The references govern
requirements and ownership; a member guide only restates *that member's* slice
of the work so an agent or teammate can act without re-reading the whole spec.

> **Precedence:** if a member guide ever conflicts with a reference document or
> with [`AGENT.md`](../../AGENT.md), the reference documents and `AGENT.md`
> win. Fix the member guide, do not act on the stale guide.

## Workstreams and status

Ownership comes from `docs/reference/CSE382_Team_Work_Division.md` §2.

| Member | Workstream | Branch | Reviewer | Guide | Status |
|---|---|---|---|---|---|
| Member 1 | Data, preprocessing, PCA/LDA | `member1/complete-audit-pca-runner` | Member 6 | `MEMBER1.md` | Done (preprocessing, PCA/LDA runner & plots, inference loader, duplicate audit, `MEMBER1.md`) |
| Member 2 | Regression (ADR) | _to record_ | Member 1 | `MEMBER2.md` | Code landed (M2): `src/regression/` with 4 ADR models on the shared split; registered in the app; report section filled |
| Member 3 | Classification (IsCanceled) | — | Member 2 | `MEMBER3_CLASSIFICATION_M1.md`, `MEMBER3_CLASSIFICATION_M2.md` | Code landed (M2): tuned four-model experiment, test comparison, saved artifact; report section filled |
| Member 4 | Clustering | — | Member 3 | `MEMBER4.md` | Code landed; runs on the shared split with a `summary.json` manifest; config separation done (clustering config in `src/clustering/clustering_config.yaml`); report section authored (merged via PR #18) |
| Member 5 | Evaluation, tuning, comparison, leakage audit | — | Member 4 | — | Code landed (metrics, logger, tuning); `docs/leakage_audit.md` started; no guide file yet |
| Member 6 | Infrastructure, application, quality | `feras` | Member 5 | `MEMBER6.md` | Present (full operating guide) |

Review ring (work division §5): 1 → 2 → 3 → 4 → 5 → 6 → 1. Fill in each
member's branch and GitHub account in their own guide when they start.
Member guide filenames should follow `MEMBER<N>.md`; `MEMBER3_CLASSIFICATION_M1.md`
predates this convention and can be renamed by its owner.

## How to create your guide

1. Copy [`_TEMPLATE.md`](_TEMPLATE.md) to `MEMBER<N>.md` (your member number).
2. Fill in the header block (name, GitHub account, role, branch, reviewer).
3. Keep it to *your* workstream only. Do not copy the whole specification, and
   do not restate other members' task lists.
4. Record only real, verified status. Do not fabricate results, metrics, or
   commit history (`AGENT.md` §3).
5. Cite the governing section (§) of the reference docs for each deliverable so
   a reader can trace it back to the source of truth.
6. Update the status date and the table above whenever your state changes.

`MEMBER6.md` is the reference example of a complete, well-structured guide.

## Consistency rules

- Start every guide with the standard header block from the template.
- Use the member number from the work division; do not renumber.
- Keep claims falsifiable: name the files, commits, and commands behind a
  "Done" status so a reviewer can check them.
- When your work depends on or diverges from another member's contract (for
  example the shared train/validation/test split), add an explicit
  **Integration note** rather than silently restating different numbers.

## Related decisions

- [Data loading, splitting, and row filtering](../decisions/data-handling-and-split.md)
  — how every task must load the dataset, use the shared split, and order row
  filtering to avoid leakage.

## Report

The Milestone 1 progress report is assembled in LaTeX under
[`docs/report/`](../report/), one section file per member. Member 6 owns the
master file and shared sections; each member writes their own
`sections/member<N>.tex`. See [`docs/report/README.md`](../report/README.md).
