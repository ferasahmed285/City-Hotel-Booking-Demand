# CSE382 Machine Learning Project

**Milestone 1 internal deadlines (City Hotel H2)**

## Key dates

| Date | What happens |
|---|---|
| Mon 26 Oct | Schedule starts |
| Mon 2 Nov | Last day for new work. All pull requests reviewed by night. |
| Tue 3 Nov | Internal freeze. Report assembly and README check, fixes only. |
| Wed 4 Nov | Submission target (ZIP without trained model files, README with GitHub URL and commit SHA). |
| Thu 5 Nov | Official M1 deadline. Spare day only, in case something breaks. |

Dates run in dependency order: people who block others finish first.

## Critical path

| Order | Deliverable | Owner | Due |
|---|---|---|---|
| 1 | Repo, config, data loader | Member 6 | Tue 27 Oct |
| 2 | Train/val/test split (fixed seed) | Member 6 | Wed 28 Oct |
| 3 | Metrics module | Member 5 | Wed 28 Oct |
| 4 | Feature lists and leakage notes | Members 2, 3, 4 | Wed 28 Oct |
| 5 | Pipeline v1 | Member 1 | Thu 29 Oct |
| 6 | Baselines on the shared pipeline | Members 2, 3, 4 | Sat 31 Oct |
| 7 | Leakage audit merge, report sections | Member 5, then everyone | Sun 1 – Mon 2 Nov |
| 8 | Assembly, README, freeze | Member 6 | Tue 3 Nov |

## Deadlines by role

### Member 6: Infrastructure (blocks everyone, so first)

| Task | Due | Done |
|---|---|---|
| Repo, members added, structure, requirements, config | Tue 27 Oct | [ ] |
| Data loader with schema check against the section 4 labels | Tue 27 Oct | [ ] |
| Split function with fixed seed, merged to main | Wed 28 Oct | [ ] |
| CLI skeleton (analyze) | Fri 30 Oct | [ ] |
| Report assembly and member-contributions table | Tue 3 Nov | [ ] |
| README with GitHub URL and commit SHA, final ZIP without model files | Wed 4 Nov | [ ] |

### Member 1: Data and preprocessing

| Task | Due | Depends on | Done |
|---|---|---|---|
| EDA data quality (missing, duplicates, invalid values) | Wed 28 Oct | Loader | [ ] |
| Pipeline v1 (imputation, encoding, scaling), usable per task | Thu 29 Oct | Feature lists | [ ] |
| Final pipeline with feature engineering | Sun 1 Nov | Baseline feedback | [ ] |
| Report section | Mon 2 Nov |  | [ ] |

### Member 5: Evaluation and leakage audit

| Task | Due | Depends on | Done |
|---|---|---|---|
| Metrics and evaluation module | Wed 28 Oct | Nothing | [ ] |
| CV protocol and tuning wrapper skeleton | Thu 29 Oct | Metrics | [ ] |
| Merge the preliminary leakage audit | Sun 1 Nov | Notes from 2, 3, 4 | [ ] |
| Final leakage audit and report section | Mon 2 Nov |  | [ ] |

### Members 2, 3, 4: Regression, classification, clustering

| Task | Due | Depends on | Done |
|---|---|---|---|
| Prediction point, feature list, leakage notes | Wed 28 Oct | Loader | [ ] |
| Task-specific EDA | Thu 29 Oct | Loader | [ ] |
| Baseline model with metrics | Sat 31 Oct | Pipeline v1, metrics | [ ] |
| Member 4 only: 2D PCA plot of clusters | Sun 1 Nov | Baseline | [ ] |
| Interpretation and report section | Mon 2 Nov |  | [ ] |

## Buffers and reviews

- **Reviews:** open each pull request on or before its due date. The next person in the review ring reviews within 24 hours. All reviews are done by Mon 2 Nov night.
- **Buffer:** Mon 2 Nov is the last day for new work. Tue 3 Nov is report assembly and a README check, so fixes happen then. Wed 4 Nov is the submission, and Thu 5 Nov is the spare day.
- **Weekends:** if Fri and Sat are rest days for your team, treat those dates as soft deadlines.
- **Blocked?** If a dependency is late by more than a day, tell the team chat straight away so the schedule can be adjusted.
