<!--
Member guide template. Copy this file to MEMBER<N>.md (use your member number)
and fill in every FILL_... placeholder. Delete these HTML comments and any
section that does not apply to your workstream, but keep the overall structure
and the header block so all guides stay consistent. See README.md in this
directory for the conventions.
-->

# MEMBERN.md — Member N Operating Guide

**Member:** FILL_FULL_NAME · GitHub [`FILL_USERNAME`](https://github.com/FILL_USERNAME)
**Role:** FILL_WORKSTREAM (from CSE382_Team_Work_Division.md §2)
**Load:** FILL_M1_HOURS h M1, FILL_M2_HOURS h M2 (plus ~4 h teach-back before the discussion)
**Branch:** `FILL_BRANCH` · **Reviewer:** Member FILL_REVIEWER · **You review:** Member FILL_REVIEWEE
**Status date:** FILL_DAY, DD Month YYYY

> **Scope:** this file covers only Member N's deliverables, interfaces,
> dependencies, and review duties. The authoritative documents are the three
> files in `docs/reference/` and `AGENT.md`. If this guide conflicts with them,
> those documents win.

---

## 1. What you own

FILL: one short paragraph — your workstream in one or two sentences, and the
one "success test" that proves your part works end to end.

| Area | You own |
|---|---|
| FILL_AREA | FILL_RESPONSIBILITY |

You do **not** own: FILL_ADJACENT_WORKSTREAMS (the parts that are explicitly
not yours).

---

## 2. Deliverables and hours

### Milestone 1

| Task | Spec | Hours | Internal due | Done when |
|---|---|---|---|---|
| FILL_TASK | §FILL | FILL | FILL_DATE | FILL_VERIFIABLE_CRITERION |

### Milestone 2

| Task | Spec | Hours | Done when |
|---|---|---|---|
| FILL_TASK | §FILL | FILL | FILL_VERIFIABLE_CRITERION |

---

## 3. Current state

Record only real, verified status. For each "Done" item, name the file,
commit, or command that proves it.

| Item | Status | Notes (file / commit / command) |
|---|---|---|
| FILL_ITEM | Done / Partial / Not started | FILL_EVIDENCE |

> **Next action:** FILL — the single next thing you will do.

---

## 4. Interfaces and dependencies

**Inputs you need from others**

| Input | Owner | Why you need it |
|---|---|---|
| FILL_INPUT | Member FILL | FILL_REASON |

**Outputs you produce**

| Output path | Consumed by |
|---|---|
| FILL_PATH | FILL_CONSUMER |

> **Shared-split contract:** every task uses the one persisted split at
> `artifacts/splits/split_seed42.npz` via `src.data.split.load_split` on the
> full 79,330-row frame from `src.data.load.load_h2`. Do not re-download the
> CSV, re-filter rows before splitting, or call `train_test_split` yourself.
> If your task excludes rows, do it **after** the split and document it here as
> an **Integration note**.

---

## 5. Leakage notes (your task)

State your prediction point and justify why each selected feature is known at
that point. Treat every feature as unsafe until documented. Post-booking
lifecycle fields, final-status fields, and status dates need special scrutiny
(`AGENT.md` §11).

| Feature | Available at prediction point? | Justification | Decision |
|---|---|---|---|
| FILL_FEATURE | Yes / No | FILL_WHY | Keep / Exclude / Transform |

---

## 6. Milestone 1 checklist

- [ ] Deliverables for M1 complete and verified
- [ ] Uses the shared loader and split (no per-task split)
- [ ] Leakage notes written for your task
- [ ] Report section drafted
- [ ] Reviewer approved your PR
- [ ] No fabricated results or commit history
