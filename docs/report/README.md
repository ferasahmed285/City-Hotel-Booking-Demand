# Milestone 1 progress report (LaTeX)

The report is assembled from one file per member so each member edits only their
own section.

```
docs/report/
├── report.tex              # master file: preamble + \input of each section
├── sections/
│   ├── overview.tex        # shared intro (Member 6)
│   ├── member1.tex         # Data, preprocessing, PCA/LDA   (placeholder)
│   ├── member2.tex         # Regression (ADR)               (authored)
│   ├── member3.tex         # Classification (IsCanceled)    (placeholder)
│   ├── member4.tex         # Clustering                     (placeholder)
│   ├── member5.tex         # Evaluation/tuning/leakage audit(placeholder)
│   ├── member6.tex         # Infrastructure/reproducibility (authored)
│   ├── contributions.tex   # member-contributions table
│   └── remaining-plan.tex  # leakage audit summary + M2 plan
└── README.md
```

## Build

Requires a LaTeX distribution (TeX Live, MiKTeX, or `tectonic`). Run twice so
the table of contents and cross-references resolve:

```powershell
cd docs/report
pdflatex report.tex
pdflatex report.tex
```

Or, if available: `latexmk -pdf report.tex`.

## Authoring rules

- Edit only your own `sections/member<N>.tex`. Member 6 owns `report.tex`,
  `overview.tex`, `contributions.tex`, and `remaining-plan.tex` assembly.
- Replace the placeholder sections with real content; they currently compile but
  carry no results and must not be cited.
- Report only verified results. Do not fabricate metrics (`AGENT.md` §3).
- Use the shared split; if your reported numbers come from a different split,
  say so and reconcile before Milestone 2
  (see `docs/decisions/data-handling-and-split.md`).
- Build artifacts (`*.aux`, `*.log`, `*.pdf`, etc.) are git-ignored.
