# COM S 5730 Final Project
## Machine Learning for Vibration-Based Structural Change Detection and Localisation

This package implements the Group 1 proposal as a reproducible machine-learning project.
The final report is **`report/FINAL_REPORT.pdf`** (LaTeX source in `report/paper/`: `main.tex`, `refs.bib`, generated
`tables/` and `figures/`). An auto-generated table summary is `results/PROJECT_SUMMARY.md`. `report/FINAL_REPORT.md`
and `.html` are an earlier draft, superseded by the PDF.

## Research questions
1. Can vibration measurements distinguish a reference state from a changed structural state?
2. Can the position of the structural change be localized among 40, 60, 80, 100, and 120 cm?
3. How do feature representation, sensor information, training-sample size, and model complexity affect generalization?
4. Do nonlinear models materially improve over interpretable linear baselines?

## Dataset
Primary dataset: Ragnitz et al. (2026), *Cantilever Beam Dataset for Structural Change Localisation*, LUIS, DOI 10.25835/dr0bu9oq.

Facts verified against the downloaded files (they differ in places from the dataset web page):
- Vertical, tapered steel cantilever (1.2 m high, 3 mm thick, ~150 mm wide at the clamp to ~18 mm at the tip);
  broadband white-noise excitation from a contactless shaker at the base. The 120 cm position is the tip.
- 37 recordings = 3 reference recordings (one per day) + 34 mass states ("35 structural states" in the ReadMe
  counts the unloaded beam once).
- Mass positions 40, 60, 80, 100, 120 cm. Masses 1, 2.5, 5, 10, 25, 50 g at every position, plus 15 g and 20 g
  at 40 cm and 60 cm only -> 8/8/6/6/6 states per position.
- Four accelerometers at 50, 72, 94, 116 cm (stored in the files in the order Acc4, Acc3, Acc2, Acc1), 600 Hz, ~5 min
  per recording (the day-3 reference is ~10.6 min).
- Day is correlated with position and mass: day 1 = 80/100/120 cm at 10/25/50 g (+ 60 cm/50 g); day 2 = 40 cm 5-50 g and
  60 cm 5-25 g; day 3 = all positions at 1/2.5 g (+ 80/100/120 cm at 5 g). See `results/figures/data_design_matrix.png`.
- `LiveBeamModalData.mat` contains identified frequencies of modes 2-4 (30 s windows) and the reference values each was
  paired with; `LiveBeamData.mat` + `Subclass/MassChanges.m` define the finite-element model.

## Critical leakage rules
- Do **not** randomly split windows from the same recording: every window of a `state_id` stays in one partition.
  All headline metrics are computed per structural state (n = 34 for localisation), with bootstrap CIs over states.
- Reference recordings are split in time. For detection, the first half defines the same-day baseline and only the
  second half is used as reference samples.
- Drift (day-offset) correction is fitted inside every outer fold, inner tuning fold and permutation, on training
  states only. Reference-relative and drift-corrected features are never stored in the feature tables.
- Features are selected by explicit name lists (`src/features.py`), never by "all numeric columns".

## Main tasks
### Task A — Detection
Binary target: reference vs changed state (34 mass states + 3 held-out reference halves).

### Task B — Localisation
Five-class target among changed states: 40, 60, 80, 100, 120 cm (34 states).

## Methods (summary)
- **Proposal features**: per-sensor time statistics, Welch spectral features, cross-sensor correlations / RMS ratios.
- **FDD modal features** (`src/fdd.py`): Frequency Domain Decomposition of the 4x4 cross-spectral matrix per 30 s
  window; SDOF fits give sub-bin natural frequencies and damping of modes 2-6; singular vectors give mode shapes.
  Mode 1 (~3.6 Hz) is estimated once per recording (state level) because it is weakly excited.
- **Reference-relative features** (`src/reference.py`): frequency shift vs the same-day reference, damping change,
  mode-shape MAC and component changes; optional unit-normalised shift direction (mass-independent).
- **In-fold drift correction** (`src/drift.py`): per-feature day offset estimated jointly with a position-specific
  quadratic mass effect on training states, then subtracted.
- **Models**: logistic regression, random forest, histogram gradient boosting (nested grouped CV for
  hyperparameters); one-class detectors (Mahalanobis, one-class SVM, isolation forest); a physics-informed curve
  classifier; the authors' finite-element model-based localisation as a training-free baseline (`src/physics.py`).
- **Evaluation** (`src/cv.py`, `src/evaluation.py`): leave-one-state-out and leave-one-mass-out, state-level
  aggregation, bootstrap CIs, McNemar tests, within-day and global label-permutation tests, day-only baseline.
- **Assumption checks** (`scripts/12_assumption_checks.py`): LDA/QDA vs logistic regression (Gaussian class
  assumption), random window-level vs grouped cross-validation (i.i.d. assumption), within-state normality tests,
  class geometry of the frequency shifts, and leave-one-state-out fits of linear vs quadratic mass curves.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results
1. Download `CantileverBeam.zip` from https://data.uni-hannover.de/en/dataset/cantilever-beam-dataset-for-structural-change-localisation
   and extract it under `data/raw/` (any folder name; files are found recursively).
2. Run, in order (total ~1 h on 8 cores):
```bash
python scripts/00_inventory_dataset.py          # optional: list files and MAT variables
python scripts/00b_make_metadata.py             # data/metadata.csv (37 rows) + design checks
python scripts/07_validate_fdd.py               # FDD vs published frequencies, transient log
python scripts/01_build_features.py             # feature tables for 10/20/30/60 s windows (~3 min)
python scripts/02_run_models.py                 # main experiments, tasks A and B (~35 min)
python scripts/03_run_ablations.py              # sensors, model complexity, window length
python scripts/05_sample_size_experiment.py     # learning curves (states / windows per state)
python scripts/06_leave_one_mass_out.py         # leave-one-mass-out localisation
python scripts/08_report_figures.py             # descriptive figures
python scripts/10_report_tables.py              # paired McNemar tables, misclassified states
python scripts/11_detection_sensitivity.py      # detection with session offsets removed, attributable limit
python scripts/04_make_project_summary.py       # results/PROJECT_SUMMARY.md
python scripts/12_assumption_checks.py          # LDA/QDA, i.i.d. leakage demo, normality, class geometry, mass curves
python scripts/13_paper_figures.py              # report/paper/figures/*.pdf (printed size, all text >= 10 pt)
python scripts/14_paper_tables.py               # report/paper/tables/*.tex (generated from results/tables)
cd report/paper && latexmk -pdf main.tex && cp main.pdf ../FINAL_REPORT.pdf && cd ../..
```
(`scripts/09_render_report.py` renders the superseded Markdown draft to HTML.)

## Software smoke test without the Hannover data
```bash
python scripts/99_smoke_test_synthetic.py       # checks that the proposal feature extraction runs
```
The synthetic data are only for checking that the software runs; they are **not** project results.

## Main outputs
- `results/tables/taskB_loso_metrics.csv`, `taskA_loso_metrics.csv`, `lomo_metrics.csv` and the ablation tables
- `results/tables/*_predictions.csv` (one row per state and configuration)
- `results/figures/*.png` (working figures) and `report/paper/figures/*.pdf` (paper figures)
- `report/FINAL_REPORT.pdf` (final report, 11 pt; figures and tables at 10 pt or larger)
- `results/PROJECT_SUMMARY.md`

## Final deliverables
- `report/FINAL_REPORT.pdf` (built from `report/paper/main.tex`; `report/FINAL_REPORT_TEMPLATE.md` is the original
  template, `report/FINAL_REPORT.md` the superseded Markdown draft)
- `report/PRESENTATION_OUTLINE.md`
- `report/TEAM_WORKFLOW.md`

## Credits and licences
- **Data.** Ragnitz et al. (2026), *Cantilever Beam Dataset for Structural Change Localisation*, LUIS,
  https://doi.org/10.25835/dr0bu9oq, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The data are not included in this repository; download them as described under "Reproducing the results".
  Tables and figures in `results/` and `report/` contain values derived from the data, including the authors'
  published natural frequencies (`LiveBeamModalData.mat`).
- **Finite-element model.** `FEBeam` in `src/physics.py` is a Python translation of the dataset's MATLAB model
  (`Subclass/MassChanges.m`, same licence). `FELocaliser` minimises the authors' objective (the distance between
  simulated and measured relative frequency shifts) but searches an exhaustive grid of positions and masses instead
  of the EngiO pattern search used in their `run_MassLocalisation.m`.
- The report's bibliography lists the methods and software used.
