# Project Execution Checklist

## Data
- [ ] Download and extract official Hannover ZIP to `data/raw/`.
- [ ] Run `scripts/00_inventory_dataset.py`.
- [ ] Confirm which raw variable contains the four acceleration channels.
- [ ] Complete `data/metadata.csv` for all structural states.
- [ ] Confirm state IDs, day, position, mass, and reference labels.
- [ ] If used, convert modal identification results to a state-level CSV.

## Preprocessing
- [ ] Inspect raw time histories and PSDs for obvious bad channels.
- [ ] Confirm 600 Hz sampling rate.
- [ ] Select final window length and overlap; document them.
- [ ] Build `features.csv`.
- [ ] Verify no NaN/inf problems beyond expected imputable values.

## Main ML
- [ ] Run detection models.
- [ ] Run localisation models.
- [ ] Verify no `state_id` appears in more than one split.
- [ ] Save test metrics and confusion matrices.

## Proposal ablations
- [ ] Time vs spectral vs modal vs combined features.
- [ ] Single-sensor and leave-one-sensor-out.
- [ ] Training-sample-size curves.
- [ ] Logistic C / Random Forest depth.
- [ ] Optional leave-one-mass-out localisation.

## Interpretation
- [ ] Compare linear vs nonlinear models.
- [ ] Identify the most useful feature groups.
- [ ] Identify the most useful sensors.
- [ ] Inspect whether neighbouring locations are confused.
- [ ] Report whether performance changes with mass magnitude/day.
- [ ] Do not generalize controlled added-mass results to all structural damage.

## Deliverables
- [ ] Fill `report/FINAL_REPORT_TEMPLATE.md` with final numeric results.
- [ ] Prepare slides from `report/PRESENTATION_OUTLINE.md`.
- [ ] Include dataset citation and DOI.
- [ ] Archive code/config/results used for final report.
