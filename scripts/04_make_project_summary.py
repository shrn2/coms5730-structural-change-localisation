"""Collect the result tables into results/PROJECT_SUMMARY.md (auto-generated; numbers only)."""
from pathlib import Path
import pandas as pd

T = Path('results/tables')


def md(path, cols=None, round_=3, query=None):
    p = T / path
    if not p.exists():
        return f'_missing: {path}_\n'
    df = pd.read_csv(p)
    if query:
        df = df.query(query)
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    return df.round(round_).to_markdown(index=False) + '\n'


def main():
    out = ['# Project results summary (auto-generated)', '',
           'All metrics are per structural state (34 mass states for localisation; 34 + 3 held-out reference '
           'halves for detection), leave-one-state-out unless stated otherwise. Brackets: 95 % bootstrap CI over states.', '',
           '## FDD validation against the published identified frequencies', md('fdd_validation_summary.csv'),
           '## Task B: localisation, leave-one-state-out', md('taskB_loso_metrics.csv'),
           '### McNemar tests (paired, state level)', md('taskB_mcnemar.csv'),
           '### McNemar tests against the best proposal-feature model (spectral + gradient boosting)', md('taskB_mcnemar_vs_best_proposal.csv'),
           '### Linear vs nonlinear (paired McNemar)', md('taskB_linear_vs_nonlinear.csv'),
           '### Label-permutation tests', md('taskB_permutation_tests.csv'),
           '### Shortcut audit: predicting the measurement day from the features', md('day_predictability.csv'),
           '### Accuracy by added mass', md('taskB_per_mass_accuracy.csv', round_=2),
           '## Task A: detection, leave-one-state-out', md('taskA_loso_metrics.csv'),
           '### Detection rate by added mass', md('taskA_detection_by_mass.csv', round_=2),
           '### Sensitivity: session offset removed from mass states (one-class detectors on frequency shifts)', md('taskA_offset_removed_metrics.csv'),
           md('taskA_offset_removed_by_mass.csv', round_=2),
           '### Shift relative to the largest session offset (>= 2 = attributable to the mass)', md('taskA_shift_to_session_offset_ratio.csv', round_=1),
           '## Leave-one-mass-out localisation', md('lomo_metrics.csv', round_=2),
           '## Ablations', '### Sensors (greedy forward path)', md('ablation_sensors_greedy.csv'),
           '### Model complexity', md('ablation_model_complexity.csv'),
           '### Window length', md('ablation_window_length.csv'),
           '### Sample size: training states', md('sample_size_states.csv'),
           '### Sample size: windows per training state', md('sample_size_windows.csv')]
    Path('results/PROJECT_SUMMARY.md').write_text('\n'.join(out))
    print('Saved results/PROJECT_SUMMARY.md')


if __name__ == '__main__':
    main()
