"""Extra statistics used in the report: linear vs nonlinear paired tests and the list of misclassified states."""
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation import mcnemar_exact

T = Path('results/tables')


def main():
    p = pd.read_csv(T / 'taskB_loso_predictions.csv')
    p['correct'] = p['pred'].astype(float) == p['true'].astype(float)
    rows = []
    for feat in ['time (proposal)', 'spectral (proposal)', 'generic (proposal)', 'FDD absolute', 'FDD relative',
                 'FDD relative + drift', 'FDD shift direction + drift', 'generic + FDD relative + drift']:
        g = p[p['features'] == feat].pivot(index='state_id', columns='model', values='correct')
        for nl in ('random_forest', 'gradient_boosting'):
            r = mcnemar_exact(g['logistic'].to_numpy(), g[nl].to_numpy())
            rows.append({'features': feat, 'linear': 'logistic', 'nonlinear': nl, 'acc_linear': g['logistic'].mean(),
                         'acc_nonlinear': g[nl].mean(), 'only_linear_correct': r['a_only_correct'],
                         'only_nonlinear_correct': r['b_only_correct'], 'p_value': r['p_value']})
    pd.DataFrame(rows).to_csv(T / 'taskB_linear_vs_nonlinear.csv', index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    # paired comparisons against the best proposal-feature model (spectral features + gradient boosting)
    ref = p[(p['features'] == 'spectral (proposal)') & (p['model'] == 'gradient_boosting')].set_index('state_id').sort_index()
    mc = []
    for f, m in [('generic (proposal)', 'gradient_boosting'), ('FDD absolute', 'logistic'), ('FDD relative', 'logistic'),
                 ('FDD shift direction + drift', 'logistic'), ('shifts', 'physics curve'), ('shifts', 'FE model (modes 234)')]:
        b = p[(p['features'] == f) & (p['model'] == m)].set_index('state_id').sort_index()
        r = mcnemar_exact(ref['correct'].to_numpy(), b['correct'].to_numpy())
        mc.append({'A': 'spectral (proposal) | gradient_boosting', 'B': f'{f} | {m}', 'acc_A': ref['correct'].mean(),
                   'acc_B': b['correct'].mean(), **r})
    pd.DataFrame(mc).to_csv(T / 'taskB_mcnemar_vs_best_proposal.csv', index=False)
    print(pd.DataFrame(mc).round(3).to_string(index=False))
    sel = p[((p['features'] == 'shifts') & (p['model'].isin(['physics curve', 'FE model (modes 234)']))) |
            ((p['features'] == 'FDD relative + drift') & (p['model'] == 'logistic')) |
            ((p['features'] == 'generic (proposal)') & (p['model'] == 'logistic'))]
    wrong = sel[~sel['correct']][['features', 'model', 'state_id', 'day', 'true', 'pred']].sort_values(['features', 'model', 'state_id'])
    wrong.to_csv(T / 'taskB_misclassified_states.csv', index=False)
    print(wrong.to_string(index=False))


if __name__ == '__main__':
    main()
