from __future__ import annotations
import numpy as np


def make_group_train_val_test(df, target, group='state_id', random_state=5730,
                              train_fraction=0.60, val_fraction=0.20):
    """Stratified split at the *group/state* level.

    Each structural state belongs to exactly one partition. For each target class,
    groups are shuffled and allocated approximately 60/20/20. When a class has
    at least three groups, at least one group is assigned to validation and test.
    """
    rng = np.random.default_rng(random_state)
    group_table = df[[group, target]].drop_duplicates()
    # A structural state must have exactly one target label.
    if group_table[group].duplicated().any():
        raise ValueError(f'Each {group} must map to exactly one {target}.')

    train_groups, val_groups, test_groups = [], [], []
    for cls, sub in group_table.groupby(target, dropna=False):
        gs = sub[group].astype(str).to_numpy().copy()
        rng.shuffle(gs)
        n = len(gs)
        if n >= 3:
            n_test = max(1, int(round(n * (1-train_fraction-val_fraction))))
            n_val = max(1, int(round(n * val_fraction)))
            if n_test + n_val >= n:
                n_test, n_val = 1, 1
        elif n == 2:
            n_test, n_val = 1, 0
        else:
            n_test, n_val = 0, 0
        test_groups.extend(gs[:n_test])
        val_groups.extend(gs[n_test:n_test+n_val])
        train_groups.extend(gs[n_test+n_val:])

    g = df[group].astype(str)
    train_idx = np.flatnonzero(g.isin(train_groups).to_numpy())
    val_idx = np.flatnonzero(g.isin(val_groups).to_numpy())
    test_idx = np.flatnonzero(g.isin(test_groups).to_numpy())
    return train_idx, val_idx, test_idx
