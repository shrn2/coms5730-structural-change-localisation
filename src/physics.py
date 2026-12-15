"""Physics-based models for localisation.

1. FEBeam: Python port of the dataset's MATLAB finite-element model (Subclass/MassChanges.m):
   Euler-Bernoulli beam, 120 elements over 1.2 m, width from the line mass (3 mm steel),
   clamped first 6 nodes, sensor/attachment point masses, extra point mass at an arbitrary node.
2. FELocaliser: the authors' model-based approach (no training): choose the (position, mass) whose
   simulated relative frequency shifts best match the measured ones.
3. PhysCurveClassifier: data-driven, physics-shaped classifier. Each position's shift vector follows
   a smooth curve in the (latent) added mass, s(m) = a_p m + b_p m^2 (+ optional day offset).
   A state is assigned to the position whose curve passes closest to its measured shifts; the
   mass along the curve is estimated at the same time.

Credit: FEBeam translates Subclass/MassChanges.m, and FELocaliser minimises the same objective as the
authors' run_MassLocalisation.m, from Ragnitz et al. (2026), Cantilever Beam Dataset for Structural
Change Localisation, LUIS, https://doi.org/10.25835/dr0bu9oq, licensed CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Changes: translated from MATLAB to Python/NumPy, and
FELocaliser searches an exhaustive grid of positions and masses instead of the EngiO pattern search.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy import linalg
from scipy.io import loadmat


class FEBeam:
    def __init__(self, beam_mat: str | Path):
        L = loadmat(str(beam_mat))
        rhoL = L['rhoLs'].ravel().astype(float)
        t, E, rho = 0.003, 2.05e11, 7850.0
        width = rhoL / (rho * t)
        EI = E * width * t ** 3 / 12.0
        n_el, le, self.n_fix = len(EI), 1.20 / len(EI), 6
        Kel = (1 / le ** 3) * np.array([[12, 6 * le, -12, 6 * le], [6 * le, 4 * le ** 2, -6 * le, 2 * le ** 2],
                                        [-12, -6 * le, 12, -6 * le], [6 * le, 2 * le ** 2, -6 * le, 4 * le ** 2]])
        Mel = (le / 420) * np.array([[156, 22 * le, 54, -13 * le], [22 * le, 4 * le ** 2, 13 * le, -3 * le ** 2],
                                     [54, 13 * le, 156, -22 * le], [-13 * le, -3 * le ** 2, -22 * le, 4 * le ** 2]])
        nd = (n_el + 1) * 2
        K, M = np.zeros((nd, nd)), np.zeros((nd, nd))
        for i in range(n_el):
            K[2 * i:2 * i + 4, 2 * i:2 * i + 4] += Kel * EI[i]
            M[2 * i:2 * i + 4, 2 * i:2 * i + 4] += Mel * rhoL[i]
        K, M = K[2 * self.n_fix:, 2 * self.n_fix:], M[2 * self.n_fix:, 2 * self.n_fix:]
        # sensors (nodes 51, 73, 95, 117), tip (121) and the shaker attachment (node 22), as in MassChanges.m
        for node, mass in [(51, 5e-3), (73, 5e-3), (95, 5e-3), (117, 5e-3), (121, 5e-3), (22, 20.6e-3)]:
            d = (node - self.n_fix - 1) * 2
            M[d, d] += mass
        self.K, self.M = K, M
        self.f_ref = self.freqs()

    def freqs(self, x_cm: float | None = None, m_kg: float = 0.0) -> np.ndarray:
        M = self.M
        if x_cm is not None and m_kg > 0:
            M = M.copy()
            d = (int(round(x_cm)) - self.n_fix) * 2      # MassChanges.m: node = round(x) - nFixture + 1
            M[d, d] += m_kg
        w = linalg.eigh(self.K, M, eigvals_only=True, subset_by_index=[0, 5])
        return np.sqrt(w) / (2 * np.pi)

    def rel_shift(self, x_cm: float, m_kg: float) -> np.ndarray:
        """Relative shift (%) of the first six natural frequencies caused by a point mass."""
        return 100.0 * (self.freqs(x_cm, m_kg) / self.f_ref - 1.0)


def fe_shift_table(beam_mat, positions_cm, masses_g, n_jobs: int = 8) -> np.ndarray:
    """Array (n_positions, n_masses, 6) of simulated relative shifts in %."""
    from joblib import Parallel, delayed

    def row(x):
        fe = FEBeam(beam_mat)
        return np.array([fe.rel_shift(x, m / 1000.0) if m > 0 else np.zeros(6) for m in masses_g])

    return np.stack(Parallel(n_jobs=n_jobs)(delayed(row)(x) for x in positions_cm))


class FELocaliser:
    """Model-based localisation by matching measured shifts to the FE table (no training data)."""

    def __init__(self, table, positions_cm, masses_g, modes=(2, 3, 4), candidates=(40, 60, 80, 100, 120)):
        self.table, self.positions = table, np.asarray(positions_cm)
        self.masses, self.modes = np.asarray(masses_g), list(modes)
        self.cand_idx = [int(np.where(self.positions == c)[0][0]) for c in candidates]
        self.candidates = np.asarray(candidates)

    def predict(self, S: np.ndarray, weights: np.ndarray | None = None):
        """S: (n_states, 6) measured shifts for modes 1..6 (NaN allowed).
        Returns (class prediction among candidates, continuous position, mass) per state."""
        cols = [k - 1 for k in self.modes]
        T = self.table[:, :, cols]
        w = np.ones(len(cols)) if weights is None else np.asarray(weights)[cols]
        out_cls, out_pos, out_mass = [], [], []
        for s in S[:, cols]:
            ok = np.isfinite(s)
            err = (((T[:, :, ok] - s[ok]) ** 2) * w[ok]).sum(axis=2)          # (n_pos, n_mass)
            best_m = err.min(axis=1)
            i_all = int(np.argmin(best_m))
            i_c = self.cand_idx[int(np.argmin(best_m[self.cand_idx]))]
            out_cls.append(self.positions[i_c])
            out_pos.append(self.positions[i_all])
            out_mass.append(self.masses[int(np.argmin(err[i_all]))])
        return np.array(out_cls), np.array(out_pos), np.array(out_mass)


class PhysCurveClassifier:
    def __init__(self, drift: bool = True, m_max: float = 60.0, m_step: float = 0.1):
        self.drift, self.grid = drift, np.arange(0.0, m_max + m_step, m_step)

    def _design(self, day, pos, mass):
        nd = len(self.days_) if self.drift else 0
        X = np.zeros((len(pos), nd + 2 * len(self.pos_)))
        for i, (d, p, m) in enumerate(zip(day, pos, mass)):
            if self.drift:
                X[i, self.days_.index(d)] = 1.0
            j = nd + 2 * self.pos_.index(p)
            X[i, j], X[i, j + 1] = m, m * m
        return X

    def fit(self, S, day, pos, mass):
        S = np.asarray(S, float)
        self.days_, self.pos_ = sorted(set(day)), sorted(set(pos))
        X = self._design(day, pos, mass)
        med = np.nanmedian(S, axis=0)
        Y = np.where(np.isfinite(S), S, med)
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        nd = len(self.days_) if self.drift else 0
        self.offsets_ = {d: coef[i] for i, d in enumerate(self.days_)} if self.drift else {}
        self.curves_ = {p: (coef[nd + 2 * j], coef[nd + 2 * j + 1]) for j, p in enumerate(self.pos_)}
        resid = Y - X @ coef
        self.sigma_ = np.maximum(resid.std(axis=0, ddof=1), 1e-3)
        return self

    def predict(self, S, day):
        S = np.asarray(S, float)
        pred_p, pred_m = [], []
        for s, d in zip(S, day):
            r = s - self.offsets_.get(d, 0.0) if self.drift else s
            ok = np.isfinite(r)
            best = (np.inf, None, None)
            for p, (a, b) in self.curves_.items():
                curve = np.outer(self.grid, a[ok]) + np.outer(self.grid ** 2, b[ok])
                e = (((curve - r[ok]) / self.sigma_[ok]) ** 2).sum(axis=1)
                j = int(np.argmin(e))
                if e[j] < best[0]:
                    best = (e[j], p, self.grid[j])
            pred_p.append(best[1]); pred_m.append(best[2])
        return np.array(pred_p), np.array(pred_m)
