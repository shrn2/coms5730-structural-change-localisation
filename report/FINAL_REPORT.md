> **Superseded draft.** The final report is `report/FINAL_REPORT.pdf` (LaTeX source in `report/paper/`). It adds the related-work, background and assumption-check sections (including LDA/QDA); the results below are the same.

# Machine Learning for Vibration-Based Structural Change Detection and Localisation

**COM S 5730 – Machine Learning**  
**Team:** Yifei Chen, Shreyan Ganguly, Pushp Raj Poudel, Ravi Singh

## Abstract
This project investigates whether vibration measurements can detect and localise controlled structural changes on a laboratory cantilever beam: magnetic masses of 1–50 g at five positions (Ragnitz et al., 2026). We compare the generic signal features of the original proposal with output-only modal features obtained by Frequency Domain Decomposition (FDD), expressed relative to a same-day reference recording. The models are logistic regression, random forests, gradient boosting, one-class detectors, a physics-informed curve classifier, and the dataset authors' finite-element model-based method. All evaluation is grouped by structural state (leave-one-state-out and leave-one-mass-out over 34 mass states). It uses nested hyperparameter selection, bootstrap confidence intervals, McNemar tests, and label-permutation tests that control for the measurement day, which is confounded with position in this dataset. Modal features localise 85–91 % of the states with standard classifiers and 97 % (33/34, mean error 1.2 cm) with the physics-informed classifier, against at most 79 % for the generic features. One-class detectors on same-day referenced modal features separate 30 of 34 changed states from held-out halves of the reference recordings (balanced accuracy 0.94), whereas the generic features fail at detection. Because each day has only one reference recording, the false-alarm rate for independent recordings cannot be measured. The detections that can conservatively be credited to the mass reach down to between 1 g (at the tip) and 10 g (at 40 cm), depending on position. Nonlinear models do not significantly outperform logistic regression. Performance is driven by feature representation and reference normalisation, and it is limited by the number of distinct structural states rather than by the number of signal windows.

## 1. Introduction
Structural changes such as added mass, stiffness variation, connection degradation, or local damage alter the measured vibration characteristics of a structure. Mapping multichannel vibration data to the presence and the location of such a change is difficult: the response is noisy, multivariate and globally coupled, and the environment changes it as well. This project studies the detection and localisation of controlled added masses on a laboratory cantilever beam with machine-learning models. The objective is not only predictive accuracy but also an understanding of which feature representations and model classes generalise to structural states that were never seen during training.

### Research questions

1. Can vibration measurements distinguish a reference state from a changed structural state?
2. Can the position of the structural change be localised among 40, 60, 80, 100 and 120 cm?
3. How do feature representation, sensor information, training-sample size and model complexity affect generalisation?
4. Do nonlinear models materially improve over interpretable linear baselines?

## 2. Dataset
We use the *Cantilever Beam Dataset for Structural Change Localisation* (Ragnitz et al., 2026). The structure is a vertical steel cantilever, 1.2 m high and 3 mm thick, whose width tapers from about 150 mm at the clamp to about 18 mm at the free end. A contactless shaker at the base applies broadband white-noise excitation, and four accelerometers at 50, 72, 94 and 116 cm record the response at 600 Hz. Magnetic masses were attached at 40, 60, 80, 100 and 120 cm (the tip).

Checking the downloaded files gave a slightly different picture from the dataset description:

* There are **37 recordings**: one reference recording on each of the three measurement days, plus **34 mass states**. The "35 structural states" of the dataset ReadMe count the unloaded beam once.
* Masses of 1, 2.5, 5, 10, 25 and 50 g were applied at every position. In addition, **15 g and 20 g were applied at 40 cm and 60 cm only**. The localisation classes therefore contain 8/8/6/6/6 states.
* Each recording lasts about 5 min (the day-3 reference lasts 10.6 min). The four channels are stored in reverse order (Acc4 to Acc1), so they are reordered by name when loaded.
* **The measurement day is correlated with position and mass** (Figure 1). Day 2 contains only the 40 and 60 cm states (5–50 g); day 1 contains 80/100/120 cm at 10–50 g plus 60 cm/50 g; day 3 contains every position at 1 and 2.5 g plus 80/100/120 cm at 5 g. Any feature that identifies the measurement day therefore carries information about the label, which we control for explicitly (Section 7.8).
* The dataset also provides identified natural frequencies of modes 2–4 from 30 s windows (`LiveBeamModalData.mat`) and a MATLAB finite-element (FE) model of the beam (`MassChanges.m`).
* Seven recordings contain short knocks, for example the first 5 s of 80 cm/10 g and the first 3 s of the day-3 reference. Windows containing them are removed (Section 4).

![Figure 1](../results/figures/data_design_matrix.png)
<p class="caption">Figure 1. Measurement day of each mass state. Position and day are strongly associated.</p>

## 3. Machine-learning formulation
The unit of analysis is the **structural state** (one recording). Each recording is cut into analysis windows, which are the training samples, but every window of a recording shares one group identifier, and all headline metrics are computed per state.

**Task A – Detection.** Binary target: reference vs. changed state. The samples are the windows of the 34 mass states and the held-out windows of the three reference recordings (Section 4), giving 37 groups.

**Task B – Localisation.** Five-class target among the 34 mass states: 40, 60, 80, 100 or 120 cm.

## 4. Data processing and leakage control

* **Windowing.** 30 s windows with 50 % overlap, matching the 30 s identification windows of the dataset authors. Signals for modal analysis are high-passed at 1 Hz (4th-order zero-phase Butterworth). A window is discarded if any channel deviates from its median by more than 15 robust standard deviations (median absolute deviation). This removed 12 of 767 windows in 7 recordings; 749 windows remain, with 16–38 per recording (median 20).
* **References.** Each reference recording is split in time. Windows that end before the midpoint (the "first half") only define that day's baseline and are never used as samples. Windows that start after the midpoint are held-out reference samples for detection. The six windows that straddle the midpoint are dropped. For localisation, where the references are never samples, the whole reference recording defines the baseline.
* **Grouped evaluation.** The main protocol is **leave-one-state-out (LOSO)**: 34 folds for Task B, 37 for Task A. Window class probabilities of the held-out state are averaged into one prediction. **Leave-one-mass-out (LOMO)** holds out all states of one mass value (8 folds) to test generalisation to unseen severities.
* **Hyperparameters.** For Task B they are selected by **nested** cross-validation: a 4-fold stratified group split of the training states only, with window-level balanced accuracy as the score. Task A has only three reference recordings, which makes inner validation folds degenerate, so its models use fixed default settings. To limit run time, the random forests in the sensor and window-length ablations, and all models in the permutation tests, learning curves and validation curves, also use fixed settings; their numbers therefore differ slightly from Table 2.
* **In-fold transforms.** The drift correction (Section 5.4) and the derived direction features are fitted on the training states of every outer fold, every inner tuning fold and every permutation. Reference-relative and drift-corrected features are never stored in the feature tables.
* **Explicit feature lists.** Every feature set is defined by name (`src/features.py`), so bookkeeping columns such as day, window index or quality flags can never enter a model.

## 5. Features
### 5.1 Proposal features (baseline)
These are computed per sensor on the raw window, exactly as proposed.

* **Time domain:** mean, standard deviation, RMS, absolute peak, peak-to-peak, crest factor, skewness and kurtosis.
* **Frequency domain** (Welch, 2048-point segments, i.e. 0.29 Hz resolution, 0.5–150 Hz): spectral centroid, bandwidth, entropy, band power, and the frequencies and heights of the five largest PSD peaks.
* **Cross-sensor:** the six pairwise correlations and three RMS ratios.

This gives 97 features. "time" denotes the 41 time-domain and cross-sensor features, "spectral" the 56 spectral features, and "generic" all 97.

### 5.2 Modal features from Frequency Domain Decomposition (FDD)
For each window the 4×4 cross-spectral density (CSD) matrix of the accelerometers is estimated with Welch averaging (Hann window, 4096-point segments, 50 % overlap, zero-padded four times) and decomposed by singular value decomposition at each frequency line (Brincker et al., 2001). Peaks of the first singular value are natural frequencies, and the corresponding singular vector is the operational mode shape at the four sensors (Figure 2).

Within a search band per mode, the spectral maximum is refined by fitting a single-degree-of-freedom resonance with a flat background to the log singular value. This gives a sub-bin frequency and a damping ratio:

$$\log s_1(f) \approx \log\!\Big(\frac{A}{(f_n^2-f^2)^2+(2\zeta f_n f)^2} + B\Big).$$

The bands are 12.0–14.4, 30.0–34.8, 57–65.5, 88–106 and 148–168 Hz for modes 2–6. They are wide enough for the largest mass-induced drop (about −9 % for 50 g at the tip). Lines within ±0.3 Hz of the 50 Hz mains harmonics are masked.

Mode 1 (about 3.6 Hz) is too weakly excited by the base shaker to be tracked in single 30 s windows: its per-window scatter is 5–9 %. It is therefore estimated once per recording from the CSD matrix averaged over all accepted windows (16384-point segments, 0.037 Hz resolution) and entered as a state-level feature.

Per window this gives 31 **FDD absolute** features: frequencies and damping ratios of modes 2–6, 20 mode-shape components, and the state-level mode-1 frequency.

![Figure 2](../results/figures/fdd_spectra.png)
<p class="caption">Figure 2. First singular value of the CSD matrix for the day-1 reference and two 50 g states; grey bands are the mode search bands.</p>

### 5.3 Reference-relative features
Environmental conditions change the absolute frequencies from day to day, so every feature is also expressed relative to the **same-day reference recording**:

* the frequency shift $\Delta f_k = 100\,(f_k/f_{k,\mathrm{ref}} - 1)$ in % for modes 1–6;
* the damping change;
* the Modal Assurance Criterion (MAC) between the mode shape and the reference shape;
* the sign-aligned change of each mode-shape component.

Together these form the 36 **FDD relative** features.

To first order, an added point mass $m$ at position $x$ changes mode $k$ by $\Delta f_k/f_k \approx -\tfrac12 m\,\phi_k(x)^2$ (mass-normalised mode shapes). The shift *pattern* across modes therefore encodes where the mass is, and its magnitude encodes how much mass there is; this is the frequency-ratio principle behind classical localisation (Cawley & Adams, 1979). The unit vector $\Delta f/\lVert\Delta f\rVert$, called **shift direction**, is therefore used as a severity-independent feature set. Figure 3 shows that the measured shift patterns closely follow the FE model.

![Figure 3](../results/figures/shift_fingerprints_25g.png)
<p class="caption">Figure 3. Measured (FDD, same-day reference) and FE-predicted frequency shifts for 25 g at each position.</p>

### 5.4 In-fold drift correction
Even relative to the same-day reference, the mass states of one day can share a small offset: the reference was recorded at a different time than the other states. Because day and position are correlated, simply mean-centring each day would also remove genuine position information (day 2 contains only 40 and 60 cm). We therefore estimate, on the training states of each fold, one model per feature:

$$x_s = c_{\mathrm{day}(s)} + a_{\mathrm{pos}(s)}\,m_s + b_{\mathrm{pos}(s)}\,m_s^2 + e_s .$$

The mass effect has no intercept, which identifies the day offsets $c_d$. These offsets are then subtracted from every sample of that day. Only the day of a test sample is used, never its position or mass. This correction is compared against no correction as an ablation. In Task B it is applied to all FDD relative features (frequency, damping, MAC and mode-shape changes). Because the same per-day constants are subtracted from training and test states alike, a misfit of the mass curves only shifts all states of a day together. The offsets are only approximately identified: day 1 has no state below 10 g and day 2 none below 5 g, so their offsets are extrapolated through the mass curves and can partly absorb misfit of those curves.

### 5.5 Validation of the modal features
The FDD frequencies were compared with the frequencies published by the dataset authors for the same states (Table 1, Figure 4):

* the mean differences are 0.002, 0.023 and 0.050 Hz for modes 2–4, i.e. 0.01–0.08 %;
* the per-state scatter of the differences is 0.005–0.014 Hz;
* the median per-window standard deviations of 0.020, 0.035 and 0.052 Hz are comparable to the published identification uncertainties;
* the FDD mode shapes agree with the FE model's mode shapes at the sensor locations (MAC 0.93, 0.997, 0.987, 0.994 and 0.966 for modes 2–6).

The comparison also exposed a property of the published table. The reference values paired with the day-3 states (33.75/63.55 Hz for modes 3/4) match the **day-1** reference recording (33.77/63.59 Hz by FDD), not the day-3 reference recording (33.92/63.84 Hz). In the published shifts, the day-3 states are therefore offset by roughly +0.3–0.4 % in modes 3–4: the yellow points in Figure 4 sit to the right of the diagonal. Referencing each state to its own day's recording removes most of this offset. Table 3 (Section 9.1) shows the consequence for localisation.

**Table 1.** Validation of the FDD modal features: 34 mass states, window means. The shift correlation and RMSE compare FDD shifts against the same-day reference with the published shifts; the RMSE mainly reflects the different reference values described above.

| Mode | FDD − published, mean (Hz) | (%) | SD over states (Hz) | Median per-window SD (Hz) | Shift correlation | Shift RMSE (%) | MAC FDD vs FE |
|---|---|---|---|---|---|---|---|
| 2 (13.9 Hz) | +0.002 | +0.01 | 0.005 | 0.020 | 0.9996 | 0.06 | 0.931 |
| 3 (33.8 Hz) | +0.023 | +0.07 | 0.012 | 0.035 | 0.995 | 0.30 | 0.997 |
| 4 (63.7 Hz) | +0.050 | +0.08 | 0.014 | 0.052 | 0.993 | 0.23 | 0.987 |
| 5 (100 Hz) | – | – | – | – | – | – | 0.994 |
| 6 (163 Hz) | – | – | – | – | – | – | 0.966 |

![Figure 4](../results/figures/fdd_validation.png)
<p class="caption">Figure 4. Per-state frequency shift: FDD against the same-day reference (this work) vs. the published shifts (colour = day).</p>

## 6. Models

* **Logistic regression** (multinomial, L2 penalty, standardised inputs, balanced class weights; C ∈ {0.01, 0.1, 1, 10, 100}). This is the interpretable linear baseline.
* **Random forest** (300 trees, √p features per split, balanced class weights; maximum depth ∈ {2, 4, 8, unlimited}).
* **Histogram gradient boosting** (150 iterations, balanced class weights; learning rate ∈ {0.05, 0.1} × maximum depth ∈ {2, 3}).
* **One-class detectors for Task A.** They are trained on reference windows only, which is the usual monitoring setting in which no damaged data exist:
    * Mahalanobis distance with a Ledoit–Wolf covariance;
    * one-class SVM (RBF kernel, ν = 0.05);
    * isolation forest (300 trees).

    The decision threshold is the 95th percentile of *out-of-sample* reference-window scores, obtained by leave-one-reference-out within the training fold. A state is flagged when more than half of its windows exceed the threshold.

* **Physics-informed curve classifier (Task B).** From the training states, each position $p$ gets a smooth shift curve in the (unknown) mass, $\Delta f(m) = a_p m + b_p m^2$, over modes 1–6. A test state is assigned to the position whose curve passes closest to its measured shift vector, weighted by the per-mode residual scale; the mass along the curve is estimated at the same time. The classifier has two parameters per mode and position, and an optional day-offset term implements the drift correction.
* **FE model-based baseline (Task B).** This is the authors' intended method, without any training. The FE model was ported from `MassChanges.m`: an Euler–Bernoulli beam with 120 elements, the sensor and attachment masses, and a point mass at any node from 7 to 120 cm. It predicts the relative frequency shifts on a grid of masses from 0 to 100 g in 0.5 g steps. A state is assigned to the candidate position whose best-matching mass minimises the squared shift mismatch over modes 2–4, as in the authors' objective, or over modes 1–4. Its frequencies agree with the measured reference frequencies to within about 1.5 % for modes 1–4 and 3–4 % for modes 5–6.
* **Day-only baseline.** The most frequent position among the training states measured on the same day. This quantifies how much the measurement day alone reveals.

No neural network was trained. With 34 independent structural states, the sample-size experiment (Section 9.5) shows that more windows do not add information, so the data do not justify a raw-signal neural network.

## 7. Experiments

1. **Main comparison (7.1):** all feature sets × all models on identical LOSO folds.
2. **Feature ablation (7.2):**
    * time vs. spectral vs. generic (proposal);
    * FDD absolute vs. FDD relative vs. FDD relative + drift vs. shift direction;
    * generic + FDD combined.
3. **Sensor ablation (7.3):** FDD features (modes 2–6) from every one of the 15 subsets of the four accelerometers, and proposal features from every subset, with a greedy forward-selection path.
4. **Sample complexity (7.4):**
    * (a) training on k = 5…33 randomly chosen training states (at least one per position, 20 repeats);
    * (b) training on all states but only w = 1…all windows per state.
5. **Model complexity (7.5):** validation curves for C, forest depth and number of boosting iterations, with training accuracy for comparison.
6. **Window length (7.6):** 10, 20, 30 and 60 s windows, trading frequency resolution against the number of windows.
7. **Severity generalisation (7.7):** leave-one-mass-out.
8. **Controls (7.8):**
    * the day-only baseline;
    * label-permutation tests that permute positions **within each day** (keeping the day–position association, so the null distribution includes everything the day alone explains) and globally;
    * how well each feature family predicts the measurement day.

## 8. Evaluation metrics
**Localisation:** state-level accuracy, macro-averaged precision, recall and F1 (each position weighs equally), mean absolute localisation error in cm, and the share of states localised within ±20 cm (at most one neighbouring position away).

**Detection:**

* ROC-AUC of the state score;
* balanced accuracy, because always answering "changed" would already reach 34/37 = 92 % accuracy;
* detection rate per mass;
* false alarms on the three held-out same-day reference halves;
* false alarms on the same reference halves referenced to a *different* day's baseline (a cross-day negative control).

**Uncertainty:**

* 95 % bootstrap intervals (2000 resamples of structural states, not windows);
* exact McNemar tests for paired comparisons on the same 34 states;
* permutation p-values (200 permutations for logistic regression and the curve classifier, 100 for the random forest; fixed default hyperparameters inside permutations).

## 9. Results
All numbers below are per structural state, from leave-one-state-out evaluation unless stated otherwise. Brackets are 95 % bootstrap intervals over states. With 34 states, one state corresponds to 2.9 accuracy points.

### 9.1 Localisation (Task B): main comparison
**Table 2.** Localisation accuracy of the machine-learning models (34 states, nested hyperparameter selection).

| Feature set | # features | Logistic regression | Random forest | Gradient boosting |
|---|---|---|---|---|
| time (proposal) | 41 | 0.62 [0.44, 0.76] | 0.50 [0.32, 0.68] | 0.53 [0.35, 0.71] |
| spectral (proposal) | 56 | 0.76 [0.62, 0.88] | 0.59 [0.41, 0.76] | 0.79 [0.65, 0.91] |
| generic = time + spectral + cross-sensor (proposal) | 97 | 0.68 [0.53, 0.82] | 0.62 [0.44, 0.76] | 0.71 [0.56, 0.85] |
| FDD absolute | 31 | 0.88 [0.76, 0.97] | 0.85 [0.74, 0.97] | 0.79 [0.65, 0.91] |
| FDD relative | 36 | 0.85 [0.74, 0.97] | 0.85 [0.74, 0.97] | 0.71 [0.53, 0.85] |
| FDD relative + drift correction | 36 | 0.85 [0.74, 0.97] | 0.85 [0.74, 0.97] | 0.74 [0.56, 0.88] |
| FDD shift direction + drift correction | 6 | **0.91 [0.79, 1.00]** | 0.85 [0.74, 0.97] | 0.79 [0.65, 0.91] |
| generic + FDD relative + drift correction | 133 | 0.71 [0.53, 0.85] | 0.74 [0.59, 0.88] | 0.79 [0.65, 0.91] |

**Table 3.** Physics-based models and baselines (34 states). MAE = mean absolute localisation error.

| Input | Model | Accuracy [95 % CI] | MAE (cm) |
|---|---|---|---|
| FDD shifts, same-day reference (modes 1–6) | physics-informed curve classifier | **0.97 [0.91, 1.00]** | 1.2 |
| | … + drift correction | 0.94 [0.85, 1.00] | 2.4 |
| FDD shifts, same-day reference (modes 2–4) | FE model-based (authors' objective, no training) | 0.88 [0.76, 0.97] | 5.9 |
| | … + drift correction | 0.94 [0.85, 1.00] | 2.4 |
| FDD shifts, same-day reference (modes 1–4) | FE model-based | 0.94 [0.85, 1.00] | 1.8 |
| | … + drift correction | 0.85 [0.71, 0.97] | 6.5 |
| published shifts (modes 2–4) | physics-informed curve classifier | 0.74 [0.59, 0.88] | 11.8 |
| | … + drift correction | 0.94 [0.85, 1.00] | 2.4 |
| published shifts (modes 2–4) | FE model-based | 0.79 [0.65, 0.91] | 9.4 |
| | … + drift correction | 0.82 [0.68, 0.94] | 7.1 |
| measurement day only | day-only baseline | 0.18 [0.06, 0.32] | 21.2 |

The main findings are the following.

* **Feature representation dominates the model choice.** The proposal features reach at most 0.79 (spectral features with gradient boosting) and 0.62–0.71 when all 97 are used. The FDD modal features reach 0.85–0.91 with logistic regression and random forests. In a paired McNemar test against the best proposal-feature model (spectral + boosting, 0.79), the best FDD model (shift direction + logistic regression, 0.91) is right on 5 states the proposal model misses and wrong on 1 it gets right (p = 0.22). Against all 97 proposal features with boosting (0.71), the split is 8 vs 1 (p = 0.039).
* **Physics-informed structure helps most.** The curve classifier, which learns two shape parameters per mode and position from the training states, localises 33 of 34 states with a mean error of 1.2 cm. It is significantly better than the best proposal-feature model (spectral + boosting: 6 vs 0 discordant states, p = 0.031). Against the best FDD machine-learning model (2 vs 0, p = 0.50) and the FE model-based method (3 vs 0, p = 0.25) it shows the same tendency, but with 34 states those differences are not significant.
* **The model-based method works but is limited by model error.** Without any training, the authors' FE approach localises 0.88 of the states (0.94 with modes 1–4). The FE model over-predicts the shifts at the tip (Figure 3). The data-driven curve classifier learns the actual shift curves and does not inherit this model error.
* **The severity-independent shift direction is the best machine-learning input.** It achieves 0.91 with only six features, better than the 36 full relative features (0.85), because the classifier no longer has to learn the mass-dependent magnitude.
* **Adding the proposal features to the modal features hurts** logistic regression: 0.85 drops to 0.71.

![Figure 5](../results/figures/taskB_accuracy_by_mass.png)
<p class="caption">Figure 5. Localisation accuracy by added mass (LOSO, per state).</p>

**Where the errors are.** For the best modal models (the curve classifier, and logistic regression and random forests on FDD features), the errors concentrate at 1 g (Figure 5). Every state of 5 g or more is localised correctly except one (40 cm/5 g with the direction features). Gradient boosting on modal features also misses a few heavier states. The proposal features also fail at 2.5 g and miss two states of 10 g or more (60 cm/50 g and 80 cm/10 g).

The remaining modal errors are confusions between **40 and 80 cm** and between **60 and 100 cm** (Figure 6). These are exactly the position pairs with similar shift patterns: mode 4 barely moves for a mass at 40 or 80 cm, and mode 3 barely moves at 60 or 100 cm (Figure 3).

* The curve classifier's single error is 80 cm/1 g, predicted as 40 cm.
* The three errors of the direction-feature model are 40→80 cm (5 g), 60→100 cm (1 g) and 80→40 cm (1 g).

![Figure 6a](../results/figures/taskB_confusion_generic.png)
![Figure 6b](../results/figures/taskB_confusion_fdd_best.png)
![Figure 6c](../results/figures/taskB_confusion_physcurve.png)
<p class="caption">Figure 6. Confusion matrices (LOSO): best proposal-feature model, best FDD machine-learning model, physics-informed curve classifier.</p>

### 9.2 Controls: do the models use the measurement day?
Because day and position are correlated, a model could score above chance by recognising the measurement session instead of the structure.

**The proposal features contain a strong session fingerprint.** They identify the measurement day of a held-out state perfectly (accuracy 1.00 for the time-domain and generic sets; 0.91–0.97 for the spectral set). Their most important random-forest inputs are the per-sensor signal means, i.e. accelerometer DC offsets, which describe the measurement session and not the structure (Figure 8).

The FDD features predict the day with 0.82–0.88 accuracy. This is expected from the design itself: the shifts encode position and mass, and those determine the day.

The decisive control is the permutation test (Table 4). Permuting positions **within each day** keeps everything that the day alone could explain. All three models remain far above this null distribution (p at the minimum attainable value). The day-only baseline itself localises only 0.18 of the states. That is below chance because leaving a state out removes it from its own day's count; the best in-sample assignment of one position per day would reach 12/34 = 0.35, which the within-day permutation null already includes.

**Table 4.** Label-permutation tests (fixed default hyperparameters, so the observed accuracies differ slightly from Table 2).

| Model | Observed accuracy | Within-day null: mean / 95th pct. | p | Global null: mean / 95th pct. | p |
|---|---|---|---|---|---|
| Proposal features, random forest (100 perm.) | 0.59 | 0.22 / 0.35 | 0.010 | 0.17 / 0.32 | 0.010 |
| FDD relative + drift, logistic regression (200 perm.) | 0.79 | 0.25 / 0.41 | 0.005 | 0.20 / 0.35 | 0.005 |
| Physics-informed curve classifier (200 perm.) | 0.97 | 0.25 / 0.41 | 0.005 | 0.20 / 0.32 | 0.005 |

### 9.3 Detection (Task A)
**Table 5.** Detection, leave-one-state-out over 34 mass states and 3 held-out reference halves (all 18 configurations). Positive class = changed. The negatives are the second halves of the reference recordings. Under "same day" they are compared with a baseline from the first half of the same recording; under "cross day", with another day's baseline.

| Features | Detector | AUC [95 % CI] | Balanced acc. | Detected states | False alarms (same day) | False alarms (cross day) |
|---|---|---|---|---|---|---|
| generic (proposal) | logistic regression | 0.70 [0.50, 0.89] | 0.47 | 32/34 | 3/3 | – |
| generic (proposal) | random forest | 0.63 [0.43, 0.81] | 0.50 | 34/34 | 3/3 | – |
| generic (proposal) | gradient boosting | 0.33 [0.00, 0.62] | 0.50 | 34/34 | 3/3 | – |
| generic (proposal) | Mahalanobis | 0.50 [0.27, 0.72] | 0.51 | 1/34 | 0/3 | – |
| generic (proposal) | one-class SVM | 0.68 [0.46, 0.86] | 0.40 | 16/34 | 2/3 | – |
| generic (proposal) | isolation forest | 0.66 [0.49, 0.82] | 0.63 | 9/34 | 0/3 | – |
| FDD absolute | logistic regression | 0.88 [0.71, 1.00] | 0.59 | 29/34 | 2/3 | – |
| FDD absolute | random forest | 0.83 [0.67, 0.96] | 0.50 | 34/34 | 3/3 | – |
| FDD absolute | gradient boosting | 0.77 [0.57, 0.94] | 0.50 | 34/34 | 3/3 | – |
| FDD absolute | Mahalanobis | 0.77 [0.56, 0.94] | 0.81 | 21/34 | 0/3 | – |
| FDD absolute | one-class SVM | 0.85 [0.67, 0.97] | 0.70 | 25/34 | 1/3 | – |
| FDD absolute | isolation forest | 0.74 [0.57, 0.89] | 0.71 | 14/34 | 0/3 | – |
| FDD relative | logistic regression | 0.95 [0.81, 1.00] | 0.77 | 30/34 | 1/3 | 0/3 |
| FDD relative | random forest | 0.96 [0.89, 1.00] | 0.50 | 34/34 | 3/3 | 3/3 |
| FDD relative | gradient boosting | 0.98 [0.91, 1.00] | 0.83 | 34/34 | 1/3 | 3/3 |
| FDD relative | Mahalanobis | 0.95 [0.86, 1.00] | 0.91 | 28/34 | 0/3 | 2/3 |
| FDD relative | one-class SVM | 0.95 [0.86, 1.00] | **0.94** | 30/34 | 0/3 | 3/3 |
| FDD relative | isolation forest | 0.91 [0.80, 1.00] | 0.91 | 28/34 | 0/3 | 1/3 |

**Proposal features cannot detect the change.** Supervised models flag every held-out reference as changed, so their balanced accuracy is about 0.5. The one-class detectors either miss most changes or raise false alarms.

**Same-day referenced modal features separate changed states from the reference data.** The one-class SVM flags 30 of 34 mass states and none of the held-out reference halves (balanced accuracy 0.94); the Mahalanobis and isolation-forest detectors reach 0.91.

**Supervised classifiers rank well but are poorly calibrated.** They rank the states well (AUC up to 0.98), but at the default threshold they also flag references. With only three reference recordings, a supervised decision boundary for the "unchanged" class is poorly determined. This is why one-class detectors trained on reference data are the more appropriate approach here.

**Which states are detected.** Figure 7 breaks detection down by mass. Every detector on FDD relative features flags every state from 5 g upwards, and the one-class SVM also flags all 2.5 g states. At 1 g, the detectors without false alarms flag only the tip position (120 cm).

**What the false-alarm estimate can and cannot show.** The held-out negatives are compared with a baseline from the *same* recording, whereas every mass state is a separate recording made at another time of the day. The 0/3 false alarms therefore do not show how often an independent recording of the unchanged beam would be flagged. Part of a mass state's deviation can also be a session offset rather than the mass. With one reference recording per day, the false-alarm rate for independent recordings cannot be measured from this dataset.

Two conservative checks bound how much of the detection can be credited to the mass (`scripts/11_detection_sensitivity.py`):

* **Session offset removed.** One-class detectors on the frequency shifts alone (modes 2–6) perform like those on the full feature set: 27–29 of 34 states detected, 0/3 false alarms. In each fold, each day's session offset was estimated from the training mass states with the drift model (Section 5.4) and subtracted from the mass states before scoring. Then 26–27 states remain detected:
    * every state of 10 g or more;
    * 5 g at 60–120 cm;
    * 2.5 g at 100 and 120 cm (and at 60 cm for two of the three detectors);
    * 1 g only at 120 cm.

    Here the offsets are subtracted from the mass states but not from the references, so any misfit of the mass curves would become an artificial difference. For mode-shape, damping and MAC features this made every state "detectable"; the check therefore uses frequency shifts only. (In Task B the same constants are subtracted from all states of a day, so this artefact cannot arise there.)

* **Shift relative to the session offsets.** After same-day referencing, the estimated offsets between a day's reference recording and its other recordings reach about 0.10–0.24 %, depending on the mode (approximate; Section 5.4). A state's shift is credited to the mass only if, in at least one mode, it is at least twice the largest such offset (Table 5b). By this rule, every state of 5 g or more qualifies, 2.5 g at 60, 100 and 120 cm, and 1 g at 100 and 120 cm.

Taking both checks together, the detection that can be credited to the mass reaches down to 10 g at 40 cm, 5 g at 80 cm, 2.5 g at 60 and 100 cm, and 1 g at 120 cm. Every 40 cm state of 5 g or more was recorded on day 2, so the 40 cm limit depends on the day-2 offset estimate. Smaller changes cannot be separated from session-to-session variation with this experimental design.

**Table 5b.** Largest frequency shift of each state (modes 1–4 and 6), divided by the largest session offset of the same mode. Values of 2 or more (bold) are credited to the mass.

| Position | 1 g | 2.5 g | 5 g | 10 g | 15 g | 20 g | 25 g | 50 g |
|---|---|---|---|---|---|---|---|---|
| 40 cm | 1.1 | 1.1 | **2.3** | **3.7** | **5.1** | **5.5** | **7.1** | **12.9** |
| 60 cm | 1.0 | **2.3** | **4.6** | **8.1** | **11.2** | **15.0** | **17.1** | **32.7** |
| 80 cm | 0.6 | 1.5 | **6.8** | **6.3** | – | – | **15.1** | **31.1** |
| 100 cm | **2.4** | **2.9** | **9.4** | **16.5** | – | – | **42.6** | **78.2** |
| 120 cm | **2.9** | **8.2** | **15.4** | **32.1** | – | – | **75.8** | **136.4** |

**The baseline must come from the same day.** In the cross-day control, a reference recording is compared against *another day's* baseline. The one-class detectors then flag 1–3 of the 3 reference halves. Day-to-day variation therefore exceeds the within-session detection threshold.

![Figure 7](../results/figures/taskA_detection_by_mass.png)
<p class="caption">Figure 7. Detection rate by added mass (LOSO).</p>

### 9.4 Feature importance
For the FDD relative features with drift correction, the random forest relies mostly on mode-shape changes (the component changes of modes 6, 4 and 3) and on the frequency shifts of modes 1 and 4 (Figure 8). For the proposal features, the sensor means (DC offsets) rank highest, which matches their perfect day prediction in Section 9.2. These importances are model-specific and describe association, not causation.

![Figure 8a](../results/figures/taskB_rf_importance_fdd.png)
![Figure 8b](../results/figures/taskB_rf_importance_generic.png)
<p class="caption">Figure 8. Random-forest feature importance (fitted on all 34 states, interpretation only): FDD relative + drift (top), proposal features (bottom).</p>

### 9.5 Ablations
**Feature representation (Table 2).**

* Among the proposal features, the spectral set (0.59–0.79) beats the time-domain set (0.50–0.62). Using all 97 together is *worse* than the spectral set alone, because the time-domain statistics mostly add session-specific dimensions.
* Modal features are better than every proposal set for every model.
* Absolute and same-day-relative modal features perform similarly for localisation (0.88 vs 0.85 with logistic regression; 1 state difference, p = 1.0).
* The six-dimensional shift direction is the best machine-learning input (0.91).
* Mode 1, estimated per recording, is useful: without it, the curve classifier drops from 0.97 to 0.91 (Table 6, "all 4"). Mode 1 is the mode that separates 40 cm from 80 cm and 60 cm from 100 cm most clearly (Figure 3).

**Drift correction (Tables 2 and 3).** After same-day referencing, the remaining day offsets estimated by the drift model are at most 0.24 % (0.47 % for the noisy mode 5); these estimates are approximate (Section 5.4) and listed in `results/tables/session_offsets_same_day_reference.csv`.

* Removing them changes nothing for logistic regression and the random forest: the predictions are identical.
* It costs the curve classifier one state (0.97 → 0.94), probably because the estimated offsets add noise.
* For the *published* shifts, whose day-3 states are paired with another day's reference, the same correction raises the curve classifier from 0.74 to 0.94 and the FE method from 0.79 to 0.82.

The correction is therefore essential when the baseline does not come from the same session, and unnecessary when it does.

**Sensor information.** Table 6 and Figure 9 cover every subset of the four accelerometers.

* **Frequencies are a global property of the beam.** The curve classifier using modes 2–6 from the single accelerometer at 72 cm (0.91) is as accurate as with all four sensors (0.91). The worst single sensor (94 cm, 0.74) sits almost exactly on a node of modes 2 and 6 in the FE model (relative amplitude 0.02–0.03), so those two frequencies are poorly observed there.
* **Mode-shape features gain only a little from more sensors.** Logistic regression on the full FDD relative set rises from 0.82 (best single sensor) to 0.88 with three sensors.
* **The proposal features depend strongly on which sensor is used** (0.26–0.62 for single sensors) and do not improve when all four are combined.

Because the subsets are ranked by the same LOSO accuracy, Table 6 is descriptive.

**Table 6.** Best sensor subset of each size (LOSO accuracy); the last column is the worst single sensor.

| Features, model | best 1 | best 2 | best 3 | all 4 | worst 1 |
|---|---|---|---|---|---|
| frequency shifts (modes 2–6), curve classifier | 0.91 | 0.88 | 0.91 | 0.91 | 0.74 |
| FDD relative + drift (modes 2–6), logistic regression | 0.82 | 0.88 | 0.88 | 0.82 | 0.74 |
| FDD relative + drift (modes 2–6), random forest | 0.74 | 0.76 | 0.76 | 0.79 | 0.56 |
| generic (proposal), logistic regression | 0.59 | 0.71 | 0.71 | 0.68 | 0.26 |
| generic (proposal), random forest | 0.62 | 0.71 | 0.68 | 0.59 | 0.26 |

![Figure 9](../results/figures/ablation_sensors.png)
<p class="caption">Figure 9. Sensor ablation over all 15 subsets of the accelerometers (line = best subset of each size).</p>

**Sample complexity (Figure 10).**

* **More structural states help steadily.** With fixed default hyperparameters, logistic regression on FDD features goes from 0.49 with 5 training states to 0.79 with 30, and on the proposal features from 0.37 to 0.64. The machine-learning curves flatten between 30 and 33 states.
* **The physics-informed classifier is the most sample-efficient**, although its curve is not monotonic: 0.83, 0.75, 0.81, 0.88, 0.92, 0.95 and 0.97 for 5, 10, 15, 20, 25, 30 and 33 training states. With one state per position, the two-parameter curve per mode is underdetermined, and the least-squares fit reduces to a shift-direction template, which works well. With 10 states, some positions have only one or two states. The dip there is probably caused by unstable curve fits through one or two small-mass states.
* **More windows per state help little.** Training on one 30 s window per state instead of all of them costs the random forest on FDD features almost nothing (0.81 vs 0.82); logistic regression drops from 0.79 to 0.68. Windows from one recording are close to replicates.

The effective sample size is the number of structural states, not the number of windows. This is also why we did not train neural networks on raw windows.

![Figure 10](../results/figures/sample_size_curves.png)
<p class="caption">Figure 10. (a) Accuracy vs number of training structural states (20 random draws each); (b) accuracy vs windows per training state.</p>

**Window length (Figure 11).** Longer windows give more precise per-window frequencies: the median within-state SD of the mode-2 shift is 0.35 % at 10 s, 0.21 % at 20 s, 0.14 % at 30 s and 0.09 % at 60 s. In return there are fewer windows (63, 31, 20 and 9 per state).

* Between 10 and 30 s, accuracy shows no consistent trend: logistic regression on FDD features scores 0.91, 0.79 and 0.85, and the curve classifier 0.94, 0.85 and 0.97. The differences are 2–4 states, within the confidence intervals.
* 60 s windows are worse for logistic regression (0.68) and the curve classifier (0.85).
* 30 s, the authors' identification length, is the best or near-best setting for the modal models.

![Figure 11](../results/figures/ablation_window_length.png)
<p class="caption">Figure 11. Window length: localisation accuracy (left) and per-window frequency precision (right).</p>

**Model complexity (Figure 12).**

* **On modal features, simple models generalise best.**
    * Logistic regression needs only weak regularisation (0.85 for C = 10–100 vs 0.74 for C ≤ 0.1).
    * The random forest is best at depth 2 (0.88) and loses slightly at larger depths (0.82 unlimited).
    * Gradient boosting is best after 5–10 iterations (0.82) and degrades to 0.74–0.76 after 100–200, while training accuracy stays at 1.0: a textbook overfitting curve.
* **On the proposal features, complexity matters little** (logistic regression 0.62–0.76, random forest 0.53–0.68, boosting 0.68–0.71), with a large train–test gap throughout.

![Figure 12](../results/figures/ablation_model_complexity.png)
<p class="caption">Figure 12. Validation curves: LOSO accuracy (solid) and training accuracy (dashed).</p>

**Linear vs. nonlinear.** Paired McNemar tests compare logistic regression with the random forest and with gradient boosting on every feature set. None of the differences is significant (all p ≥ 0.06).

* On the modal features, logistic regression is at least as accurate as both nonlinear models; it beats boosting by 3–5 states (p = 0.06–0.25).
* Only on the proposal-based sets (spectral, generic, and generic + FDD) does boosting gain 1–3 states over logistic regression (p ≥ 0.25).

### 9.6 Generalisation to unseen masses (leave-one-mass-out)
**Table 7.** Leave-one-mass-out localisation: all states of one mass value are held out, 8 folds, pooled over 34 states. Selected configurations are shown; all 21 are in `results/tables/lomo_metrics.csv`. The LOSO column repeats Tables 2/3 for comparison.

| Features | Model | LOMO accuracy [95 % CI] | LOSO | 1 g | 2.5 g | 5 g | 10–50 g |
|---|---|---|---|---|---|---|---|
| generic (proposal) | logistic regression | 0.82 [0.68, 0.94] | 0.68 | 3/5 | 3/5 | 5/5 | 17/19 |
| generic (proposal) | gradient boosting | 0.79 [0.65, 0.91] | 0.71 | 3/5 | 2/5 | 5/5 | 17/19 |
| FDD relative | logistic regression | **1.00 [1.00, 1.00]** | 0.85 | 5/5 | 5/5 | 5/5 | 19/19 |
| FDD relative + drift | logistic regression | 0.91 [0.79, 1.00] | 0.85 | 2/5 | 5/5 | 5/5 | 19/19 |
| FDD shift direction + drift | random forest | 0.91 [0.82, 1.00] | 0.85 | 4/5 | 4/5 | 4/5 | 19/19 |
| FDD shifts | physics-informed curve classifier | 0.94 [0.85, 1.00] | 0.97 | 4/5 | 5/5 | 5/5 | 18/19 |
| FDD shifts | FE model-based (modes 1–4) | 0.94 [0.85, 1.00] | 0.94 | 4/5 | 4/5 | 5/5 | 19/19 |

Generalising to a mass value never seen in training is **not harder** than leave-one-state-out; most models score the same or higher. Across all configurations, the modal machine-learning models reach 0.79–1.00, and the curve classifier and the FE method 0.88–0.94 each (with or without drift correction).

A plausible explanation, consistent with where the errors occur, is the following. Under LOSO, a held-out 1 g state is classified while the four other 1 g states are in the training set: they were measured on the same day at other positions and have almost identical, near-zero shift vectors. Being its nearest neighbours, they pull it towards a wrong position. Under LOMO these near-duplicates are absent, and the decision regions learnt from the larger masses, which are separated by shift direction, extend down to small shifts. Logistic regression on the FDD relative features then localises all 34 states, including all five 1 g states; with only five such states, this should not be over-interpreted.

The curve classifier must extrapolate its quadratic mass curves outside the training range. It misplaces one 50 g state (40 → 80 cm) and the 80 cm/1 g state (80 → 40 cm), again within the 40/80 cm pair.

![Figure 13](../results/figures/lomo_accuracy_by_mass.png)
<p class="caption">Figure 13. Leave-one-mass-out accuracy by held-out mass.</p>

## 10. Discussion
**RQ1 – Detection.** Vibration measurements distinguish changed from reference states, provided two conditions hold: the features describe the structure rather than the measurement session, and the baseline comes from the same session.

* With same-day referenced modal features, one-class detectors trained only on reference data separate 28–30 of 34 changed states from the held-out reference halves (balanced accuracy 0.91–0.94, AUC 0.91–0.95).
* The proposal features cannot detect the change. They largely encode the session (e.g. accelerometer offsets), so a reference from another day looks as "changed" as a mass state.
* The held-out negatives come from the same recording as the baseline, so they cannot show how often an independent recording of the unchanged beam would be flagged. Two conservative checks credit the detection to the mass down to between 1 g (at the tip) and 10 g (at 40 cm), depending on position. One check removes the estimated session offset; the other requires a shift of at least twice the session offsets. Smaller changes cannot be separated from session effects with one reference recording per day, and comparing against another day's baseline produces false alarms.
* All false-alarm estimates rest on three reference recordings.

**RQ2 – Localisation.** The five positions can be distinguished.

* Modal features localise 85–91 % of the states with standard classifiers and 97 % (33/34, mean error 1.2 cm) with the physics-informed curve classifier.
* The best models localise every state of 5 g or more.
* The remaining errors involve the smallest masses and occur between position pairs with physically similar modal sensitivity (40/80 cm, 60/100 cm).
* The day-only baseline (0.18) and the within-day permutation tests (p ≤ 0.01) show that the accuracy is not explained by recognising the measurement session.

**RQ3 – What drives generalisation.**

* **Feature representation is the dominant factor**: 0.50–0.79 for the proposal features vs. 0.85–0.97 for modal features. The mass effects (0.02–9 % of a natural frequency) are, for most states, smaller than the 0.29 Hz resolution of the proposal's spectral features. Sub-bin, mode-aligned frequency estimates are therefore essential. The severity-independent shift direction is the best machine-learning representation.
* **Normalisation matters more than post-hoc correction.** Referencing each state to the same session's reference does most of the work. The in-fold drift correction rescues poorly referenced inputs (0.74 → 0.94 on the published shifts) but is neutral to slightly harmful once same-day references are used.
* **Sensors.** One well-placed accelerometer suffices for frequency-based localisation, because frequencies are global. Generic features depend strongly on sensor choice.
* **Sample size.** Performance is limited by the number of distinct structural states, not windows: the learning curves rise steadily up to about 30 training states, and one window per state is almost as good as twenty. The physics-informed model is the most sample-efficient (0.83 with one state per position, 0.97 with 33).
* **Model complexity.** On modal features, low-capacity models (weakly regularised logistic regression, depth-2 forests, few boosting iterations) generalise best; added capacity only overfits.
* **Unseen severities.** The modal models generalise to held-out mass values: 0.79–1.00 for the machine-learning models, 0.88–0.94 for the curve classifier and the FE method.

**RQ4 – Linear vs. nonlinear.** Nonlinear models do not materially improve over the linear baseline. Random forests and gradient boosting never significantly beat logistic regression, and on the modal features logistic regression is as good as or better than both. The best model overall is a structured, low-parameter model whose form follows the physics; it is significantly better than the best nonlinear model on the proposal features (spectral + boosting: 6 vs 0 discordant states, p = 0.031). In the right representation the problem is close to linear: at a fixed position, frequency shifts are nearly proportional to the added mass, with mild saturation only for heavy masses near the tip.

**Data-driven vs. model-based.** The authors' FE model-based method needs no training and localises 0.88–0.94 of the states. The data-driven curve classifier reaches 0.97 because it learns the actual shift curves, whereas the FE model over-predicts the shifts near the tip (Figure 3). A natural next step is to combine the two, using FE simulations as prior information and correcting them with measured states.

## 11. Limitations

* **Few independent units.** There are only 34 mass states, so confidence intervals are ±0.1–0.15 wide, and most differences between the better models are not statistically significant. Many configurations were compared, so "best-of" selections (e.g. the best-vs-best McNemar test, the best sensor subsets) are optimistic.
* **Exploration on the same data.** Some design choices were informed by exploratory analysis of the same dataset; for example, the curve-classifier form was first tried on the published shifts. All reported numbers are still leave-one-state-out or leave-one-mass-out, without any information from the test state.
* **Controlled masses on one beam.** The changes are added magnetic masses on one laboratory beam measured on three days. The results do not automatically transfer to cracks, stiffness loss, other structures, or field conditions with larger temperature and load variation.
* **Day confounded with position.** Day and position are confounded by the experimental design, so generalisation to a new measurement day cannot be tested cleanly. The within-day permutation test controls for the day, but subtle session effects cannot be ruled out entirely.
* **Three reference recordings.** Detection false-alarm estimates rest on three held-out reference halves, each compared with the other half of the same recording. The false-alarm rate for independent recordings of the unchanged beam therefore cannot be estimated. The detection models use default hyperparameters.
* **Mode quality.** Mode 1 is weakly excited and is estimated per recording; modes 5 and 6 are noisier. The FE model was used as published, without recalibration.

## 12. Conclusions
Vibration measurements can detect and localise added masses of a few grams on the cantilever beam, provided the features describe the beam's modal properties relative to a same-session reference.

One-class detectors on such features separate 30 of 34 changed states from held-out reference data. With one reference recording per day, the detections that can confidently be credited to the mass reach down to between 1 g (at the tip) and 10 g (at 40 cm). The proposal's generic signal statistics fail at detection and reach at most 0.79 localisation accuracy.

Modal features localise 85–91 % of the states with standard classifiers. A physics-informed curve classifier with two parameters per mode and position localises 97 % (33/34, mean error 1.2 cm) and also generalises to mass values not seen in training.

Feature representation and reference normalisation matter far more than model complexity. Nonlinear models never significantly outperform logistic regression, and performance is limited by the number of distinct structural states rather than by the number of signal windows.

The remaining errors involve 1 g masses and position pairs with similar modal sensitivity (40/80 cm, 60/100 cm), which marks the practical limit of frequency-based localisation with these modes.

## References

* Ragnitz, J., Jonscher, C., Hofmeister, B., Warnken, S., & Rolfes, R. (2026). *Cantilever Beam Dataset for Structural Change Localisation*. LUIS, Leibniz University Hannover. https://doi.org/10.25835/dr0bu9oq
* Ragnitz, J., Jonscher, C., Möller, S., Hofmeister, B., Wolniak, M., Hübler, C., & Rolfes, R. (2026). *On a Trust Metric for Stochastic Multi-Objective Model-Based Damage Localisation* [Preprint]. Institutionelles Repositorium der Leibniz Universität Hannover. https://doi.org/10.15488/20828
* Jonscher, C., Warnken, S., Ragnitz, J., Heinemeyer, J., Märtins, D., Möller, S., Hofmeister, B., & Rolfes, R. (2025). Real-time capable model updating of digital twins: A case study of a cantilever beam. In *Experimental Vibration Analysis for Civil Engineering Structures* (Lecture Notes in Civil Engineering, pp. 997–1006). Springer Nature Switzerland. https://doi.org/10.1007/978-3-031-96110-6_99
* Brincker, R., Zhang, L., & Andersen, P. (2001). Modal identification of output-only systems using frequency domain decomposition. *Smart Materials and Structures*, 10(3), 441–445.
* Cawley, P., & Adams, R. D. (1979). The location of defects in structures from measurements of natural frequencies. *Journal of Strain Analysis*, 14(2), 49–57.
* Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
* Schölkopf, B., Platt, J. C., Shawe-Taylor, J., Smola, A. J., & Williamson, R. C. (2001). Estimating the support of a high-dimensional distribution. *Neural Computation*, 13(7), 1443–1471.
* Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. *Proc. IEEE International Conference on Data Mining*, 413–422.
* Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

## Appendix: reproducibility
All code is in `src/` and `scripts/`; `README.md` lists the commands in order (about 1 h on 8 cores). Every number in this report comes from the files in `results/tables/`, and `results/PROJECT_SUMMARY.md` collects them.
