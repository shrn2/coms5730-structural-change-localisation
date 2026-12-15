# Machine Learning for Vibration-Based Structural Change Detection and Localisation

**COM S 5730 – Machine Learning**  
**Team:** Yifei Chen, Shreyan Ganguly, Pushp Raj Poudel, Ravi Singh

## Abstract
This project investigates whether vibration-based measurements can detect and localize controlled structural changes in a cantilever beam. Using the 2026 Cantilever Beam Dataset for Structural Change Localisation, we compare interpretable linear classifiers with nonlinear ensemble methods. We additionally study the effects of feature representation, sensor availability, training-sample size, and model complexity. To avoid optimistic estimates caused by overlapping windows from the same physical test state, all train/validation/test partitions are group-aware at the structural-state level. **[Insert final best detection and localisation performance.]**

## 1. Introduction
Structural changes such as added mass, stiffness variation, connection degradation, or local damage can alter measured vibration characteristics. Mapping multichannel vibration data to a structural-change state or location is challenging because the response is noisy, multivariate, and globally coupled. The objective is therefore not only predictive accuracy but also understanding which feature/model choices generalize to held-out structural states.

### Research questions
1. Can a machine-learning model distinguish reference from changed states?
2. Can it localize the position of the structural change?
3. Which feature representation is most useful?
4. How much sensor information is necessary?
5. How does performance depend on training-sample size and model complexity?

## 2. Dataset
The Hannover dataset contains raw measurements, identified modal properties, and a numerical model. Thirty-five structural states were produced using magnetic added masses. The experiment used five mass positions (40, 60, 80, 100, 120 cm), six mass values (1, 2.5, 5, 10, 25, 50 g), and a reference state for each of three measurement days. Four acceleration sensors were mounted at 50, 72, 94, and 116 cm. Signals were sampled at 600 Hz and each state was measured for five minutes. Modal-identification results were obtained using 30 s windows.

## 3. Machine-Learning Formulation
### 3.1 Detection
Binary target: reference vs changed state.

### 3.2 Localisation
Five-class target among changed states: 40, 60, 80, 100, 120 cm.

## 4. Data Processing and Leakage Control
Raw responses are divided into analysis windows. All windows from a common structural state share one group identifier. No group appears in more than one of train, validation, and test sets. This prevents highly related windows from the same five-minute experiment from creating an artificially easy test set.

## 5. Features
### 5.1 Time-domain
Mean, standard deviation, RMS, absolute peak, peak-to-peak amplitude, crest factor, skewness, and kurtosis for each accelerometer.

### 5.2 Frequency-domain
Welch PSD features including dominant spectral peaks, spectral centroid, bandwidth, spectral entropy, and total band power.

### 5.3 Cross-sensor
Pairwise correlations and relative RMS ratios.

### 5.4 Modal
If the modal-identification table is prepared, include identified eigenfrequencies and their reported standard deviations.

## 6. Models
- Logistic Regression: interpretable baseline.
- Random Forest: nonlinear ensemble baseline.
- Histogram Gradient Boosting: sequential nonlinear tree ensemble.
- Optional MLP: only if the leakage-safe sample size is adequate.

## 7. Experiments
### 7.1 Main comparison
Compare all models on identical group-aware partitions.

### 7.2 Feature ablation
Time-only vs spectral-only vs modal-only vs combined.

### 7.3 Sensor ablation
Single-sensor and leave-one-sensor-out experiments.

### 7.4 Sample-complexity experiment
Train on increasing fractions of the training structural states and plot performance.

### 7.5 Model-complexity experiment
Vary Logistic Regression regularization and Random Forest depth.

### 7.6 Optional severity generalization
Leave-one-mass-value-out: train localisation models on five mass magnitudes and evaluate on the held-out magnitude.

## 8. Evaluation Metrics
Detection: accuracy, precision, recall, F1-score, confusion matrix.  
Localisation: accuracy, macro-precision, macro-recall, macro-F1, confusion matrix.

Macro-F1 is emphasized for localisation because each position class should contribute equally.

## 9. Results
### 9.1 Main model comparison
Insert `results/tables/model_metrics.csv`.

### 9.2 Detection confusion matrices
Insert the detection confusion matrices.

### 9.3 Localisation confusion matrices
Insert the five-class localisation confusion matrices.

### 9.4 Feature importance
Insert Random Forest importance figure. Interpret it as model-specific importance rather than causality.

### 9.5 Ablation studies
Insert `results/tables/ablation_results.csv` and summarize the effect of feature groups, sensors, and model complexity.

## 10. Discussion
Discuss whether nonlinear models improve materially over Logistic Regression; whether modal, spectral, or time-domain features dominate; which sensors are most informative; whether performance saturates with more training states; whether errors occur mainly between neighboring mass positions; and whether day-to-day or mass-severity distribution shift is visible.

Avoid claiming general damage detection beyond the controlled added-mass structural-change experiment.

## 11. Limitations
The physical changes in the dataset are controlled magnetic masses rather than every possible type of structural damage. Results therefore demonstrate structural-change detection/localisation under this laboratory design and should not automatically be generalized to cracks, joint degradation, or full-scale field structures. Windowed samples are correlated within a physical test, motivating group-aware validation.

## 12. Conclusions
**[Write 4–6 sentences directly answering the five research questions using the final test and ablation results.]**

## References
Ragnitz, J., Jonscher, C., Hofmeister, B., Warnken, S., & Rolfes, R. (2026). *Cantilever Beam Dataset for Structural Change Localisation*. LUIS. https://doi.org/10.25835/dr0bu9oq
