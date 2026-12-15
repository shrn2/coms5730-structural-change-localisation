# Project results summary (auto-generated)

All metrics are per structural state (34 mass states for localisation; 34 + 3 held-out reference halves for detection), leave-one-state-out unless stated otherwise. Brackets: 95 % bootstrap CI over states.

## FDD validation against the published identified frequencies
|   mode |   bias_hz |   sd_diff_hz |   bias_pct |   corr_rel_shift |   rmse_rel_shift_pct |   median_window_sd_hz |
|-------:|----------:|-------------:|-----------:|-----------------:|---------------------:|----------------------:|
|      2 |     0.002 |        0.005 |      0.014 |            1     |                0.056 |                 0.02  |
|      3 |     0.023 |        0.012 |      0.07  |            0.995 |                0.301 |                 0.035 |
|      4 |     0.05  |        0.014 |      0.079 |            0.993 |                0.228 |                 0.052 |

## Task B: localisation, leave-one-state-out
| features                       | model                         |   accuracy | acc_ci       |   f1_macro | f1_ci        |   mean_abs_error_cm |   within_20cm |   window_acc |   n_states |
|:-------------------------------|:------------------------------|-----------:|:-------------|-----------:|:-------------|--------------------:|--------------:|-------------:|-----------:|
| time (proposal)                | logistic                      |      0.618 | [0.44, 0.76] |      0.625 | [0.45, 0.76] |              13.529 |         0.824 |        0.596 |         34 |
| time (proposal)                | random_forest                 |      0.5   | [0.32, 0.68] |      0.51  | [0.34, 0.65] |              12.941 |         0.882 |        0.474 |         34 |
| time (proposal)                | gradient_boosting             |      0.529 | [0.35, 0.71] |      0.543 | [0.35, 0.69] |              13.529 |         0.882 |        0.489 |         34 |
| spectral (proposal)            | logistic                      |      0.765 | [0.62, 0.88] |      0.768 | [0.60, 0.89] |               5.294 |         0.971 |        0.723 |         34 |
| spectral (proposal)            | random_forest                 |      0.588 | [0.41, 0.76] |      0.585 | [0.42, 0.72] |              12.941 |         0.794 |        0.595 |         34 |
| spectral (proposal)            | gradient_boosting             |      0.794 | [0.65, 0.91] |      0.782 | [0.60, 0.90] |               5.294 |         0.941 |        0.689 |         34 |
| generic (proposal)             | logistic                      |      0.676 | [0.53, 0.82] |      0.685 | [0.52, 0.81] |              10.588 |         0.853 |        0.659 |         34 |
| generic (proposal)             | random_forest                 |      0.618 | [0.44, 0.76] |      0.635 | [0.46, 0.76] |              10     |         0.912 |        0.587 |         34 |
| generic (proposal)             | gradient_boosting             |      0.706 | [0.56, 0.85] |      0.714 | [0.54, 0.84] |               6.471 |         0.971 |        0.628 |         34 |
| FDD absolute                   | logistic                      |      0.882 | [0.76, 0.97] |      0.883 | [0.72, 0.98] |               3.529 |         0.941 |        0.821 |         34 |
| FDD absolute                   | random_forest                 |      0.853 | [0.74, 0.97] |      0.862 | [0.70, 0.96] |               4.706 |         0.941 |        0.823 |         34 |
| FDD absolute                   | gradient_boosting             |      0.794 | [0.65, 0.91] |      0.803 | [0.64, 0.92] |               6.471 |         0.882 |        0.784 |         34 |
| FDD relative                   | logistic                      |      0.853 | [0.74, 0.97] |      0.854 | [0.69, 0.96] |               5.294 |         0.882 |        0.812 |         34 |
| FDD relative                   | random_forest                 |      0.853 | [0.74, 0.97] |      0.862 | [0.70, 0.96] |               4.706 |         0.941 |        0.857 |         34 |
| FDD relative                   | gradient_boosting             |      0.706 | [0.53, 0.85] |      0.722 | [0.54, 0.85] |              10.588 |         0.824 |        0.749 |         34 |
| FDD relative + drift           | logistic                      |      0.853 | [0.74, 0.97] |      0.854 | [0.69, 0.96] |               5.294 |         0.882 |        0.812 |         34 |
| FDD relative + drift           | random_forest                 |      0.853 | [0.74, 0.97] |      0.855 | [0.69, 0.96] |               4.706 |         0.941 |        0.832 |         34 |
| FDD relative + drift           | gradient_boosting             |      0.735 | [0.56, 0.88] |      0.747 | [0.56, 0.87] |              10     |         0.824 |        0.769 |         34 |
| FDD shift direction + drift    | logistic                      |      0.912 | [0.79, 1.00] |      0.913 | [0.78, 1.00] |               3.529 |         0.912 |        0.85  |         34 |
| FDD shift direction + drift    | random_forest                 |      0.853 | [0.74, 0.97] |      0.851 | [0.68, 0.96] |               6.471 |         0.853 |        0.806 |         34 |
| FDD shift direction + drift    | gradient_boosting             |      0.794 | [0.65, 0.91] |      0.806 | [0.64, 0.92] |               7.647 |         0.853 |        0.793 |         34 |
| generic + FDD relative + drift | logistic                      |      0.706 | [0.53, 0.85] |      0.698 | [0.52, 0.84] |               8.235 |         0.882 |        0.715 |         34 |
| generic + FDD relative + drift | random_forest                 |      0.735 | [0.59, 0.88] |      0.747 | [0.57, 0.87] |               7.059 |         0.912 |        0.763 |         34 |
| generic + FDD relative + drift | gradient_boosting             |      0.794 | [0.65, 0.91] |      0.801 | [0.64, 0.91] |               6.471 |         0.882 |        0.762 |         34 |
| shifts                         | physics curve                 |      0.971 | [0.91, 1.00] |      0.97  | [0.88, 1.00] |               1.176 |         0.971 |      nan     |         34 |
| shifts                         | physics curve + drift         |      0.941 | [0.85, 1.00] |      0.942 | [0.83, 1.00] |               2.353 |         0.941 |      nan     |         34 |
| shifts                         | FE model (modes 234)          |      0.882 | [0.76, 0.97] |      0.885 | [0.74, 0.98] |               5.882 |         0.912 |      nan     |         34 |
| shifts                         | FE model (modes 234) + drift  |      0.941 | [0.85, 1.00] |      0.942 | [0.84, 1.00] |               2.353 |         0.941 |      nan     |         34 |
| shifts                         | FE model (modes 1234)         |      0.941 | [0.85, 1.00] |      0.936 | [0.81, 1.00] |               1.765 |         0.971 |      nan     |         34 |
| shifts                         | FE model (modes 1234) + drift |      0.853 | [0.71, 0.97] |      0.855 | [0.69, 0.96] |               6.471 |         0.853 |      nan     |         34 |
| measurement day                | day-only baseline             |      0.176 | [0.06, 0.32] |      0.126 | [0.07, 0.17] |              21.176 |         0.765 |      nan     |         34 |
| published shifts (modes 2-4)   | physics curve                 |      0.735 | [0.59, 0.88] |      0.733 | [0.55, 0.86] |              11.765 |         0.765 |      nan     |         34 |
| published shifts (modes 2-4)   | FE model (modes 234)          |      0.794 | [0.65, 0.91] |      0.792 | [0.61, 0.92] |               9.412 |         0.824 |      nan     |         34 |
| published shifts (modes 2-4)   | physics curve + drift         |      0.941 | [0.85, 1.00] |      0.94  | [0.82, 1.00] |               2.353 |         0.941 |      nan     |         34 |
| published shifts (modes 2-4)   | FE model (modes 234) + drift  |      0.824 | [0.68, 0.94] |      0.826 | [0.68, 0.93] |               7.059 |         0.824 |      nan     |         34 |

### McNemar tests (paired, state level)
| A                                      | B                                      |   acc_A |   acc_B |   a_only_correct |   b_only_correct |   p_value |
|:---------------------------------------|:---------------------------------------|--------:|--------:|-----------------:|-----------------:|----------:|
| generic (proposal) | gradient_boosting | FDD shift direction + drift | logistic |   0.706 |   0.912 |                1 |                8 |     0.039 |
| FDD relative | logistic                | FDD relative + drift | logistic        |   0.853 |   0.853 |                0 |                0 |     1     |
| FDD relative | random_forest           | FDD relative + drift | random_forest   |   0.853 |   0.853 |                0 |                0 |     1     |
| FDD absolute | logistic                | FDD relative | logistic                |   0.882 |   0.853 |                1 |                0 |     1     |
| FDD shift direction + drift | logistic | shifts | physics curve                 |   0.912 |   0.971 |                0 |                2 |     0.5   |
| shifts | FE model (modes 234)          | shifts | physics curve                 |   0.882 |   0.971 |                0 |                3 |     0.25  |
| generic (proposal) | gradient_boosting | shifts | physics curve                 |   0.706 |   0.971 |                0 |                9 |     0.004 |

### McNemar tests against the best proposal-feature model (spectral + gradient boosting)
| A                                       | B                                      |   acc_A |   acc_B |   a_only_correct |   b_only_correct |   p_value |
|:----------------------------------------|:---------------------------------------|--------:|--------:|-----------------:|-----------------:|----------:|
| spectral (proposal) | gradient_boosting | generic (proposal) | gradient_boosting |   0.794 |   0.706 |                4 |                1 |     0.375 |
| spectral (proposal) | gradient_boosting | FDD absolute | logistic                |   0.794 |   0.882 |                0 |                3 |     0.25  |
| spectral (proposal) | gradient_boosting | FDD relative | logistic                |   0.794 |   0.853 |                1 |                3 |     0.625 |
| spectral (proposal) | gradient_boosting | FDD shift direction + drift | logistic |   0.794 |   0.912 |                1 |                5 |     0.219 |
| spectral (proposal) | gradient_boosting | shifts | physics curve                 |   0.794 |   0.971 |                0 |                6 |     0.031 |
| spectral (proposal) | gradient_boosting | shifts | FE model (modes 234)          |   0.794 |   0.882 |                3 |                6 |     0.508 |

### Linear vs nonlinear (paired McNemar)
| features                       | linear   | nonlinear         |   acc_linear |   acc_nonlinear |   only_linear_correct |   only_nonlinear_correct |   p_value |
|:-------------------------------|:---------|:------------------|-------------:|----------------:|----------------------:|-------------------------:|----------:|
| time (proposal)                | logistic | random_forest     |        0.618 |           0.5   |                     5 |                        1 |     0.219 |
| time (proposal)                | logistic | gradient_boosting |        0.618 |           0.529 |                     4 |                        1 |     0.375 |
| spectral (proposal)            | logistic | random_forest     |        0.765 |           0.588 |                     7 |                        1 |     0.07  |
| spectral (proposal)            | logistic | gradient_boosting |        0.765 |           0.794 |                     1 |                        2 |     1     |
| generic (proposal)             | logistic | random_forest     |        0.676 |           0.618 |                     3 |                        1 |     0.625 |
| generic (proposal)             | logistic | gradient_boosting |        0.676 |           0.706 |                     1 |                        2 |     1     |
| FDD absolute                   | logistic | random_forest     |        0.882 |           0.853 |                     1 |                        0 |     1     |
| FDD absolute                   | logistic | gradient_boosting |        0.882 |           0.794 |                     3 |                        0 |     0.25  |
| FDD relative                   | logistic | random_forest     |        0.853 |           0.853 |                     1 |                        1 |     1     |
| FDD relative                   | logistic | gradient_boosting |        0.853 |           0.706 |                     5 |                        0 |     0.062 |
| FDD relative + drift           | logistic | random_forest     |        0.853 |           0.853 |                     1 |                        1 |     1     |
| FDD relative + drift           | logistic | gradient_boosting |        0.853 |           0.735 |                     4 |                        0 |     0.125 |
| FDD shift direction + drift    | logistic | random_forest     |        0.912 |           0.853 |                     3 |                        1 |     0.625 |
| FDD shift direction + drift    | logistic | gradient_boosting |        0.912 |           0.794 |                     4 |                        0 |     0.125 |
| generic + FDD relative + drift | logistic | random_forest     |        0.706 |           0.735 |                     1 |                        2 |     1     |
| generic + FDD relative + drift | logistic | gradient_boosting |        0.706 |           0.794 |                     0 |                        3 |     0.25  |

### Label-permutation tests
| features             | model         | permutation   |   n_perm |   observed_acc |   null_mean |   null_95 |   p_value |
|:---------------------|:--------------|:--------------|---------:|---------------:|------------:|----------:|----------:|
| generic (proposal)   | random_forest | within day    |      100 |          0.588 |       0.216 |     0.353 |     0.01  |
| generic (proposal)   | random_forest | global        |      100 |          0.588 |       0.169 |     0.324 |     0.01  |
| FDD relative + drift | logistic      | within day    |      200 |          0.794 |       0.254 |     0.412 |     0.005 |
| FDD relative + drift | logistic      | global        |      200 |          0.794 |       0.195 |     0.353 |     0.005 |
| shifts               | physics curve | within day    |      200 |          0.971 |       0.25  |     0.412 |     0.005 |
| shifts               | physics curve | global        |      200 |          0.971 |       0.198 |     0.324 |     0.005 |

### Shortcut audit: predicting the measurement day from the features
| features            | model         |   day_accuracy |
|:--------------------|:--------------|---------------:|
| time (proposal)     | logistic      |          1     |
| time (proposal)     | random_forest |          1     |
| spectral (proposal) | logistic      |          0.971 |
| spectral (proposal) | random_forest |          0.912 |
| generic (proposal)  | logistic      |          1     |
| generic (proposal)  | random_forest |          1     |
| FDD absolute        | logistic      |          0.882 |
| FDD absolute        | random_forest |          0.824 |
| FDD relative        | logistic      |          0.853 |
| FDD relative        | random_forest |          0.882 |

### Accuracy by added mass
| features                       | model                         |   1.0 |   2.5 |   5.0 |   10.0 |   15.0 |   20.0 |   25.0 |   50.0 |
|:-------------------------------|:------------------------------|------:|------:|------:|-------:|-------:|-------:|-------:|-------:|
| FDD absolute                   | gradient_boosting             |   0   |   0.6 |   1   |    1   |    1   |    1   |    1   |    1   |
| FDD absolute                   | logistic                      |   0.2 |   1   |   1   |    1   |    1   |    1   |    1   |    1   |
| FDD absolute                   | random_forest                 |   0.2 |   0.8 |   1   |    1   |    1   |    1   |    1   |    1   |
| FDD relative                   | gradient_boosting             |   0   |   0.4 |   1   |    1   |    0.5 |    1   |    1   |    0.8 |
| FDD relative                   | logistic                      |   0   |   1   |   1   |    1   |    1   |    1   |    1   |    1   |
| FDD relative                   | random_forest                 |   0.2 |   0.8 |   1   |    1   |    1   |    1   |    1   |    1   |
| FDD relative + drift           | gradient_boosting             |   0   |   0.4 |   1   |    1   |    1   |    1   |    1   |    0.8 |
| FDD relative + drift           | logistic                      |   0   |   1   |   1   |    1   |    1   |    1   |    1   |    1   |
| FDD relative + drift           | random_forest                 |   0.2 |   0.8 |   1   |    1   |    1   |    1   |    1   |    1   |
| FDD shift direction + drift    | gradient_boosting             |   0.2 |   0.6 |   0.8 |    1   |    1   |    1   |    1   |    1   |
| FDD shift direction + drift    | logistic                      |   0.6 |   1   |   0.8 |    1   |    1   |    1   |    1   |    1   |
| FDD shift direction + drift    | random_forest                 |   0.4 |   0.6 |   1   |    1   |    1   |    1   |    1   |    1   |
| generic (proposal)             | gradient_boosting             |   0   |   0.4 |   1   |    0.8 |    1   |    1   |    1   |    0.8 |
| generic (proposal)             | logistic                      |   0   |   0.4 |   1   |    0.8 |    1   |    1   |    0.8 |    0.8 |
| generic (proposal)             | random_forest                 |   0   |   0.2 |   0.6 |    0.8 |    1   |    1   |    1   |    0.8 |
| generic + FDD relative + drift | gradient_boosting             |   0.2 |   0.4 |   1   |    1   |    1   |    1   |    1   |    1   |
| generic + FDD relative + drift | logistic                      |   0   |   0.4 |   0.8 |    0.8 |    1   |    1   |    1   |    1   |
| generic + FDD relative + drift | random_forest                 |   0   |   0.4 |   0.8 |    1   |    1   |    1   |    1   |    1   |
| measurement day                | day-only baseline             |   0   |   0   |   0.2 |    0.2 |    0.5 |    0.5 |    0.2 |    0.2 |
| published shifts (modes 2-4)   | FE model (modes 234)          |   0.2 |   0.6 |   0.8 |    1   |    1   |    1   |    1   |    1   |
| published shifts (modes 2-4)   | FE model (modes 234) + drift  |   0.6 |   1   |   0.8 |    1   |    1   |    0.5 |    0.8 |    0.8 |
| published shifts (modes 2-4)   | physics curve                 |   0.2 |   0.6 |   0.8 |    1   |    1   |    1   |    1   |    0.6 |
| published shifts (modes 2-4)   | physics curve + drift         |   0.6 |   1   |   1   |    1   |    1   |    1   |    1   |    1   |
| shifts                         | FE model (modes 1234)         |   0.8 |   0.8 |   1   |    1   |    1   |    1   |    1   |    1   |
| shifts                         | FE model (modes 1234) + drift |   0.4 |   0.8 |   0.8 |    1   |    1   |    1   |    1   |    1   |
| shifts                         | FE model (modes 234)          |   0.8 |   0.6 |   0.8 |    1   |    1   |    1   |    1   |    1   |
| shifts                         | FE model (modes 234) + drift  |   0.8 |   1   |   1   |    1   |    1   |    0.5 |    1   |    1   |
| shifts                         | physics curve                 |   0.8 |   1   |   1   |    1   |    1   |    1   |    1   |    1   |
| shifts                         | physics curve + drift         |   0.8 |   1   |   1   |    1   |    1   |    1   |    1   |    0.8 |
| spectral (proposal)            | gradient_boosting             |   0.2 |   0.8 |   1   |    0.8 |    1   |    1   |    0.8 |    1   |
| spectral (proposal)            | logistic                      |   0   |   0.8 |   1   |    0.8 |    1   |    1   |    1   |    0.8 |
| spectral (proposal)            | random_forest                 |   0.2 |   0.2 |   0.6 |    0.6 |    1   |    1   |    1   |    0.6 |
| time (proposal)                | gradient_boosting             |   0   |   0   |   0.4 |    0.6 |    1   |    1   |    1   |    0.8 |
| time (proposal)                | logistic                      |   0   |   0.2 |   0.8 |    0.8 |    1   |    1   |    0.8 |    0.8 |
| time (proposal)                | random_forest                 |   0   |   0.2 |   0.2 |    0.4 |    1   |    1   |    1   |    0.8 |

## Task A: detection, leave-one-state-out
| features           | model             |   auc | auc_ci       |   balanced_accuracy |   detection_rate | false_alarms_ref   | false_alarms_cross_day_ref   |
|:-------------------|:------------------|------:|:-------------|--------------------:|-----------------:|:-------------------|:-----------------------------|
| generic (proposal) | logistic          | 0.696 | [0.50, 0.89] |               0.471 |            0.941 | 3/3                | nan                          |
| generic (proposal) | random_forest     | 0.627 | [0.43, 0.81] |               0.5   |            1     | 3/3                | nan                          |
| generic (proposal) | gradient_boosting | 0.333 | [0.00, 0.62] |               0.5   |            1     | 3/3                | nan                          |
| generic (proposal) | mahalanobis       | 0.5   | [0.27, 0.72] |               0.515 |            0.029 | 0/3                | nan                          |
| generic (proposal) | one_class_svm     | 0.676 | [0.46, 0.86] |               0.402 |            0.471 | 2/3                | nan                          |
| generic (proposal) | isolation_forest  | 0.657 | [0.49, 0.82] |               0.632 |            0.265 | 0/3                | nan                          |
| FDD absolute       | logistic          | 0.882 | [0.71, 1.00] |               0.593 |            0.853 | 2/3                | nan                          |
| FDD absolute       | random_forest     | 0.833 | [0.67, 0.96] |               0.5   |            1     | 3/3                | nan                          |
| FDD absolute       | gradient_boosting | 0.775 | [0.57, 0.94] |               0.5   |            1     | 3/3                | nan                          |
| FDD absolute       | mahalanobis       | 0.775 | [0.56, 0.94] |               0.809 |            0.618 | 0/3                | nan                          |
| FDD absolute       | one_class_svm     | 0.853 | [0.67, 0.97] |               0.701 |            0.735 | 1/3                | nan                          |
| FDD absolute       | isolation_forest  | 0.735 | [0.57, 0.89] |               0.706 |            0.412 | 0/3                | nan                          |
| FDD relative       | logistic          | 0.951 | [0.81, 1.00] |               0.775 |            0.882 | 1/3                | 0/3                          |
| FDD relative       | random_forest     | 0.961 | [0.89, 1.00] |               0.5   |            1     | 3/3                | 3/3                          |
| FDD relative       | gradient_boosting | 0.98  | [0.91, 1.00] |               0.833 |            1     | 1/3                | 3/3                          |
| FDD relative       | mahalanobis       | 0.951 | [0.86, 1.00] |               0.912 |            0.824 | 0/3                | 2/3                          |
| FDD relative       | one_class_svm     | 0.951 | [0.86, 1.00] |               0.941 |            0.882 | 0/3                | 3/3                          |
| FDD relative       | isolation_forest  | 0.912 | [0.80, 1.00] |               0.912 |            0.824 | 0/3                | 1/3                          |

### Detection rate by added mass
| features           | model             |   1.0 |   2.5 |   5.0 |   10.0 |   15.0 |   20.0 |   25.0 |   50.0 |
|:-------------------|:------------------|------:|------:|------:|-------:|-------:|-------:|-------:|-------:|
| FDD absolute       | gradient_boosting |   1   |   1   |   1   |    1   |    1   |      1 |    1   |    1   |
| FDD absolute       | isolation_forest  |   0   |   0.2 |   0.2 |    0.4 |    0.5 |      0 |    0.8 |    1   |
| FDD absolute       | logistic          |   0.2 |   0.8 |   1   |    1   |    1   |      1 |    1   |    1   |
| FDD absolute       | mahalanobis       |   0   |   0.2 |   0.6 |    0.8 |    0.5 |      1 |    1   |    1   |
| FDD absolute       | one_class_svm     |   0.2 |   0.4 |   0.8 |    0.8 |    1   |      1 |    1   |    1   |
| FDD absolute       | random_forest     |   1   |   1   |   1   |    1   |    1   |      1 |    1   |    1   |
| FDD relative       | gradient_boosting |   1   |   1   |   1   |    1   |    1   |      1 |    1   |    1   |
| FDD relative       | isolation_forest  |   0.2 |   0.6 |   1   |    1   |    1   |      1 |    1   |    1   |
| FDD relative       | logistic          |   0.2 |   1   |   1   |    1   |    1   |      1 |    1   |    1   |
| FDD relative       | mahalanobis       |   0.2 |   0.6 |   1   |    1   |    1   |      1 |    1   |    1   |
| FDD relative       | one_class_svm     |   0.2 |   1   |   1   |    1   |    1   |      1 |    1   |    1   |
| FDD relative       | random_forest     |   1   |   1   |   1   |    1   |    1   |      1 |    1   |    1   |
| generic (proposal) | gradient_boosting |   1   |   1   |   1   |    1   |    1   |      1 |    1   |    1   |
| generic (proposal) | isolation_forest  |   0   |   0   |   0   |    0.2 |    0   |      0 |    1   |    0.6 |
| generic (proposal) | logistic          |   0.8 |   1   |   1   |    1   |    1   |      1 |    1   |    0.8 |
| generic (proposal) | mahalanobis       |   0   |   0   |   0   |    0   |    0   |      0 |    0.2 |    0   |
| generic (proposal) | one_class_svm     |   0   |   0   |   0.2 |    0.4 |    1   |      1 |    1   |    0.8 |
| generic (proposal) | random_forest     |   1   |   1   |   1   |    1   |    1   |      1 |    1   |    1   |

### Sensitivity: session offset removed from mass states (one-class detectors on frequency shifts)
| offset_removed   | model            |   auc | auc_ci       |   balanced_accuracy | detected_states   | false_alarms_ref   |
|:-----------------|:-----------------|------:|:-------------|--------------------:|:------------------|:-------------------|
| False            | isolation_forest | 0.922 | [0.81, 1.00] |               0.897 | 27/34             | 0/3                |
| False            | mahalanobis      | 0.951 | [0.84, 1.00] |               0.912 | 28/34             | 0/3                |
| False            | one_class_svm    | 0.902 | [0.80, 1.00] |               0.926 | 29/34             | 0/3                |
| True             | isolation_forest | 0.873 | [0.76, 0.97] |               0.882 | 26/34             | 0/3                |
| True             | mahalanobis      | 0.882 | [0.77, 0.98] |               0.897 | 27/34             | 0/3                |
| True             | one_class_svm    | 0.873 | [0.76, 0.97] |               0.897 | 27/34             | 0/3                |

| offset_removed   | model            |   1.0 |   2.5 |   5.0 |   10.0 |   15.0 |   20.0 |   25.0 |   50.0 |
|:-----------------|:-----------------|------:|------:|------:|-------:|-------:|-------:|-------:|-------:|
| False            | isolation_forest |   0.2 |   0.4 |   1   |      1 |      1 |      1 |      1 |      1 |
| False            | mahalanobis      |   0.2 |   0.6 |   1   |      1 |      1 |      1 |      1 |      1 |
| False            | one_class_svm    |   0.2 |   0.8 |   1   |      1 |      1 |      1 |      1 |      1 |
| True             | isolation_forest |   0.2 |   0.4 |   0.8 |      1 |      1 |      1 |      1 |      1 |
| True             | mahalanobis      |   0.2 |   0.6 |   0.8 |      1 |      1 |      1 |      1 |      1 |
| True             | one_class_svm    |   0.2 |   0.6 |   0.8 |      1 |      1 |      1 |      1 |      1 |

### Shift relative to the largest session offset (>= 2 = attributable to the mass)
|   position_cm |   1.0 |   2.5 |   5.0 |   10.0 |   15.0 |   20.0 |   25.0 |   50.0 |
|--------------:|------:|------:|------:|-------:|-------:|-------:|-------:|-------:|
|            40 |   1.1 |   1.1 |   2.3 |    3.7 |    5.1 |    5.5 |    7.1 |   12.9 |
|            60 |   1   |   2.3 |   4.6 |    8.1 |   11.2 |   15   |   17.1 |   32.7 |
|            80 |   0.6 |   1.5 |   6.8 |    6.3 |  nan   |  nan   |   15.1 |   31.1 |
|           100 |   2.4 |   2.9 |   9.4 |   16.5 |  nan   |  nan   |   42.6 |   78.2 |
|           120 |   2.9 |   8.2 |  15.4 |   32.1 |  nan   |  nan   |   75.8 |  136.4 |

## Leave-one-mass-out localisation
| features                       | model                         |   accuracy | acc_ci       |   f1_macro | f1_ci        |   mean_abs_error_cm |   acc_1g |   acc_2.5g |   acc_5g |   acc_10g |   acc_15g |   acc_20g |   acc_25g |   acc_50g |
|:-------------------------------|:------------------------------|-----------:|:-------------|-----------:|:-------------|--------------------:|---------:|-----------:|---------:|----------:|----------:|----------:|----------:|----------:|
| generic (proposal)             | logistic                      |       0.82 | [0.68, 0.94] |       0.83 | [0.69, 0.94] |                4.71 |      0.6 |        0.6 |      1   |       0.8 |       1   |       1   |         1 |       0.8 |
| generic (proposal)             | random_forest                 |       0.76 | [0.62, 0.88] |       0.77 | [0.59, 0.89] |                6.47 |      0.4 |        0.4 |      0.8 |       1   |       1   |       1   |         1 |       0.8 |
| generic (proposal)             | gradient_boosting             |       0.79 | [0.65, 0.91] |       0.79 | [0.61, 0.92] |                7.06 |      0.6 |        0.4 |      1   |       0.8 |       1   |       1   |         1 |       0.8 |
| FDD relative                   | logistic                      |       1    | [1.00, 1.00] |       1    | [1.00, 1.00] |                0    |      1   |        1   |      1   |       1   |       1   |       1   |         1 |       1   |
| FDD relative                   | random_forest                 |       0.85 | [0.74, 0.97] |       0.86 | [0.71, 0.97] |                4.71 |      0.2 |        0.8 |      1   |       1   |       1   |       1   |         1 |       1   |
| FDD relative                   | gradient_boosting             |       0.79 | [0.65, 0.91] |       0.8  | [0.62, 0.92] |                7.65 |      0.2 |        0.8 |      1   |       1   |       0.5 |       1   |         1 |       0.8 |
| FDD relative + drift           | logistic                      |       0.91 | [0.79, 1.00] |       0.91 | [0.79, 1.00] |                2.35 |      0.4 |        1   |      1   |       1   |       1   |       1   |         1 |       1   |
| FDD relative + drift           | random_forest                 |       0.88 | [0.76, 0.97] |       0.88 | [0.73, 0.98] |                3.53 |      0.4 |        0.8 |      1   |       1   |       1   |       1   |         1 |       1   |
| FDD relative + drift           | gradient_boosting             |       0.85 | [0.74, 0.97] |       0.85 | [0.70, 0.97] |                5.88 |      0.4 |        0.8 |      1   |       1   |       1   |       1   |         1 |       0.8 |
| FDD shift direction + drift    | logistic                      |       0.88 | [0.76, 0.97] |       0.88 | [0.74, 0.98] |                5.29 |      0.4 |        1   |      0.8 |       1   |       1   |       1   |         1 |       1   |
| FDD shift direction + drift    | random_forest                 |       0.91 | [0.82, 1.00] |       0.91 | [0.80, 1.00] |                3.53 |      0.8 |        0.8 |      0.8 |       1   |       1   |       1   |         1 |       1   |
| FDD shift direction + drift    | gradient_boosting             |       0.82 | [0.68, 0.94] |       0.82 | [0.64, 0.93] |                7.65 |      0.6 |        0.4 |      0.8 |       1   |       1   |       1   |         1 |       1   |
| generic + FDD relative + drift | logistic                      |       0.88 | [0.76, 0.97] |       0.89 | [0.76, 0.97] |                4.71 |      0.6 |        0.8 |      0.8 |       1   |       1   |       1   |         1 |       1   |
| generic + FDD relative + drift | random_forest                 |       0.85 | [0.74, 0.97] |       0.86 | [0.70, 0.97] |                4.71 |      0.4 |        0.6 |      1   |       1   |       1   |       1   |         1 |       1   |
| generic + FDD relative + drift | gradient_boosting             |       0.88 | [0.76, 0.97] |       0.88 | [0.75, 0.98] |                3.53 |      0.4 |        0.8 |      1   |       1   |       1   |       1   |         1 |       1   |
| shifts                         | physics curve                 |       0.94 | [0.85, 1.00] |       0.94 | [0.84, 1.00] |                2.35 |      0.8 |        1   |      1   |       1   |       1   |       1   |         1 |       0.8 |
| shifts                         | physics curve + drift         |       0.88 | [0.76, 0.97] |       0.88 | [0.76, 0.97] |                4.12 |      0.6 |        0.8 |      1   |       1   |       1   |       1   |         1 |       0.8 |
| shifts                         | FE model (modes 234)          |       0.88 | [0.76, 0.97] |       0.89 | [0.74, 0.97] |                5.88 |      0.8 |        0.6 |      0.8 |       1   |       1   |       1   |         1 |       1   |
| shifts                         | FE model (modes 234) + drift  |       0.88 | [0.76, 0.97] |       0.89 | [0.75, 0.97] |                5.29 |      0.6 |        1   |      0.8 |       1   |       1   |       0.5 |         1 |       1   |
| shifts                         | FE model (modes 1234)         |       0.94 | [0.85, 1.00] |       0.94 | [0.82, 1.00] |                1.76 |      0.8 |        0.8 |      1   |       1   |       1   |       1   |         1 |       1   |
| shifts                         | FE model (modes 1234) + drift |       0.88 | [0.76, 0.97] |       0.88 | [0.75, 0.97] |                5.88 |      0.8 |        0.8 |      0.6 |       1   |       1   |       1   |         1 |       1   |

## Ablations
### Sensors (greedy forward path)
| family                            | model         |   n_sensors |   sensors |   accuracy |
|:----------------------------------|:--------------|------------:|----------:|-----------:|
| FDD relative + drift (modes 2-6)  | logistic      |           1 |         3 |      0.824 |
| FDD relative + drift (modes 2-6)  | logistic      |           2 |        13 |      0.794 |
| FDD relative + drift (modes 2-6)  | logistic      |           3 |       134 |      0.882 |
| FDD relative + drift (modes 2-6)  | logistic      |           4 |      1234 |      0.824 |
| FDD relative + drift (modes 2-6)  | random_forest |           1 |         2 |      0.735 |
| FDD relative + drift (modes 2-6)  | random_forest |           2 |        23 |      0.735 |
| FDD relative + drift (modes 2-6)  | random_forest |           3 |       234 |      0.765 |
| FDD relative + drift (modes 2-6)  | random_forest |           4 |      1234 |      0.794 |
| frequency shifts only (modes 2-6) | physics curve |           1 |         2 |      0.912 |
| frequency shifts only (modes 2-6) | physics curve |           2 |        12 |      0.882 |
| frequency shifts only (modes 2-6) | physics curve |           3 |       124 |      0.912 |
| frequency shifts only (modes 2-6) | physics curve |           4 |      1234 |      0.912 |
| generic (proposal)                | logistic      |           1 |         3 |      0.588 |
| generic (proposal)                | logistic      |           2 |        13 |      0.706 |
| generic (proposal)                | logistic      |           3 |       134 |      0.706 |
| generic (proposal)                | logistic      |           4 |      1234 |      0.676 |
| generic (proposal)                | random_forest |           1 |         3 |      0.618 |
| generic (proposal)                | random_forest |           2 |        34 |      0.706 |
| generic (proposal)                | random_forest |           3 |       134 |      0.676 |
| generic (proposal)                | random_forest |           4 |      1234 |      0.588 |

### Model complexity
| features             | model             | param     |    value |   loso_accuracy |   train_accuracy |
|:---------------------|:------------------|:----------|---------:|----------------:|-----------------:|
| generic (proposal)   | logistic          | C         |    0.001 |           0.618 |            0.824 |
| generic (proposal)   | logistic          | C         |    0.01  |           0.618 |            0.912 |
| generic (proposal)   | logistic          | C         |    0.1   |           0.706 |            1     |
| generic (proposal)   | logistic          | C         |    1     |           0.647 |            1     |
| generic (proposal)   | logistic          | C         |   10     |           0.706 |            1     |
| generic (proposal)   | logistic          | C         |  100     |           0.765 |            1     |
| generic (proposal)   | logistic          | C         | 1000     |           0.676 |            1     |
| generic (proposal)   | random_forest     | max_depth |    1     |           0.529 |            0.706 |
| generic (proposal)   | random_forest     | max_depth |    2     |           0.676 |            0.824 |
| generic (proposal)   | random_forest     | max_depth |    3     |           0.618 |            0.853 |
| generic (proposal)   | random_forest     | max_depth |    4     |           0.559 |            0.912 |
| generic (proposal)   | random_forest     | max_depth |    6     |           0.588 |            0.941 |
| generic (proposal)   | random_forest     | max_depth |    8     |           0.559 |            1     |
| generic (proposal)   | random_forest     | max_depth |  nan     |           0.588 |            1     |
| generic (proposal)   | gradient_boosting | max_iter  |    5     |           0.676 |            0.941 |
| generic (proposal)   | gradient_boosting | max_iter  |   10     |           0.706 |            0.971 |
| generic (proposal)   | gradient_boosting | max_iter  |   25     |           0.706 |            1     |
| generic (proposal)   | gradient_boosting | max_iter  |   50     |           0.706 |            1     |
| generic (proposal)   | gradient_boosting | max_iter  |  100     |           0.706 |            1     |
| generic (proposal)   | gradient_boosting | max_iter  |  200     |           0.706 |            1     |
| FDD relative + drift | logistic          | C         |    0.001 |           0.735 |            0.765 |
| FDD relative + drift | logistic          | C         |    0.01  |           0.735 |            0.853 |
| FDD relative + drift | logistic          | C         |    0.1   |           0.735 |            0.971 |
| FDD relative + drift | logistic          | C         |    1     |           0.794 |            1     |
| FDD relative + drift | logistic          | C         |   10     |           0.853 |            1     |
| FDD relative + drift | logistic          | C         |  100     |           0.853 |            1     |
| FDD relative + drift | logistic          | C         | 1000     |           0.824 |            1     |
| FDD relative + drift | random_forest     | max_depth |    1     |           0.853 |            0.941 |
| FDD relative + drift | random_forest     | max_depth |    2     |           0.882 |            1     |
| FDD relative + drift | random_forest     | max_depth |    3     |           0.853 |            1     |
| FDD relative + drift | random_forest     | max_depth |    4     |           0.824 |            1     |
| FDD relative + drift | random_forest     | max_depth |    6     |           0.824 |            1     |
| FDD relative + drift | random_forest     | max_depth |    8     |           0.824 |            1     |
| FDD relative + drift | random_forest     | max_depth |  nan     |           0.824 |            1     |
| FDD relative + drift | gradient_boosting | max_iter  |    5     |           0.824 |            1     |
| FDD relative + drift | gradient_boosting | max_iter  |   10     |           0.824 |            1     |
| FDD relative + drift | gradient_boosting | max_iter  |   25     |           0.794 |            1     |
| FDD relative + drift | gradient_boosting | max_iter  |   50     |           0.765 |            1     |
| FDD relative + drift | gradient_boosting | max_iter  |  100     |           0.735 |            1     |
| FDD relative + drift | gradient_boosting | max_iter  |  200     |           0.765 |            1     |

### Window length
|   window_s | features             | model         |   accuracy |   windows_per_state |   window_sd_df2_pct |   window_sd_df3_pct |   window_sd_df4_pct |
|-----------:|:---------------------|:--------------|-----------:|--------------------:|--------------------:|--------------------:|--------------------:|
|         10 | generic (proposal)   | logistic      |      0.735 |                  63 |               0.353 |               0.167 |               0.14  |
|         10 | generic (proposal)   | random_forest |      0.559 |                  63 |               0.353 |               0.167 |               0.14  |
|         10 | FDD relative + drift | logistic      |      0.912 |                  63 |               0.353 |               0.167 |               0.14  |
|         10 | FDD relative + drift | random_forest |      0.794 |                  63 |               0.353 |               0.167 |               0.14  |
|         10 | shifts               | physics curve |      0.941 |                  63 |               0.353 |               0.167 |               0.14  |
|         20 | generic (proposal)   | logistic      |      0.735 |                  31 |               0.205 |               0.115 |               0.094 |
|         20 | generic (proposal)   | random_forest |      0.618 |                  31 |               0.205 |               0.115 |               0.094 |
|         20 | FDD relative + drift | logistic      |      0.794 |                  31 |               0.205 |               0.115 |               0.094 |
|         20 | FDD relative + drift | random_forest |      0.824 |                  31 |               0.205 |               0.115 |               0.094 |
|         20 | shifts               | physics curve |      0.853 |                  31 |               0.205 |               0.115 |               0.094 |
|         30 | generic (proposal)   | logistic      |      0.676 |                  20 |               0.142 |               0.104 |               0.082 |
|         30 | generic (proposal)   | random_forest |      0.588 |                  20 |               0.142 |               0.104 |               0.082 |
|         30 | FDD relative + drift | logistic      |      0.853 |                  20 |               0.142 |               0.104 |               0.082 |
|         30 | FDD relative + drift | random_forest |      0.824 |                  20 |               0.142 |               0.104 |               0.082 |
|         30 | shifts               | physics curve |      0.971 |                  20 |               0.142 |               0.104 |               0.082 |
|         60 | generic (proposal)   | logistic      |      0.559 |                   9 |               0.088 |               0.064 |               0.055 |
|         60 | generic (proposal)   | random_forest |      0.559 |                   9 |               0.088 |               0.064 |               0.055 |
|         60 | FDD relative + drift | logistic      |      0.676 |                   9 |               0.088 |               0.064 |               0.055 |
|         60 | FDD relative + drift | random_forest |      0.853 |                   9 |               0.088 |               0.064 |               0.055 |
|         60 | shifts               | physics curve |      0.853 |                   9 |               0.088 |               0.064 |               0.055 |

### Sample size: training states
| features             | model         |   k_states |   mean |     std |
|:---------------------|:--------------|-----------:|-------:|--------:|
| FDD relative + drift | logistic      |          5 |  0.485 |   0.077 |
| FDD relative + drift | logistic      |         10 |  0.591 |   0.068 |
| FDD relative + drift | logistic      |         15 |  0.699 |   0.031 |
| FDD relative + drift | logistic      |         20 |  0.729 |   0.04  |
| FDD relative + drift | logistic      |         25 |  0.763 |   0.038 |
| FDD relative + drift | logistic      |         30 |  0.794 |   0.021 |
| FDD relative + drift | logistic      |         33 |  0.794 | nan     |
| FDD relative + drift | random_forest |          5 |  0.444 |   0.075 |
| FDD relative + drift | random_forest |         10 |  0.531 |   0.093 |
| FDD relative + drift | random_forest |         15 |  0.666 |   0.088 |
| FDD relative + drift | random_forest |         20 |  0.734 |   0.039 |
| FDD relative + drift | random_forest |         25 |  0.779 |   0.05  |
| FDD relative + drift | random_forest |         30 |  0.828 |   0.017 |
| FDD relative + drift | random_forest |         33 |  0.824 | nan     |
| generic (proposal)   | logistic      |          5 |  0.369 |   0.064 |
| generic (proposal)   | logistic      |         10 |  0.45  |   0.08  |
| generic (proposal)   | logistic      |         15 |  0.515 |   0.041 |
| generic (proposal)   | logistic      |         20 |  0.582 |   0.062 |
| generic (proposal)   | logistic      |         25 |  0.622 |   0.047 |
| generic (proposal)   | logistic      |         30 |  0.644 |   0.03  |
| generic (proposal)   | logistic      |         33 |  0.647 | nan     |
| generic (proposal)   | random_forest |          5 |  0.324 |   0.06  |
| generic (proposal)   | random_forest |         10 |  0.374 |   0.09  |
| generic (proposal)   | random_forest |         15 |  0.45  |   0.051 |
| generic (proposal)   | random_forest |         20 |  0.487 |   0.066 |
| generic (proposal)   | random_forest |         25 |  0.541 |   0.061 |
| generic (proposal)   | random_forest |         30 |  0.581 |   0.038 |
| generic (proposal)   | random_forest |         33 |  0.588 | nan     |
| shifts               | physics curve |          5 |  0.825 |   0.044 |
| shifts               | physics curve |         10 |  0.754 |   0.05  |
| shifts               | physics curve |         15 |  0.813 |   0.045 |
| shifts               | physics curve |         20 |  0.878 |   0.042 |
| shifts               | physics curve |         25 |  0.921 |   0.037 |
| shifts               | physics curve |         30 |  0.953 |   0.024 |
| shifts               | physics curve |         33 |  0.971 | nan     |

### Sample size: windows per training state
| features             | model         | windows_per_state   |   mean |     std |
|:---------------------|:--------------|:--------------------|-------:|--------:|
| FDD relative + drift | logistic      | 1                   |  0.682 |   0.043 |
| FDD relative + drift | logistic      | 2                   |  0.718 |   0.042 |
| FDD relative + drift | logistic      | 4                   |  0.738 |   0.017 |
| FDD relative + drift | logistic      | 8                   |  0.753 |   0.025 |
| FDD relative + drift | logistic      | all                 |  0.794 | nan     |
| FDD relative + drift | random_forest | 1                   |  0.809 |   0.032 |
| FDD relative + drift | random_forest | 2                   |  0.809 |   0.029 |
| FDD relative + drift | random_forest | 4                   |  0.815 |   0.024 |
| FDD relative + drift | random_forest | 8                   |  0.812 |   0.015 |
| FDD relative + drift | random_forest | all                 |  0.824 | nan     |
| generic (proposal)   | logistic      | 1                   |  0.482 |   0.059 |
| generic (proposal)   | logistic      | 2                   |  0.565 |   0.048 |
| generic (proposal)   | logistic      | 4                   |  0.606 |   0.056 |
| generic (proposal)   | logistic      | 8                   |  0.647 |   0.037 |
| generic (proposal)   | logistic      | all                 |  0.647 | nan     |
| generic (proposal)   | random_forest | 1                   |  0.468 |   0.069 |
| generic (proposal)   | random_forest | 2                   |  0.568 |   0.039 |
| generic (proposal)   | random_forest | 4                   |  0.582 |   0.027 |
| generic (proposal)   | random_forest | 8                   |  0.588 |   0.028 |
| generic (proposal)   | random_forest | all                 |  0.588 | nan     |
