# Tables of the paper (all values in %)

Seeds [0, 1, 2, 3, 4]; mean ± s.d. over seeds unless a seed is named.

## Detection on the test split

| Model | ROC-AUC (%) | Recall @ 0.1% FPR (%) | Recall @ 1% FPR (%) | ECE (%) |
|---|---|---|---|---|
| Prior pipeline, 0.6/0.4 fusion | 99.76 ± 0.03 | 83.37 ± 2.22 | 95.11 ± 1.06 | 30.30 ± 0.25 |
| Prior pipeline, adaptive fusion | 99.55 ± 0.08 | 79.61 ± 4.53 | 92.40 ± 1.06 | 32.04 ± 0.30 |
| Prior ML branch | 91.89 ± 0.58 | 9.11 ± 1.60 | 32.92 ± 0.89 | 38.22 ± 0.22 |
| Prior NLP branch | 99.86 ± 0.02 | 93.26 ± 0.70 | 98.12 ± 0.26 | 10.04 ± 0.09 |
| CARTA character model alone | 99.88 ± 0.03 | 95.40 ± 1.34 | 98.58 ± 0.42 | 4.29 ± 0.22 |
| CARTA structure-token model alone | 99.91 ± 0.01 | 96.78 ± 1.47 | 99.32 ± 0.09 | 3.40 ± 0.09 |
| CARTA boosted trees alone | 99.84 ± 0.02 | 54.90 ± 3.58 | 99.41 ± 0.18 | 0.55 ± 0.11 |
| CARTA (full stack) | 99.98 ± 0.01 | 99.33 ± 0.34 | 99.89 ± 0.05 | 0.14 ± 0.03 |

## Per-source results (thresholds within each source)

| Source | ROC-AUC CARTA (%) | ROC-AUC prior (%) | R@0.1% CARTA | R@0.1% prior | R@1% CARTA | R@1% prior |
|---|---|---|---|---|---|---|
| csic2010 | 99.98 ± 0.02 | 98.89 ± 0.22 | 95.87 ± 5.19 | 69.02 ± 1.98 | 99.71 ± 0.22 | 85.20 ± 2.68 |
| httpparams | 99.99 ± 0.02 | 99.96 ± 0.02 | 99.93 ± 0.07 | 99.73 ± 0.12 | 99.97 ± 0.05 | 99.89 ± 0.04 |
| weblogs2019 | 99.70 ± 0.57 | 99.28 ± 0.63 | 95.07 ± 2.20 | 87.25 ± 3.30 | 98.55 ± 1.45 | 97.39 ± 0.65 |

## Ablations (seed 0)

| Variant | ROC-AUC (%) | R@0.1% (%) | R@1% (%) | ECE (%) |
|---|---|---|---|---|
| Full CARTA | 99.98 | 99.33 | 99.88 | 0.12 |
| Without boosted trees | 99.94 | 95.98 | 99.60 | 0.33 |
| Text models only (no context features) | 99.92 | 96.46 | 99.33 | 0.23 |
| Tabular models only (with context features) | 99.92 | 97.31 | 99.29 | 0.27 |
| Without endpoint profiles | 99.97 | 97.86 | 99.74 | 0.17 |
| Without isotonic base calibration | 99.97 | 98.36 | 99.90 | 0.23 |
| Without structure tokens | 99.98 | 98.91 | 99.86 | 0.16 |
| Without character n-grams | 99.96 | 98.93 | 99.83 | 0.17 |
| Without context features | 99.97 | 99.38 | 99.88 | 0.15 |
| Without Isolation Forest | 99.98 | 99.45 | 99.88 | 0.10 |

## Single-source training (seed 0)

| Trained on -> tested on | ROC-AUC CARTA (%) | ROC-AUC prior (%) | R@1% CARTA (%) | R@1% prior (%) |
|---|---|---|---|---|
| csic2010->csic2010 | 99.99 | 99.02 | 99.87 | 85.96 |
| httpparams->httpparams | 100.00 | 99.96 | 100.00 | 99.89 |
| weblogs2019->weblogs2019 | 99.87 | 99.95 | 98.55 | 100.00 |
| csic2010->httpparams | 92.79 | 92.20 | 71.16 | 72.41 |
| httpparams->csic2010 | 62.28 | 61.16 | 17.73 | 12.05 |
| csic2010->weblogs2019 | 47.82 | 81.89 | 1.45 | 68.12 |
| httpparams->weblogs2019 | 73.78 | 88.28 | 21.74 | 68.12 |
| weblogs2019->csic2010 | 50.29 | 60.05 | 2.34 | 17.95 |
| weblogs2019->httpparams | 53.12 | 87.25 | 34.05 | 81.81 |

## Fusion rules and calibration under one protocol (Table 8)

| Scores and fusion rule | ROC-AUC (%) | R@0.1% (%) | R@1% (%) | ECE as output (%) | ECE after isotonic map (%) |
|---|---|---|---|---|---|
| character model alone | 99.88 | 95.40 ± 1.34 | 98.58 ± 0.42 | 4.29 | 0.21 |
| structure-token model alone | 99.91 | 96.78 ± 1.47 | 99.32 ± 0.09 | 3.40 | 0.17 |
| boosted trees alone | 99.84 | 54.90 ± 3.58 | 99.41 ± 0.18 | 0.55 | 0.18 |
| Isolation Forest alone | 91.50 | 8.13 ± 0.99 | 16.12 ± 2.21 | 28.36 | 0.49 |
| mean of calibrated probabilities (4 bases) | 99.97 | 98.74 ± 0.52 | 99.80 ± 0.07 | 5.79 | 0.16 |
| mean of calibrated probabilities (3 supervised bases) | 99.97 | 98.90 ± 0.33 | 99.90 ± 0.04 | 0.93 | 0.16 |
| mean of logits (4 bases) | 99.97 | 98.99 ± 0.37 | 99.83 ± 0.05 | - | 0.15 |
| maximum of calibrated probabilities | 99.92 | 87.24 ± 14.87 | 99.70 ± 0.14 | 10.67 | 0.12 |
| rank fusion (mean of empirical CDFs) | 99.68 | 84.36 ± 0.71 | 90.76 ± 1.13 | 25.63 | 0.38 |
| logistic stacking on calibrated logits (CARTA meta without context) | 99.97 | 99.20 ± 0.28 | 99.84 ± 0.05 | 0.12 | 0.15 |
| logistic stacking on raw logits | 99.96 | 98.94 ± 0.65 | 99.84 ± 0.08 | 0.22 | 0.14 |
| boosted-tree stacking on raw scores | 99.96 | 99.29 ± 0.22 | 99.87 ± 0.08 | 0.14 | 0.12 |
| maximum of calibrated probabilities, without boosted trees (diagnostic) | 99.84 | 93.88 ± 4.76 | 98.68 ± 0.16 | 10.36 | 0.20 |
| rank fusion, without Isolation Forest (diagnostic) | 99.95 | 98.83 ± 0.55 | 99.57 ± 0.08 | 27.82 | 0.11 |
| CARTA stack, fitted on training out-of-fold scores (Table 7) | 99.98 | 99.33 ± 0.34 | 99.89 ± 0.05 | 0.14 | 0.16 |
| prior pipeline, 0.6/0.4 fusion | 99.76 | 83.37 ± 2.22 | 95.11 ± 1.06 | 30.30 | 0.32 |
| prior NLP branch | 99.86 | 93.26 ± 0.70 | 98.12 ± 0.26 | 10.04 | 0.25 |
| prior ML branch | 91.89 | 9.11 ± 1.60 | 32.92 ± 0.89 | 38.22 | 0.54 |
| prior ML and NLP branches, logistic stacking (cross-fitted) | 99.86 | 94.04 ± 1.31 | 98.34 ± 0.25 | 0.30 | 0.26 |

## Marginal and training-conditional thresholds, CARTA, one global cell (Table 12)

| Tier | Budget (%) | Marginal: test FPR % (FP) | Marginal: recall (%) | Marginal: re-splits above budget (%) | PAC: test FPR % (FP) | PAC: recall (%) | PAC: re-splits above budget (%) |
|---|---|---|---|---|---|---|---|
| low | 5.00 | 4.898 (410.0) | 99.96 | 46.6 | 4.597 (384.8) | 99.94 | 11.5 |
| medium | 1.00 | 1.051 (88.0) | 99.88 | 45.8 | 0.889 (74.4) | 99.88 | 10.4 |
| high | 0.20 | 0.251 (21.0) | 99.73 | 42.6 | 0.167 (14.0) | 99.59 | 7.7 |
| critical | 0.05 | 0.081 (6.8) | 98.48 | 35.2 | 0.026 (2.2) | 86.98 | 2.6 |

## Recalibration on unlabelled traffic, labelled web-server logs (Table 18, last two rows)

| Detector | Budget (%) | Alert rate (%) | Benign FPR (%) | Recall (%) | Recall, benign-only calibration (%) |
|---|---|---|---|---|---|
| carta | 5.0 | 4.940 | 3.312 | 99.73 | 99.73 |
| carta | 1.0 | 0.949 | 0.004 | 55.06 | 98.62 |
| carta | 0.2 | 0.169 | 0.000 | 9.84 | 95.51 |
| prior | 5.0 | 4.949 | 3.350 | 98.48 | 98.54 |
| prior | 1.0 | 0.970 | 0.016 | 55.99 | 97.37 |
| prior | 0.2 | 0.188 | 0.000 | 10.99 | 87.59 |
