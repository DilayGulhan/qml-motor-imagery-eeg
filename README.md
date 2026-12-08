# Hybrid Quantum-Classical BCI: Motor Imagery Classification

**A comparison of classical and quantum machine learning models for EEG motor-imagery decoding, including validation on real IBM quantum hardware.**

## Abstract

This thesis project benchmarks classical and quantum machine learning models on the BCI Competition IV 2a dataset: 9 subjects performing left-hand vs. right-hand motor imagery, with session 1 used for training and session 2 (a different day) used for testing. Four classical models (Logistic Regression, Random Forest, SVM-RBF, CSP+LDA) are compared against three quantum models (QSVC, VQC, QNN) built on a `ZZFeatureMap` quantum kernel/circuit. Beyond simulation, the quantum models are deployed on real IBM hardware (`ibm_fez`) to measure how noise and device drift affect classification accuracy in practice.

## Table of contents

1. [Dataset](#1-dataset)
2. [Methodology](#2-methodology)
3. [Results](#3-results)
4. [Key findings](#4-key-findings)
5. [Repository structure](#5-repository-structure)
6. [How to run](#6-how-to-run)
7. [Dataset license note](#7-dataset-license-note)

## 1. Dataset

[BCI Competition IV, dataset 2a](https://www.bbci.de/competition/iv/#dataset2a): 22-channel EEG (plus 3 EOG channels), 9 subjects, two recording sessions per subject (training and evaluation, recorded on different days). Each session contains 6 runs of 48 trials across 4 motor-imagery classes (left hand, right hand, feet, tongue); this project uses only the **left-hand vs. right-hand** trials.

## 2. Methodology

**Preprocessing and features:**

```
Raw EEG → 8-30 Hz band-pass filter → per-trial 22x22 covariance matrix (OAS estimator)
        → Riemannian tangent space → PCA (4 components) or CSP (4 components)
```

**Classical models** (section 4 of the notebook): Logistic Regression, Random Forest, SVM (RBF kernel), and CSP+LDA — the standard BCI baseline, trained directly on CSP log-variance features rather than the tangent-space/PCA pipeline.

**Quantum models** (section 5): features are rescaled to `[0, π]` and encoded with a `ZZFeatureMap` on **4 qubits** (`reps=2`, linear entanglement).
- **QSVC** — a quantum kernel (fidelity between encoded states) plugged into an SVM; kernel bandwidth `α` and `C` are chosen by cross-validation on session 1.
- **VQC** — a variational circuit (`RealAmplitudes` ansatz) trained with COBYLA.
- **QNN** — the same ansatz used as a quantum neural network, trained with L-BFGS-B.

All models are trained once on session 1 and evaluated once on session 2 (a genuinely unseen day), which is what makes this a realistic test of generalization rather than in-sample cross-validation.

**Real hardware** (section 9): the trained VQC/QNN circuits and the QSVC kernel circuit are compiled for `ibm_fez` and run with 3000 shots, and compared against the ideal (noiseless, exact) and simulated-noisy (`FakeFez`) predictions for the same trials. Section 9.9 adds a drift-control run on a second device (`ibm_marrakesh`), sending both days' trials in a single job to test whether calibrating and testing in the same session reduces the device's measured drift.

## 3. Results

### 3.1 Main comparison

Mean ± std day-2 (test) accuracy, precision, recall, F1 and AUC over 9 subjects, plus each model's average rank among the 7 main models (lower is better):

| Model | Accuracy | Precision | Recall | F1 | AUC | Avg. rank |
|---|---|---|---|---|---|---|
| **CSP+LDA** | **78.7% ± 15.5%** | 76.8% ± 16.0% | 84.0% ± 13.5% | 80.1% ± 14.5% | 84.8% ± 15.3% | **1.61** |
| QSVC | 74.5% ± 19.0% | 76.0% ± 18.0% | 70.2% ± 28.7% | 71.0% ± 24.7% | 79.7% ± 19.3% | 2.83 |
| Logistic Regression | 74.1% ± 18.9% | 75.1% ± 18.5% | 72.2% ± 25.9% | 72.2% ± 22.2% | 79.9% ± 19.0% | 3.44 |
| Random Forest | 72.8% ± 18.4% | 74.1% ± 18.1% | 69.9% ± 24.7% | 70.8% ± 21.1% | 77.0% ± 20.4% | 4.00 |
| SVM (RBF) | 72.7% ± 19.0% | 72.6% ± 19.2% | 75.2% ± 21.2% | 73.1% ± 19.1% | 77.4% ± 21.1% | 4.50 |
| VQC | 67.1% ± 14.7% | 75.2% ± 17.9% | 62.8% ± 30.4% | 61.7% ± 25.9% | 74.8% ± 17.2% | 5.39 |
| QNN | 64.8% ± 13.5% | 65.8% ± 21.4% | 56.0% ± 23.8% | 57.5% ± 16.0% | 68.9% ± 20.4% | 6.22 |

Additional models trained directly on CSP features: LR [CSP] 77.7% ± 15.2%, SVM [CSP] 76.5% ± 16.5%, QSVC [CSP] 77.2% ± 15.6%.

![Day 2 accuracy per model across 9 subjects](BCI_Quantum_Project/report/figures/fig1_models_boxplot.png)

### 3.2 Statistical comparisons

A Friedman test over the 7 main models rejects the null of "all equal" strongly (**p = 6.6 × 10⁻⁵**), i.e. the models are not interchangeable overall. However, in pairwise Wilcoxon tests with Holm correction (9 subjects is a small sample for pairwise tests), **no individual comparison reaches p < 0.05**:

| Comparison | Mean diff. | Better in | p (Wilcoxon) | p (Holm) |
|---|---|---|---|---|
| VQC − QSVC | −7.3 pp | 1/9 | 0.008 | 0.063 |
| CSP+LDA − Logistic Regression | +4.6 pp | 8/9 | 0.012 | 0.082 |
| QNN − QSVC | −13.9 pp | 0/9 | 0.016 | 0.094 |
| QSVC − SVM (RBF) | +1.8 pp | 7/9 | 0.117 | 0.586 |
| QSVC [CSP] − CSP+LDA | −1.5 pp | 3/9 | 0.219 | 0.875 |
| QSVC − Logistic Regression | +0.4 pp | 5/9 | 0.406 | 1.000 |
| QSVC [CSP] − QSVC | +2.7 pp | 5/9 | 0.445 | 1.000 |
| QSVC [CSP] − SVM [CSP] | +0.6 pp | 3/9 | 0.875 | 1.000 |

The strongest trends (VQC and QNN underperforming QSVC, CSP+LDA outperforming plain Logistic Regression) are consistent in direction across almost all subjects but fall just short of significance after correction — this is a sample-size limitation (9 subjects), not evidence that the effect is absent.

### 3.3 Feature dimensionality (qubit/PCA scan)

Scanning the number of features (= qubits for the quantum models) from 2 to 8, for both the PCA and CSP feature lines:

![Mean day 2 accuracy vs. number of features, PCA and CSP lines](BCI_Quantum_Project/report/figures/fig2_qubit_scan.png)

- Going from n=4 to n=8 improves every model by roughly **4 points** on the PCA line, regardless of whether the model is classical or quantum — reinforcing that representation size, not model type, is the main lever.
- On the CSP line, accuracy peaks around n=4–6 and degrades at n=8, consistent with CSP's known sensitivity to over-parameterization on a 9-subject dataset.
- QSVC tracks its classical counterparts (LR, SVM) closely at every feature count on both lines — it rarely leads or lags by more than a couple of points.

### 3.4 Hybrid routing

A Logistic Regression "router" classifies each session-2 trial; the ~24% of trials it is least confident about (threshold picked from session-1 out-of-fold probabilities) are instead routed to a "quantum expert" (QSVC) or a "classical expert" (SVM):

| | router alone | hybrid (QSVC expert) | hybrid (SVM expert) | QSVC alone | SVM alone |
|---|---|---|---|---|---|
| PCA | 74.1% | 74.5% | 73.6% | 74.5% | 72.7% |
| CSP | 77.7% | 76.9% | 77.2% | 77.2% | 76.5% |

Routing to either expert changes overall accuracy by at most ~1 point in either direction — it does not help. The likely reason: trials routed as "uncertain" are genuinely harder for *every* model (confident-trial accuracy is 78–82%, vs. only 63–65% on uncertain trials for every model tested), and those uncertain trials contain a higher share of artifact-flagged epochs than confident ones (13.1% vs. 7.6% on the CSP line, 10.8% vs. 8.3% on the PCA line). This points to signal quality, not representation choice, as the bottleneck on the hard trials — a quantum kernel does not recover information that isn't in the EEG epoch to begin with.

### 3.5 Real hardware (`ibm_fez`, subject 1, 3000 shots)

| Model | Ideal | Noiseless sim | Noisy sim (FakeFez) | Hardware (`ibm_fez`) |
|---|---|---|---|---|
| VQC accuracy | 89.6%* | ~89% | ~88% | **62.5%** → 76.4% (calibrated) |
| QNN accuracy | 87.5%* | ~87% | ~86% | **80.6%** |

*session-2 simulator accuracy from section 5.4/5.5, shown for reference.

![Accuracy chain from ideal simulation to real hardware](BCI_Quantum_Project/report/figures/fig3_hardware_chain.png)

- The noisy simulator (`FakeFez`) under-predicted the real accuracy drop by a wide margin — it anticipated only a 1–2 point loss, but the real device lost up to 27 points (VQC) before calibration.
- The dominant error mode is a **systematic offset in the circuit's output, not loss of information**: AUC stays high on hardware (VQC 0.941, QNN 0.931), meaning the ranking of trials is still largely correct even though the fixed decision threshold (0) is wrong for the device's actual output distribution.
- Recomputing the decision threshold using the *training-session* hardware measurements (no test-set leakage) recovers most of VQC's lost accuracy: 62.5% → **76.4%**.
- The device's output offset drifted measurably within about an hour of continuous use (−0.023 on the training run → −0.075 on the test run), which is itself informative: a threshold calibrated once may not stay valid for long-running hardware sessions.
- The quantum kernel (QSVC) shows the same pattern at the kernel-value level: mean kernel value drops from 0.870 (ideal) to 0.803 (hardware), with correlation to the ideal kernel still high (r = 0.989) but visibly lower than the noiseless (r = 0.996) or even noisy-simulated (r = 0.994) kernel.

**Drift control (section 9.9):** to test whether the offset drift above was a calibration-timing artifact rather than a device property, both training and test trials were sent to a second device (`ibm_marrakesh`) **in a single job**, so the gap between the two measurements shrinks from ~1 hour to effectively zero.

| | offset (train) | offset (test) | VQC accuracy, no calibration | VQC accuracy, calibrated |
|---|---|---|---|---|
| `ibm_fez`, ~1h apart (9.8) | −0.075 | −0.023 | 62.5% | 76.4% |
| `ibm_marrakesh`, same job (9.9) | −0.007 | −0.007 | **85.4%** | — |

When calibration and test are measured in the same job, the offset is about 10x smaller and identical across both days, and VQC reaches 85.4% accuracy **without any threshold calibration** — confirming that most of the earlier accuracy loss was a time-dependent shift in the device's output, not a fixed hardware property. The practical implication: calibrating in the same session as the measurement it corrects is far more reliable than calibrating once and reusing the threshold later.

## 4. Key findings

- **Feature representation, not model family, is what drives accuracy.** Classical and quantum models trained on the same features land within a few points of each other; CSP+LDA's edge comes from its purpose-built CSP features, not from being a "simpler" classical model.
- **QSVC performs best at small kernel bandwidths** (α ≈ 0.01–0.05) — i.e. in the regime where its quantum kernel most closely approximates a classical RBF kernel. This is consistent with QSVC tracking SVM-RBF so closely throughout the dataset.
- **Going from 4 to 8 PCA components improves every model by ~4 points**, classical and quantum alike.
- **Real quantum hardware is usable but needs calibration.** The raw hardware accuracy drop is large and poorly predicted by standard noise simulation, but most of it is a correctable systematic shift rather than destroyed information — threshold calibration on training-session hardware data is enough to recover most of the gap.
- **Calibration should be measured in the same session as the test, not reused across sessions.** Measuring calibration and test trials in a single job cut the device's output drift by ~10x compared to measuring them an hour apart, and let VQC reach 85.4% accuracy with no calibration step at all.

## 5. Repository structure

```
hybrid_quantum_classical_bci.ipynb   # main notebook (all sections, in order)
BCI_Quantum_Project/                 # raw results (CSV / NPZ) produced by the notebook
BCI_Quantum_Project/report/          # summary tables (table_*.csv)
BCI_Quantum_Project/report/figures/  # figures used in this README
requirements.txt
```

## 6. How to run

- Google Colab is recommended.
- The dataset is downloaded from Kaggle (`prashastham/bci-competition-iv-dataset-2a`) via `KAGGLE_API_TOKEN`, stored in Colab Secrets — it is not included in this repo.
- Section 9 (real IBM hardware) additionally needs `IBM_QUANTUM_TOKEN` and `IBM_QUANTUM_CRN` in Colab Secrets, and requires setting `RUN_HARDWARE = True` (off by default) to avoid spending QPU time by accident.
- Sections 6.2, 6.5, and 7.2 contain long-running loops (tens of minutes); their results are already saved under `BCI_Quantum_Project/`, so these cells pick up where a previous run left off rather than recomputing from scratch.

## 7. Dataset license note

The BCI Competition IV 2a dataset has its own usage terms. No dataset files are included in this repository.

## License

This repository's code is MIT-licensed — see [LICENSE](LICENSE).
