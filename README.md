# Hybrid Quantum-Classical BCI: Motor Imagery Classification

**A comparison of classical and quantum machine learning models for EEG motor-imagery decoding, including validation on real IBM quantum hardware.**

## Abstract

This thesis project benchmarks classical and quantum machine learning models on the BCI Competition IV 2a dataset: 9 subjects performing left-hand vs. right-hand motor imagery, with session 1 used for training and session 2 (a different day) used for testing. Four classical models (Logistic Regression, Random Forest, SVM-RBF, CSP+LDA) are compared against three quantum models (QSVC, VQC, QNN) built on a `ZZFeatureMap` quantum kernel/circuit. Beyond simulation, the quantum models are deployed on real IBM hardware (`ibm_fez`, two subjects) to measure how noise and device drift affect classification accuracy in practice, and those real-hardware outputs are then plugged into a hybrid classical-router + quantum-expert system to see whether the hybrid design limits the damage from hardware noise.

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

**Real hardware** (section 9): the trained VQC/QNN circuits and the QSVC kernel circuit are compiled for `ibm_fez` and run with 3000 shots, and compared against the ideal (noiseless, exact) and simulated-noisy (`FakeFez`) predictions for the same trials. Section 9.9 adds a drift-control run on a second device (`ibm_marrakesh`), sending both days' trials in a single job to test whether calibrating and testing in the same session reduces the device's measured drift. Section 9.10 repeats the real-hardware VQC/QNN run on a second subject to check whether the first subject's results generalize, and section 9.11 inspects which physical qubits the transpiler actually assigned to each hardware job, to separate "the device drifted over time" from "the device used different qubits this time."

**Hybrid routing with real hardware** (section 10): the classical router from section 7 is combined with VQC/QNN, but this time using their *actual measured hardware outputs* (not simulation) as the quantum expert's decision on the trials the router is least confident about. A parallel run with a classical SVM expert checks whether any benefit from the quantum expert is quantum-specific or just "a different model disagrees on different trials." Section 10.4 repeats this with a QSVC expert instead, but since a full QSVC kernel would need one hardware circuit per support vector per test trial, it only measures the kernel values needed for the router's uncertain trials — keeping the QPU budget comparable to VQC/QNN.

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
| QNN | 60.6% ± 13.5% | 65.8% ± 21.4% | 56.0% ± 23.8% | 57.5% ± 16.0% | 68.9% ± 20.4% | 6.22 |

Additional models trained directly on CSP features: LR [CSP] 77.7% ± 15.2%, SVM [CSP] 76.5% ± 16.5%, QSVC [CSP] 77.2% ± 15.6%.

*QNN's accuracy varies somewhat between training runs because of randomness in its optimizer (a separate run averaged 64.8%); its relative ranking versus the other models does not change.*

![Day 2 accuracy per model across 9 subjects](BCI_Quantum_Project/report/figures/fig1_models_boxplot.png)

### 3.2 Statistical comparisons

A Friedman test over the 7 main models rejects the null of "all equal" strongly (**p = 6.6 × 10⁻⁵**), i.e. the models are not interchangeable overall. However, in pairwise Wilcoxon tests with Holm correction (9 subjects is a small sample for pairwise tests), **no individual comparison reaches p < 0.05**:

| Comparison | Mean diff. | Better in | p (Wilcoxon) | p (Holm) |
|---|---|---|---|---|
| VQC − QSVC | −7.3 pp | 1/9 | 0.008 | 0.062 |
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

### 3.6 A second subject on real hardware (`ibm_fez`, subject 8)

To check whether subject 1's hardware results are a one-off, a second subject (8, chosen ahead of time by session-1 cross-validation score, without looking at test data) was run on `ibm_fez`, with both days measured in a single job as in 9.9:

| Model | Ideal | Hardware, no calibration | Hardware, calibrated |
|---|---|---|---|
| VQC accuracy | 75.7% | 72.9% | 73.6% |
| QNN accuracy | 83.3% | 78.5% | 77.1% |

- This run happened to catch the device shortly after maintenance, with an output offset an order of magnitude smaller than subject 1's worst case (−0.025 / −0.022, essentially no drift between the two days) — and correspondingly, the accuracy loss from hardware noise was small (VQC −2.8 pp, QNN −4.8 pp) and threshold calibration gave no net benefit this time (the shift it corrects for was already small, while session-to-session changes in the EEG itself started to dominate instead).
- Together with subject 1 (section 9.9), this suggests the earlier large accuracy drop (section 9.6/9.8) was mainly a symptom of catching the device in a bad drift state, not something intrinsic to running this circuit on real hardware.
- **Physical-qubit control (section 9.11):** reading back the actually-compiled circuits shows the transpiler kept subject 1's VQC on the *same* readout qubit across all three `ibm_fez` runs, yet the measured offset on that one qubit still changed over time (−0.075 → −0.023 → −0.007). The transpiler also picks different physical qubits depending on the device's calibration at submission time (subject 8's run, post-maintenance, used an entirely different qubit layout) — a reproducibility caveat for anyone repeating this experiment.

### 3.7 Hybrid routing with real-hardware quantum experts

Section 7's router + expert design is repeated here, but the "expert" decision for uncertain trials now comes from the measured real-hardware VQC/QNN outputs above, instead of a simulation:

| Subject | Trials routed to expert | Router alone | Hybrid, best hardware run | Hybrid, worst hardware run | Net trials fixed − broken |
|---|---|---|---|---|---|
| 1 | 40/144 (28%) | 90.3% | 91.7% (VQC, 8 Dec) | 88.2% (QNN, 7 Dec) | 0 to +2 |
| 8 | 26/144 (18%) | 97.9% | 93.1% (VQC, calibrated) | 91.0% (VQC/QNN, threshold 0) | −7 to −10 |

- **The hybrid design contains the hardware failure:** on 7 December, VQC alone collapsed to 62.5% accuracy on subject 1, but because the router only sends its ~28% least-confident trials to the quantum expert, the hybrid system still scored 90.3% that same day — identical to the router alone.
- **The quantum expert does not improve on the classical router.** For subject 1 it changes at most 2 trials out of 144 (net gain 0 to +2); for subject 8, where the router is already very accurate on the uncertain trials (88.5%), every quantum expert configuration makes things worse (net −7 to −10 trials).
- **This complementarity is not quantum-specific:** repeating the same analysis with a classical SVM expert (section 10.3) gets the same net gain as the hardware VQC for subject 1 (+2 trials) while disagreeing with the router on half as many trials, and is close to neutral for subject 8 — the pattern is "a different model is occasionally right where the router is wrong," not something unique to quantum models.
- **Practical upside:** since only 18–28% of trials were routed to the quantum expert, a deployed version of this system would send that much less to the QPU — a 4–5x reduction in hardware usage compared to running every trial on the device.

### 3.8 QSVC as a real-hardware hybrid expert (subject 1)

Section 10.4 repeats the same hybrid-routing experiment with QSVC as the expert instead of VQC/QNN. QSVC is trained on the ideal kernel exactly as in section 5.3 (C = 10, 92.4% accuracy, 53 support vectors); only the kernel values needed for the router's 40 uncertain trials (40 × 53 support-vector pairs + 30 calibration pairs, 395 shots, 228 QPU-seconds) are measured on `ibm_fez`:

| Expert | Hybrid accuracy | On uncertain trials | Net trials fixed − broken |
|---|---|---|---|
| Router alone | 90.3% | 65.0% | — |
| QSVC, ideal kernel | **92.4%** | 72.5% | **+3** |
| QSVC, FakeFez (simulated noise) | 88.2–89.6% | 57.5–62.5% | −3 to −1 |
| QSVC, `ibm_fez` (raw or corrected kernel) | **84.7%** | 45.0% | **−8** |

![Hybrid routing with the QSVC expert: ideal, FakeFez and ibm_fez](BCI_Quantum_Project/report/figures/fig6_qsvc_expert_hardware.png)

- **In simulation, QSVC is the best expert tried** — net +3 trials, ahead of the classical SVM expert's +2 (section 3.7) and VQC/QNN's 0 to +2. But it is also the one that transfers worst to real hardware: the measured kernel values drop from a mean of 0.980 (ideal) to 0.891, and even after a linear bias correction (→ 0.975) their correlation with the ideal kernel is only r = 0.73 — markedly worse than the r = 0.989 seen for the full kernel in section 9.7b.
- **The likely cause is the small kernel bandwidth itself:** at α = 0.05 (the bandwidth that makes QSVC strongest in simulation — see "Key findings" below) the pairwise kernel values for this test set cluster close to 1, so the small differences between them that drive the SVM's decision are easily swamped by hardware noise. Correcting the mean offset did not change a single prediction.
- **Net effect on hardware: worse than doing nothing.** The hybrid system drops to 84.7% (below the 90.3% router-alone baseline), the worst outcome of any real-hardware expert tested in section 10 (compare VQC/QNN's net 0 to +2 in section 3.7) — the same hybrid design that contained VQC's hardware failure does not contain QSVC's.

## 4. Key findings

- **Feature representation, not model family, is what drives accuracy.** Classical and quantum models trained on the same features land within a few points of each other; CSP+LDA's edge comes from its purpose-built CSP features, not from being a "simpler" classical model.
- **QSVC performs best at small kernel bandwidths** (α ≈ 0.01–0.05) — i.e. in the regime where its quantum kernel most closely approximates a classical RBF kernel. This is consistent with QSVC tracking SVM-RBF so closely throughout the dataset.
- **Going from 4 to 8 PCA components improves every model by ~4 points**, classical and quantum alike.
- **Real quantum hardware is usable but needs calibration.** The raw hardware accuracy drop is large and poorly predicted by standard noise simulation, but most of it is a correctable systematic shift rather than destroyed information — threshold calibration on training-session hardware data is enough to recover most of the gap.
- **Calibration should be measured in the same session as the test, not reused across sessions.** Measuring calibration and test trials in a single job cut the device's output drift by ~10x compared to measuring them an hour apart, and let VQC reach 85.4% accuracy with no calibration step at all.
- **A second subject confirms the first was mostly a drift story, not a hardware-reliability story.** Caught at a point when the device wasn't drifting, the same circuits lost only 3–5 points to hardware noise — an order of magnitude less than the worst-case run.
- **A hybrid classical-router + quantum-expert design limits (but doesn't eliminate) the cost of hardware noise — and the effect is not guaranteed.** Routing only the router's least-confident trials to the quantum expert kept overall accuracy at the router's own level even on the day VQC alone collapsed to 62.5% — but the quantum expert never beat the classical router outright, and a classical expert reproduces the same effect, so the benefit is "being selective about when to trust the expert," not anything quantum-specific. It also isn't automatic: QSVC, the strongest expert in simulation (net +3 trials, section 3.8), was the worst on real hardware (net −8) because its small kernel bandwidth makes it more sensitive to noise, not less.
- **The transpiler's choice of physical qubits is itself a reproducibility variable.** Repeating the same circuit later, or on a different subject, can land on different physical qubits depending on the device's calibration at submission time — worth fixing explicitly (pinning the layout) in any follow-up hardware experiment.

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
- Section 9 (real IBM hardware) additionally needs `IBM_QUANTUM_TOKEN` and `IBM_QUANTUM_CRN` in Colab Secrets, and requires setting `RUN_HARDWARE = True` (off by default) to avoid spending QPU time by accident. Section 9.11 (checking which physical qubits each hardware job used) needs a second secret, `IBM_QUANTUM_CRN_2`, since the hardware jobs it inspects were split across two IBM Quantum instances.
- Sections 6.2, 6.5, 7.2, and the real-hardware cells in sections 9 and 10.4b contain long-running steps or send paid QPU jobs; their results are already saved under `BCI_Quantum_Project/`, and the hardware cells additionally refuse to re-run (via an `assert not os.path.exists(...)` guard) if their output file already exists, so a saved run is never accidentally repeated or overwritten. Section 10.1–10.3 (hybrid routing with the VQC/QNN real-hardware experts) reads these saved hardware results and sends no new QPU jobs itself; section 10.4 (the QSVC expert) sends one additional hardware job to measure the kernel values its hybrid decision needs.

## 7. Dataset license note

The BCI Competition IV 2a dataset has its own usage terms. No dataset files are included in this repository.

## License

This repository's code is MIT-licensed — see [LICENSE](LICENSE).
