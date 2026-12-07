# Hybrid Quantum-Classical BCI: Motor Imagery Classification

This is my thesis project comparing classical and quantum machine learning models on the BCI Competition IV 2a dataset (left-hand vs. right-hand motor imagery, 9 subjects, session 1 used for training and session 2 for testing). It benchmarks classical models (Logistic Regression, Random Forest, SVM-RBF, CSP+LDA) against quantum models (QSVC, VQC, QNN), including experiments on real IBM quantum hardware (`ibm_fez`).

## Pipeline

8-30 Hz band-pass filter → 22x22 covariance matrices (OAS estimator) → Riemannian tangent space → PCA (4 components) or CSP → classical/quantum models. Quantum models encode features with a `ZZFeatureMap` on 4 qubits.

## Main results

Mean day 2 (test) accuracy over 9 subjects:

| Model | Accuracy |
|---|---|
| CSP+LDA | 78.7% |
| QSVC | 74.5% |
| Logistic Regression | 74.1% |
| Random Forest | 72.8% |
| SVM (RBF) | 72.7% |
| VQC | 67.1% |
| QNN | 64.8% |

QSVC vs. SVM is not a statistically significant difference (Holm-corrected p ≈ 0.59).

![Day 2 accuracy per model across 9 subjects](BCI_Quantum_Project/report/figures/fig1_models_boxplot.png)

## Key findings

- What drives performance is the feature representation, not the model type (classical vs. quantum).
- QSVC gets its best results at a small kernel bandwidth (α ≈ 0.01-0.05), i.e. in the regime where it behaves most like a classical RBF kernel.
- Increasing the number of PCA components from 4 to 8 improves all models together by about 4 points.

### Real hardware (`ibm_fez`, subject 1, 3000 shots)

- QNN accuracy dropped from 87.5% (simulation) to 80.6% (hardware); VQC dropped from 89.6% to 62.5%.
- Noisy simulations (FakeFez) only predicted a 1-2 point drop — the real loss comes from a systematic shift that the noise model doesn't capture. The underlying information is largely preserved (AUC: VQC 0.941, QNN 0.931).
- Calibrating the decision threshold using the training-session hardware data raised VQC accuracy to 76.4%.
- The device drifted noticeably within about an hour of use (offset from -0.075 to -0.023).

![Ideal to real-hardware accuracy chain for VQC and QNN](BCI_Quantum_Project/report/figures/fig3_hardware_chain.png)

## Repository structure

```
hybrid_quantum_classical_bci.ipynb   # main notebook
BCI_Quantum_Project/                 # raw results (CSV / NPZ)
BCI_Quantum_Project/report/          # summary tables and report/ figures/
requirements.txt
```

## How to run

- Google Colab is recommended.
- The dataset is downloaded from Kaggle (`prashastham/bci-competition-iv-dataset-2a`) via `KAGGLE_API_TOKEN`, stored in Colab Secrets — it is not included in this repo.
- Section 9 (real IBM hardware) additionally needs `IBM_QUANTUM_TOKEN` and `IBM_QUANTUM_CRN` in Colab Secrets, and requires setting `RUN_HARDWARE = True` (off by default) to avoid spending QPU time by accident.
- Sections 6.2, 6.5, and 7.2 contain long-running loops (tens of minutes); their results are already saved under `BCI_Quantum_Project/`.

## Dataset note

The BCI Competition IV 2a dataset has its own usage terms. No dataset files are included in this repository.

## License

MIT — see [LICENSE](LICENSE).
