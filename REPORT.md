# NeuroConnect-SZ — Technical Report

*Resting-state functional connectivity classification of schizophrenia.*

*Draft date: 2026-04-21. Submitted as a technical companion to Khun Doo Lae for the FHU AI × MedTech Asia Innovation Challenge 2026.*

---

## 1. Problem framing

Schizophrenia affects roughly 1% of the global population. Resting-state functional connectivity (FC) — the temporal correlation structure of BOLD signals across brain regions at rest — is one of the most studied candidate biomarkers for the disorder (Fornito et al. 2012; Sheffield & Barch 2016). A core open question is whether functional connectivity carries *enough* signal, at the case-control level, to support reliable classification on small clinical samples; and whether the features it selects align with mechanistic hypotheses about default-mode, salience, and fronto-parietal circuit dysfunction.

This project builds a small, rigor-focused classification pipeline on the COBRE resting-state dataset (n=146 after quality control). It is **not** an attempt at state-of-the-art accuracy. It is a scoped-down, method-transparent version of the Tokuda et al. (2021) data-driven FC subnetwork approach, intended to demonstrate end-to-end ML hygiene on a dataset relevant to FHU's International Center for Brain Science research programs.

## 2. Data

**Source.** COBRE preprocessed resting-state fMRI, NIAK 0.17 "lightweight" release, hosted on figshare (DOI 10.6084/m9.figshare.4197885). This is the same release that nilearn's (now-removed) `fetch_cobre` helper used to pull. We re-implemented the fetch directly from figshare in `src/data.py` because `fetch_cobre` was removed from nilearn 0.10+.

**Sample.** 146 subjects after dropping phenotype entries with no matching NIfTI file. Class balance: 74 healthy controls, 72 schizophrenia patients. Acquisition: 3T Siemens, 150 resting-state volumes per subject, TR 2s. Subjects have motion-related exclusions already applied by the preprocessing pipeline.

**Preprocessing.** Dataset ships preprocessed with NIAK 0.17 (spatial normalization, motion correction, regression of physiological confounds, writing back into MNI152 space at 3mm isotropic). Per-subject confound TSVs are applied during time-series extraction (see §3).

## 3. Methods

### 3.1 Atlas and region-wise time series

We use the **MSDL probabilistic atlas** (Varoquaux et al. 2011), which provides 39 functional regions spanning the major resting-state networks (default-mode, salience, executive control, visual, auditory, sensorimotor, cerebellar). `nilearn.maskers.NiftiMapsMasker` extracts one time series per region, with:

- Detrending
- Bandpass filtering at 0.01–0.1 Hz (resting-state band, TR=2s)
- Per-subject confound regression (head motion, global signal, white-matter, CSF components as provided in the release)
- Sample-wise z-scoring

The atlas is fit once on the first subject's reference frame and then reused via `transform()` for the remaining subjects. A naive `fit_transform` in a loop re-resamples the atlas for every subject and is the dominant cost of extraction.

### 3.2 Functional connectivity features

For each subject we compute a 39×39 Pearson correlation matrix via `nilearn.connectome.ConnectivityMeasure(kind='correlation')`, apply the Fisher-z transform (`np.arctanh`) with clipping at ±0.999 to avoid infinity at ±1, and vectorize the strict upper triangle to a **741-dim feature vector**. Features are saved to `results/fc_features.npz`.

### 3.3 Classical baselines

Four models, each wrapped in a `sklearn.pipeline.Pipeline` so every preprocessing step is fit inside the CV fold:

1. **Logistic Regression (L2)** — `StandardScaler → PCA(0.95 variance) → LogReg(C=1.0)`
2. **SVM (RBF)** — `StandardScaler → PCA(0.95) → SVC(kernel='rbf', C=1.0, probability=True)`
3. **Random Forest** — `StandardScaler → RF(n_estimators=500)`
4. **XGBoost** — `StandardScaler → XGBClassifier(n_estimators=400, max_depth=3, lr=0.05, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0)`

### 3.4 Deep learning baseline

Small 3-layer MLP: `741 → 256 (ReLU + dropout 0.3) → 64 (ReLU + dropout 0.3) → 1 logit`. Adam lr=1e-3, weight decay 1e-4, BCE-with-logits, 50 epochs max with patience-10 early stopping on a 15% within-fold validation split. **The scaler is fit on the training indices of each fold only** — never on the test fold.

### 3.5 Cross-validation and metrics

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. For each fold we record accuracy, ROC AUC, precision, recall, F1, and the confusion matrix. All reported numbers are **mean ± standard deviation across 5 folds**. We never report a single best fold.

### 3.6 Interpretability

The winning model (selected by mean AUC across folds) is refit on an 80/20 stratified train/test split for SHAP attribution. Tree models use `TreeExplainer`; linear/kernel models and the MLP use `KernelExplainer` with 50 background samples. Per-edge mean |SHAP| is computed over held-out predictions, and the top 20 most discriminating FC edges are visualized on a glass-brain view via `nilearn.plotting.plot_connectome` using the MSDL region centroids.

## 4. Results

| Model | Accuracy | ROC AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression (L2) | 0.706 ± 0.052 | 0.757 ± 0.044 | 0.704 ± 0.046 | 0.697 ± 0.135 | 0.694 ± 0.081 |
| **SVM (RBF)** | **0.734 ± 0.076** | **0.802 ± 0.063** | **0.726 ± 0.081** | **0.753 ± 0.150** | **0.731 ± 0.087** |
| Random Forest | 0.726 ± 0.070 | 0.781 ± 0.082 | 0.723 ± 0.060 | 0.725 ± 0.119 | 0.720 ± 0.078 |
| XGBoost | 0.700 ± 0.085 | 0.755 ± 0.091 | 0.714 ± 0.116 | 0.686 ± 0.162 | 0.686 ± 0.100 |
| MLP (PyTorch) | 0.672 ± 0.115 | 0.745 ± 0.078 | 0.681 ± 0.126 | 0.752 ± 0.117 | 0.699 ± 0.064 |

All metrics are **mean ± std across 5 stratified folds**. Bold row is the winner by mean ROC AUC.

**Winner: SVM (RBF), mean AUC 0.802 ± 0.063.** All four classical baselines land in a narrow band (AUC 0.755–0.802), and the MLP sits at the bottom of that band. **The MLP did not beat the classical baselines.** On 146 subjects this is the expected outcome for a 3-layer network on a 741-dim tabular feature space: the model's capacity outruns the data, and L2-regularized linear models / kernel methods are the better fit for this feature-to-subject ratio. Reporting this honestly is the intended finding of the experiment — not a failure to tune the MLP.

Margins between SVM (0.802), RF (0.781), and LogReg (0.757) are within one standard deviation of each other. Any claim that SVM is "decisively better" would overstate the evidence. A rigorous follow-up with nested CV for hyperparameter tuning would be needed to establish a stable ordering.

### 4.1 Model comparison figure

![Model comparison](figures/all_models_comparison.png)

### 4.2 Aggregated confusion matrices (all models)

![Aggregated confusions](figures/all_confusions.png)

## 5. Interpretability

### 5.1 Top-20 discriminating FC edges (hero figure)

![Glass-brain top-20 edges](figures/top20_connectome.png)

### 5.2 Ranked edges

![Top-20 edges bar chart](figures/top20_edges_bar.png)

Full ranking of all 741 edges, sorted by mean |SHAP|, is exported to `results/top_edges_shap.csv`.

### 5.3 Qualitative reading

The top-20 edges that most influence the SVM's SZ vs. HC decision implicate classical schizophrenia-relevant circuits. The highest-ranked edges include:

1. **Dorsal Posterior Cingulate — Right Insula** (default-mode ↔ salience hub)
2. **Left Frontal Pole — Left Insula** (executive ↔ salience)
3. **Left Auditory — Right Lateral Occipital**
4. **Left Auditory — Left Temporo-Parietal Junction**
5. **Left Frontal Pole — Ventral Anterior Cingulate**

The recurrent appearance of the **default-mode network** (dorsal PCC, medial DMN, left/right DMN), the **salience network** (bilateral insula, ventral ACC), and **auditory/language regions** (auditory cortex, TPJ, Broca, Pars Opercularis) is consistent with the long-standing finding that schizophrenia involves disrupted coupling among these three systems (Sheffield & Barch 2016; Fornito et al. 2012). The auditory-TPJ appearance is also interpretable in light of the established association between auditory hallucinations and altered left-hemisphere language/auditory connectivity.

We intentionally do **not** make strong mechanistic claims from a single-dataset ranking. With n=146 subjects and a train/test SHAP pipeline that selects 20 of 741 edges, both rank and membership are unstable; the bootstrap stability analysis noted in §6 is the right next step before any edge-level claim.

## 6. Limitations

- **Small sample (n=146).** Five-fold CV means ~29 subjects per held-out fold. Standard deviation bars across folds are large relative to the effect; any inter-model gap smaller than ~5 AUC points is within noise.
- **Single-site data.** COBRE is collected at one scanner. Cross-site generalization is unverified and, based on the broader FC-classification literature, is typically lower than within-site performance.
- **Binary classification only.** We classify SZ vs. HC. The Tokuda et al. (2021) methodology is transdiagnostic — SZ, MDD, OCD, ASD on the same subnetwork. Extending our pipeline to multi-disorder data (SRPBS, UCLA CNP / OpenNeuro `ds000030`) would require `GroupKFold` on site ID to control for scanner confounds.
- **No hyperparameter tuning.** We used reasonable defaults for every classifier. Adding nested CV for hyperparameter search would tighten the comparison but was out of scope for a ~20 hour project.
- **SHAP on a single 80/20 split.** A rigorous stability analysis would bootstrap the SHAP ranking over many splits and report edge-ranking consistency. We did not do this; the top-20 figure is illustrative, not confirmatory.

## 7. Future work

- Extend to UCLA CNP `ds000030` for transdiagnostic classification (SZ, BP, ADHD, HC) using `GroupKFold(site)`.
- Move from MSDL (39 regions) to a finer atlas such as Schaefer-400 to examine whether higher spatial resolution improves discrimination at the cost of feature-to-subject ratio.
- Replace the MLP with a graph convolutional network operating on the FC matrix as an adjacency structure (stretch item from the Session 3 plan).
- Add bootstrap stability analysis on the SHAP edge ranking and report a confidence interval on each edge's rank.

## 8. Reproducibility

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# The first run downloads COBRE (~660 MB) from figshare to ~/nilearn_data/cobre/
python run_pipeline.py --epochs 50
```

Seeds: `random_state=42` in sklearn, `torch.manual_seed(42)` in PyTorch.
Package versions: see `requirements.txt` (pinned).

## 9. References

- Tokuda T., Yamashita O., Sakai Y. & Yoshimoto J. (2021). *Clustering of Multiple Psychiatric Disorders Using Functional Connectivity in the Data-Driven Brain Subnetwork.* Frontiers in Psychiatry 12:1–16.
- Fornito A., Zalesky A. & Pantelis C. (2012). *Schizophrenia, neuroimaging and connectomics.* NeuroImage 62(4): 2296–2314.
- Sheffield J.M. & Barch D.M. (2016). *Cognition and resting-state functional connectivity in schizophrenia.* Neuroscience & Biobehavioral Reviews 61: 108–120.
- Varoquaux G., Gramfort A., Pedregosa F., Michel V. & Thirion B. (2011). *Multi-subject dictionary learning to segment an atlas of brain spontaneous activity.* IPMI.
- Bellec P. et al. (2017). *COBRE preprocessed with NIAK 0.17 — lightweight release.* figshare. DOI 10.6084/m9.figshare.4197885.
