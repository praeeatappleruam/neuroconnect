# NeuroConnect-SZ

Interpretable schizophrenia classification from resting-state fMRI functional connectivity.

A small, rigor-focused neuroimaging ML project on the [COBRE](https://figshare.com/articles/dataset/COBRE_preprocessed_with_NIAK_0_17_-_lightweight_release/4197885) resting-state dataset (146 subjects: 72 schizophrenia + 74 healthy controls). The goal is **a correct, honest, reproducible pipeline** — not state-of-the-art accuracy.

Companion project to **Khun Doo Lae**, a Thai-first caregiver-facing LLM app. Together they cover the psychiatric disease-management pipeline from neuroimaging biomarker to family support.

## Method

For each subject, we extract resting-state time series using the [MSDL](https://nilearn.github.io/stable/modules/generated/nilearn.datasets.fetch_atlas_msdl.html) atlas (39 functional regions), compute pairwise Pearson correlation to form a 39×39 functional connectivity (FC) matrix, Fisher-z transform, and flatten the upper triangle into a 741-dim feature vector. We train four classical baselines (Logistic Regression L2, SVM-RBF, Random Forest, XGBoost) and a 3-layer PyTorch MLP, all under 5-fold stratified cross-validation with every preprocessing step inside a `sklearn.pipeline.Pipeline` (no data leakage). We apply SHAP to the winning model and visualize the top 20 most discriminating FC edges on a glass-brain view via `nilearn.plotting.plot_connectome`.

## Why this project

- Aligns methodologically with FHU ICBS: Tokuda, Yamashita, Sakai & Yoshimoto (2021) *Clustering of Multiple Psychiatric Disorders Using Functional Connectivity in the Data-Driven Brain Subnetwork*, Frontiers in Psychiatry.
- Demonstrates end-to-end neuroimaging ML hygiene: data-leakage avoidance via pipelines, stratified CV, honest effect sizes, and interpretability.
- Scoped to ~20 hours of focused work. Intentionally small enough that every step — atlas parcellation, FC computation, CV, SHAP — is auditable.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# One-shot run (downloads COBRE ~660MB from figshare on first invocation):
python run_pipeline.py --epochs 50

# Or work through the notebooks incrementally:
jupyter lab
# notebooks/ in order: 01 -> 02 -> 03 -> 04 -> 05
```

### Dataset note

`fetch_cobre` was removed from nilearn 0.10+, so `src/data.py` downloads the same [figshare release](https://figshare.com/articles/dataset/COBRE_preprocessed_with_NIAK_0_17_-_lightweight_release/4197885) (DOI 10.6084/m9.figshare.4197885) directly. The returned `SimpleNamespace` mirrors the old nilearn Bunch API (`.func`, `.confounds`, `.phenotypic`) so existing code works unchanged.

## Results

| Model | Accuracy | ROC AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression (L2) | 0.706 ± 0.052 | 0.757 ± 0.044 | 0.704 ± 0.046 | 0.697 ± 0.135 | 0.694 ± 0.081 |
| **SVM (RBF)** | **0.734 ± 0.076** | **0.802 ± 0.063** | **0.726 ± 0.081** | **0.753 ± 0.150** | **0.731 ± 0.087** |
| Random Forest | 0.726 ± 0.070 | 0.781 ± 0.082 | 0.723 ± 0.060 | 0.725 ± 0.119 | 0.720 ± 0.078 |
| XGBoost | 0.700 ± 0.085 | 0.755 ± 0.091 | 0.714 ± 0.116 | 0.686 ± 0.162 | 0.686 ± 0.100 |
| MLP (PyTorch) | 0.672 ± 0.115 | 0.745 ± 0.078 | 0.681 ± 0.126 | 0.752 ± 0.117 | 0.699 ± 0.064 |

All metrics are **mean ± std across 5 stratified folds**. Bold row is the winner by mean ROC AUC.

**Winner: SVM (RBF), mean AUC 0.802 ± 0.063.** The MLP did not beat the classical baselines — on 146 subjects with 741 features, L2-regularized / kernel methods are the better fit. This is the expected and honest outcome of the experiment. See `REPORT.md` §4 for full discussion.

![Model comparison across 5-fold CV](figures/all_models_comparison.png)

## Hero figure

![Top 20 discriminating FC edges on a glass-brain view](figures/top20_connectome.png)

*Top 20 functional-connectivity edges ranked by SHAP attribution on the winning model. Node positions are MSDL region centroids.*

## Limitations

- **Small sample (n=146).** Results are suggestive, not definitive. Inter-model gaps smaller than ~5 AUC points are within CV noise.
- **Single-site data.** Generalization to other scanners is unverified.
- **Binary SZ vs. HC.** Does not address the transdiagnostic subtyping that the Tokuda et al. paper demonstrates on multi-disorder data. A stretch extension using UCLA CNP (OpenNeuro `ds000030`) is noted in `REPORT.md`.

See `REPORT.md` for full methods, results, and limitations.

## Project structure

```
neuroconnect-sz/
├── README.md               # This file
├── REPORT.md               # 2-4 page methods + results report
├── CLAUDE.md               # Session-handoff context
├── requirements.txt        # Pinned dependencies
├── run_pipeline.py         # One-shot end-to-end driver
├── build_notebooks.py      # Regenerates notebooks/*.ipynb deterministically
├── notebooks/              # 01..05 session notebooks (executed in order)
├── src/                    # data, connectivity, models, train, evaluate, interpret
├── figures/                # Hero + supporting PNGs
└── results/                # .npz features, metrics table, SHAP edges (gitignored)
```

## License

- **COBRE data:** CC-BY-NC, for research use only. See [COINS project terms](https://www.coins.trendscenter.org/).
- **This codebase:** MIT.

## References

- Tokuda T., Yamashita O., Sakai Y. & Yoshimoto J. (2021). *Clustering of Multiple Psychiatric Disorders Using Functional Connectivity in the Data-Driven Brain Subnetwork.* Frontiers in Psychiatry 12: 1–16.
- Fornito A., Zalesky A. & Pantelis C. (2012). *Schizophrenia, neuroimaging and connectomics.* NeuroImage.
- Sheffield J.M. & Barch D.M. (2016). *Cognition and resting-state functional connectivity in schizophrenia.* Neuroscience & Biobehavioral Reviews.
- Bellec P. et al. (2017). *COBRE preprocessed with NIAK 0.17 — lightweight release.* figshare.
