# CLAUDE.md — NeuroConnect-SZ

**You are working on NeuroConnect-SZ**, a small, rigor-focused neuroimaging ML project that classifies schizophrenia from resting-state fMRI functional connectivity. The project is a technical companion to **Khun Doo Lae** (a Thai caregiver-facing LLM app that lives in the parent directory). Together the two projects are being submitted to the **FHU AI × MedTech Asia Innovation Challenge 2026** at Fujita Health University, Japan.

This project's purpose is **demonstrating hard-skill AI competence** — data pipelines, classical + deep-learning ML, cross-validation hygiene, interpretability — on an FHU-ICBS-relevant dataset. It is **not** trying to beat state of the art. It is trying to be correct, honest, and reproducible.

The project owner has ~20 hours to invest (2 weekends). Stay inside that budget. Scope up only if Session 1 finishes ahead of time.

---

## Why this shape

FHU's International Center for Brain Science runs two research programs that this project maps directly onto:

- **Division of Computational Science** (Yoshimoto, Nakano). Their 2021 Frontiers in Psychiatry paper — *Tokuda, Yamashita, Sakai, Yoshimoto (2021). Clustering of Multiple Psychiatric Disorders Using Functional Connectivity in the Data-Driven Brain Subnetwork* — is the methodological reference for this project.
- **Division of Neuropsychiatric Statistics and AI** (Terao). Focuses on large-scale data-driven disease management for schizophrenia, bipolar, and major depression.

The cover-letter paragraph the project owner is going to use is: *"I built NeuroConnect-SZ as a scoped-down, rigor-focused version of the Tokuda/Yoshimoto (2021) approach, to understand at the code level the kind of data-driven psychiatric neuroscience your team does."* That is the bar: rigor over novelty.

---

## Tech stack

- **Python 3.11+**
- **nilearn** — one-line fetch of the COBRE preprocessed dataset; brain atlas + connectome plotting
- **scikit-learn** — classical ML pipelines and cross-validation
- **PyTorch** — MLP model (and optional GCN stretch)
- **SHAP** — interpretability
- **XGBoost** — strong classical baseline
- **matplotlib + seaborn** — figures
- **Jupyter** — one notebook per session

No CUDA required. COBRE is small enough to run on CPU; training an MLP for 50 epochs × 5 folds takes minutes.

---

## The plan: 4 sessions × ~5 hours

### Session 1 — Data + features

1. `pip install -r requirements.txt`
2. In a Python shell, `from nilearn import datasets; d = datasets.fetch_cobre(n_subjects=None)` — downloads ~1.2GB the first time to `~/nilearn_data/`.
3. Start `notebooks/01_data_exploration.ipynb`. Inspect `d`: subject demographics, phenotypic labels, file paths.
4. Choose atlas: **MSDL (39 regions)** to start. Fallback: Harvard-Oxford cortical (48 regions). Reason: small atlases give more favorable feature-to-subject ratios in a 147-subject dataset.
5. Compute Pearson connectivity per subject with `nilearn.connectome.ConnectivityMeasure(kind='correlation')`. Fisher-z transform (`np.arctanh`).
6. Save features: `np.savez_compressed('results/fc_features.npz', X=features, y=labels, subject_ids=ids)`.
7. Sanity plots: 6-subject FC grid; 1 SZ vs 1 HC side-by-side; class-balance bar chart.
8. Commit: `"session 1: COBRE fetch + MSDL functional connectivity features"`.

### Session 2 — Classical ML baseline

1. `notebooks/03_classical_ml.ipynb`.
2. Split: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
3. Pipeline per model: `StandardScaler` → optional `PCA(n_components=0.95)` → classifier. **Always `Pipeline()` — never fit scaler outside the fold.**
4. Four classifiers: `LogisticRegression(penalty='l2', C=1.0)`, `SVC(kernel='rbf', probability=True)`, `RandomForestClassifier(n_estimators=500)`, `xgboost.XGBClassifier`.
5. Per fold, collect: accuracy, ROC AUC, precision, recall, F1, confusion matrix. Aggregate mean ± std across folds.
6. Figure: bar chart of model × metric with error bars.
7. Markdown summary inside the notebook: what worked, what didn't, plausible explanations.
8. Commit: `"session 2: classical ML baseline with 5-fold CV"`.

### Session 3 — Deep learning

**Default path: MLP on flattened upper-triangle FC.** Stretch: GCN with PyTorch Geometric.

1. `src/models.py` — define a small MLP: input (741 for MSDL) → 256 → 64 → 1, ReLU + dropout 0.3, BCE logits loss.
2. `notebooks/04_deep_learning.ipynb` — training loop inside the same 5-fold CV. Adam, lr=1e-3, 50 epochs, early stopping on validation loss.
3. Record the same metrics as Session 2. Compare head-to-head.
4. **If the MLP does not beat the best classical model, report this honestly in the notebook.** On 147 subjects, this is a common result and reporting it shows mature judgment. FHU reviewers will read the honesty as strength, not weakness.
5. Commit: `"session 3: PyTorch MLP + head-to-head comparison"`.

### Session 4 — Interpretability + polish

1. `notebooks/05_interpretability.ipynb`. Pick the winning model (by mean AUC across folds).
2. SHAP: `shap.KernelExplainer` for the MLP; `shap.TreeExplainer` if XGBoost wins.
3. Aggregate mean |SHAP| per feature across held-out predictions → rank FC edges.
4. Hero figure: `nilearn.plotting.plot_connectome()` showing the top-20 most discriminating edges on a glass-brain view. This is the figure the README links to.
5. Supporting figure: bar chart of top-20 edges with human-readable region names.
6. Write **`REPORT.md`** — 2–4 pages: problem framing, data, methods, results (table), interpretability, limitations, future work.
7. Write **`README.md`** — 2-paragraph pitch, embed the hero figure, results table, "how to reproduce" section.
8. Commit: `"session 4: SHAP interpretability + report + README polish"`.

---

## Non-negotiable rigor invariants

Break any of these and the project's credibility collapses:

1. **No data leakage. Ever.** Every preprocessing step (scaler, PCA, feature selection) goes inside the CV fold. Use `sklearn.pipeline.Pipeline` so it is impossible to forget. If you fit a scaler on the full dataset "to save time" you have invalidated the whole project.
2. **Report mean ± std across folds.** Never a single best fold. If asked for "the accuracy", the answer is the number with its CV standard deviation.
3. **Stratify the CV on the diagnostic label.** COBRE is 72/75 so it's near-balanced, but stratifying still gives tighter estimates.
4. **Use GroupKFold if you extend to multi-site data.** (Not needed for COBRE; is needed if you ever add UCLA CNP or SRPBS). Site effects will leak.
5. **No hyperparameter tuning on test folds.** If you tune, use nested CV: an inner CV for hyperparameter selection, the outer 5-fold for the reported estimate.
6. **Be explicit about sample size.** 147 subjects is small. State this in the report's Limitations section. Do not oversell.
7. **Set random seeds and pin versions.** `requirements.txt` has pinned versions; reproducibility is part of the deliverable.
8. **Interpretability is not optional.** A 90% accurate black box is less valuable than an 85% accurate model you can explain. The SHAP figure is non-negotiable.

---

## Project structure

```
neuroconnect-sz/
├── CLAUDE.md               # This file — handoff context
├── README.md               # Public-facing pitch + results
├── REPORT.md               # (write during Session 4) 2–4 page methods/results
├── requirements.txt        # Pinned dependencies
├── .gitignore
├── notebooks/
│   ├── 01_data_exploration.ipynb       # Session 1
│   ├── 02_connectivity_features.ipynb  # Session 1 (optional split)
│   ├── 03_classical_ml.ipynb           # Session 2
│   ├── 04_deep_learning.ipynb          # Session 3
│   └── 05_interpretability.ipynb       # Session 4
├── src/
│   ├── __init__.py
│   ├── data.py             # COBRE fetch + phenotype cleaning
│   ├── connectivity.py     # FC computation from time series
│   ├── models.py           # MLP (and optional GCN)
│   ├── train.py            # CV loop helpers
│   ├── evaluate.py         # Metrics + plotting helpers
│   └── interpret.py        # SHAP + brain-atlas visualization
├── figures/                # Saved PNGs for README/REPORT
└── results/                # .npz features, metrics tables, model checkpoints (gitignored)
```

The `src/` folder is currently empty. **Don't pre-stub it.** Write each module in the session that needs it. Notebooks import from `src/` — if you find yourself copy-pasting code across notebooks, move it into `src/`.

---

## Environment setup

```bash
# First time
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

# Sanity check — this should download COBRE (~1.2GB) the first time
python -c "from nilearn import datasets; d = datasets.fetch_cobre(n_subjects=5); print('loaded', len(d.func), 'subjects')"

# Start Jupyter when ready
jupyter lab
```

Python 3.11 is the target. Newer versions should work but are untested for this stack.

---

## Common gotchas (ML-specific)

1. **`fetch_cobre` takes a while on first call.** Don't abort — it's downloading and caching. Subsequent calls are instant because of `~/nilearn_data/`.
2. **Don't compute FC matrices inside a loop in every notebook.** Compute once in Session 1, save to `.npz`, load in Sessions 2–4.
3. **Class imbalance is real even at 72/75.** Always report ROC AUC alongside accuracy; accuracy alone can be misleading near 50/50.
4. **`SVC` needs `probability=True` if you want AUC.** Otherwise `predict_proba` throws.
5. **XGBoost will beat random forest ~80% of the time on tabular-ish features.** Expect this; it's not a bug.
6. **Don't commit `results/*.npz` or model checkpoints.** Gitignored; derivable from the scripts.
7. **MSDL atlas returns 39 regions but `maps_img` is 4D (x, y, z, region).** If you need the region list, inspect `atlas.labels`.
8. **Fisher-z transform hits `inf` for correlations of exactly ±1.** Clip first: `np.arctanh(np.clip(r, -0.999, 0.999))`.

---

## Talking to me productively in the CLI

- **Start sessions by naming the session number.** *"Let's start Session 1."* That pulls the right checklist from this file.
- **When reporting results, paste the numbers.** I can't see your notebook output unless you paste it; give me the confusion matrix or the CV table and I'll interpret.
- **Ask for a rigor review after each session.** *"Audit this session for data leakage or evaluation bugs."* This is the single highest-value request.
- **Don't accept suggestions that conflict with the invariants above.** If I ever suggest fitting a scaler outside a CV fold, push back — I'm wrong.

---

## What "done" looks like (checklist)

- [ ] Public GitHub repo with clean structure.
- [ ] Five executable Jupyter notebooks, each with commentary.
- [ ] `requirements.txt` with pinned versions.
- [ ] Results table: classical ML + deep learning × {accuracy, AUC, precision, recall, F1} with CV std.
- [ ] Hero figure: glass-brain top-20 FC edges.
- [ ] `REPORT.md`: problem, data, methods, results, limitations.
- [ ] `README.md`: 2-paragraph pitch, embedded hero figure, results table, reproduce instructions.
- [ ] **Honest numbers.** If simple logistic regression is the winning model, say so — don't inflate the MLP's result to look more impressive.

---

## Related documents (in parent directory)

- **`../FHU-ML-PROJECT-PLAN.md`** — the original plan document with more rationale per decision.
- **`../RESEARCH-BRIEF.md`** — the Thailand mental-health research brief (shared clinical framing with Khun Doo Lae).
- **`../PITCH-ONE-PAGER.md`** — the distilled pitch for the FHU application.
- **`../CLAUDE.md`** — the sibling project (Khun Doo Lae) handoff.

You don't need to read these to do your job here, but the project owner may reference them.

---

## First thing to do on first CLI turn

The project owner will likely say *"let's start"* or *"let's do Session 1"*. Respond by:

1. Confirming the environment is set up: `pip install -r requirements.txt` then the COBRE sanity-check one-liner.
2. Opening `notebooks/01_data_exploration.ipynb` (create it if missing).
3. Writing the first cells: imports, `fetch_cobre`, basic dataset inspection.
4. Asking them to run it and paste back what they see.

Do **not** scaffold all 5 notebooks at once; that's fake progress. Build incrementally, cell by cell, and make the owner actually run each cell so they understand what's happening. This is a learning project as much as a portfolio project.
