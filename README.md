# LNP Encapsulation Efficiency Predictor

![CI](https://github.com/Iris-Bo/lnp-encapsulation-predictor/actions/workflows/ci.yml/badge.svg)

An end-to-end machine learning system that predicts the **encapsulation efficiency (EE%)** of a lipid nanoparticle (LNP) formulation from its composition and particle size — from raw literature data to a containerized REST API.

Trained on 580 published formulations extracted from the [LNP Atlas](https://lnp-atlas.kisti.re.kr/). The deployed model is a tuned Random Forest regressor with a cross-validated mean absolute error of **10.1 percentage points**, compared to **16.0** for a no-model constant baseline.

---

## 1. The problem

Lipid nanoparticles are the delivery vehicle behind mRNA vaccines and a growing class of siRNA and gene-editing therapeutics. An LNP is built from four lipid classes — an **ionizable lipid** (binds the nucleic acid and drives endosomal escape), a **helper phospholipid**, a **sterol** (usually cholesterol), and a **PEG-lipid** (controls particle size and colloidal stability) — combined at a defined molar ratio.

**Encapsulation efficiency** is the percentage of nucleic acid cargo actually trapped inside the particles rather than left free in solution. It is one of the first critical quality attributes measured in formulation development: low EE% means wasted drug substance, higher cost of goods, and a formulation that will not pass release testing.

Finding a formulation with high EE% is normally done by screening: each candidate costs materials, instrument time, and an EE% assay (typically RiboGreen). The design space is large — lipid identity, four molar ratios, cargo type — so screening is expensive and slow.

**The question this project asks:** can published formulation data predict encapsulation efficiency well enough to prioritize which formulations are worth making? And secondarily — which formulation variables actually drive EE%?

This is a regression problem on small, messy, heterogeneous literature data. The interesting engineering is as much in the data cleaning and honest evaluation as in the model.

---

## 2. Architecture

```mermaid
flowchart LR
    A["LNP Atlas export<br/>1092 formulations<br/>28 columns"] --> B["Notebooks 01–03<br/>cleaning &<br/>feature engineering"]
    B --> C[("df_final_all_features.csv<br/>580 × 44 features")]
    C --> D["Notebook 04<br/>model comparison,<br/>tuning, SHAP"]
    D -- "tracked in" --> M[("MLflow<br/>sqlite + registry")]
    D --> E["src/train.py<br/>retrain champion"]
    E --> F[("models/*.pkl")]
    F --> G["FastAPI<br/>/predict<br/>Pydantic validation"]
    G --> H["Docker image"]
    H --> I["pytest + GitHub Actions CI"]
```

| Layer | Choice | Why |
| :--- | :--- | :--- |
| Data & modeling | pandas, scikit-learn, XGBoost | Standard, well-documented, right scale for ~600 rows |
| Interpretability | SHAP | Turns the model back into formulation insight, which is the point for a lab user |
| Experiment tracking | MLflow (SQLite backend + model registry) | Every run's params, metrics, dataset and artifact are recoverable; needed once there are >10 variants |
| Serving | FastAPI + Pydantic + Uvicorn | Type-validated request schemas and auto-generated OpenAPI docs with no extra work |
| Packaging | Docker | Pins the Python and scikit-learn versions that the pickled model was built with |
| Quality gates | pytest + GitHub Actions | Tests and image build run on every push and pull request to `main` |

---

## 3. Dataset and cleaning

The LNP Atlas export contains 1092 formulations compiled from the literature. Because the values are transcribed from papers, almost every column needed parsing before it could be modeled — EE% alone arrived as a text column containing entries such as `~85`, `90-95`, `>85`, `82.4 ± 3.3`, and `81.1-83.5 (microfluidic); 61.5 (bulk mixed)`.

Every exclusion below is deliberate and documented in [notebooks/01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) and [notebooks/03_categorical_features.ipynb](notebooks/03_categorical_features.ipynb):

| Step | Rows remaining |
| :--- | ---: |
| Raw LNP Atlas export | 1092 |
| Drop records with no reported encapsulation efficiency | 639 |
| Parse text target (approximations → value, ranges → midpoint, thresholds → threshold) | 638 |
| Remove two 0 % records that source-paper review did not confirm | 636 |
| Remove one non-standard formulation with two helper lipids in a combined ratio | 635 |
| Keep only formulations whose four molar ratios sum to 95–105 % | 603 |
| Parse particle size; drop missing and condition-ambiguous measurements | 582 |
| Remove cargo-free ("empty") control formulations, where EE% is undefined | 580 |

Two cleaning decisions are worth calling out, because they are domain judgements rather than generic data cleaning:

- **Molar ratio harmonization.** Ratios were reported in two different component orders (ionizable:helper:sterol:PEG and ionizable:PEG:sterol:helper). Since PEG-lipid is always included at a far lower molar percentage than the helper lipid, the relative magnitude of those two values identifies which convention a record used. 407 records were reordered on that basis, rather than being discarded.
- **Large particles were kept.** A handful of formulations exceed 300 nm. These were retained: the measurements look valid and consistent with their source publications, and genuinely poor formulations carry real signal for a model that is meant to flag poor formulations.

**Target distribution after cleaning** (n = 580): mean 76.3 %, median 84.0 %, standard deviation 20.4, range 1.0–100.3 %. The distribution is strongly left-skewed — most published formulations work well, which is itself a publication-bias artefact worth keeping in mind.

### Feature engineering

| Feature group | Count | Encoding |
| :--- | ---: | :--- |
| Molar ratios (ionizable, helper, sterol, PEG) | 4 | Continuous, parsed from the ratio string |
| Particle size (nm) | 1 | Continuous |
| Ionizable lipid identity | 16 | One-hot |
| Helper lipid identity | 5 | One-hot |
| Sterol identity | 1 | Binary (`cholesterol` vs. other) |
| PEG-lipid identity | 13 | One-hot |
| Cargo type (mRNA / siRNA / ASO / DNA) | 4 | One-hot |
| **Total features** | **44** | target: `encapsulation_efficiency` |

Any lipid appearing fewer than 5 times was grouped into an `Other` category before one-hot encoding. This keeps the feature matrix dense, stops a tree-based model from memorizing single-observation lipids, and avoids the failure mode where a category appears only in the test fold. One formatting inconsistency (`C14-PEG 2000` vs. `C14-PEG2000`) was merged, which recovered 14 records into the correct category. The redundant `sterol_Other` column was dropped because it is perfectly collinear with `sterol_cholesterol`.

---

## 4. Modeling and results

### Does lipid identity add information beyond the ratios?

First comparison, single 80/20 train/test split ([notebooks/02_baseline_model.ipynb](notebooks/02_baseline_model.ipynb)):

| Model | Features | MAE | R² |
| :--- | :--- | ---: | ---: |
| Linear Regression | 5 numeric | 13.36 | 0.12 |
| Random Forest | 5 numeric | 10.37 | 0.30 |
| Linear Regression | 5 numeric + ionizable lipid (21) | 11.25 | 0.32 |
| Random Forest | 5 numeric + ionizable lipid (21) | 8.82 | 0.49 |

Two conclusions: the relationship is non-linear (Random Forest beats Linear Regression on every feature set), and **ionizable lipid chemistry carries information that the molar ratios do not**.

### Why these numbers were not the final answer

Re-running the 21-feature and 44-feature models under a different `random_state` moved R² from ~0.30 to ~0.60 for *both* models. On a 580-row dataset, a single train/test split measures the split as much as the model. Everything after this point is therefore evaluated with **5-fold cross-validation** ([notebooks/04_model_improvement.ipynb](notebooks/04_model_improvement.ipynb)):

| Model | Features | CV MAE | CV R² |
| :--- | :--- | ---: | ---: |
| Constant prediction (dataset mean) | — | 16.02 | 0.00 |
| Random Forest (defaults) | 21 | 10.68 ± 0.69 | 0.409 ± 0.119 |
| Random Forest (defaults) | 44 | 10.41 ± 0.58 | 0.427 ± 0.112 |
| **Random Forest (grid-search tuned)** | **44** | **10.14** | — |
| XGBoost (defaults) | 44 | 11.18 ± 0.69 | 0.337 ± 0.148 |
| XGBoost (grid-search tuned) | 44 | 10.14 | — |

Tuned configuration: `n_estimators=100`, `max_depth=None`, `min_samples_split=10`. A second, wider grid returned the same optimum, so the search had converged rather than hit the edge of its grid.

**Model selection.** A tuned gradient-boosting model matched the Random Forest to three decimal places (10.1405 vs. 10.1404) and neither could go lower. When two structurally different algorithms converge on the same error, the ceiling is in the data, not the algorithm: the remaining error is largely irreducible, coming from process variables the dataset never recorded — mixing method and device, flow rate, buffer composition, N/P ratio, operator. Random Forest was deployed because it reaches the same accuracy while being faster to train, less sensitive to hyperparameters, and more robust on ~600 rows.

**The champion model is therefore the tuned Random Forest on the full 44-feature set.** It is persisted as `models/random_forest_tuned.pkl`, with its required column order in `models/feature_names_tuned.pkl`, and it is the model the API loads at startup.

**What 10.1 points of MAE means in practice.** Predicting the dataset mean for every formulation gives an MAE of 16.0, so the model removes about a third of that error. That is useful for triage — ranking candidate formulations, flagging compositions likely to encapsulate poorly — and not sufficient to replace an EE% measurement.

### Interpretability (SHAP)

SHAP values on the champion model turn the predictions back into formulation insight:

- **PEG-lipid choice is the single most influential variable.** The presence of `C14-PEG2000` pushes predicted EE% strongly down.
- **Particle size is inversely related to EE%.** Larger particles consistently lower the prediction.
- **Ionizable lipid chemistry matters directionally**: proprietary/optimized `Custom lipid` entries push predictions up, while `C12-200` pushes them down.
- **Sterol content has a floor effect.** Formulations with a low sterol ratio are penalized sharply, consistent with cholesterol's role in bilayer packing and particle stability.
- **High PEG and high ionizable ratios both hurt**, pointing to an oversaturation limit.

These agree with formulation intuition, which is the sanity check that matters most for a model intended to support experimental decisions.

---

## 5. Known limitations

Stated plainly, because they determine what the model may and may not be used for.

- **No locked holdout set.** Hyperparameters were tuned with 5-fold CV over the whole dataset, so the reported MAE is unbiased with respect to the fitted trees but slightly optimistic with respect to hyperparameter choice. With 580 rows, reserving a 20 % holdout would have left under 400 rows per training fold. This is a conscious trade-off, and the first thing to change as the dataset grows.
- **Literature data, not a controlled experiment.** Records come from many labs, instruments, and assay protocols. Publication bias skews EE% high, and process parameters (mixing device, flow rate, buffer, N/P ratio) are not captured at all — the largest single source of remaining error.
- **Interpolation only.** Predictions are meaningful inside the chemical space of the training set. A novel ionizable lipid maps to the `Other` category, which captures nothing about its structure.
- **Correlated compositional features.** The four molar ratios sum to ~100 %, so they are mutually constrained. Tree ensembles handle this, but individual feature importances should be read as "informative", not "causal".
- **Dropped records are not missing at random.** Formulations reported under multiple conditions were excluded because no consistent selection rule existed. Those are plausibly the more carefully characterized studies.
- **Character encoding artefacts.** The source export is not UTF-8; some lipid names carry mojibake (for example `¥â-sitosterol` for β-sitosterol) that is preserved verbatim in the API's accepted-value list.

---

## 6. Quickstart

### Option 1: Run the API via Docker (recommended)

```bash
docker build -t lnp-prediction .
docker run -d -p 8000:8000 --name lnp-api lnp-prediction
```

- Interactive Swagger docs: <http://localhost:8000/docs>
- Health check: <http://localhost:8000/health>

```bash
docker stop lnp-api; docker rm lnp-api
```

### Option 2: Run the API locally

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Option 3: Reproduce the modeling work

Install the development dependencies (adds JupyterLab, MLflow, XGBoost, SHAP, pytest):

```powershell
pip install -r requirements-dev.txt
```

Retrain the champion model and log the run to MLflow. `train.py` imports its data loader as a sibling module, so run it from inside `src/`:

```powershell
cd src
python train.py
```

This runs 5-fold cross-validation, logs params, metrics and the dataset to MLflow, refits on the full dataset, and writes `models/random_forest_tuned.pkl` and `models/feature_names_tuned.pkl`.

Inspect the experiments, compare runs, and browse the model registry:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db   # then open http://127.0.0.1:5000
```

Open the notebooks to follow the analysis end to end:

```powershell
jupyter lab
```

### Run the tests

```powershell
pytest -v
```

---

## 7. API reference

### `GET /health`

```json
{ "status": "healthy" }
```

### `POST /predict`

All ten fields are required. Molar ratios are percentages (0–100), particle size is in nanometres and must be positive. Lipid names are matched case-insensitively; the full list of accepted values is in the Swagger docs at `/docs`.

```json
{
  "particle_size_nm": 85.5,
  "ionizable_ratio": 50.0,
  "helper_ratio": 10.0,
  "sterol_ratio": 38.5,
  "peg_ratio": 1.5,
  "ionizable_lipid": "DLin-MC3-DMA",
  "helper_lipid": "DSPC",
  "sterol_lipid": "Cholesterol",
  "peg_lipid": "DMG-PEG2000",
  "target_type": "mRNA"
}
```

```json
{ "predicted_encapsulation_efficiency": 92.4 }
```

| Status | Meaning |
| :--- | :--- |
| `200` | Prediction returned |
| `400` | A lipid name or cargo type is not in the supported vocabulary |
| `422` | Pydantic validation failed — missing field, non-numeric value, or out-of-range ratio |

Unseen lipids are rejected with a `400` rather than silently encoded as all-zeros, so a caller never receives a prediction the model was not built to make.

---

## 8. Repository structure

```
├── app/
│   ├── main.py             # FastAPI app: lifespan model loading, /health, /predict
│   └── schemas.py          # Pydantic request/response models with field constraints
├── src/
│   ├── data.py             # Dataset loading, feature/target split, feature names
│   └── train.py            # CV evaluation, MLflow logging, refit, artifact export
├── notebooks/
│   ├── 01_data_exploration.ipynb      # EDA, target & numeric cleaning, first features
│   ├── 02_baseline_model.ipynb        # Linear Regression vs. Random Forest baselines
│   ├── 03_categorical_features.ipynb  # Helper/sterol/PEG/cargo encoding, 44-feature set
│   └── 04_model_improvement.ipynb     # CV, grid search, XGBoost comparison, SHAP
├── data/processed/         # Cleaned, model-ready datasets (raw export is gitignored)
├── models/                 # Pickled models, feature-name lists, results table
├── tests/test_api.py       # API contract tests (health, success, 400, 422)
├── .github/workflows/ci.yml
├── Dockerfile
├── requirements.txt        # Runtime deps, pinned to the versions the model pickle expects
└── requirements-dev.txt    # Adds notebooks, MLflow, XGBoost, SHAP, pytest
```

The raw LNP Atlas export is intentionally not committed; `data/processed/` holds the cleaned datasets so every result can be reproduced without it.

---

## 9. Testing and CI

[tests/test_api.py](tests/test_api.py) covers the API contract rather than the model's numbers — the health endpoint, a successful prediction inside the physically valid 0–100 % range, a Pydantic rejection (negative particle size), a missing required field, and an unsupported lipid name returning a custom `400`.

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs on every push and pull request to `main`: install dependencies on Python 3.12, run the test suite, then build the Docker image. The image build is part of CI because a passing test suite does not prove the container still assembles.

---

## 10. Roadmap

Completed:

- [x] **Exploratory data analysis** — target and feature cleaning, distributions, correlation analysis
- [x] **Baseline modeling** — Linear Regression vs. Random Forest on numeric and one-hot features
- [x] **Inference service** — FastAPI with Pydantic schema validation and vocabulary checks
- [x] **Containerization** — Docker image for reproducible inference
- [x] **Automated testing & CI** — pytest suite and GitHub Actions build checks
- [x] **Experiment tracking** — MLflow runs, dataset lineage, and model registry
- [x] **Model improvement** — extended feature set, grid-search tuning, XGBoost comparison, SHAP interpretability
- [x] **Champion model deployment** — API serves the tuned 44-feature Random Forest

Next:

- [ ] Add prediction intervals (quantile regression or per-tree spread), so a user sees the uncertainty alongside the point estimate
- [ ] Represent lipids by structure (SMILES-derived descriptors or fingerprints) instead of one-hot identity, so unseen lipids become predictable
- [ ] Refactor cleaning from notebooks into a tested `src/` pipeline
- [ ] Reserve a locked holdout test set once the dataset grows
- [ ] Deploy the container to a public endpoint with request logging

---

## 11. Data source

Formulation data: **[LNP Atlas](https://lnp-atlas.kisti.re.kr/)**, a curated database of published lipid nanoparticle formulations (KISTI). The raw export used here was downloaded on 2026-08-04. Individual formulations trace back to their source publications via the `paper_doi` column retained in `data/processed/df_model.csv`.

This is a learning and portfolio project. It is not validated for formulation decisions in a regulated setting.
