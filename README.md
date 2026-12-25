# FinGuard: fraud detection and credit risk scoring

Capstone 1 of 2 (Applied AI and Data Intelligence). FinGuard detects fraudulent card
transactions and scores loan applicants. Every decision comes with SHAP reasons, and the
credit model gets a fairness audit.

## Architecture

```
Kaggle datasets → prepare.py → data/processed/*.parquet
                                 ↓
          features/ → models/train_*.py (MLflow) → models/*.joblib
                                 ↓
     simulator/replay.py → api/main.py (FastAPI + SHAP) → dashboard/app.py (Streamlit)
                                 ↓
                         FinSight AI (Capstone 2) calls /score_applicant
```

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
pytest                       # unit tests should pass before you download any data
```

On Mac or Linux, activate with `source .venv/bin/activate`.

## Windows note

If you see `DLL load failed ... An Application Control policy has blocked this file`, Windows
Smart App Control is blocking a package build it doesn't know yet. `requirements.txt` pins
scikit-learn below 1.10 for this reason. Keep the virtual environment inside the project folder.

## Get the data

1. Create a Kaggle API token (kaggle.com → Settings → Create New Token) and save `kaggle.json`
   to `%USERPROFILE%\.kaggle\`.
2. For IEEE-CIS and Home Credit, open each competition page once and click **Join competition**.
3. Download:

```powershell
python -m finguard.data.download ulb            # 150 MB, quick start (or no Kaggle account needed:
#   curl -L -o data/raw/ulb/creditcard.csv https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)
python -m finguard.data.download ieee home_credit
```

## Run the pipeline

```powershell
python -m finguard.data.prepare fraud           # uses fraud.dataset in configs/config.yaml
python -m finguard.models.train_fraud
python -m finguard.data.prepare credit
python -m finguard.models.train_credit

uvicorn finguard.api.main:app --reload --port 8000   # API docs at http://127.0.0.1:8000/docs
python -m finguard.simulator.replay --rate 5         # in a second terminal
streamlit run dashboard/app.py                       # in a third terminal
mlflow ui                                            # compare experiment runs
```

Start with `fraud.dataset: ulb` to get the whole pipeline working end to end. Then switch to
`ieee`, which has card IDs, so the velocity features (`tx_count_1h`, `amount_vs_user_mean`, and others) switch on.

## Project layout

| Path | What it holds |
| --- | --- |
| `configs/config.yaml` | Dataset choice, costs, model parameters |
| `src/finguard/data/` | Download and cleaning |
| `src/finguard/features/` | Leak-free behavioural features |
| `src/finguard/models/` | Training scripts, SHAP explanations |
| `src/finguard/evaluation/` | PR-AUC, KS, cost-based threshold, PSI drift, fairness |
| `src/finguard/api/` | FastAPI scoring service |
| `src/finguard/simulator/` | Live transaction replay |
| `dashboard/` | Streamlit analyst dashboard |
| `notebooks/` | EDA and experiments (plan in `notebooks/README.md`) |
| `tests/` | Unit tests |
| `reports/` | JSON results written by the training scripts |

## Results

### ULB dataset (first run, 25 Dec 2026)

Time-based split: the first 80% of the two days trains the models and the last 20% (56,962
transactions, 75 frauds) tests them. Costs are in EUR, with a false alarm costing 50.

| Model | PR-AUC | ROC-AUC | Recall @ 1% FPR | Threshold | Cost saved (EUR) |
| --- | --- | --- | --- | --- | --- |
| Logistic regression (class-weighted) | 0.763 | 0.987 | 0.880 | 0.99 | 1,794 of 7,729 |
| LightGBM (266 trees, early stopping) | **0.814** | 0.987 | **0.893** | 0.18 | **4,892** of 7,729 |

Live replay of the first 10,000 test transactions through the API: 14 flagged, 13 of them
real fraud, out of 15 frauds in that slice.

**Finding on class imbalance.** Weighting fraud cases by the full class ratio (about 580 to 1)
with large trees made LightGBM collapse to PR-AUC 0.002. No weighting with small,
regularised trees and early stopping gave 0.814. See `configs/config.yaml`.

Key findings from the notebooks: 23% of frauds are exactly 1.00 EUR (card testing); hours
01–05 hold 5.7% of transactions but 24% of frauds; the 17 missed frauds look legitimate on
every strong feature, so catching them needs per-card history.

### IEEE-CIS dataset

To do: switch `fraud.dataset` to `ieee`, so the per-card velocity features are used.

## Milestones

- [x] ULB pipeline running end to end (data, training, API, replay, dashboard)
- [x] EDA, imbalance and SHAP notebooks on ULB (`notebooks/01`, `03`, `04`)
- [ ] Weeks 1–2: data downloaded, EDA notebooks
- [ ] Weeks 3–4: baselines, feature engineering
- [ ] Weeks 5–6: LightGBM/XGBoost tuning, imbalance experiments
- [ ] Weeks 7–8: SHAP, fairness, scoring API
- [ ] Weeks 9–10: dashboard, drift, simulator; FinSight AI integration
- [ ] Weeks 11–12: model card, report, demo video
