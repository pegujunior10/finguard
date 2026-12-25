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

## Get the data

1. Create a Kaggle API token (kaggle.com → Settings → Create New Token) and save `kaggle.json`
   to `%USERPROFILE%\.kaggle\`.
2. For IEEE-CIS and Home Credit, open each competition page once and click **Join competition**.
3. Download:

```powershell
python -m finguard.data.download ulb            # 150 MB, quick start
python -m finguard.data.download ieee home_credit
```

## Run the pipeline

```powershell
python -m finguard.data.prepare fraud           # uses fraud.dataset in configs/config.yaml
python -m finguard.models.train_fraud
python -m finguard.data.prepare credit
python -m finguard.models.train_credit

uvicorn finguard.api.main:app --reload --port 8000   # API docs at http://localhost:8000/docs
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

Fill this in as you go: baseline vs LightGBM, with SMOTE vs class weights.

| Model | PR-AUC | Recall @ 1% FPR | Cost saved (₹) |
| --- | --- | --- | --- |
| Logistic regression | | | |
| LightGBM | | | |

## Milestones

- [ ] Weeks 1–2: data downloaded, EDA notebooks
- [ ] Weeks 3–4: baselines, feature engineering
- [ ] Weeks 5–6: LightGBM/XGBoost tuning, imbalance experiments
- [ ] Weeks 7–8: SHAP, fairness, scoring API
- [ ] Weeks 9–10: dashboard, drift, simulator; FinSight AI integration
- [ ] Weeks 11–12: model card, report, demo video
