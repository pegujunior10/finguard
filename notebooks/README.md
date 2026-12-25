# Notebooks

Keep notebooks for exploration and figures; move reusable code into `src/finguard/`.

| Notebook | Purpose |
| --- | --- |
| `01_eda_fraud.ipynb` | Done (ULB). Class imbalance, card testing, night-time risk, feature separation |
| `02_eda_credit.ipynb` | Missing values, target rate by feature, correlations |
| `03_imbalance_experiments.ipynb` | Done (ULB). Six imbalance strategies compared, cost-based threshold |
| `04_shap_analysis.ipynb` | Done (ULB). SHAP importance, why 17 frauds are missed, false alarms |
| `05_fairness.ipynb` | Group metrics and mitigation (reweighting, per-group thresholds) |

Open them in VS Code and pick the **FinGuard (.venv)** kernel. Figures are also saved to
`reports/figures/` for the report. Notebooks 02 and 05 need the Home Credit dataset.

Start each notebook with:

```python
from finguard.config import load_config
cfg = load_config()
```
