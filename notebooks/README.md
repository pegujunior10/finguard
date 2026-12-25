# Notebooks

Keep notebooks for exploration and figures; move reusable code into `src/finguard/`.

| Notebook | Purpose |
| --- | --- |
| `01_eda_fraud.ipynb` | Class imbalance, amount and time distributions, fraud by hour |
| `02_eda_credit.ipynb` | Missing values, target rate by feature, correlations |
| `03_imbalance_experiments.ipynb` | Class weights vs SMOTE vs undersampling |
| `04_shap_analysis.ipynb` | Global feature importance, error analysis on misses and false alarms |
| `05_fairness.ipynb` | Group metrics and mitigation (reweighting, per-group thresholds) |

Start each notebook with:

```python
from finguard.config import load_config
cfg = load_config()
```
