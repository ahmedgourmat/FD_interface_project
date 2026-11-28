# DataMine Studio

A Streamlit interface for data mining: explore a dataset, prepare it, then run
unsupervised (clustering) or supervised (classification / regression) algorithms.

## Features

**Unsupervised mode:** K-Means, AGNES, DIANA, DBSCAN, DENCLUE, with the elbow method and cluster metrics.

**Supervised mode**
- **Guided pre-processing pipeline.** Every step must be validated before the next one unlocks:
  1. Columns: choose the columns to keep (IDs, constant and mostly-empty columns are flagged)
  2. Duplicates: remove or keep repeated rows
  3. Missing values: mean / median / mode / constant / drop rows (text columns: mode, constant or drop rows only)
  4. Encoding: one-hot or label, per text column
  5. Normalisation: Min-Max, Z-score or Robust, per column
  6. Summary: final dataset and full pipeline log
- **Models** (existing libraries, nothing re-implemented): k-NN, Naive Bayes, C4.5 (chefboost),
  CART, linear / Ridge / Lasso / Elastic Net / logistic regression, MLP (scikit-learn).
- **For each model:**
  - a training log of what was learned and how
  - a step-by-step explanation of a single prediction
  - a hyperparameter diagram (e.g. k-NN score vs k, one line per distance metric) with "Use these values"
  - metrics, confusion matrix / predicted-vs-actual, and a comparison table
- **No data leakage:** fill values, encoders and scalers are fitted on the training split only.

## Getting started

Requires Python 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
streamlit run app.py
```

Supported input formats: CSV and ARFF.

## Project structure

| File | Role |
|---|---|
| `app.py` | Main Streamlit app: upload, exploration, target & types, unsupervised mode |
| `preprocessing_pipeline.py` | Step-by-step pre-processing pipeline (supervised mode) |
| `supervised_models.py` | Model building, training, logs, explanations, tuning curves |
| `supervised_ui.py` | Streamlit interface for the supervised models |
| `ui_helpers.py` | Shared UI components and styles |
| `config.toml` | Streamlit theme |

## Notes

- chefboost's C4.5 is pure Python and slow on large data. The C4.5 tab can train on a sample of the rows.
- Streamlit only reads the theme from `.streamlit/config.toml`. Move `config.toml` there to apply it.
