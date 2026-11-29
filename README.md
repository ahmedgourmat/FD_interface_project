# DataMine Studio

A Streamlit app for data mining. Load a dataset, explore it, prepare it, then run
clustering or supervised learning (classification and regression).

## Features

**Unsupervised mode:** K-Means, AGNES (average, complete, single or Ward linkage) and DIANA, with the elbow method, dendrograms and cluster metrics. Large datasets are sampled for the hierarchical methods.

**Supervised mode**
- **Guided pre-processing.** Validate each step to unlock the next:
  1. Columns: choose which to keep (IDs, constant and mostly empty columns are flagged)
  2. Duplicates: remove or keep repeated rows
  3. Missing values: mean / median / mode / constant / drop rows (text columns: mode, constant or drop rows only)
  4. Encoding: one-hot or label, per text column
  5. Normalisation: Min-Max, Z-score or Robust, per column
  6. Summary: final dataset and full pipeline log
- **Models:** k-NN, Naive Bayes (Gaussian, Bernoulli and Categorical), C4.5 (chefboost), CART,
  simple and multiple linear regression, and MLP (scikit-learn).
- **For each model:**
  - a training log
  - a step-by-step explanation of one prediction
  - a "Find the best settings" diagram (for example k-NN score against k) that fills in the best values
  - metrics, a confusion matrix or predicted-vs-actual chart, and a comparison table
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
| `.streamlit/config.toml` | Streamlit theme (light) |

## Notes

- chefboost's C4.5 is slow on large datasets. The C4.5 tab can train on a sample of the rows.
- The light theme only applies when the file sits in `.streamlit/config.toml`, next to `app.py`. Without it, tables and some widgets follow your system's dark mode.