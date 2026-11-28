"""Supervised models: training, step-by-step logs, single-prediction explanations and tuning curves.

All algorithms come from existing libraries — nothing is re-implemented:
    k-NN, Naive Bayes, CART, linear/logistic regression, MLP → scikit-learn
    C4.5 (gain ratio)                                        → chefboost

Every model is wrapped in a scikit-learn ``Pipeline(prep → model)`` where ``prep`` is built from the
user's pre-processing recipe and fitted on the training split only.
"""
from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import (ElasticNet, Lasso, LinearRegression,
                                  LogisticRegression, Ridge)
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, get_scorer,
                             mean_absolute_error, mean_squared_error,
                             precision_recall_fscore_support, precision_score,
                             r2_score, recall_score)
from sklearn.model_selection import (KFold, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import (DecisionTreeClassifier, DecisionTreeRegressor,
                          export_text)

from preprocessing_pipeline import (build_preprocessor, clean_categorical,
                                    describe_preprocessor)
from ui_helpers import fmt_num, short_label

# ───────────────────────────── catalogue ─────────────────────────────
ALGOS = [
    {"key": "knn", "name": "k-NN", "tag": "Instance-based", "tasks": "Classification · Regression",
     "desc": "Predicts from the k closest training points. No training phase — the model is the data itself.",
     "best": ["Small datasets", "Irregular boundaries", "Few features"]},
    {"key": "nb", "name": "Naive Bayes", "tag": "Probabilistic", "tasks": "Classification",
     "desc": "Applies Bayes' theorem assuming features are independent given the class: it learns one simple "
             "distribution per feature and class, then picks the most probable class.",
     "best": ["Very fast", "Small training sets", "Many features"]},
    {"key": "c45", "name": "C4.5", "tag": "Decision tree", "tasks": "Classification",
     "desc": "Grows a tree by choosing, at each node, the attribute with the highest gain ratio "
             "(information gain ÷ split information). Built with the chefboost library.",
     "best": ["Interpretability", "Mixed feature types", "Rule extraction"]},
    {"key": "cart", "name": "CART", "tag": "Decision tree", "tasks": "Classification · Regression",
     "desc": "Builds binary trees using Gini impurity (or entropy) and prunes with cost-complexity.",
     "best": ["Interpretability", "Non-linear patterns", "Feature importance"]},
    {"key": "reg", "name": "Regression", "tag": "Linear model", "tasks": "Regression · Classification (logistic)",
     "desc": "Fits a linear relationship between the features and the target (logistic regression for classes), "
             "with optional regularisation.",
     "best": ["Baselines", "Explainable coefficients", "Large datasets"]},
    {"key": "mlp", "name": "MLP", "tag": "Neural network", "tasks": "Classification · Regression",
     "desc": "A feed-forward neural network trained by back-propagation, able to learn complex non-linear patterns.",
     "best": ["Complex patterns", "Many samples", "Scaled features"]},
]
ALGO_BY_KEY = {a["key"]: a for a in ALGOS}
CLASSIFICATION_ONLY = {"nb", "c45"}

KNN_METRICS = {"Euclidean": ("minkowski", 2), "Manhattan": ("minkowski", 1), "Chebyshev": ("chebyshev", None),
               "Cosine": ("cosine", None), "Minkowski": ("minkowski", None)}
CART_CRIT = {"Gini": "gini", "Entropy": "entropy", "Log loss": "log_loss",
             "Squared error": "squared_error", "Absolute error": "absolute_error"}
MLP_ACT = {"ReLU": "relu", "Tanh": "tanh", "Logistic": "logistic", "Identity": "identity"}
MLP_SOLVER = {"Adam": "adam", "SGD": "sgd", "L-BFGS": "lbfgs"}
REG_KINDS_REGRESSION = ["Linear (OLS)", "Ridge (L2)", "Lasso (L1)", "Elastic Net"]
REG_KINDS_CLASSIFICATION = ["Logistic"]
ALPHA_GRID = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
VAR_SMOOTHING_GRID = [1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
NB_ALPHA_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
LR_GRID = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]
SCORERS = {"Accuracy": "accuracy", "F1 (macro)": "f1_macro", "R²": "r2"}


def detect_task(y: pd.Series) -> str:
    numeric = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
    return "Regression" if (numeric and y.nunique(dropna=True) > 15) else "Classification"


# ───────────────────────────── data ─────────────────────────────
def prepare_xy(prep, task):
    X = prep.data[prep.features].copy()
    for c in prep.features:
        if prep.kinds[c] == "categorical":
            X[c] = clean_categorical(X[c])
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    y = prep.data[prep.target]
    y = clean_categorical(y) if task == "Classification" else pd.to_numeric(y, errors="coerce").astype(float)
    return X, y


def split_data(X, y, task, test_size, seed, stratify):
    notes = []
    strat = y if (task == "Classification" and stratify) else None
    if strat is not None and y.value_counts().min() < 2:
        strat = None
        notes.append("Stratified split turned off: at least one class has a single row.")
    try:
        parts = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=strat)
    except ValueError as e:
        notes.append(f"Stratified split impossible ({e}); used a random split instead.")
        parts = train_test_split(X, y, test_size=test_size, random_state=seed)
    return (*parts, notes)


def cv_splitter(task, y, folds, seed):
    if task == "Classification" and y.value_counts().min() >= folds:
        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return KFold(n_splits=folds, shuffle=True, random_state=seed)


def _subsample(X, y, n, seed):
    if len(X) <= n:
        return X, y
    Xs = X.sample(n=n, random_state=seed)
    return Xs, y.loc[Xs.index]


# ───────────────────────────── C4.5 (chefboost) ─────────────────────────────
_C45_LOCK = threading.Lock()
_C45_WORK = Path(tempfile.gettempdir()) / "fd_studio_c45"


class C45Classifier(ClassifierMixin, BaseEstimator):
    """scikit-learn style wrapper around chefboost's C4.5 (gain ratio).

    chefboost writes the learned tree as Python code (outputs/rules/rules.py, relative to the working
    directory) and imports it back, so training runs inside a private temp folder under a lock.
    """

    def __init__(self, max_depth=5):
        self.max_depth = max_depth

    @staticmethod
    def _safe_names(cols):
        return [f"{c}_" if str(c) == "Decision" else str(c) for c in cols]

    def _frame(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names_in_)
        X = X.copy()
        X.columns = self._safe_names(X.columns)
        for c in X.columns:
            if pd.api.types.is_numeric_dtype(X[c]):
                X[c] = X[c].astype(float)
            else:
                X[c] = X[c].astype(object)
        return X

    def fit(self, X, y):
        from chefboost import Chefboost as chef
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.array([str(c) for c in X.columns], dtype=object)
        df = self._frame(X)
        y = np.asarray([str(v) for v in y], dtype=object)
        df["Decision"] = pd.Series(y, index=df.index, dtype=object)
        self.columns_ = [c for c in df.columns if c != "Decision"]
        self.classes_ = np.array(sorted(set(y)), dtype=object)
        self.majority_ = pd.Series(y).value_counts().idxmax()
        self.n_features_in_ = len(self.columns_)
        buf = io.StringIO()
        with _C45_LOCK:
            _C45_WORK.mkdir(parents=True, exist_ok=True)
            if str(_C45_WORK) not in sys.path:
                sys.path.insert(0, str(_C45_WORK))
            old = os.getcwd()
            try:
                os.chdir(_C45_WORK)
                importlib.invalidate_caches()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.model_ = chef.fit(df, {"algorithm": "C4.5", "max_depth": int(self.max_depth)},
                                           target_label="Decision", silent=True)
                    rules_path = _C45_WORK / "outputs" / "rules" / "rules.py"
                    self.rules_ = rules_path.read_text(encoding="utf-8")
                    try:
                        self.importance_ = chef.feature_importance(str(rules_path), silent=True).rename(columns={"final_importance": "importance"})
                    except Exception:
                        self.importance_ = None
            finally:
                os.chdir(old)
        return self

    def _row_values(self, row):
        return [float(v) if isinstance(v, (int, float, np.number)) and not isinstance(v, bool) else v for v in row]

    def predict(self, X):
        from chefboost import Chefboost as chef
        X = self._frame(X)
        out = []
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for row in X.itertuples(index=False, name=None):
                try:
                    p = chef.predict(self.model_, self._row_values(row))
                except Exception:
                    p = None
                out.append(self.majority_ if p is None else str(p))
        return np.array(out, dtype=object)

    # ── helpers for logs ──
    def tree_stats(self):
        metas = [json.loads(m) for m in re.findall(r"#\s*(\{.*\})", self.rules_)]
        depth = max((m.get("depth", 0) for m in metas), default=0)
        leaves = len(re.findall(r"^\s*return\b", self.rules_, flags=re.M))
        return {"nodes": metas, "depth": depth, "leaves": leaves}

    def readable_rules(self):
        names = self.columns_
        out = []
        for ln in self.rules_.splitlines()[1:]:
            m = re.match(r"^(\s*)#\s*(\{.*\})", ln)
            if m:
                meta = json.loads(m.group(2))
                out.append(f"{m.group(1)}# {meta['instances']} rows · entropy {meta['metric_value']} "
                           f"→ split on “{meta['feature']}”")
                continue
            ln = re.sub(r"obj\[(\d+)\]", lambda g: f"[{names[int(g.group(1))]}]", ln)
            ln = re.sub(r"\d+\.\d{5,}", lambda g: fmt_num(float(g.group(0))), ln)
            out.append(ln)
        return "\n".join(out)

    def trace(self, row):
        """Follow the generated if/elif rules for one row → (path of conditions, prediction)."""
        obj = self._row_values(row)
        names = self.columns_
        lines = [ln for ln in self.rules_.splitlines()[1:] if ln.strip() and not ln.strip().startswith("#")]
        path, level, pending = [], None, False
        for ln in lines:
            ind = len(ln) - len(ln.lstrip())
            s = ln.strip()
            if level is None or pending:
                level, pending = ind, False
            if ind > level:
                continue
            if ind < level:
                break
            if s.startswith(("if ", "elif ")):
                cond = s.split(" ", 1)[1].rstrip(":")
                try:
                    ok = bool(eval(cond, {"__builtins__": {}}, {"obj": obj}))  # rules generated by chefboost
                except Exception:
                    ok = False
                if ok:
                    readable = re.sub(r"obj\[(\d+)\]", lambda g: names[int(g.group(1))], cond)
                    readable = re.sub(r"\d+\.\d{5,}", lambda g: fmt_num(float(g.group(0))), readable)
                    path.append(readable)
                    pending = True
            elif s.startswith("else"):
                path.append("otherwise")
                pending = True
            elif s.startswith("return"):
                try:
                    return path, str(eval(s[6:].strip(), {"__builtins__": {}}, {}))
                except Exception:
                    break
        return path, None


# ───────────────────────────── estimators ─────────────────────────────
def make_model(key, p, task, seed):
    clf = task == "Classification"
    if key == "knn":
        metric, mp = KNN_METRICS[p["metric"]]
        kw = dict(n_neighbors=int(p["k"]), weights="distance" if p["weights"] == "Distance-based" else "uniform",
                  metric=metric)
        if metric == "minkowski":
            kw["p"] = int(p.get("p", 2)) if p["metric"] == "Minkowski" else mp
        if metric == "cosine":
            kw["algorithm"] = "brute"
        return KNeighborsClassifier(**kw) if clf else KNeighborsRegressor(**kw)
    if key == "nb":
        if p["variant"] == "Bernoulli":
            return BernoulliNB(alpha=float(p["alpha"]), binarize=float(p["binarize"]))
        return GaussianNB(var_smoothing=float(p["var_smoothing"]))
    if key == "c45":
        return C45Classifier(max_depth=int(p["max_depth"]))
    if key == "cart":
        kw = dict(criterion=CART_CRIT[p["criterion"]], splitter=p["splitter"].lower(),
                  max_depth=None if p["unlimited"] else int(p["max_depth"]),
                  min_samples_split=int(p["min_split"]), min_samples_leaf=int(p["min_leaf"]),
                  ccp_alpha=float(p["ccp_alpha"]), random_state=seed)
        return DecisionTreeClassifier(**kw) if clf else DecisionTreeRegressor(**kw)
    if key == "reg":
        kind, fi = p["kind"], bool(p["intercept"])
        if kind == "Logistic":
            return LogisticRegression(C=float(p["C"]), max_iter=int(p["max_iter"]), fit_intercept=fi)
        if kind == "Ridge (L2)":
            return Ridge(alpha=float(p["alpha"]), fit_intercept=fi)
        if kind == "Lasso (L1)":
            return Lasso(alpha=float(p["alpha"]), max_iter=int(p["max_iter"]), fit_intercept=fi)
        if kind == "Elastic Net":
            return ElasticNet(alpha=float(p["alpha"]), l1_ratio=float(p["l1_ratio"]), max_iter=int(p["max_iter"]),
                              fit_intercept=fi)
        return LinearRegression(fit_intercept=fi)
    if key == "mlp":
        solver = MLP_SOLVER[p["solver"]]
        kw = dict(hidden_layer_sizes=tuple(int(h) for h in p["hidden"]), activation=MLP_ACT[p["activation"]],
                  solver=solver, learning_rate_init=float(p["lr"]), max_iter=int(p["epochs"]),
                  alpha=float(p["alpha"]), random_state=seed,
                  batch_size="auto" if p["batch"] == "auto" else int(p["batch"]))
        if solver != "lbfgs":
            kw["early_stopping"] = bool(p["early"])
        return MLPClassifier(**kw) if clf else MLPRegressor(**kw)
    raise ValueError(key)


def make_pipeline(key, p, task, prep, seed):
    encode = key != "c45"                    # C4.5 branches on the categories themselves
    scale = key not in ("c45", "cart")       # trees don't care about units → readable thresholds
    pre = build_preprocessor(prep.recipe, prep.features, prep.kinds, encode=encode, scale=scale)
    if key == "c45":
        pre.set_output(transform="pandas")
    return Pipeline([("prep", pre), ("model", make_model(key, p, task, seed))])


# ───────────────────────────── metrics ─────────────────────────────
MAIN_METRIC = {"Classification": "Accuracy", "Regression": "R²"}


def compute_metrics(task, y_true, y_pred):
    if task == "Classification":
        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "F1-score": f1_score(y_true, y_pred, average="macro", zero_division=0),
        }
    mse = mean_squared_error(y_true, y_pred)
    return {"R²": r2_score(y_true, y_pred), "MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": float(np.sqrt(mse))}


def per_class_report(y_true, y_pred, labels):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"Class": labels, "Precision": p, "Recall": r, "F1": f, "Support": s}).round(3)


def confusion(y_true, y_pred, labels):
    return confusion_matrix(y_true, y_pred, labels=labels)


# ───────────────────────────── training ─────────────────────────────
def train_model(key, params, task, prep, settings):
    """Split → fit pipeline on train → evaluate on test (+ optional CV) → result dict with a full log."""
    seed = int(settings["seed"])
    X, y = prepare_xy(prep, task)
    X_tr, X_te, y_tr, y_te, notes = split_data(X, y, task, settings["test_size"], seed, settings["stratify"])
    if key == "c45" and settings.get("c45_sample") and len(X_tr) > settings["c45_sample"]:
        n0 = len(X_tr)
        X_tr, y_tr = _subsample(X_tr, y_tr, int(settings["c45_sample"]), seed)
        notes.append(f"C4.5 trained on a random sample of {len(X_tr):,} of the {n0:,} training rows (speed).")

    pipe = make_pipeline(key, params, task, prep, seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_time = time.perf_counter() - t0
    conv_warn = any(issubclass(w.category, ConvergenceWarning) for w in caught)

    t0 = time.perf_counter()
    y_pred = pipe.predict(X_te)
    pred_time = time.perf_counter() - t0
    y_pred_tr = pipe.predict(X_tr)
    if task == "Classification":
        y_pred, y_pred_tr = np.asarray(y_pred).astype(str), np.asarray(y_pred_tr).astype(str)

    cv = None
    folds = int(settings.get("cv") or 0)
    if folds > 1:
        if key == "c45" and len(X_tr) > 600:
            notes.append("Cross-validation skipped for C4.5 on more than 600 rows (chefboost is slow).")
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = cross_val_score(clone(pipe), X_tr, y_tr, cv=cv_splitter(task, y_tr, folds, seed),
                                         scoring=SCORERS[settings["score"]])
            cv = {"mean": float(scores.mean()), "std": float(scores.std()), "scores": scores.tolist(),
                  "folds": folds, "metric": settings["score"]}

    labels = sorted(set(y_tr) | set(y_te)) if task == "Classification" else None
    r = {
        "key": key, "name": ALGO_BY_KEY[key]["name"], "task": task, "params": dict(params), "pipe": pipe,
        "X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "y_te": y_te, "y_pred": y_pred, "y_pred_tr": y_pred_tr,
        "metrics": compute_metrics(task, y_te, y_pred), "metrics_train": compute_metrics(task, y_tr, y_pred_tr),
        "cv": cv, "fit_time": fit_time, "pred_time": pred_time, "notes": notes, "conv_warn": conv_warn,
        "labels": labels, "n_total": len(X), "settings": dict(settings),
    }
    r["log"] = build_log(r, prep)
    return r


# ───────────────────────────── logs ─────────────────────────────
def _feature_names(pipe):
    try:
        return [str(n) for n in pipe.named_steps["prep"].get_feature_names_out()]
    except Exception:
        return None


def _params_line(model):
    keep = {"KNeighborsClassifier": ["n_neighbors", "metric", "p", "weights"],
            "KNeighborsRegressor": ["n_neighbors", "metric", "p", "weights"],
            "GaussianNB": ["var_smoothing"], "BernoulliNB": ["alpha", "binarize"],
            "C45Classifier": ["max_depth"],
            "DecisionTreeClassifier": ["criterion", "splitter", "max_depth", "min_samples_split", "min_samples_leaf", "ccp_alpha"],
            "DecisionTreeRegressor": ["criterion", "splitter", "max_depth", "min_samples_split", "min_samples_leaf", "ccp_alpha"],
            "LinearRegression": ["fit_intercept"], "Ridge": ["alpha", "fit_intercept"],
            "Lasso": ["alpha", "fit_intercept", "max_iter"], "ElasticNet": ["alpha", "l1_ratio", "max_iter"],
            "LogisticRegression": ["C", "fit_intercept", "max_iter"],
            "MLPClassifier": ["hidden_layer_sizes", "activation", "solver", "learning_rate_init", "max_iter", "alpha", "batch_size", "early_stopping"],
            "MLPRegressor": ["hidden_layer_sizes", "activation", "solver", "learning_rate_init", "max_iter", "alpha", "batch_size", "early_stopping"]}
    name = type(model).__name__
    ps = model.get_params()
    shown = ", ".join(f"{k}={ps[k]!r}" for k in keep.get(name, []) if k in ps)
    return f"{name}({shown})"


def build_log(r, prep):
    pipe, model, task = r["pipe"], r["pipe"].named_steps["model"], r["task"]
    n_tr, n_te = len(r["X_tr"]), len(r["X_te"])
    names = _feature_names(pipe) or []
    L = ["## 1 · Data",
         f"- {r['n_total']:,} rows × {len(prep.features)} feature(s) → target `{prep.target}`",
         f"- task: {task}" + (f" with {len(r['labels'])} classes" if task == "Classification" else ""),
         "## 2 · Train / test split",
         f"- training rows: {n_tr:,}   test rows: {n_te:,}   (test = {r['settings']['test_size']:.0%}, "
         f"seed = {r['settings']['seed']}, stratified = {'yes' if r['settings']['stratify'] and task == 'Classification' else 'no'})"]
    L += [f"warn: {n}" for n in r["notes"]]
    L += [f"## 3 · Pre-processing learned on the {n_tr:,} training rows only"]
    desc = describe_preprocessor(pipe.named_steps["prep"])
    L += desc or ["  (nothing to learn — no missing value, encoding or scaling for these columns)"]
    if r["key"] == "c45":
        L.append("note: C4.5 keeps text categories as they are and numbers in their original units.")
    elif r["key"] == "cart":
        L.append("note: scaling skipped — trees split on thresholds, so units don't matter and rules stay readable.")
    L.append(f"- the model receives {len(names) if names else '?'} input(s)")
    L += ["## 4 · Model", f"- {_params_line(model)}"]
    L += [f"- {ln}" for ln in model_summary(r, names)]
    L += ["## 5 · Training", f"- fitted in {r['fit_time']:.3f} s · predicted {n_te:,} test rows in {r['pred_time']:.3f} s"]
    if r["conv_warn"]:
        L.append("warn: the optimiser hit the iteration limit before converging — raise the max iterations/epochs.")
    L.append("## 6 · Evaluation")
    m, mt = r["metrics"], r["metrics_train"]
    L.append("- test : " + "   ".join(f"{k} {fmt_num(v)}" for k, v in m.items()))
    L.append("- train: " + "   ".join(f"{k} {fmt_num(v)}" for k, v in mt.items()))
    main = MAIN_METRIC[task]
    gap = mt[main] - m[main]
    if gap > 0.10:
        L.append(f"warn: train {main} is {gap:.2f} higher than test → the model is probably overfitting.")
    else:
        L.append(f"ok: train/test gap on {main} = {gap:+.3f} → no strong sign of overfitting.")
    if r["cv"]:
        L.append(f"- {r['cv']['folds']}-fold cross-validation on the training rows: {r['cv']['metric']} = "
                 f"{r['cv']['mean']:.3f} ± {r['cv']['std']:.3f}")
    return L


def model_summary(r, names):
    """Algorithm-specific lines describing what the fitted model learned and how it predicts."""
    key, model, task = r["key"], r["pipe"].named_steps["model"], r["task"]
    n_tr = len(r["X_tr"])
    out = []
    if key == "knn":
        vote = ("distance-weighted vote (closer neighbours count more)" if model.weights == "distance" else "majority vote") \
            if task == "Classification" else \
            ("distance-weighted average of their targets" if model.weights == "distance" else "average of their targets")
        out += [f"no real training: the {n_tr:,} training points ({len(names)} numbers each) are simply stored",
                f"to predict a point: compute its {r['params']['metric'].lower()} distance to all {n_tr:,} stored points",
                f"keep the k = {model.n_neighbors} closest, then take the {vote}"]
    elif key == "nb":
        prior = getattr(model, "class_prior_", None)
        if prior is None:
            prior = np.exp(model.class_log_prior_)
        out.append("class priors P(class) = share of training rows: "
                   + ", ".join(f"{short_label(c, 12)} {p:.3f}" for c, p in zip(model.classes_, prior)))
        if isinstance(model, GaussianNB):
            out += [f"for each class and each of the {model.theta_.shape[1]} inputs it stores a mean μ and a variance σ² "
                    f"→ {model.theta_.size * 2:,} numbers in total",
                    "prediction: P(class | x) ∝ P(class) × Π N(xᵢ; μ, σ²) → the class with the highest posterior wins"]
        else:
            out += [f"inputs are binarised (value > {model.binarize} → 1), then it stores P(xᵢ = 1 | class) per input",
                    f"Laplace smoothing alpha = {model.alpha} avoids zero probabilities",
                    "prediction: P(class | x) ∝ P(class) × Π P(xᵢ | class) → highest posterior wins"]
    elif key == "c45":
        st_ = model.tree_stats()
        out.append("split criterion: gain ratio = information gain ÷ split information (chefboost C4.5)")
        if st_["nodes"]:
            root = st_["nodes"][0]
            out.append(f"root node: {root['instances']:,} rows, entropy {root['metric_value']} → best gain ratio on “{root['feature']}”")
        out.append(f"tree depth {st_['depth']} · {st_['leaves']} leaves (decisions) · max depth allowed {model.max_depth}")
        if model.importance_ is not None and len(model.importance_):
            top = model.importance_.head(3)
            out.append("most important: " + ", ".join(f"{row.feature} ({row.importance:.2f})" for row in top.itertuples()))
    elif key == "cart":
        t = model.tree_
        out.append(f"criterion {model.criterion} · depth {model.get_depth()} · {model.get_n_leaves()} leaves")
        if t.node_count > 1 and names:
            out.append(f"root split: {names[t.feature[0]]} ≤ {fmt_num(t.threshold[0])} "
                       f"(on {t.n_node_samples[0]:,} rows, impurity {t.impurity[0]:.3f})")
        imp = pd.Series(model.feature_importances_, index=names or None).sort_values(ascending=False)
        out.append("most important: " + ", ".join(f"{short_label(k, 20)} ({v:.2f})" for k, v in imp.head(3).items() if v > 0))
    elif key == "reg":
        coef = np.atleast_2d(model.coef_)
        icpt = np.atleast_1d(model.intercept_) if np.ndim(model.intercept_) else np.array([model.intercept_])
        if isinstance(model, LogisticRegression):
            if coef.shape[0] == 1:
                out.append(f"P({model.classes_[1]}) = σ(b + Σ wᵢ·xᵢ),  σ(z) = 1 / (1 + e^(−z))")
            else:
                out.append(f"one linear score per class ({coef.shape[0]}), turned into probabilities with softmax")
            terms = coef[0]
        else:
            terms = coef[0]
            order = np.argsort(-np.abs(terms))[:6]
            eq = " ".join(f"{'+' if terms[j] >= 0 else '−'} {fmt_num(abs(terms[j]))}·{short_label(names[j], 16)}" for j in order)
            more = f" … (+{len(terms) - 6} more)" if len(terms) > 6 else ""
            out.append(f"ŷ = {fmt_num(icpt[0])} {eq}{more}")
        n_zero = int((np.abs(coef) < 1e-12).sum())
        if n_zero:
            out.append(f"{n_zero} coefficient(s) are exactly 0 — the L1 penalty removed those inputs")
        out.append("coefficients were found by minimising the "
                   + ("log-loss" if isinstance(model, LogisticRegression) else "sum of squared errors")
                   + (" + penalty" if not isinstance(model, LinearRegression) else ""))
    elif key == "mlp":
        sizes = [model.coefs_[0].shape[0]] + list(model.hidden_layer_sizes) + [model.coefs_[-1].shape[1]]
        n_w = sum(w.size + b.size for w, b in zip(model.coefs_, model.intercepts_))
        out += [f"architecture: {' → '.join(map(str, sizes))}  ({n_w:,} trainable weights)",
                f"activation {model.activation} · output {model.out_activation_} · solver {model.solver}",
                f"trained for {model.n_iter_} epoch(s); final training loss {fmt_num(model.loss_)}"]
        if getattr(model, "best_validation_score_", None) is not None:
            out.append(f"early stopping kept 10% of the training rows aside; best validation score {model.best_validation_score_:.3f}")
    return out


# ───────────────────────────── single-prediction explanations ─────────────────────────────
def _row(r, i):
    pre = r["pipe"].named_steps["prep"]
    return pre.transform(r["X_te"].iloc[[i]])


def explain(r, i):
    """Return {'lines': [...], 'table': DataFrame|None, 'table2': DataFrame|None, 'extra': {...}}."""
    key, model, task = r["key"], r["pipe"].named_steps["model"], r["task"]
    true_v = r["y_te"].iloc[i]
    pred_v = r["y_pred"][i]
    names = _feature_names(r["pipe"]) or []
    head = [f"## Test row #{i} (original row id {r['X_te'].index[i]})",
            f"- true value: {true_v if task == 'Classification' else fmt_num(true_v)}"
            f"   predicted: {pred_v if task == 'Classification' else fmt_num(pred_v)}"
            + ("   ✓ correct" if task == "Classification" and str(true_v) == str(pred_v) else
               "   ✗ wrong" if task == "Classification" else f"   error {fmt_num(float(pred_v) - float(true_v))}")]
    fn = {"knn": _explain_knn, "nb": _explain_nb, "c45": _explain_c45, "cart": _explain_cart,
          "reg": _explain_reg, "mlp": _explain_mlp}[key]
    res = fn(r, i, model, names)
    res["lines"] = head + res["lines"]
    return res


def _explain_knn(r, i, model, names):
    xq = np.asarray(_row(r, i), dtype=float)
    dist, idx = model.kneighbors(xq)
    dist, idx = dist[0], idx[0]
    targets = r["y_tr"].iloc[idx]
    if model.weights == "distance":
        with np.errstate(divide="ignore"):
            w = 1.0 / dist
        if np.isinf(w).any():
            w = np.isinf(w).astype(float)
    else:
        w = np.ones_like(dist)
    tbl = pd.DataFrame({"Rank": np.arange(1, len(idx) + 1), "Training row id": r["X_tr"].index[idx],
                        "Distance": dist.round(4), "Target": targets.values, "Weight": np.round(w, 4)})
    lines = [f"## The {len(idx)} nearest training rows ({r['params']['metric'].lower()} distance)"]
    if r["task"] == "Classification":
        votes = pd.Series(w, index=targets.values).groupby(level=0).sum().sort_values(ascending=False)
        lines.append("- votes: " + ", ".join(f"{k} = {fmt_num(v)}" for k, v in votes.items()))
        lines.append(f"ok: the class with the most votes wins → {votes.index[0]}")
    else:
        pred = float(np.sum(w * targets.values.astype(float)) / np.sum(w))
        lines.append(f"- {'weighted ' if model.weights == 'distance' else ''}average of the {len(idx)} targets = {fmt_num(pred)}")
    Xt_tr = np.asarray(r["pipe"].named_steps["prep"].transform(r["X_tr"]), dtype=float)
    return {"lines": lines, "table": tbl, "table2": None,
            "extra": {"Xt_tr": Xt_tr, "xq": xq[0], "neighbours": idx, "y_tr": r["y_tr"].values}}


def _explain_nb(r, i, model, names):
    xq = np.asarray(_row(r, i), dtype=float)[0]
    classes = [str(c) for c in model.classes_]
    if isinstance(model, GaussianNB):
        mu, var = model.theta_, model.var_
        ll = -0.5 * np.log(2 * np.pi * var) - (xq - mu) ** 2 / (2 * var)
        log_prior = np.log(model.class_prior_)
        what = "log N(xᵢ; μ, σ²)"
    else:
        xb = (xq > model.binarize).astype(float)
        flp = model.feature_log_prob_
        ll = xb * flp + (1 - xb) * np.log1p(-np.exp(flp))
        log_prior = model.class_log_prior_
        what = "log P(xᵢ | class)"
    joint = log_prior + ll.sum(axis=1)
    post = model.predict_proba(xq.reshape(1, -1))[0]
    tbl = pd.DataFrame({"Class": classes, "log P(class)": log_prior.round(3),
                        f"Σ {what}": ll.sum(axis=1).round(3), "log-joint": joint.round(3),
                        "Posterior P(class | x)": post.round(4)}).sort_values("Posterior P(class | x)", ascending=False)
    spread = ll.max(axis=0) - ll.min(axis=0)
    top = np.argsort(-spread)[:8]
    t2 = pd.DataFrame({"Input": [names[j] if j < len(names) else j for j in top], "Value": xq[top].round(4)})
    for k, c in enumerate(classes[:6]):
        t2[f"{what} · {short_label(c, 10)}"] = ll[k, top].round(3)
    lines = ["## Bayes' rule, one class at a time",
             "- log-joint = log P(class) + Σ " + what,
             "- posterior = exp(log-joint) normalised so that the classes sum to 1",
             f"ok: highest posterior → {tbl.iloc[0]['Class']} ({tbl.iloc[0]['Posterior P(class | x)']:.3f})",
             "note: second table = the inputs that separate the classes most for this row"]
    return {"lines": lines, "table": tbl, "table2": t2, "extra": {}}


def _explain_c45(r, i, model, names):
    row = r["pipe"].named_steps["prep"].transform(r["X_te"].iloc[[i]]).iloc[0]
    path, pred = model.trace(list(row.values))
    lines = ["## Path through the C4.5 tree"]
    if path:
        lines += [f"{'  ' * d}└ {cond}" for d, cond in enumerate(path)]
    lines.append(f"ok: leaf reached → {pred}" if pred is not None else
                 f"warn: no rule matches (unseen category) → falls back to the majority class {model.majority_}")
    vals = pd.DataFrame({"Attribute": row.index, "Value": [fmt_num(v) if isinstance(v, (int, float, np.number)) else v for v in row.values]})
    return {"lines": lines, "table": vals, "table2": None, "extra": {}}


def _explain_cart(r, i, model, names):
    xq = np.asarray(_row(r, i), dtype=float)
    t = model.tree_
    nodes = model.decision_path(xq).indices
    leaf = model.apply(xq)[0]
    lines = ["## Path through the CART tree"]
    for d, node in enumerate(nodes):
        if node == leaf:
            break
        f, thr = t.feature[node], t.threshold[node]
        v = xq[0, f]
        go = "≤" if v <= thr else ">"
        lines.append(f"{'  ' * d}└ {names[f]} = {fmt_num(v)} {go} {fmt_num(thr)}   "
                     f"(node of {t.n_node_samples[node]:,} rows, impurity {t.impurity[node]:.3f})")
    val = t.value[leaf][0]
    if r["task"] == "Classification":
        frac = val / val.sum() if val.sum() else val
        dist = ", ".join(f"{c} {p:.0%}" for c, p in zip(model.classes_, frac) if p > 0)
        lines.append(f"ok: leaf with {t.n_node_samples[leaf]:,} training rows ({dist}) → majority class {model.classes_[np.argmax(frac)]}")
    else:
        lines.append(f"ok: leaf with {t.n_node_samples[leaf]:,} training rows → their mean target {fmt_num(val[0])}")
    return {"lines": lines, "table": None, "table2": None, "extra": {}}


def _explain_reg(r, i, model, names):
    xq = np.asarray(_row(r, i), dtype=float)[0]
    coef = np.atleast_2d(model.coef_)
    icpt = np.atleast_1d(model.intercept_)
    lines = []
    if isinstance(model, LogisticRegression):
        scores = coef @ xq + icpt
        proba = model.predict_proba(xq.reshape(1, -1))[0]
        if coef.shape[0] == 1:
            k = 0
            lines += ["## Logistic regression for this row",
                      f"- z = b + Σ wᵢ·xᵢ = {fmt_num(icpt[0])} + {fmt_num(scores[0] - icpt[0])} = {fmt_num(scores[0])}",
                      f"- P({model.classes_[1]}) = σ(z) = {proba[1]:.4f}   P({model.classes_[0]}) = {proba[0]:.4f}",
                      f"ok: threshold 0.5 → {model.classes_[int(proba[1] >= .5)]}"]
        else:
            k = int(np.argmax(scores))
            lines += ["## One linear score per class, then softmax"]
            lines += [f"- {c}: score {fmt_num(s)} → P = {p:.4f}" for c, s, p in zip(model.classes_, scores, proba)]
            lines.append(f"ok: highest probability → {model.classes_[k]}")
        contrib = coef[k] * xq
    else:
        contrib = coef[0] * xq
        total = icpt[0] + contrib.sum()
        lines += ["## ŷ = intercept + Σ (coefficient × input)",
                  f"- intercept {fmt_num(icpt[0])} + contributions {fmt_num(contrib.sum())} = {fmt_num(total)}"]
    order = np.argsort(-np.abs(contrib))[:12]
    tbl = pd.DataFrame({"Input": [names[j] for j in order], "Value": xq[order].round(4),
                        "Coefficient": coef[k if isinstance(model, LogisticRegression) else 0][order].round(4),
                        "Contribution": contrib[order].round(4)})
    lines.append("note: table = the inputs that pushed this prediction the most (largest |contribution|)")
    return {"lines": lines, "table": tbl, "table2": None, "extra": {}}


def _explain_mlp(r, i, model, names):
    a = np.asarray(_row(r, i), dtype=float)
    act = {"relu": lambda z: np.maximum(z, 0), "tanh": np.tanh, "logistic": lambda z: 1 / (1 + np.exp(-z)),
           "identity": lambda z: z}[model.activation]
    lines = ["## Forward pass through the network", f"- input layer: {a.shape[1]} values"]
    for li, (W, b) in enumerate(zip(model.coefs_[:-1], model.intercepts_[:-1])):
        a = act(a @ W + b)
        extra = f", {np.mean(a > 0):.0%} active" if model.activation == "relu" else ""
        lines.append(f"- hidden layer {li + 1}: {W.shape[1]} neurons = {model.activation}(previous · W + b) "
                     f"→ mean {np.mean(a):.3f}{extra}")
    z = a @ model.coefs_[-1] + model.intercepts_[-1]
    lines.append(f"- output layer: {z.shape[1]} value(s) → {model.out_activation_}")
    tbl = None
    if r["task"] == "Classification":
        proba = model.predict_proba(np.asarray(_row(r, i), dtype=float))[0]
        tbl = pd.DataFrame({"Class": [str(c) for c in model.classes_], "Probability": proba.round(4)}) \
            .sort_values("Probability", ascending=False)
        lines.append(f"ok: highest probability → {tbl.iloc[0]['Class']} ({tbl.iloc[0]['Probability']:.3f})")
    else:
        lines.append(f"ok: output = {fmt_num(z[0, 0])}")
    return {"lines": lines, "table": tbl, "table2": None, "extra": {}}


# ───────────────────────────── tuning curves ─────────────────────────────
def _tuning_data(prep, task, settings, max_rows):
    seed = int(settings["seed"])
    X, y = prepare_xy(prep, task)
    X_tr, _, y_tr, _, _ = split_data(X, y, task, settings["test_size"], seed, settings["stratify"])
    n0 = len(X_tr)
    X_tr, y_tr = _subsample(X_tr, y_tr, max_rows, seed)
    note = f"Computed on the training rows only ({len(X_tr):,}" + (f" sampled from {n0:,}" if n0 > len(X_tr) else "") + ")."
    return X_tr, y_tr, note


def _curve(pipe, X, y, param, grid, cv, scoring):
    """Same result as sklearn's validation_curve, but much faster: in each fold the pre-processing is fitted
    once (on that fold's training part only — still no leakage) and only the model is refitted per value."""
    scorer = get_scorer(scoring)
    name = param.split("__", 1)[1]
    splits = list(cv.split(X, y))
    tr = np.full((len(grid), len(splits)), np.nan)
    te = np.full((len(grid), len(splits)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f, (a, b) in enumerate(splits):
            pre = clone(pipe.named_steps["prep"])
            Xa, Xb = pre.fit_transform(X.iloc[a]), pre.transform(X.iloc[b])
            ya, yb = y.iloc[a], y.iloc[b]
            for j, v in enumerate(grid):
                m = clone(pipe.named_steps["model"]).set_params(**{name: v})
                try:
                    m.fit(Xa, ya)
                    tr[j, f], te[j, f] = scorer(m, Xa, ya), scorer(m, Xb, yb)
                except ValueError:      # e.g. k larger than the fold
                    pass
        return np.nanmean(tr, 1), np.nanmean(te, 1), np.nanstd(te, 1)


def _best(series_list):
    best = None
    for s in series_list:
        if s.get("style") == "dashed" or s.get("reference"):
            continue
        j = int(np.nanargmax(s["y"]))
        if best is None or s["y"][j] > best[2] + 1e-12:
            best = (s["name"], s["x"][j], float(s["y"][j]))
    return best


def tune(key, params, task, prep, settings, progress=None):
    """Return a list of chart specs: {title, xlabel, xlog, series:[{name,x,y,std,style}], best:{label,score,set}}."""
    seed = int(settings["seed"])
    scoring = SCORERS[settings["score"]] if task == "Classification" else "r2"
    score_name = settings["score"] if task == "Classification" else "R²"
    folds = int(settings.get("cv") or 0) or 5
    charts = []

    if key == "knn":
        X, y, note = _tuning_data(prep, task, settings, 2000)
        cv = cv_splitter(task, y, folds, seed)
        k_max = max(1, min(29, int(len(X) * (1 - 1 / folds)) - 1))   # slider goes up to 30
        ks = list(range(1, k_max + 1, 2))
        series = []
        names = ["Euclidean", "Manhattan", "Chebyshev", "Cosine"]
        for n_i, name in enumerate(names):
            pipe = make_pipeline("knn", dict(params, metric=name), task, prep, seed)
            _, te, sd = _curve(pipe, X, y, "model__n_neighbors", ks, cv, scoring)
            series.append({"name": name, "x": ks, "y": te.tolist(), "std": sd.tolist()})
            if progress:
                progress((n_i + 1) / len(names))
        b = _best(series)
        charts.append({"title": f"Cross-validated {score_name} vs number of neighbours, one line per distance",
                       "xlabel": "k (number of neighbours)", "xlog": False, "series": series, "score": score_name,
                       "note": note + f" {folds}-fold CV, weighting = {params['weights'].lower()}.",
                       "best": {"label": f"k = {b[1]} with {b[0]} distance", "score": b[2],
                                "set": {"knn_k": int(b[1]), "knn_metric": b[0]}}})

    elif key == "nb":
        X, y, note = _tuning_data(prep, task, settings, 5000)
        cv = cv_splitter(task, y, folds, seed)
        pipe = make_pipeline("nb", dict(params, variant="Gaussian"), task, prep, seed)
        _, te, sd = _curve(pipe, X, y, "model__var_smoothing", VAR_SMOOTHING_GRID, cv, scoring)
        s1 = [{"name": "Gaussian NB", "x": VAR_SMOOTHING_GRID, "y": te.tolist(), "std": sd.tolist()}]
        b1 = _best(s1)
        if progress:
            progress(.5)
        pipe = make_pipeline("nb", dict(params, variant="Bernoulli"), task, prep, seed)
        _, te2, sd2 = _curve(pipe, X, y, "model__alpha", NB_ALPHA_GRID, cv, scoring)
        s2 = [{"name": "Bernoulli NB", "x": NB_ALPHA_GRID, "y": te2.tolist(), "std": sd2.tolist()}]
        b2 = _best(s2)
        if progress:
            progress(1.0)
        charts.append({"title": f"Gaussian NB — {score_name} vs variance smoothing", "xlabel": "var_smoothing (log scale)",
                       "xlog": True, "series": s1, "score": score_name, "note": note + f" {folds}-fold CV.",
                       "best": {"label": f"Gaussian, var_smoothing = {b1[1]:g}", "score": b1[2],
                                "set": {"nb_variant": "Gaussian", "nb_vs": b1[1]}}})
        charts.append({"title": f"Bernoulli NB — {score_name} vs Laplace smoothing", "xlabel": "alpha (log scale)",
                       "xlog": True, "series": s2, "score": score_name,
                       "note": f"Inputs binarised at {params['binarize']}.",
                       "best": {"label": f"Bernoulli, alpha = {b2[1]:g}", "score": b2[2],
                                "set": {"nb_variant": "Bernoulli", "nb_alpha": b2[1]}}})

    elif key == "c45":
        X, y, note = _tuning_data(prep, task, settings, 400)
        strat = y if y.value_counts().min() >= 2 else None
        try:
            Xa, Xb, ya, yb = train_test_split(X, y, test_size=.3, random_state=seed, stratify=strat)
        except ValueError:
            Xa, Xb, ya, yb = train_test_split(X, y, test_size=.3, random_state=seed)
        depths = list(range(1, 7))
        tr_s, va_s = [], []
        for d_i, d in enumerate(depths):
            pipe = make_pipeline("c45", dict(params, max_depth=d), task, prep, seed).fit(Xa, ya)
            tr_s.append(accuracy_score(ya.astype(str), pipe.predict(Xa)))
            va_s.append(accuracy_score(yb.astype(str), pipe.predict(Xb)))
            if progress:
                progress((d_i + 1) / len(depths))
        series = [{"name": "Validation", "x": depths, "y": va_s, "std": None},
                  {"name": "Training", "x": depths, "y": tr_s, "std": None, "style": "dashed"}]
        b = _best(series)
        charts.append({"title": "C4.5 — accuracy vs maximum depth (training vs validation)", "xlabel": "max depth",
                       "xlog": False, "series": series, "score": "Accuracy",
                       "note": note + " chefboost is slow, so this uses one 70/30 hold-out split instead of CV. "
                                      "A widening gap between the two lines means overfitting.",
                       "best": {"label": f"max depth = {b[1]}", "score": b[2], "set": {"c45_depth": int(b[1])}}})

    elif key == "cart":
        X, y, note = _tuning_data(prep, task, settings, 5000)
        cv = cv_splitter(task, y, folds, seed)
        depths = list(range(1, 21))
        crits = ["Gini", "Entropy"] if task == "Classification" else ["Squared error", "Absolute error"]
        series = []
        for c_i, crit in enumerate(crits):
            pipe = make_pipeline("cart", dict(params, criterion=crit, unlimited=False), task, prep, seed)
            tr, te, sd = _curve(pipe, X, y, "model__max_depth", depths, cv, scoring)
            series.append({"name": crit, "x": depths, "y": te.tolist(), "std": sd.tolist()})
            if crit == params["criterion"] or (c_i == 0 and params["criterion"] not in crits):
                train_line = {"name": f"{crit} · training", "x": depths, "y": tr.tolist(), "std": None, "style": "dashed"}
            if progress:
                progress((c_i + 1) / len(crits))
        b = _best(series)
        charts.append({"title": f"CART — cross-validated {score_name} vs maximum depth", "xlabel": "max depth",
                       "xlog": False, "series": series + [train_line], "score": score_name,
                       "note": note + f" {folds}-fold CV. The dashed line is the score on the training rows: "
                                      "when it keeps rising while the solid lines fall, the tree is overfitting.",
                       "best": {"label": f"max depth = {b[1]} with {b[0]}", "score": b[2],
                                "set": {"cart_depth": int(b[1]), "cart_crit": b[0], "cart_unl": False}}})

    elif key == "reg":
        X, y, note = _tuning_data(prep, task, settings, 5000)
        cv = cv_splitter(task, y, folds, seed)
        if task == "Classification":
            pipe = make_pipeline("reg", dict(params, kind="Logistic"), task, prep, seed)
            tr, te, sd = _curve(pipe, X, y, "model__C", C_GRID, cv, scoring)
            series = [{"name": "Validation (CV)", "x": C_GRID, "y": te.tolist(), "std": sd.tolist()},
                      {"name": "Training", "x": C_GRID, "y": tr.tolist(), "std": None, "style": "dashed"}]
            b = _best(series)
            charts.append({"title": f"Logistic regression — {score_name} vs C (inverse regularisation)",
                           "xlabel": "C (log scale) — small = strong regularisation", "xlog": True,
                           "series": series, "score": score_name, "note": note + f" {folds}-fold CV.",
                           "best": {"label": f"C = {b[1]:g}", "score": b[2], "set": {"reg_C": b[1]}}})
        else:
            series = []
            kinds = ["Ridge (L2)", "Lasso (L1)", "Elastic Net"]
            for k_i, kind in enumerate(kinds):
                pipe = make_pipeline("reg", dict(params, kind=kind), task, prep, seed)
                _, te, sd = _curve(pipe, X, y, "model__alpha", ALPHA_GRID, cv, scoring)
                series.append({"name": kind, "x": ALPHA_GRID, "y": te.tolist(), "std": sd.tolist()})
                if progress:
                    progress((k_i + 1) / (len(kinds) + 1))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ols = cross_val_score(make_pipeline("reg", dict(params, kind="Linear (OLS)"), task, prep, seed),
                                      X, y, cv=cv, scoring=scoring).mean()
            series.append({"name": "OLS (no penalty)", "x": ALPHA_GRID, "y": [float(ols)] * len(ALPHA_GRID),
                           "std": None, "reference": True})
            b = _best(series)
            label, setv = f"{b[0]} with alpha = {b[1]:g}", {"reg_kind": b[0], "reg_alpha": b[1]}
            if ols >= b[2]:
                label, setv, b = "Linear (OLS) — regularisation doesn't help", {"reg_kind": "Linear (OLS)"}, (None, None, float(ols))
            charts.append({"title": "Regularised regression — cross-validated R² vs alpha", "xlabel": "alpha (log scale)",
                           "xlog": True, "series": series, "score": "R²",
                           "note": note + f" {folds}-fold CV. The flat grey line is plain least squares.",
                           "best": {"label": label, "score": b[2], "set": setv}})

    elif key == "mlp":
        X, y, note = _tuning_data(prep, task, settings, 1500)
        folds = 3
        cv = cv_splitter(task, y, folds, seed)
        n_layers = len(params["hidden"])
        sizes = [4, 8, 16, 32, 64, 128]
        fast = dict(params, epochs=min(int(params["epochs"]), 200))
        pipe = make_pipeline("mlp", fast, task, prep, seed)
        grid = [tuple([s] * n_layers) for s in sizes]
        tr, te, sd = _curve(pipe, X, y, "model__hidden_layer_sizes", grid, cv, scoring)
        s1 = [{"name": "Validation (CV)", "x": sizes, "y": te.tolist(), "std": sd.tolist()},
              {"name": "Training", "x": sizes, "y": tr.tolist(), "std": None, "style": "dashed"}]
        b1 = _best(s1)
        if progress:
            progress(.5)
        charts.append({"title": f"MLP — {score_name} vs neurons per hidden layer ({n_layers} layer(s))",
                       "xlabel": "neurons per hidden layer (log scale)", "xlog": True, "series": s1, "score": score_name,
                       "note": note + f" {folds}-fold CV, at most {fast['epochs']} epochs per fit.",
                       "best": {"label": f"{b1[1]} neurons per layer", "score": b1[2],
                                "set": {f"mlp_n{j}": int(b1[1]) for j in range(n_layers)}}})
        if params["solver"] != "L-BFGS":
            tr2, te2, sd2 = _curve(pipe, X, y, "model__learning_rate_init", LR_GRID, cv, scoring)
            s2 = [{"name": "Validation (CV)", "x": LR_GRID, "y": te2.tolist(), "std": sd2.tolist()},
                  {"name": "Training", "x": LR_GRID, "y": tr2.tolist(), "std": None, "style": "dashed"}]
            b2 = _best(s2)
            charts.append({"title": f"MLP — {score_name} vs learning rate", "xlabel": "learning rate (log scale)",
                           "xlog": True, "series": s2, "score": score_name,
                           "note": "Too small: training stalls. Too large: the loss jumps around and never settles.",
                           "best": {"label": f"learning rate = {b2[1]:g}", "score": b2[2], "set": {"mlp_lr": b2[1]}}})
        if progress:
            progress(1.0)
    return charts
