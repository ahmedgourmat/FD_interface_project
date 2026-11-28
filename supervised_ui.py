"""Streamlit interface for the supervised mode: one tab per algorithm with
hyperparameters → tuning diagram → training → metrics, charts, explanation of one prediction and full log."""
from __future__ import annotations

import html

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.tree import export_text, plot_tree

import supervised_models as sm
from ui_helpers import (fmt_num, inject_supervised_css, kpi_cards, panel_title,
                        render_log, section_header, short_label, show_table,
                        style_ax)

# Validated categorical order (blue, orange, aqua, yellow, magenta) — fixed order, never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
_GREY, _INK2 = "#94a3b8", "#475569"
CV_OPTIONS = {"None": 0, "3 folds": 3, "5 folds": 5, "10 folds": 10}


# ───────────────────────────── small helpers ─────────────────────────────
def _d(key, default):
    """Give a widget its default through session state (so 'Use these values' can overwrite it cleanly)."""
    if key not in st.session_state:
        st.session_state[key] = default


def _apply(values: dict):
    for k, v in values.items():
        st.session_state[k] = v


def _show(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _mlp_svg(n_in, hidden, n_out):
    layers = [max(n_in, 1)] + list(hidden) + [max(n_out, 1)]
    W, H, cap, gap = 700, 270, 7, 34
    xs = [70 + i * (W - 140) / (len(layers) - 1) for i in range(len(layers))]
    pos = []
    for x, n in zip(xs, layers):
        shown = min(n, cap)
        pos.append([(x, H / 2 - 12 + (j - (shown - 1) / 2) * gap) for j in range(shown)])
    parts = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img">']
    for a, b in zip(pos[:-1], pos[1:]):
        for (x1, y1) in a:
            for (x2, y2) in b:
                parts.append(f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" stroke="#cbd5e1" stroke-width="1" opacity=".7"/>')
    last = len(layers) - 1
    for li, (pts, n) in enumerate(zip(pos, layers)):
        color = "#3182ce" if li == 0 else ("#38a169" if li == last else "#ed8936")
        for (x, y) in pts:
            parts.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="9" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
        name = "Input" if li == 0 else ("Output" if li == last else f"Hidden {li}")
        parts.append(f'<text x="{pts[0][0]:.0f}" y="{H - 12}" text-anchor="middle" font-size="12" font-weight="600" fill="#475569" font-family="Inter,sans-serif">{name} · {n}</text>')
    parts.append("</svg>")
    return '<div class="dm-net">' + "".join(parts) + "</div>"


def _n_inputs(prep):
    """How many columns the encoded data will have (for the network drawing)."""
    n = 0
    for c in prep.features:
        if prep.kinds[c] == "categorical" and prep.recipe["encoding"].get(c, "onehot") == "onehot":
            n += max(int(prep.data[c].nunique()), 1)
        else:
            n += 1
    return n


# ───────────────────────────── setup ─────────────────────────────
def _setup(prep):
    y = prep.data[prep.target]
    task = sm.detect_task(y)
    with st.expander("Target, features & evaluation", expanded=True):
        n_cls = int(y.nunique())
        chips = [f"Target · {short_label(prep.target, 28)}", f"Task · {task}"]
        if task == "Classification":
            chips.append(f"{n_cls} classes")
        chips.append(f"{len(prep.features)} feature(s)")
        st.markdown("".join(f'<span class="dm-chip">{html.escape(c)}</span>' for c in chips)
                    + f'<span class="dm-chip ok">{len(prep.data):,} rows after pre-processing</span>',
                    unsafe_allow_html=True)
        if task == "Classification" and n_cls <= 12:
            vc = y.astype(str).value_counts()
            bars = "".join(
                f'<div class="dm-bar"><span class="dm-bar-l">{html.escape(short_label(k, 16))}</span>'
                f'<div class="dm-bar-t"><i style="width:{v / vc.max() * 100:.0f}%"></i></div>'
                f'<span class="dm-bar-v">{v}</span></div>' for k, v in vc.items())
            st.markdown(f'<div class="dm-bars"><div class="dm-bars-t">Target distribution</div>{bars}</div>',
                        unsafe_allow_html=True)
        _d("sup_test", 20); _d("sup_seed", 42); _d("sup_cv", "None"); _d("sup_score", "Accuracy")
        if "sup_strat" not in st.session_state:
            st.session_state["sup_strat"] = task == "Classification"
        e1, e2, e3, e4, e5 = st.columns(5)
        e1.slider("Test set size", 10, 50, step=5, format="%d%%", key="sup_test")
        e2.number_input("Random seed", min_value=0, step=1, key="sup_seed")
        e3.selectbox("Cross-validation", list(CV_OPTIONS), key="sup_cv",
                     help="Extra score computed by k-fold CV on the training rows. The diagrams always use CV (5 folds if None).")
        e4.checkbox("Stratified split", disabled=(task == "Regression"), key="sup_strat",
                    help="Keep the class proportions identical in the training and test sets.")
        if task == "Classification":
            e5.selectbox("Score for diagrams & CV", ["Accuracy", "F1 (macro)"], key="sup_score")
        else:
            e5.text_input("Score for diagrams & CV", "R²", disabled=True)
        st.caption("Nothing from the test rows is ever used for fitting, filling, scaling or tuning.")
    settings = {"test_size": st.session_state["sup_test"] / 100, "seed": int(st.session_state["sup_seed"]),
                "cv": CV_OPTIONS[st.session_state["sup_cv"]], "stratify": bool(st.session_state["sup_strat"]),
                "score": st.session_state["sup_score"] if task == "Classification" else "R²"}
    return task, settings


# ───────────────────────────── hyperparameters ─────────────────────────────
def _hyperparams(k, task, prep, n_train):
    if k == "knn":
        _d("knn_k", 5); _d("knn_metric", "Euclidean"); _d("knn_w", "Uniform"); _d("knn_p", 3)
        a, b, c = st.columns(3)
        a.slider("Number of neighbours (k)", 1, 30, key="knn_k")
        metric = b.selectbox("Distance metric", ["Euclidean", "Manhattan", "Minkowski", "Chebyshev", "Cosine"], key="knn_metric")
        c.selectbox("Weighting", ["Uniform", "Distance-based"], key="knn_w")
        p = 2
        if metric == "Minkowski":
            p = st.slider("Minkowski power (p)", 1, 5, key="knn_p")
        return {"k": st.session_state["knn_k"], "metric": metric, "weights": st.session_state["knn_w"], "p": p}

    if k == "nb":
        _d("nb_variant", "Gaussian"); _d("nb_vs", 1e-9); _d("nb_alpha", 1.0); _d("nb_bin", 0.0)
        a, b, c = st.columns(3)
        variant = a.selectbox("Variant", ["Gaussian", "Bernoulli"], key="nb_variant",
                              help="Gaussian: each feature follows a bell curve per class. Bernoulli: each feature is 0/1.")
        if variant == "Gaussian":
            b.select_slider("Variance smoothing", options=sm.VAR_SMOOTHING_GRID, key="nb_vs",
                            format_func=lambda v: f"{v:g}")
            c.caption("Adds a small fraction of the largest variance to every variance, for numerical stability.")
        else:
            b.select_slider("Laplace smoothing (alpha)", options=sm.NB_ALPHA_GRID, key="nb_alpha", format_func=lambda v: f"{v:g}")
            c.number_input("Binarise threshold", step=0.1, key="nb_bin",
                           help="Values above become 1. After z-scoring, 0 means “above average”.")
        return {"variant": variant, "var_smoothing": st.session_state["nb_vs"], "alpha": st.session_state["nb_alpha"],
                "binarize": st.session_state["nb_bin"]}

    if k == "c45":
        _d("c45_depth", 4); _d("c45_sample", 1000)
        a, b, c = st.columns(3)
        a.text_input("Split criterion", "Gain ratio", disabled=True)
        b.slider("Max depth", 1, 15, key="c45_depth")
        c.select_slider("Train on at most (rows)", options=[200, 500, 1000, 2000, 5000, 100000], key="c45_sample",
                        format_func=lambda v: "all" if v == 100000 else f"{v:,}")
        st.caption(f"chefboost is written in pure Python, so it is slow (≈ 5 s for 150 rows × 4 features, ≈ 35 s for "
                   f"570 rows × 30 features at depth 4). Your training set has {n_train:,} rows. Its C4.5 has no "
                   "error-based pruning: limit the depth to control overfitting.")
        return {"max_depth": st.session_state["c45_depth"]}

    if k == "cart":
        crits = ["Gini", "Entropy", "Log loss"] if task == "Classification" else ["Squared error", "Absolute error"]
        if st.session_state.get("cart_crit") not in crits:
            st.session_state["cart_crit"] = crits[0]
        _d("cart_split", "Best"); _d("cart_unl", False); _d("cart_depth", 6); _d("cart_split_n", 2)
        _d("cart_leaf", 1); _d("cart_ccp", 0.0)
        a, b, c = st.columns(3)
        a.selectbox("Split criterion", crits, key="cart_crit")
        b.selectbox("Splitter", ["Best", "Random"], key="cart_split")
        unl = c.checkbox("Unlimited depth", key="cart_unl")
        d, e, f, g = st.columns(4)
        d.slider("Max depth", 1, 30, disabled=unl, key="cart_depth")
        e.slider("Min samples to split", 2, 50, key="cart_split_n")
        f.slider("Min samples per leaf", 1, 50, key="cart_leaf")
        g.slider("Pruning strength (ccp_alpha)", 0.0, 0.1, step=0.005, key="cart_ccp")
        ss = st.session_state
        return {"criterion": ss["cart_crit"], "splitter": ss["cart_split"], "unlimited": unl,
                "max_depth": ss["cart_depth"], "min_split": ss["cart_split_n"], "min_leaf": ss["cart_leaf"],
                "ccp_alpha": ss["cart_ccp"]}

    if k == "reg":
        kinds = sm.REG_KINDS_CLASSIFICATION if task == "Classification" else sm.REG_KINDS_REGRESSION
        if st.session_state.get("reg_kind") not in kinds:
            st.session_state["reg_kind"] = kinds[0]
        _d("reg_alpha", 1.0); _d("reg_l1", 0.5); _d("reg_C", 1.0); _d("reg_int", True); _d("reg_iter", 1000)
        a, b = st.columns([1.2, 2])
        kind = a.selectbox("Model", kinds, key="reg_kind")
        with b:
            if kind in ("Ridge (L2)", "Lasso (L1)", "Elastic Net"):
                st.select_slider("Regularisation strength (alpha)", options=sm.ALPHA_GRID, key="reg_alpha",
                                 format_func=lambda v: f"{v:g}")
                if kind == "Elastic Net":
                    st.slider("L1 ratio", 0.0, 1.0, step=0.05, key="reg_l1")
            elif kind == "Logistic":
                st.select_slider("Inverse regularisation (C)", options=sm.C_GRID, key="reg_C", format_func=lambda v: f"{v:g}")
            else:
                st.caption("Ordinary least squares has no hyperparameter to tune.")
        c, d = st.columns(2)
        c.checkbox("Fit intercept", key="reg_int")
        if kind in ("Lasso (L1)", "Elastic Net", "Logistic"):
            d.slider("Max iterations", 100, 5000, step=100, key="reg_iter")
        if task == "Classification":
            st.caption("Your target is categorical, so this tab uses logistic regression (linear regression would "
                       "treat class labels as numbers).")
        ss = st.session_state
        return {"kind": kind, "alpha": ss["reg_alpha"], "l1_ratio": ss["reg_l1"], "C": ss["reg_C"],
                "intercept": ss["reg_int"], "max_iter": ss["reg_iter"]}

    if k == "mlp":
        _d("mlp_layers", 2); _d("mlp_act", "ReLU"); _d("mlp_solver", "Adam"); _d("mlp_lr", 0.001)
        _d("mlp_epochs", 300); _d("mlp_batch", "auto"); _d("mlp_alpha", 0.0001); _d("mlp_early", n_train >= 1000)
        a, b, c = st.columns(3)
        n_layers = a.slider("Hidden layers", 1, 5, key="mlp_layers")
        b.selectbox("Activation", list(sm.MLP_ACT), key="mlp_act")
        solver = c.selectbox("Solver", list(sm.MLP_SOLVER), key="mlp_solver")
        st.markdown("**Neurons per layer**")
        ncols = st.columns(n_layers)
        hidden = []
        for i in range(n_layers):
            _d(f"mlp_n{i}", 64 if i == 0 else 32)
            hidden.append(ncols[i].number_input(f"Layer {i + 1}", 1, 512, key=f"mlp_n{i}"))
        d, e, f, g = st.columns(4)
        d.select_slider("Learning rate", options=sm.LR_GRID, key="mlp_lr", disabled=solver == "L-BFGS",
                        format_func=lambda v: f"{v:g}")
        e.slider("Max epochs", 50, 1000, step=50, key="mlp_epochs")
        f.selectbox("Batch size", ["auto", 16, 32, 64, 128], key="mlp_batch")
        g.select_slider("L2 penalty (alpha)", options=[0.0, 0.00001, 0.0001, 0.001, 0.01], key="mlp_alpha",
                        format_func=lambda v: f"{v:g}")
        st.checkbox("Early stopping (hold out 10% of the training rows)", key="mlp_early", disabled=solver == "L-BFGS",
                    help="Useful on large datasets. On small ones the 10% hold-out is tiny and stops training too early.")
        n_out = prep.data[prep.target].nunique() if task == "Classification" else 1
        if task == "Classification" and n_out == 2:
            n_out = 1
        st.markdown(_mlp_svg(_n_inputs(prep), hidden, n_out), unsafe_allow_html=True)
        ss = st.session_state
        return {"hidden": hidden, "activation": ss["mlp_act"], "solver": solver, "lr": ss["mlp_lr"],
                "epochs": ss["mlp_epochs"], "batch": ss["mlp_batch"], "alpha": ss["mlp_alpha"], "early": ss["mlp_early"]}


TUNE_HELP = {
    "knn": "Each line is a distance metric; the x-axis is k. Small k follows noise (overfitting), large k blurs the "
           "classes (underfitting). Pick the peak.",
    "nb": "Naive Bayes has almost nothing to tune: the curves show how much the smoothing matters on your data "
          "and whether Gaussian or Bernoulli fits it better.",
    "c45": "Deeper trees fit the training rows better and better, but past some depth the validation score stops "
           "improving or drops — that's where to stop.",
    "cart": "Same idea as C4.5, with both split criteria side by side.",
    "reg": "Regularisation shrinks the coefficients. Too little → overfitting, too much → every coefficient goes "
           "to zero and the model underfits.",
    "mlp": "Network size and learning rate are the two settings that matter most. This runs several small networks, "
           "so it can take up to a minute.",
}


# ───────────────────────────── charts ─────────────────────────────
def _plot_curve(ch):
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    solid_colors, slot = {}, 0
    for s in ch["series"]:
        if not s.get("reference") and s.get("style") != "dashed":
            solid_colors[s["name"]] = SERIES[slot % len(SERIES)]
            slot += 1
    ends = []
    for s in ch["series"]:
        x, y = np.asarray(s["x"], dtype=float), np.asarray(s["y"], dtype=float)
        if s.get("reference"):
            ax.plot(x, y, color=_GREY, lw=2, ls=":", label=s["name"])
            continue
        if s.get("style") == "dashed":
            base = next((n for n in solid_colors if s["name"].startswith(n)), None)
            color = solid_colors.get(base) or SERIES[slot % len(SERIES)]
            if base is None:
                slot += 1
            ax.plot(x, y, color=color, lw=1.6, ls="--", alpha=.85, label=s["name"])
        else:
            color = solid_colors[s["name"]]
            ax.plot(x, y, color=color, lw=2, marker="o", ms=4, label=s["name"])
            if s.get("std") is not None:
                sd = np.asarray(s["std"], dtype=float)
                ax.fill_between(x, y - sd, y + sd, color=color, alpha=.10, lw=0)
        ends.append([x[-1], y[-1], s["name"], color])
    best = ch.get("best") or {}
    b_set = best.get("set", {})
    # mark the best point on the series it came from
    for s in ch["series"]:
        if s.get("reference") or s.get("style") == "dashed":
            continue
        ys = np.asarray(s["y"], dtype=float)
        j = int(np.nanargmax(ys))
        if best.get("score") is not None and abs(ys[j] - best["score"]) < 1e-12:
            ax.scatter([s["x"][j]], [ys[j]], s=150, marker="*", color=solid_colors[s["name"]], edgecolor="white",
                       linewidth=1.5, zorder=5)
            ax.annotate(f"best {ys[j]:.3f}", (s["x"][j], ys[j]), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=8, color=_INK2)
            break
    if ch["xlog"]:
        ax.set_xscale("log")
    ax.set_xlabel(ch["xlabel"], fontsize=8.5, color=_INK2)
    ax.set_ylabel(ch["score"], fontsize=8.5, color=_INK2)
    ax.grid(alpha=.25, lw=.6)
    # direct labels at the right end (≤ 4 series), nudged apart so they don't collide
    if 2 <= len(ends) <= 4:
        lo, hi = ax.get_ylim()
        gap = (hi - lo) * 0.06
        ends.sort(key=lambda e: e[1])
        for a, b in zip(ends, ends[1:]):
            if b[1] - a[1] < gap:
                b[1] = a[1] + gap
        for x_, y_, name, color in ends:
            ax.annotate(short_label(name, 18), (x_, y_), textcoords="offset points", xytext=(6, 0), va="center",
                        fontsize=7.5, color=_INK2, annotation_clip=False)
        ax.margins(x=0.12)
    if len(ch["series"]) >= 2:
        ax.legend(fontsize=7.5, frameon=False, loc="best")
    style_ax(ax, ch["title"], 9.5)
    _show(fig)
    return b_set


def _confusion_plot(r):
    labels = r["labels"]
    cm = sm.confusion(r["y_te"], r["y_pred"], labels)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(6.2, min(5.6, 2.8 + 0.25 * n)))
    ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.grid(False)
    ticks = [short_label(l, 12) for l in labels]
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(ticks, rotation=35 if n > 3 else 0, ha="right" if n > 3 else "center", fontsize=7.5)
    ax.set_yticklabels(ticks, fontsize=7.5)
    ax.set_xlabel("Predicted", fontsize=8.5, color=_INK2); ax.set_ylabel("Actual", fontsize=8.5, color=_INK2)
    if n <= 15:
        mx = cm.max() or 1
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if cm[i, j] > mx * .55 else "#0f172a")
    style_ax(ax, "Confusion matrix (test rows)", 9.5)
    ax.grid(False)
    ax.set_facecolor("#ffffff")
    _show(fig)


def _pred_vs_actual(r):
    y, p = np.asarray(r["y_te"], dtype=float), np.asarray(r["y_pred"], dtype=float)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.scatter(y, p, s=14, color=SERIES[0], alpha=.65, edgecolor="white", linewidth=.4)
    lo, hi = float(min(y.min(), p.min())), float(max(y.max(), p.max()))
    ax.plot([lo, hi], [lo, hi], color=_GREY, ls="--", lw=1.2)
    ax.annotate("perfect prediction", (hi, hi), textcoords="offset points", xytext=(-4, -12), ha="right", fontsize=7.5, color=_INK2)
    ax.set_xlabel("Actual", fontsize=8.5, color=_INK2); ax.set_ylabel("Predicted", fontsize=8.5, color=_INK2)
    style_ax(ax, "Predicted vs actual (test rows)", 9.5)
    _show(fig)


def _hbars(values: pd.Series, title, xlabel, diverging=False):
    values = values.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.2, max(2.6, 0.32 * len(values) + 1.1)))
    colors = [SERIES[0] if (v >= 0 or not diverging) else SERIES[1] for v in values.values]
    ax.barh(range(len(values)), values.values, color=colors, height=.62)
    ax.set_yticks(range(len(values)))
    ax.set_yticklabels([short_label(i, 22) for i in values.index], fontsize=7.5)
    if diverging:
        ax.axvline(0, color=_GREY, lw=1)
    ax.set_xlabel(xlabel, fontsize=8.5, color=_INK2)
    style_ax(ax, title, 9.5)
    _show(fig)


def _generic_panel(r):
    if r["task"] == "Classification":
        rep = sm.per_class_report(r["y_te"], r["y_pred"], r["labels"])
        if len(rep) <= 15:
            _hbars(rep.set_index("Class")["F1"], "F1-score per class (test rows)", "F1")
        else:
            panel_title("Per-class scores")
            show_table(rep)
    else:
        res = np.asarray(r["y_pred"], dtype=float) - np.asarray(r["y_te"], dtype=float)
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        ax.hist(res, bins=min(30, max(8, int(np.sqrt(len(res))))), color=SERIES[0], edgecolor="white", linewidth=.5)
        ax.axvline(0, color=_GREY, ls="--", lw=1.2)
        ax.set_xlabel("prediction − actual", fontsize=8.5, color=_INK2)
        style_ax(ax, "Residuals (test rows)", 9.5)
        _show(fig)


def _algo_panel(r):
    key, model = r["key"], r["pipe"].named_steps["model"]
    names = sm._feature_names(r["pipe"]) or []
    if key == "cart":
        imp = pd.Series(model.feature_importances_, index=names).sort_values(ascending=False).head(12)
        _hbars(imp[imp > 0] if (imp > 0).any() else imp, "Feature importance (impurity decrease)", "importance")
    elif key == "c45" and model.importance_ is not None and len(model.importance_):
        imp = model.importance_.set_index("feature")["importance"].head(12)
        _hbars(imp, "Feature importance (chefboost)", "importance")
    elif key == "reg":
        coef = np.atleast_2d(model.coef_)
        k = 0
        title = "Coefficients"
        if coef.shape[0] > 1:
            title = f"Coefficients for class “{short_label(model.classes_[0], 14)}”"
        s = pd.Series(coef[k], index=names)
        s = s.reindex(s.abs().sort_values(ascending=False).index).head(15)
        _hbars(s, title + " (largest |value|)", "coefficient (blue + / orange −)", diverging=True)
    elif key == "mlp" and getattr(model, "loss_curve_", None) is not None:
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        ax.plot(range(1, len(model.loss_curve_) + 1), model.loss_curve_, color=SERIES[0], lw=2)
        ax.set_xlabel("epoch", fontsize=8.5, color=_INK2); ax.set_ylabel("training loss", fontsize=8.5, color=_INK2)
        style_ax(ax, "Training loss per epoch", 9.5)
        _show(fig)
        if getattr(model, "validation_scores_", None):
            fig, ax = plt.subplots(figsize=(6.2, 2.8))
            ax.plot(range(1, len(model.validation_scores_) + 1), model.validation_scores_, color=SERIES[1], lw=2)
            ax.set_xlabel("epoch", fontsize=8.5, color=_INK2); ax.set_ylabel("score", fontsize=8.5, color=_INK2)
            style_ax(ax, "Early-stopping validation score per epoch", 9.5)
            _show(fig)
    else:
        _generic_panel(r)


def _knn_plot(r, ex):
    Xt, xq, nb, y_tr = ex["Xt_tr"], ex["xq"], ex["neighbours"], ex["y_tr"]
    if Xt.shape[1] < 2:
        return
    pca = PCA(n_components=2, random_state=0).fit(Xt)
    P, q = pca.transform(Xt), pca.transform(xq.reshape(1, -1))[0]
    rng = np.random.default_rng(0)
    show = np.arange(len(P)) if len(P) <= 2500 else np.unique(np.r_[rng.choice(len(P), 2500, replace=False), nb])
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    if r["task"] == "Classification":
        counts = pd.Series(y_tr).value_counts()
        top = list(counts.index[:3])
        for c_i, cls in enumerate(top):
            m = show[np.asarray(y_tr)[show] == cls]
            ax.scatter(P[m, 0], P[m, 1], s=10, color=SERIES[c_i], alpha=.45, label=short_label(cls, 14), lw=0)
        rest = show[~np.isin(np.asarray(y_tr)[show], top)]
        if len(rest):
            ax.scatter(P[rest, 0], P[rest, 1], s=10, color=_GREY, alpha=.4, label="other classes", lw=0)
    else:
        sc = ax.scatter(P[show, 0], P[show, 1], s=10, c=np.asarray(y_tr, dtype=float)[show], cmap="Blues", alpha=.6, lw=0)
        fig.colorbar(sc, ax=ax, shrink=.8).ax.tick_params(labelsize=7)
    ax.scatter(P[nb, 0], P[nb, 1], s=70, facecolor="none", edgecolor="#0f172a", lw=1.4, label=f"{len(nb)} nearest")
    for j in nb:
        ax.plot([q[0], P[j, 0]], [q[1], P[j, 1]], color="#0f172a", lw=.6, alpha=.35)
    ax.scatter([q[0]], [q[1]], s=180, marker="*", color="#0f172a", edgecolor="white", lw=1.2, zorder=5, label="test row")
    ax.legend(fontsize=7.5, frameon=False, loc="best")
    style_ax(ax, "Training rows projected on 2 principal components", 9.5)
    _show(fig)
    st.caption("PCA squeezes all inputs into 2 dimensions, so the circled neighbours may not look like the closest "
               "points on screen — the distances in the table are the real ones.")


# ───────────────────────────── results ─────────────────────────────
def _results(r, params, fp):
    task, key = r["task"], r["key"]
    if r["fp"] != fp:
        st.warning("These results come from different data or split settings — train again to refresh them.")
    elif r["params"] != params:
        st.caption("You changed the hyperparameters since this training — click Train to update the results.")
    sub_tr = {k: f"train {fmt_num(v, 3)}" for k, v in r["metrics_train"].items()}
    kpi_cards([(k, fmt_num(v, 3), sub_tr[k]) for k, v in r["metrics"].items()])
    chips = [f"fitted in {r['fit_time']:.3f} s", f"{len(r['X_tr']):,} train / {len(r['X_te']):,} test rows"]
    if r["cv"]:
        chips.append(f"{r['cv']['folds']}-fold CV {r['cv']['metric']} {r['cv']['mean']:.3f} ± {r['cv']['std']:.3f}")
    st.markdown("".join(f'<span class="dm-chip">{html.escape(c)}</span>' for c in chips), unsafe_allow_html=True)
    for n in r["notes"]:
        st.caption(f"⚠ {n}")

    c1, c2 = st.columns(2)
    with c1:
        _confusion_plot(r) if task == "Classification" else _pred_vs_actual(r)
    with c2:
        _algo_panel(r)

    model = r["pipe"].named_steps["model"]
    if key == "c45":
        with st.expander("Rules generated by chefboost (C4.5)", expanded=False):
            st.code(model.readable_rules(), language="python")
    if key == "cart":
        names = sm._feature_names(r["pipe"])
        with st.expander("Tree drawing & rules", expanded=False):
            fig, ax = plt.subplots(figsize=(11, 4.6))
            plot_tree(model, max_depth=3, feature_names=names, class_names=[str(c) for c in getattr(model, "classes_", [])] or None,
                      filled=True, impurity=False, proportion=True, rounded=True, fontsize=7, ax=ax)
            _show(fig)
            st.caption("Only the first 3 levels are drawn. The full rules:")
            st.code(export_text(model, feature_names=names, max_depth=8, decimals=3), language="text")
    if task == "Classification":
        with st.expander("Scores per class", expanded=False):
            show_table(sm.per_class_report(r["y_te"], r["y_pred"], r["labels"]))

    # explanation of a single prediction
    st.markdown('<div class="dm-subhead">How the model made one prediction</div>', unsafe_allow_html=True)
    n_te = len(r["X_te"])
    wrong = [i for i in range(n_te) if str(r["y_pred"][i]) != str(r["y_te"].iloc[i])] if task == "Classification" else []
    a, b = st.columns([1, 3])
    idx = a.number_input("Test row", 0, n_te - 1, 0, key=f"exp_{key}_{n_te}")
    if wrong:
        b.caption("Wrongly predicted test rows: " + ", ".join(map(str, wrong[:20])) + ("…" if len(wrong) > 20 else ""))
    try:
        ex = sm.explain(r, int(idx))
        e1, e2 = st.columns([1.15, 1]) if (ex["table"] is not None or key == "knn") else (st.container(), None)
        with e1:
            render_log(ex["lines"], height=360)
        if e2 is not None:
            with e2:
                if ex["table"] is not None:
                    show_table(ex["table"])
        if ex.get("table2") is not None:
            show_table(ex["table2"])
        if key == "knn":
            kc, _ = st.columns([1.7, 1])
            with kc:
                _knn_plot(r, ex["extra"])
    except Exception as e:  # never break the page for an explanation
        st.info(f"No explanation available for this row ({e}).")

    st.markdown('<div class="dm-subhead">Training log</div>', unsafe_allow_html=True)
    render_log(r["log"])


# ───────────────────────────── tabs ─────────────────────────────
def _algo_tab(algo, prep, task, settings, fp):
    k = algo["key"]
    best = "".join(f'<span class="dm-chip">{b}</span>' for b in algo["best"])
    st.markdown(
        f'<div class="dm-algo"><div class="dm-algo-top"><span class="dm-chip warn">{algo["tag"]}</span>'
        f'<span class="dm-chip ok">{algo["tasks"]}</span></div><div class="dm-algo-desc">{algo["desc"]}</div>'
        f'<div class="dm-algo-best"><span>Best for</span>{best}</div></div>', unsafe_allow_html=True)
    if k in sm.CLASSIFICATION_ONLY and task == "Regression":
        st.warning(f"{algo['name']} only handles classification and your target is continuous. Use k-NN, CART, "
                   "Regression or MLP — or turn the target into classes in “Target & data types”.")
        return

    n_train = int(len(prep.data) * (1 - settings["test_size"]))
    with st.expander("Hyperparameters", expanded=True):
        params = _hyperparams(k, task, prep, n_train)

    with st.expander("Help me choose the hyperparameters (diagram)", expanded=True):
        st.caption(TUNE_HELP[k])
        if st.button("Compute the diagram", key=f"tune_btn_{k}"):
            bar = st.progress(0.0, text="Cross-validating on the training rows…")
            try:
                charts = sm.tune(k, params, task, prep, settings, progress=lambda f: bar.progress(min(float(f), 1.0)))
                st.session_state[f"tune_{k}"] = {"fp": fp, "charts": charts}
            except Exception as e:
                st.error(f"Could not compute the diagram: {e}")
            bar.empty()
        t = st.session_state.get(f"tune_{k}")
        if t:
            if t["fp"] != fp:
                st.caption("⚠ Computed with different data or split settings — recompute to refresh.")
            for i, ch in enumerate(t["charts"]):
                g1, g2 = st.columns([2.3, 1], gap="large")
                with g1:
                    _plot_curve(ch)
                with g2:
                    b = ch["best"]
                    score = f" → {ch['score']} {b['score']:.3f}" if b.get("score") is not None else ""
                    st.markdown(f'<div class="dm-best">Best: <b>{html.escape(b["label"])}</b>{html.escape(score)}</div>',
                                unsafe_allow_html=True)
                    st.button("Use these values", key=f"use_{k}_{i}", on_click=_apply, args=(b["set"],),
                              width="stretch", help="Copies the best values into the hyperparameters above.")
                    st.caption(ch["note"])

    if st.button(f"Train {algo['name']}", key=f"run_{k}", type="primary"):
        with st.spinner(f"Training {algo['name']}…"):
            try:
                r = sm.train_model(k, params, task, prep, dict(settings, c45_sample=st.session_state.get("c45_sample")))
                r["fp"] = fp
                st.session_state.setdefault("sup_results", {})[k] = r
            except Exception as e:
                st.error(f"Training failed: {e}")

    st.markdown('<div class="dm-subhead">Results</div>', unsafe_allow_html=True)
    r = st.session_state.get("sup_results", {}).get(k)
    if r is None:
        st.markdown('<div class="dm-panel"><b>No model trained yet</b><span>Set the hyperparameters and click '
                    f'“Train {algo["name"]}”</span></div>', unsafe_allow_html=True)
    else:
        _results(r, params, fp)


def _comparison(task, fp):
    st.markdown('<div class="dm-subhead">Model comparison</div>', unsafe_allow_html=True)
    results = [r for r in st.session_state.get("sup_results", {}).values() if r["fp"] == fp and r["task"] == task]
    if not results:
        st.caption("Train at least one model to compare them here (same data and split for all).")
        return
    main = sm.MAIN_METRIC[task]
    rows = []
    for r in results:
        row = {"Algorithm": r["name"], **{k: round(v, 4) for k, v in r["metrics"].items()},
               f"Train {main}": round(r["metrics_train"][main], 4),
               "CV": f"{r['cv']['mean']:.3f} ± {r['cv']['std']:.3f}" if r["cv"] else "—",
               "Time (s)": round(r["fit_time"], 2)}
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(main, ascending=False).reset_index(drop=True)
    c1, c2 = st.columns([1.4, 1])
    with c1:
        show_table(table)
        best = table.iloc[0]
        st.success(f"Best on the test rows: **{best['Algorithm']}** ({main} {best[main]:.3f}).")
    with c2:
        _hbars(table.set_index("Algorithm")[main], f"{main} on the test rows", main)


# ───────────────────────────── entry point ─────────────────────────────
def render_supervised(prep, step_no=4):
    inject_supervised_css()
    section_header("Supervised learning",
                   "Tune an algorithm, train it, and see step by step how it reached its predictions.",
                   step_no, "sec-model")
    task, settings = _setup(prep)
    fp = f"{prep.sig}|{settings['test_size']}|{settings['seed']}|{settings['stratify']}|{settings['cv']}|{settings['score']}"
    tabs = st.tabs([a["name"] for a in sm.ALGOS])
    for tab, algo in zip(tabs, sm.ALGOS):
        with tab:
            _algo_tab(algo, prep, task, settings, fp)
    _comparison(task, fp)
