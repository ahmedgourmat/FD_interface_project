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
                        pill_tabs, render_log, section_header, short_label, show_table,
                        style_ax)


# Validated categorical order (blue, orange, aqua, yellow, magenta) — fixed order, never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
_GREY, _INK2 = "#94a3b8", "#475569"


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
    if st.session_state.get("tgt_type") == "Continuous (numeric)" and pd.api.types.is_numeric_dtype(y):
        task = "Regression"  # the user explicitly chose a continuous target
    with st.expander("Target and evaluation", expanded=True):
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
        _d("sup_test", 20); _d("sup_score", "Accuracy")
        e1, e2 = st.columns(2)
        e1.slider("Share of data kept for testing", 10, 50, step=5, format="%d%%", key="sup_test",
                  help="The test data is a part of your dataset that is set aside. The model never sees it while "
                       "learning, so its score on it shows how well the model works on new data.")
        if task == "Classification":
            e2.selectbox("Score used in the diagrams", ["Accuracy", "F1 (macro)"], key="sup_score")
        else:
            e2.text_input("Score used in the diagrams", "R²", disabled=True)
        st.caption("The test data is never used for training, filling, scaling or tuning.")
    settings = {"test_size": st.session_state["sup_test"] / 100, "seed": 42, "cv": 0,
                "stratify": task == "Classification",
                "score": st.session_state["sup_score"] if task == "Classification" else "R²"}
    return task, settings


# ───────────────────────────── hyperparameters ─────────────────────────────
def _hyperparams(k, task, prep, n_train):
    if k == "knn":
        _d("knn_k", 5); _d("knn_metric", "Euclidean"); _d("knn_p", 3)
        a, b = st.columns(2)
        a.slider("Number of neighbours (k)", 1, 30, key="knn_k")
        metric = b.selectbox("Distance metric", ["Euclidean", "Manhattan", "Minkowski", "Chebyshev", "Cosine"], key="knn_metric")
        p = 2
        if metric == "Minkowski":
            p = st.slider("Minkowski power (p)", 1, 5, key="knn_p")
        return {"k": st.session_state["knn_k"], "metric": metric, "p": p}

    if k == "nb":
        _d("nb_variant", "Gaussian"); _d("nb_vs", 1e-9); _d("nb_alpha", 1.0); _d("nb_bin", 0.0)
        a, b = st.columns([1, 2])
        variant = a.selectbox("Variant", ["Gaussian", "Bernoulli", "Categorical"], key="nb_variant")
        b.caption({"Gaussian": "For numeric features: each feature follows a bell curve within each class.",
                   "Bernoulli": "For yes/no (0/1) features.",
                   "Categorical": "For features with a few distinct values. Numbers with many values are cut into 5 groups."}[variant])
        # smoothing is set automatically (default values, or the best ones found by "Find the best settings")
        return {"variant": variant, "var_smoothing": st.session_state["nb_vs"], "alpha": st.session_state["nb_alpha"],
                "binarize": st.session_state["nb_bin"]}

    if k == "c45":
        _d("c45_depth", 4)
        a, b = st.columns(2)
        a.text_input("Split criterion", "Gain ratio", disabled=True)
        b.slider("Max depth", 1, 15, key="c45_depth")
        st.caption("C4.5 has no pruning, so limit the depth to control overfitting.")
        return {"max_depth": st.session_state["c45_depth"]}

    if k == "cart":
        crits = ["Gini", "Entropy", "Log loss"] if task == "Classification" else ["Squared error", "Absolute error"]
        if st.session_state.get("cart_crit") not in crits:
            st.session_state["cart_crit"] = crits[0]
        _d("cart_unl", False); _d("cart_depth", 6); _d("cart_split_n", 2)
        _d("cart_leaf", 1); _d("cart_ccp", 0.0)
        a, c = st.columns(2)
        a.selectbox("Split criterion", crits, key="cart_crit")
        unl = c.checkbox("Unlimited depth", key="cart_unl")
        d, e, f, g = st.columns(4)
        d.slider("Max depth", 1, 30, disabled=unl, key="cart_depth")
        e.slider("Min samples to split", 2, 50, key="cart_split_n")
        f.slider("Min samples per leaf", 1, 50, key="cart_leaf")
        g.slider("Pruning strength", 0.0, 0.1, step=0.005, key="cart_ccp")
        ss = st.session_state
        return {"criterion": ss["cart_crit"], "unlimited": unl,
                "max_depth": ss["cart_depth"], "min_split": ss["cart_split_n"], "min_leaf": ss["cart_leaf"],
                "ccp_alpha": ss["cart_ccp"]}

    if k == "reg":
        numeric = [c for c in prep.features if prep.kinds[c] == "numeric"]
        _d("reg_kind", sm.REG_KINDS[0])
        kind = st.selectbox("Type", sm.REG_KINDS, key="reg_kind",
                            help="Multiple: uses all the features. Simple: uses one feature only.")
        feature = None
        if kind == "Simple linear regression":
            if not numeric:
                st.warning("Simple regression needs a numeric feature and none is available. Using all features instead.")
                return {"kind": sm.REG_KINDS[0], "feature": None}
            feat_opts = numeric + [sm.PCA_FEATURE]
            if st.session_state.get("reg_feat") not in feat_opts:
                st.session_state["reg_feat"] = numeric[0]
            feature = st.selectbox("Feature", feat_opts, key="reg_feat",
                                   format_func=lambda c: c if c == sm.PCA_FEATURE else short_label(c, 40))
            if feature == sm.PCA_FEATURE:
                st.caption(f"Reduces the {len(prep.features)} selected feature(s) to one principal component (PC1), "
                           "then fits y = b₀ + b₁·PC1. PCA is learned on the training rows only.")
            else:
                st.caption("Fits a line: y = b₀ + b₁·x, using this feature only.")
        else:
            st.caption("Uses every feature: y = b₀ + b₁·x₁ + b₂·x₂ + …")
        return {"kind": kind, "feature": feature}

    if k == "mlp":
        _d("mlp_layers", 2); _d("mlp_act", "ReLU"); _d("mlp_solver", "Adam"); _d("mlp_lr", 0.001)
        _d("mlp_epochs", 300); _d("mlp_alpha", 0.0001); _d("mlp_early", n_train >= 1000)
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
        d, e, g = st.columns(3)
        d.select_slider("Learning rate", options=sm.LR_GRID, key="mlp_lr", disabled=solver == "L-BFGS",
                        format_func=lambda v: f"{v:g}")
        e.slider("Max epochs", 50, 1000, step=50, key="mlp_epochs")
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
                "epochs": ss["mlp_epochs"], "batch": "auto", "alpha": ss["mlp_alpha"], "early": ss["mlp_early"]}


TUNE_HELP = {
    "knn": "Each line is a distance metric and the x-axis is k. A small k follows noise (overfitting) and a large k blurs the "
           "classes (underfitting). Pick the peak.",
    "nb": "Each chart is one version of Naive Bayes. The best version and smoothing value for your data are picked "
          "for you.",
    "c45": "Deeper trees fit the training rows better, but past a certain depth the validation score stops "
           "improving or drops. Stop there.",
    "cart": "Same idea as C4.5, with both split criteria side by side.",
    "reg": "Regularisation shrinks the coefficients. Too little leads to overfitting. Too much pushes every coefficient "
           "to zero and the model underfits.",
    "mlp": "Network size and learning rate matter most. This trains several small networks, "
           "so it can take a while.",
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
    style_ax(ax, "Confusion matrix (test data)", 9.5)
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
    style_ax(ax, "Predicted vs actual (test data)", 9.5)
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
            _hbars(rep.set_index("Class")["F1"], "F1-score per class (test data)", "F1")
        else:
            panel_title("Per-class scores")
            show_table(rep)
    else:
        res = np.asarray(r["y_pred"], dtype=float) - np.asarray(r["y_te"], dtype=float)
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        ax.hist(res, bins=min(30, max(8, int(np.sqrt(len(res))))), color=SERIES[0], edgecolor="white", linewidth=.5)
        ax.axvline(0, color=_GREY, ls="--", lw=1.2)
        ax.set_xlabel("prediction − actual", fontsize=8.5, color=_INK2)
        style_ax(ax, "Residuals (test data)", 9.5)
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


def _results(r, params, fp):
    task, key = r["task"], r["key"]
    if r["fp"] != fp:
        st.warning("These results use different data or split settings. Train again to refresh them.")
    elif r["params"] != params:
        st.caption("You changed the hyperparameters since training. Click Train to update the results.")
    sub_tr = {k: f"train {fmt_num(v, 3)}" for k, v in r["metrics_train"].items()}
    kpi_cards([(k, fmt_num(v, 3), sub_tr[k]) for k, v in r["metrics"].items()])
    chips = [f"{len(r['X_tr']):,} training rows", f"{len(r['X_te']):,} test examples"]
    st.markdown("".join(f'<span class="dm-chip">{html.escape(c)}</span>' for c in chips), unsafe_allow_html=True)
    for n in r["notes"]:
        st.caption(n)

    c1, c2 = st.columns(2)
    with c1:
        if r.get("binary_reg"):
            _confusion_plot({**r, "y_te": r["y_cls_te"], "y_pred": r["y_cls_pred"]})
        elif task == "Classification":
            _confusion_plot(r)
        else:
            _pred_vs_actual(r)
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

    st.markdown('<div class="dm-subhead">Training log</div>', unsafe_allow_html=True)
    render_log(r["log"])


# ───────────────────────────── tabs ─────────────────────────────
def _make_target_numeric():
    st.session_state["tgt_type"] = "Continuous (numeric)"      # same choice as Target & data types → Target type


def _algo_tab(algo, prep, task, settings, fp):
    k = algo["key"]
    best = "".join(f'<span class="dm-chip">{b}</span>' for b in algo["best"])
    st.markdown(
        f'<div class="dm-algo"><div class="dm-algo-top"><span class="dm-chip warn">{algo["tag"]}</span>'
        f'<span class="dm-chip ok">{algo["tasks"]}</span></div><div class="dm-algo-desc">{algo["desc"]}</div>'
        f'<div class="dm-algo-best"><span>Best for</span>{best}</div></div>', unsafe_allow_html=True)
    if k in sm.CLASSIFICATION_ONLY and task == "Regression":
        st.warning(f"{algo['name']} only handles classification and your target is continuous. Use k-NN, CART, "
                   "Linear regression or MLP, or turn the target into classes in “Target & data types”.")
        return

    if k in sm.REGRESSION_ONLY and task == "Classification":
        _y = prep.data[prep.target]
        if pd.api.types.is_numeric_dtype(_y) and not pd.api.types.is_bool_dtype(_y):
            # numeric target with few values (e.g. a 0/1 target from "Binary (0/1)"): linear regression works on the numbers
            task = "Regression"
            settings = {**settings, "score": "R²", "binary_reg": True}   # same split as the classifiers; fp stays the same
            st.info(f"{algo['name']} uses your numeric target ({_y.nunique()} distinct values, e.g. 0/1) as numbers. "
                    "Accuracy, Precision, Recall and F1 are computed from its predictions (class 1 when the prediction "
                    "is ≥ 0.5), so it appears in the comparison table with the other models.")
        else:
            st.warning(f"{algo['name']} needs a numeric target, but yours is categorical. Use k-NN, Naive Bayes, "
                       "C4.5, CART or MLP, or make the target numeric.")
            st.button("Make the target numeric", key=f"mk_num_{k}", type="primary", on_click=_make_target_numeric,
                      help="Text labels are converted to numbers (0, 1, 2…, alphabetical order). "
                           "Same as Target & data types → Target variable → Target type → Continuous (numeric).")
            st.markdown("Or change it yourself in [Target & data types](#sec-target) → *Target variable* "
                        "(target) or *Column types* (features).")
            return

    pending = st.session_state.pop(f"pending_{k}", None)      # best values found by the last search
    if pending:
        _apply(pending)

    n_train = int(len(prep.data) * (1 - settings["test_size"]))
    with st.expander("Hyperparameters", expanded=True):
        params = _hyperparams(k, task, prep, n_train)

    if k != "reg":
        with st.expander("Find good hyperparameters", expanded=True):
            st.caption(TUNE_HELP[k])
            if st.button("Find the best settings", key=f"tune_btn_{k}",
                         help="Tests many values on the training data and fills in the best ones above."):
                bar = st.progress(0.0, text="Testing different values on the training data…")
                try:
                    charts = sm.tune(k, params, task, prep, settings, progress=lambda f: bar.progress(min(float(f), 1.0)))
                    st.session_state[f"tune_{k}"] = {"fp": fp, "charts": charts}
                    if k == "nb":      # the charts are alternatives: keep the best one
                        pick = [max(charts, key=lambda c: c["best"]["score"])]
                    else:              # the charts tune different settings: keep them all
                        pick = charts
                    st.session_state[f"pending_{k}"] = {key_: v for c in pick for key_, v in c["best"]["set"].items()}
                    bar.empty()
                    st.rerun()
                except Exception as e:
                    bar.empty()
                    st.error(f"Could not compute the diagram: {e}")
            t = st.session_state.get(f"tune_{k}")
            if t:
                if t["fp"] != fp:
                    st.caption("Computed with different data or split settings. Run it again to refresh.")
                else:
                    st.caption("The best values have been filled in above.")
                for ch in t["charts"]:
                    g1, g2 = st.columns([2.3, 1], gap="large")
                    with g1:
                        _plot_curve(ch)
                    with g2:
                        b = ch["best"]
                        score = f": {ch['score']} {b['score']:.3f}" if b.get("score") is not None else ""
                        st.markdown(f'<div class="dm-best">Best: <b>{html.escape(b["label"])}</b>{html.escape(score)}</div>',
                                    unsafe_allow_html=True)
                        st.caption(ch["note"])

    if st.button(f"Train {algo['name']}", key=f"run_{k}", type="primary"):
        with st.spinner(f"Training {algo['name']}…"):
            try:
                r = sm.train_model(k, params, task, prep, settings)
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
    results = [r for r in st.session_state.get("sup_results", {}).values() if r["fp"] == fp]
    if not results:
        st.caption("Train at least one model to compare results here. All models use the same data and split.")
        return
    order = ["Accuracy", "Precision", "Recall", "F1-score", "R²", "MAE", "MSE", "RMSE"]
    rows = []
    for r in results:
        m, mt = r["metrics"], r["metrics_train"]
        row = {"Algorithm": r["name"]}
        row.update({k: (round(m[k], 4) if k in m else np.nan) for k in order})
        row["Train Accuracy"] = round(mt["Accuracy"], 4) if "Accuracy" in mt else np.nan
        row["Train R²"] = round(mt["R²"], 4) if "R²" in mt else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    table = table.loc[:, table.notna().any()]            # drop columns no model has (shown as — when only some do)
    main = "Accuracy" if "Accuracy" in table.columns else "R²"
    table = table.sort_values(main, ascending=False, na_position="last").reset_index(drop=True)
    c1, c2 = st.columns([1.4, 1])
    with c1:
        show_table(table)
        best = table.iloc[0]
        st.success(f"Best on the test data: **{best['Algorithm']}** ({main} {best[main]:.3f}).")
        if main == "Accuracy" and table["Accuracy"].isna().any():
            st.caption("A dash means the score does not apply to that model.")
    with c2:
        _hbars(table.dropna(subset=[main]).set_index("Algorithm")[main], f"{main} on the test data", main)


# ───────────────────────────── entry point ─────────────────────────────
def render_supervised(prep, step_no=4):
    inject_supervised_css()
    section_header("Supervised learning",
                   "Choose an algorithm, adjust its settings, train it, and see how it makes predictions.",
                   step_no, "sec-model")
    task, settings = _setup(prep)
    fp = f"{prep.sig}|{settings['test_size']}|{settings['seed']}|{settings['stratify']}|{settings['cv']}|{settings['score']}"
    tabs = pill_tabs([a["name"] for a in sm.ALGOS], "algo_tabs")
    for tab, algo in zip(tabs, sm.ALGOS):
        with tab:
            _algo_tab(algo, prep, task, settings, fp)
    _comparison(task, fp)

__version__ = "7"