"""Guided, step-by-step pre-processing pipeline for the supervised mode.

The user walks through six steps and validates each one before the next unlocks:

    Columns → Duplicates → Missing values → Encoding → Normalisation → Summary

Every decision is stored in a *recipe* (a plain dict). The recipe is used twice:

* **Preview** – applied to the whole dataset so the user can see what each step does.
* **Training** – ``build_preprocessor`` turns the recipe into a scikit-learn
  ``ColumnTransformer`` that is fitted on the *training split only* (no data leakage).

Row-level operations that need no statistics (dropping columns, removing duplicates,
dropping rows with missing values) are safe to run before the split and are applied
by ``apply_row_ops``.
"""
from __future__ import annotations

import copy
import hashlib
import html
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder,
                                   RobustScaler, StandardScaler)

from ui_helpers import (fmt_num, inject_supervised_css, panel_title, render_log,
                        section_header, short_label, show_table, stat_cards, style_ax)

# ───────────────────────────── vocabulary ─────────────────────────────
STEPS = [
    ("columns", "Columns"),
    ("duplicates", "Duplicates"),
    ("missing", "Missing values"),
    ("encoding", "Encoding"),
    ("scaling", "Normalisation"),
    ("summary", "Summary"),
]
STEP_INDEX = {k: i for i, (k, _) in enumerate(STEPS)}

# Numeric columns can use statistics; text columns only have a mode — no average exists.
NUM_FILL = {"median": "Median", "mean": "Mean (average)", "most_frequent": "Mode (most frequent)",
            "constant": "Constant value", "drop_rows": "Drop rows"}
CAT_FILL = {"most_frequent": "Mode (most frequent)", "constant": "Constant value", "drop_rows": "Drop rows"}
ENCODINGS = {"onehot": "One-hot (one 0/1 column per category)", "ordinal": "Label (one integer per category)"}
SCALERS = {"none": "None", "minmax": "Min-Max → [0, 1]", "zscore": "Z-score (mean 0, std 1)",
           "robust": "Robust (median / IQR)"}

_BLUE, _ORANGE = "#3182ce", "#ed8936"


# ───────────────────────────── data helpers ─────────────────────────────
def column_kind(s: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return "numeric"
    return "categorical"


def clean_categorical(s: pd.Series) -> pd.Series:
    """Object column of plain strings (1.0 → '1') with np.nan for missing — what sklearn & chefboost expect.

    Works on the distinct values only, so it stays fast on large columns."""
    def _f(v):
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            return str(int(v))
        return str(v)
    missing = s.isna()
    out = s.astype(object).where(~missing, None)
    mapping = {v: _f(v) for v in pd.unique(out[~missing])}
    out = out.map(mapping).astype(object)
    out[missing.to_numpy()] = np.nan
    return out


def _signature(df: pd.DataFrame, target: str, name: str) -> str:
    """Cheap fingerprint of the data. It runs on every Streamlit rerun, so hashing every cell of a large
    table made the app feel frozen. The target column is hashed in full (a changed threshold or class
    mapping must change the signature); the other columns are hashed on at most 2,000 evenly spaced rows."""
    try:
        step = max(len(df) // 2000, 1)
        h = int(pd.util.hash_pandas_object(df.iloc[::step], index=False).sum())
        if target in df.columns:
            h += int(pd.util.hash_pandas_object(df[target], index=False).sum())
    except Exception:
        h = 0
    raw = f"{name}|{df.shape}|{target}|{list(map(str, df.columns))}|{list(map(str, df.dtypes))}|{h}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def default_recipe() -> dict:
    return {"drop": [], "dedup": True, "missing": {}, "encoding": {}, "scaling": {}}


def _on(key: str, through: int) -> bool:
    """Is step `key` part of the first `through` (validated) steps?"""
    return STEP_INDEX[key] < through


def fill_value(s: pd.Series, strategy: str, const=None):
    """The value SimpleImputer would learn from `s` (used for previews & messages)."""
    d = s.dropna()
    if d.empty:
        return const
    if strategy == "mean":
        return float(d.mean())
    if strategy == "median":
        return float(d.median())
    if strategy == "most_frequent":
        return d.mode().iloc[0]
    if strategy == "constant":
        return const
    return None


def _scale_series(s: pd.Series, method: str) -> pd.Series:
    s = s.astype(float)
    if method == "minmax":
        lo, hi = s.min(), s.max()
        return (s - lo) / (hi - lo) if hi != lo else s * 0.0
    if method == "zscore":
        sd = s.std(ddof=0)
        return (s - s.mean()) / sd if sd else s * 0.0
    if method == "robust":
        q1, med, q3 = s.quantile([.25, .5, .75])
        iqr = q3 - q1
        return (s - med) / iqr if iqr else s - med
    return s


def apply_row_ops(df: pd.DataFrame, recipe: dict, target: str, through: int) -> tuple[pd.DataFrame, list]:
    """Operations that need no statistics — safe to apply before the train/test split."""
    notes = []
    out = df.copy()
    if _on("columns", through):          # only once step 1 is validated — step 1 itself must list every column
        out = out.drop(columns=[c for c in recipe["drop"] if c in out.columns])
    if _on("duplicates", through) and recipe["dedup"]:
        n = int(out.duplicated().sum())
        if n:
            out = out.drop_duplicates()
            notes.append(f"{n:,} duplicate row(s) removed")
    if _on("missing", through):
        n = int(out[target].isna().sum())
        if n:
            out = out[out[target].notna()]
            notes.append(f"{n:,} row(s) without a target value removed")
        for col, m in recipe["missing"].items():
            if m["strategy"] == "drop_rows" and col in out.columns:
                n = int(out[col].isna().sum())
                if n:
                    out = out[out[col].notna()]
                    notes.append(f"{n:,} row(s) with missing `{col}` removed")
    return out.reset_index(drop=True), notes


def preview_transform(rows: pd.DataFrame, recipe: dict, target: str, through: int) -> pd.DataFrame:
    """Apply the statistical steps on *all* rows — for display only (training refits on the train split)."""
    X = rows.copy()
    feats = [c for c in X.columns if c != target]
    kinds = {c: column_kind(X[c]) for c in feats}
    for c in feats:
        if kinds[c] == "categorical":
            X[c] = clean_categorical(X[c])
    if _on("missing", through):
        for col, m in recipe["missing"].items():
            if col in X.columns and m["strategy"] not in ("drop_rows",):
                v = fill_value(X[col], m["strategy"], m.get("value"))
                if v is not None:
                    X[col] = X[col].fillna(v)
    if _on("encoding", through):
        parts = []
        for c in X.columns:
            if c in kinds and kinds[c] == "categorical":
                enc = recipe["encoding"].get(c, "onehot")
                if enc == "onehot":
                    cats = sorted(X[c].dropna().unique(), key=str)
                    for cat in cats:
                        parts.append(pd.Series((X[c] == cat).astype(int), name=f"{c}_{cat}"))
                else:
                    cats = sorted(X[c].dropna().unique(), key=str)
                    mapping = {v: i for i, v in enumerate(cats)}
                    parts.append(pd.Series(X[c].map(mapping), name=c))
            else:
                parts.append(X[c])
        X = pd.concat(parts, axis=1)
    if _on("scaling", through):
        for col, method in recipe["scaling"].items():
            if col in X.columns and method != "none" and col != target:
                X[col] = _scale_series(X[col], method)
    return X


def data_through(df: pd.DataFrame, recipe: dict, target: str, through: int) -> pd.DataFrame:
    rows, _ = apply_row_ops(df, recipe, target, through)
    return preview_transform(rows, recipe, target, through)


# ───────────────────── training-time preprocessor (fit on train only) ─────────────────────
def _scaler(method):
    return {"minmax": MinMaxScaler(), "zscore": StandardScaler(), "robust": RobustScaler()}.get(method)


def build_preprocessor(recipe: dict, features: list, kinds: dict, encode: bool = True,
                       scale: bool = True) -> ColumnTransformer:
    """One small sklearn Pipeline per column (impute → encode → scale), wrapped in a ColumnTransformer.

    `encode=False, scale=False` keeps categorical values as text and numbers in their units (used by C4.5).
    """
    transformers = []
    for i, col in enumerate(features):
        steps = []
        m = recipe["missing"].get(col)
        if m and m["strategy"] in ("mean", "median", "most_frequent", "constant"):
            kw = {"strategy": m["strategy"]}
            if m["strategy"] == "constant":
                kw["fill_value"] = m["value"]
            steps.append(("impute", SimpleImputer(**kw)))
        if kinds[col] == "categorical":
            if encode:
                if recipe["encoding"].get(col, "onehot") == "onehot":
                    steps.append(("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)))
                else:
                    steps.append(("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)))
                    sc = _scaler(recipe["scaling"].get(col, "none")) if scale else None
                    if sc is not None:
                        steps.append(("scale", sc))
        elif scale:
            sc = _scaler(recipe["scaling"].get(col, "none"))
            if sc is not None:
                steps.append(("scale", sc))
        transformers.append((f"c{i}", Pipeline(steps) if steps else "passthrough", [col]))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def describe_preprocessor(ct: ColumnTransformer) -> list:
    """Human-readable list of what the fitted preprocessor learned (from the training rows)."""
    lines = []
    for _, trans, cols in ct.transformers_:
        if not hasattr(trans, "steps"):      # "passthrough" / FunctionTransformer: nothing learned
            continue
        col = cols[0]
        bits = []
        for name, step in trans.steps:
            if name == "impute":
                v = step.statistics_[0]
                label = {"mean": "mean", "median": "median", "most_frequent": "mode", "constant": "constant"}[step.strategy]
                bits.append(f"missing → {label} = {fmt_num(v) if isinstance(v, (int, float, np.number)) else repr(v)}")
            elif name == "encode" and isinstance(step, OneHotEncoder):
                cats = list(step.categories_[0])
                bits.append(f"one-hot → {len(cats)} columns ({', '.join(short_label(c, 12) for c in cats[:4])}{'…' if len(cats) > 4 else ''})")
            elif name == "encode":
                cats = list(step.categories_[0])
                shown = ", ".join(f"{short_label(c, 10)}={i}" for i, c in enumerate(cats[:4]))
                bits.append(f"label → {shown}{'…' if len(cats) > 4 else ''}")
            elif name == "scale" and isinstance(step, MinMaxScaler):
                bits.append(f"min-max with min = {fmt_num(step.data_min_[0])}, max = {fmt_num(step.data_max_[0])}")
            elif name == "scale" and isinstance(step, StandardScaler):
                bits.append(f"z-score with mean = {fmt_num(step.mean_[0])}, std = {fmt_num(step.scale_[0])}")
            elif name == "scale" and isinstance(step, RobustScaler):
                bits.append(f"robust with median = {fmt_num(step.center_[0])}, IQR = {fmt_num(step.scale_[0])}")
        if bits:
            lines.append(f"  {short_label(col, 24)}: " + " · ".join(bits))
    return lines


@dataclass
class PrepResult:
    data: pd.DataFrame      # rows after the stat-free steps: target + kept features, original values
    target: str
    features: list
    kinds: dict
    recipe: dict
    preview: pd.DataFrame   # full pipeline applied on all rows (display only)
    sig: str
    log: list


# ───────────────────────────── UI pieces ─────────────────────────────
def _state(sig: str) -> dict:
    pp = st.session_state.get("pp")
    if not pp or pp.get("sig") != sig:
        pp = {"sig": sig, "started": False, "step": 0, "done": False, "ver": 0,
              "recipe": default_recipe(), "log": {}, "summary": {}}
        st.session_state["pp"] = pp
    return pp


def _goto(pp, i):
    pp["step"] = i
    pp["done"] = False
    pp["ver"] += 1


def _edit(pp, i):
    """Re-open one validated step without losing the others: remember where the user was and come back to it."""
    if pp.get("resume") is None:
        pp["resume"] = {"step": pp["step"], "done": pp["done"], "recipe": copy.deepcopy(pp["recipe"])}
    pp["step"] = i
    pp["done"] = False
    pp["ver"] += 1


def _after_edit(r):
    """Where to go once an edit is saved: the summary if every step was already validated, otherwise
    back to the step the user had reached (later steps were never validated)."""
    if r["done"] or r["step"] >= STEP_INDEX["summary"]:
        return STEP_INDEX["summary"], False
    return r["step"], r["done"]


def _frontier(pp):
    """(number of validated steps, is everything finished) — ignoring a step that is being edited."""
    r = pp.get("resume")
    return (r["step"], r["done"]) if r else (pp["step"], pp["done"])


def _stepper(pp):
    cells = []
    front, all_done = _frontier(pp)
    cur = -1 if pp["done"] else pp["step"]
    for i, (_, title) in enumerate(STEPS):
        state = "cur" if i == cur else ("done" if (i < front or all_done) else "")
        mark = "✓" if state == "done" else str(i + 1)
        cells.append(f'<div class="pp-step {state}"><span class="n">{mark}</span><span class="t">{title}</span></div>')
    st.markdown('<div class="pp-stepper">' + "".join(cells) + "</div>", unsafe_allow_html=True)


def _done_rows(pp):
    front, all_done = _frontier(pp)
    last = len(STEPS) if all_done else front
    for i in range(last):
        if pp.get("resume") and i == pp["step"] and not pp["done"]:
            continue                      # this one is open for editing below
        key, title = STEPS[i]
        c1, c2 = st.columns([8, 1])
        c1.markdown(f'<div class="pp-done"><b>✓ {title}</b><span>{html.escape(pp["summary"].get(key, ""))}</span></div>',
                    unsafe_allow_html=True)
        if c2.button("Edit", key=f"pp_edit_{i}", width="stretch"):
            _edit(pp, i)
            st.rerun()


def _nav(pp, key, label="Validate and continue"):
    r = pp.get("resume")
    if r:       # editing one step: save and return to where the user was, or cancel
        c1, c2, _ = st.columns([1, 2.2, 3.5])
        if c1.button("Cancel", key=f"pp_cancel_{key}", width="stretch"):
            pp["recipe"] = r["recipe"]
            pp["step"], pp["done"], pp["resume"] = r["step"], r["done"], None
            pp["ver"] += 1
            st.rerun()
        to_summary = _after_edit(r)[0] == STEP_INDEX["summary"] and key != "summary"
        return c2.button("Save and go to summary" if to_summary else ("Save changes" if label == "Validate and continue" else label),
                         type="primary", key=f"pp_ok_{key}", width="stretch")
    c1, c2, _ = st.columns([1, 1.7, 4])
    if c1.button("← Back", key=f"pp_back_{key}", disabled=pp["step"] == 0, width="stretch"):
        _goto(pp, pp["step"] - 1)
        st.rerun()
    return c2.button(label, type="primary", key=f"pp_ok_{key}", width="stretch")


def _advance(pp, key, summary, log_lines):
    pp["summary"][key] = summary
    pp["log"][key] = log_lines
    r = pp.get("resume")
    if r:       # back to where the user was: the other steps keep their validation
        pp["step"], pp["done"] = _after_edit(r)
        pp["resume"] = None
    else:
        pp["step"] += 1
    pp["ver"] += 1
    st.rerun()


def _card(title, body):
    st.markdown(f'<div class="pp-card"><div class="h">{title}</div><div class="p">{body}</div></div>',
                unsafe_allow_html=True)


def _chips(items):
    st.markdown(" ".join(f'<span class="dm-chip {tone}">{html.escape(t)}</span>' for t, tone in items),
                unsafe_allow_html=True)


# ── step 1: columns ──────────────────────────────────────────────
def _step_columns(df_in, pp, target):
    rec = pp["recipe"]
    _card("Step 1 · Choose the columns to keep",
          "Untick the columns the models should <b>not</b> use, such as identifiers, free text, columns that give away the "
          "answer, or anything irrelevant. The notes column flags likely candidates.")
    feats = [c for c in df_in.columns if c != target]
    n = len(df_in)
    nun = df_in.nunique(dropna=True)
    rows = []
    for c in feats:
        s = df_in[c]
        kind = column_kind(s)
        miss = s.isna().mean()
        if kind == "datetime":
            note = "Dates can't be used directly. Drop this column."
        elif nun[c] <= 1:
            note = "Constant, so it carries no information"
        elif n > 20 and nun[c] >= 0.95 * n and not pd.api.types.is_float_dtype(s):
            note = "Looks like an identifier"
        elif miss > 0.5:
            note = f"{miss:.0%} missing"
        else:
            note = ""
        rows.append({
            "Keep": (c not in rec["drop"]) and kind != "datetime",
            "Column": str(c), "Type": kind.title(), "Missing %": round(miss * 100, 1), "Unique": int(nun[c]),
            "Example values": ", ".join(short_label(v, 14) for v in s.dropna().unique()[:3]),
            "Note": note,
        })
    table = pd.DataFrame(rows)
    _chips([(f"Target · {short_label(target, 30)} (always kept)", "ok")])

    b1, b2, _ = st.columns([1.2, 1.6, 5])
    if b1.button("Keep all", key="pp_keepall", width="stretch"):
        rec["drop"] = [c for c, r in zip(feats, rows) if r["Type"] == "Datetime"]
        pp["ver"] += 1
        st.rerun()
    if b2.button("Untick flagged columns", key="pp_flagged", width="stretch"):
        rec["drop"] = [c for c, r in zip(feats, rows) if r["Note"]]
        pp["ver"] += 1
        st.rerun()

    edited = st.data_editor(
        table, hide_index=True, key=f"pp_cols_{pp['sig']}_{pp['ver']}", width="stretch",
        disabled=["Column", "Type", "Missing %", "Unique", "Example values", "Note"],
        column_config={"Keep": st.column_config.CheckboxColumn("Keep", width="small")},
    )
    keep_flags = list(edited["Keep"])
    kept = [c for c, k in zip(feats, keep_flags) if k]
    dropped = [c for c, k in zip(feats, keep_flags) if not k]
    _chips([(f"{len(kept)} feature(s) kept", "ok"), (f"{len(dropped)} dropped", "warn" if dropped else "")])

    # constant columns: one click to remove or keep them (keeps every other tick as it is now)
    const_cols = [c for c, r in zip(feats, rows) if r["Unique"] <= 1 and r["Type"] != "Datetime"]
    if const_cols:
        n_const_dropped = sum(c in dropped for c in const_cols)
        st.caption(f"{len(const_cols)} constant column(s): "
                   + ", ".join(f"`{short_label(c, 24)}`" for c in const_cols[:6]) + ("…" if len(const_cols) > 6 else "")
                   + ". They have a single value, so they carry no information.")
        c1, c2, _sp = st.columns([2, 2, 4])
        if c1.button(f"Remove constant columns ({len(const_cols)})", key="pp_rm_const", width="stretch",
                     disabled=n_const_dropped == len(const_cols)):
            rec["drop"] = [c for c in feats if c in dropped or c in const_cols]
            pp["ver"] += 1
            st.rerun()
        if c2.button("Keep constant columns", key="pp_keep_const", width="stretch",
                     disabled=n_const_dropped == 0):
            rec["drop"] = [c for c in dropped if c not in const_cols]
            pp["ver"] += 1
            st.rerun()

    if _nav(pp, "columns"):
        bad_dates = [c for c in kept if column_kind(df_in[c]) == "datetime"]
        if not kept:
            st.error("Keep at least one feature column.")
        elif bad_dates:
            st.error("Date columns can't be used by the models. Untick "
                     + ", ".join(f"`{c}`" for c in bad_dates)
                     + " (or convert them in “Column types” above).")
        else:
            rec["drop"] = dropped
            log = ["## Step 1 · Columns", f"- target: {target}", f"- {len(kept)} feature(s) kept"]
            log += [f"- dropped `{c}`" for c in dropped] or ["- no column dropped"]
            _advance(pp, "columns",
                     f"{len(kept)} kept, {len(dropped)} dropped" + (f" ({', '.join(short_label(c, 16) for c in dropped[:4])}{'…' if len(dropped) > 4 else ''})" if dropped else ""),
                     log)


# ── step 2: duplicates ──────────────────────────────────────────
def _step_duplicates(df_in, pp, target):
    rec = pp["recipe"]
    _card("Step 2 · Duplicate rows",
          "Identical rows add no new information, give some observations extra weight, and can land in both the "
          "training and test sets, which inflates the score.")
    dup = df_in.duplicated(keep="first")
    n_dup = int(dup.sum())
    remove = False
    if n_dup == 0:
        st.success(f"No duplicate rows among the {len(df_in):,} rows.")
    else:
        _chips([(f"{n_dup:,} duplicate row(s)", "warn"), (f"{n_dup / len(df_in):.1%} of the data", "")])
        panel_title("Examples (every copy shown)")
        show_table(df_in[df_in.duplicated(keep=False)].head(20))
        choice = st.radio("What should happen to them?",
                          ["Remove the copies (keep the first occurrence)", "Keep them"],
                          index=0 if rec["dedup"] else 1, key=f"pp_dup_{pp['ver']}")
        remove = choice.startswith("Remove")
    feats = [c for c in df_in.columns if c != target]
    conflict = int((df_in.duplicated(subset=feats, keep=False) & ~df_in.duplicated(keep=False)).sum())
    if conflict:
        st.info(f"{conflict:,} row(s) share identical features but have a different target. They are not duplicates, "
                "so they stay, but no model can get all of them right.")
    if _nav(pp, "duplicates"):
        rec["dedup"] = remove
        log = ["## Step 2 · Duplicates",
               f"- {n_dup:,} duplicate row(s) found" + (" → removed" if remove and n_dup else " → kept" if n_dup else "")]
        _advance(pp, "duplicates",
                 "none found" if n_dup == 0 else (f"{n_dup:,} removed" if remove else f"{n_dup:,} kept"), log)


# ── step 3: missing values ───────────────────────────────────────
def _missing_plot(before: pd.Series, after: pd.Series, kind: str, name: str):
    filled_mask = before.isna() & after.notna()
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    if kind == "numeric":
        obs = before.dropna().astype(float)
        fil = after[filled_mask].astype(float)
        bins = np.histogram_bin_edges(pd.concat([obs, fil]) if len(fil) else obs, bins=min(30, max(8, int(np.sqrt(max(len(obs), 1))))))
        ax.hist([obs, fil], bins=bins, stacked=True, color=[_BLUE, _ORANGE], edgecolor="white", linewidth=.5,
                label=["observed", "filled"])
    else:
        obs = before.dropna().astype(str).value_counts()
        fil = after[filled_mask].astype(str).value_counts()
        cats = obs.add(fil, fill_value=0).sort_values(ascending=False).head(10).index
        o, f = obs.reindex(cats, fill_value=0), fil.reindex(cats, fill_value=0)
        x = np.arange(len(cats))
        ax.bar(x, o.values, color=_BLUE, width=.62, label="observed")
        ax.bar(x, f.values, bottom=o.values, color=_ORANGE, width=.62, label="filled")
        ax.set_xticks(x)
        ax.set_xticklabels([short_label(c, 12) for c in cats], rotation=25, ha="right", fontsize=7.5)
    style_ax(ax, f"{short_label(name, 34)} (observed vs filled values)")
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _step_missing(df_in, pp, target):
    rec = pp["recipe"]
    _card("Step 3 · Missing values",
          "Choose how each incomplete column is filled. <b>Mean and median only work on numeric columns.</b> Text "
          "columns can use the mode (most frequent value), a constant, or have their rows dropped.")
    n_tgt = int(df_in[target].isna().sum())
    if n_tgt:
        st.warning(f"{n_tgt:,} row(s) have no value for the target `{target}`. A target can't be guessed, "
                   "so these rows are removed automatically.")
    base = df_in[df_in[target].notna()]
    feats = [c for c in base.columns if c != target]
    miss = base[feats].isna().sum()
    miss = miss[miss > 0]
    current = {}

    if miss.empty:
        st.success("No missing values in the feature columns.")
    else:
        kinds = {c: column_kind(base[c]) for c in miss.index}
        bars = "".join(
            f'<div class="dm-bar"><span class="dm-bar-l" title="{html.escape(str(c), quote=True)}">{html.escape(short_label(c, 16))}</span>'
            f'<div class="dm-bar-t"><i style="width:{v / len(base) * 100:.1f}%"></i></div>'
            f'<span class="dm-bar-v">{v / len(base):.0%}</span></div>'
            for c, v in miss.sort_values(ascending=False).items()
        )
        st.markdown(f'<div class="dm-bars"><div class="dm-bars-t">Share of missing values</div>{bars}</div>',
                    unsafe_allow_html=True)

        # quick "apply to all" controls
        q1, q2, q3 = st.columns([2, 2, 1.2])
        all_num = q1.selectbox("Numeric columns", list(NUM_FILL), format_func=NUM_FILL.get, key="pp_miss_allnum")
        all_cat = q2.selectbox("Text / categorical columns", list(CAT_FILL), format_func=CAT_FILL.get, key="pp_miss_allcat")
        q3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if q3.button("Apply to all", key="pp_miss_apply", width="stretch"):
            for c in miss.index:
                rec["missing"][c] = {"strategy": all_num if kinds[c] == "numeric" else all_cat,
                                     "value": rec["missing"].get(c, {}).get("value")}
            pp["ver"] += 1
            st.rerun()

        h = st.columns([2.3, 2.2, 1.6, 2.2])
        for col_, t in zip(h, ["Column", "Strategy", "Constant", "Effect (preview on all rows)"]):
            col_.markdown(f'<div class="dm-ptitle">{t}</div>', unsafe_allow_html=True)
        for i, c in enumerate(miss.index):
            kind = kinds[c]
            opts = NUM_FILL if kind == "numeric" else CAT_FILL
            prev = rec["missing"].get(c, {})
            default = prev.get("strategy") if prev.get("strategy") in opts else ("median" if kind == "numeric" else "most_frequent")
            r = st.columns([2.3, 2.2, 1.6, 2.2])
            r[0].markdown(f"**{html.escape(short_label(c, 26))}**  \n"
                          f'<span class="dm-chip">{kind}</span><span class="dm-chip warn">{int(miss[c]):,} missing</span>',
                          unsafe_allow_html=True)
            strat = r[1].selectbox("Strategy", list(opts), index=list(opts).index(default), format_func=opts.get,
                                   key=f"pp_miss_{pp['ver']}_{i}", label_visibility="collapsed")
            value = None
            if strat == "constant":
                if kind == "numeric":
                    value = r[2].number_input("Value", value=float(prev.get("value") or 0.0),
                                              key=f"pp_missv_{pp['ver']}_{i}", label_visibility="collapsed")
                else:
                    value = r[2].text_input("Value", value=str(prev.get("value") or "Unknown"),
                                            key=f"pp_missv_{pp['ver']}_{i}", label_visibility="collapsed")
            if strat == "drop_rows":
                effect = f"removes {int(miss[c]):,} row(s)"
            else:
                v = fill_value(base[c], strat, value)
                effect = f"fills {int(miss[c]):,} value(s) with {fmt_num(v) if kind == 'numeric' else repr(v)}"
            r[3].markdown(f"<span style='font-size:13.5px'>{html.escape(effect)}</span>", unsafe_allow_html=True)
            current[c] = {"strategy": strat, "value": value}

        trial = dict(rec, missing=current)
        rows_after, _ = apply_row_ops(df_in, trial, target, STEP_INDEX["missing"] + 1)
        _chips([(f"rows: {len(df_in):,} → {len(rows_after):,}", "warn" if len(rows_after) < len(df_in) else "ok")])

        insp = st.selectbox("Inspect a column", list(miss.index), format_func=lambda c: short_label(c, 40),
                            key="pp_miss_inspect")
        if current[insp]["strategy"] != "drop_rows":
            after = preview_transform(base, trial, target, STEP_INDEX["missing"] + 1)[insp]
            before = clean_categorical(base[insp]) if kinds[insp] == "categorical" else base[insp]
            pc, pn = st.columns([1.6, 1], gap="large")
            with pc:
                _missing_plot(before, after, kinds[insp], insp)
            pn.caption("Orange = the values that will be filled in. Filling many values with the mean or the "
                       "median creates a spike at that value and shrinks the spread of the column.")
        else:
            st.caption("Rows with a missing value in this column will be removed. Nothing is filled.")

    if _nav(pp, "missing"):
        rec["missing"] = current
        log = ["## Step 3 · Missing values"]
        if n_tgt:
            log.append(f"warn: {n_tgt:,} row(s) with a missing target removed")
        if not current:
            log.append("- nothing to fill")
        for c, m in current.items():
            if m["strategy"] == "drop_rows":
                log.append(f"- `{c}`: rows with a missing value dropped ({int(miss[c]):,})")
            else:
                v = fill_value(base[c], m["strategy"], m["value"])
                shown = fmt_num(v) if column_kind(base[c]) == "numeric" else repr(v)
                log.append(f"- `{c}`: {NUM_FILL.get(m['strategy'], m['strategy']).lower()} "
                           f"({shown} on all rows, recomputed on the training split at training time)")
        summ = "nothing to fill" if not current else f"{len(current)} column(s) handled"
        _advance(pp, "missing", summ + (f", {n_tgt} row(s) without target removed" if n_tgt else ""), log)


# ── step 4: encoding ────────────────────────────────────────────
def _step_encoding(df_in, pp, target):
    rec = pp["recipe"]
    _card("Step 4 · Encode text columns",
          "Most models need numbers. <b>One-hot</b> creates one 0/1 column per category and adds no false order. "
          "<b>Label</b> replaces each category with an integer, which is compact but implies an order (fine for trees). "
          "C4.5 reads categories directly, so this step doesn't affect it.")
    feats = [c for c in df_in.columns if c != target]
    cats = [c for c in feats if column_kind(df_in[c]) == "categorical"]
    current = {}
    if not cats:
        st.success("Every feature is already numeric, so there is nothing to encode.")
    else:
        h = st.columns([2.4, 1, 3, 2.6])
        for col_, t in zip(h, ["Column", "Categories", "Most frequent values", "Encoding"]):
            col_.markdown(f'<div class="dm-ptitle">{t}</div>', unsafe_allow_html=True)
        for i, c in enumerate(cats):
            vc = df_in[c].value_counts()
            n_cat = len(vc)
            default = rec["encoding"].get(c, "onehot" if n_cat <= 10 else "ordinal")
            r = st.columns([2.4, 1, 3, 2.6])
            r[0].markdown(f"**{html.escape(short_label(c, 28))}**")
            r[1].markdown(f"`{n_cat}`")
            r[2].markdown("<span style='font-size:13px'>" + html.escape(", ".join(short_label(v, 14) for v in vc.index[:4]))
                          + ("…" if n_cat > 4 else "") + "</span>", unsafe_allow_html=True)
            enc = r[3].selectbox("Encoding", list(ENCODINGS), index=list(ENCODINGS).index(default),
                                 format_func=ENCODINGS.get, key=f"pp_enc_{pp['ver']}_{i}", label_visibility="collapsed")
            if enc == "onehot" and n_cat > 20:
                r[3].caption(f"⚠ creates {n_cat} columns")
            current[c] = enc
        n_out = sum(df_in[c].nunique() if current[c] == "onehot" else 1 for c in cats) + (len(feats) - len(cats))
        _chips([(f"features: {len(feats)} → {n_out}", "")])
        trial = dict(rec, encoding=current)
        prev = preview_transform(df_in.head(200), trial, target, STEP_INDEX["encoding"] + 1)
        new_cols = [c for c in prev.columns if c not in df_in.columns or c in cats]
        panel_title("Preview of the encoded columns")
        show_table(prev[new_cols[:30]].head(8))

    if _nav(pp, "encoding"):
        rec["encoding"] = current
        log = ["## Step 4 · Encoding"]
        log += [f"- `{c}`: {'one-hot' if e == 'onehot' else 'label'} ({df_in[c].nunique()} categories)"
                for c, e in current.items()] or ["- no text column to encode"]
        n1 = sum(1 for e in current.values() if e == "onehot")
        _advance(pp, "encoding", "no text column" if not current else f"{n1} one-hot, {len(current) - n1} label", log)


# ── step 5: normalisation ───────────────────────────────────────
def _step_scaling(df_in, pp, target):
    rec = pp["recipe"]
    _card("Step 5 · Normalisation",
          "Put features on a comparable scale. <b>k-NN, MLP and regularised regression need this</b>, otherwise the "
          "columns with the largest values dominate. Trees (C4.5, CART) aren't affected, "
          "so they keep the original units and their rules stay readable.")
    raw_feats = [c for c in pp["recipe_cols"] if c != target]
    num = [c for c in raw_feats if c in df_in.columns and pd.api.types.is_numeric_dtype(df_in[c])
           and (pp["kinds"][c] == "numeric" or rec["encoding"].get(c) == "ordinal")]
    current = {}
    if not num:
        st.info("No numeric column to scale (one-hot columns are already 0/1).")
    else:
        q1, q2, _ = st.columns([2.2, 1.2, 3])
        all_m = q1.selectbox("Method for every column", list(SCALERS), index=2, format_func=SCALERS.get, key="pp_sc_all")
        q2.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if q2.button("Apply to all", key="pp_sc_apply", width="stretch"):
            rec["scaling"] = {c: all_m for c in num}
            pp["ver"] += 1
            st.rerun()
        show_table(pd.DataFrame({
            "Column": [str(c) for c in num],
            "Min": [df_in[c].min() for c in num], "Max": [df_in[c].max() for c in num],
            "Mean": [df_in[c].mean() for c in num], "Std": [df_in[c].std() for c in num],
        }))
        panel_title("Method per column")
        grid = st.columns(3)
        for i, c in enumerate(num):
            default = rec["scaling"].get(c, "zscore")
            current[c] = grid[i % 3].selectbox(short_label(c, 34), list(SCALERS), index=list(SCALERS).index(default),
                                               format_func=SCALERS.get, key=f"pp_sc_{pp['ver']}_{i}")

        insp = st.selectbox("Inspect a column", num, format_func=lambda c: short_label(c, 40), key="pp_sc_inspect")
        after = _scale_series(df_in[insp], current[insp])
        def _rng(x):
            d_ = x.dropna().astype(float)
            return f"{d_.min():.3g} to {d_.max():.3g}"
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 2.6))
        for ax, s, title, color in ((a1, df_in[insp], f"Before: {_rng(df_in[insp])}", _BLUE),
                                    (a2, after, f"After ({SCALERS[current[insp]].split(' ')[0]}): {_rng(after)}", _ORANGE)):
            d = s.dropna().astype(float)
            ax.hist(d, bins=min(30, max(8, int(np.sqrt(max(len(d), 1))))), color=color, edgecolor="white", linewidth=.5)
            style_ax(ax, title)
        fig.tight_layout()
        pc, pn = st.columns([1.6, 1], gap="large")
        pc.pyplot(fig)
        plt.close(fig)
        pn.caption("Both charts have the same shape. Only the numbers on the x-axis change. "
                   "With Min-Max the smallest value becomes 0 and the largest becomes 1.")

    if _nav(pp, "scaling"):
        rec["scaling"] = current
        log = ["## Step 5 · Normalisation"]
        log += [f"- `{c}`: {SCALERS[m]}" for c, m in current.items()] or ["- nothing to scale"]
        counts = pd.Series(list(current.values())).map(SCALERS).value_counts() if current else pd.Series(dtype=int)
        summ = ", ".join(f"{v} × {k.split(' ')[0]}" for k, v in counts.items()) or "nothing to scale"
        _advance(pp, "scaling", summ, log)


# ── step 6: summary ─────────────────────────────────────────────
def _all_log(pp, df, target):
    lines = []
    for key, _ in STEPS[:-1]:
        lines += pp["log"].get(key, [])
    return lines


def _summary_body(df, pp, target, final):
    rows_before, rows_after = len(df), len(final)
    feats_before = df.shape[1] - 1
    stat_cards([
        ("rows", "Rows", f"{rows_after:,}", f"from {rows_before:,}", "ok" if rows_after == rows_before else "warn"),
        ("cols", "Features", f"{final.shape[1] - 1}", f"from {feats_before} column(s)", ""),
        ("warn", "Missing values", f"{int(final.drop(columns=[target]).isna().sum().sum()):,}", "after filling", "ok"),
        ("ok", "Target", short_label(target, 16), f"{final[target].nunique()} distinct values", ""),
    ])
    panel_title("Final dataset (preview on all rows)")
    show_table(final.head(50))
    panel_title("Pipeline log")
    render_log(_all_log(pp, df, target))
    


def _step_summary(df, pp, target):
    _card("Step 6 · Review and finish",
          "Review the final dataset and the list of changes. You can go back to any step.")
    final = data_through(df, pp["recipe"], target, len(STEPS))
    _summary_body(df, pp, target, final)
    if _nav(pp, "summary", "Finish and go to models"):
        pp["summary"]["summary"] = f"{len(final):,} rows × {final.shape[1] - 1} features ready"
        pp["done"] = True
        pp["resume"] = None
        pp["ver"] += 1
        st.rerun()


# ───────────────────────────── entry point ─────────────────────────────
def run_preprocessing_pipeline(df: pd.DataFrame, target: str | None, file_name: str, step_no: int = 3):
    """Render the pipeline. Returns a PrepResult once the user has validated every step, else None."""
    inject_supervised_css()
    section_header("Pre-processing pipeline",
                   "Validate each step to unlock the next one.",
                   step_no, "sec-prep")
    if target is None or target not in df.columns:
        st.info("Choose the **target column** (what to predict) in *Target & data types* above to start pre-processing.")
        return None

    df = df.rename(columns=str)           # sklearn needs string column names
    target = str(target)
    sig = _signature(df, target, file_name)
    pp = _state(sig)
    pp["recipe_cols"] = list(df.columns)
    pp["kinds"] = {c: column_kind(df[c]) for c in df.columns}

    if not pp["started"]:
        st.markdown(
            '<div class="pp-card"><div class="h">Prepare the data for the models</div>'
            '<div class="p">Prepare the data in six steps. Each step shows what it changes, and nothing is applied '
            'until you click <b>Validate</b>.</div><ol>'
            '<li><b>Columns</b>: drop the ones you don\'t need</li>'
            '<li><b>Duplicates</b>: remove repeated rows</li>'
            '<li><b>Missing values</b>: fill with mean, median, mode or a constant, or drop rows</li>'
            '<li><b>Encoding</b>: turn text categories into numbers</li>'
            '<li><b>Normalisation</b>: Min-Max, Z-score or Robust, per column</li>'
            '<li><b>Summary</b>: review the result and the full log</li></ol></div>',
            unsafe_allow_html=True,
        )
        if st.button("Start pre-processing", type="primary", key="pp_start"):
            pp["started"] = True
            st.rerun()
        return None

    # after an edit, columns can have missing values that no later step has handled yet: ask the user
    if pp.get("resume") is None and (pp["done"] or pp["step"] > STEP_INDEX["missing"]):
        d2 = data_through(df, pp["recipe"], target, STEP_INDEX["missing"])
        unhandled = [c for c in d2.columns if c != target and d2[c].isna().any() and c not in pp["recipe"]["missing"]]
        if unhandled:
            _edit(pp, STEP_INDEX["missing"])
            pp["notice"] = ("Your change left missing values in " + ", ".join(f"`{c}`" for c in unhandled[:5])
                            + (" …" if len(unhandled) > 5 else "") + ". Choose how to fill them, then save.")

    _stepper(pp)
    _done_rows(pp)
    if pp.get("notice"):
        st.info(pp.pop("notice"))

    if not pp["done"]:
        key = STEPS[pp["step"]][0]
        df_in = data_through(df, pp["recipe"], target, pp["step"])
        with st.container(border=True):
            if key == "columns":
                _step_columns(df_in, pp, target)
            elif key == "duplicates":
                _step_duplicates(df_in, pp, target)
            elif key == "missing":
                _step_missing(df_in, pp, target)
            elif key == "encoding":
                _step_encoding(df_in, pp, target)
            elif key == "scaling":
                _step_scaling(df_in, pp, target)
            else:
                _step_summary(df, pp, target)
        if st.button("↺ Restart the pipeline", key="pp_restart"):
            st.session_state.pop("pp", None)
            st.rerun()
        return None

    # finished
    rows, _ = apply_row_ops(df, pp["recipe"], target, len(STEPS))
    features = [c for c in rows.columns if c != target]
    final = preview_transform(rows, pp["recipe"], target, len(STEPS))
    pp["summary"]["summary"] = f"{len(final):,} rows × {final.shape[1] - 1} features ready"
    with st.expander("Final dataset & pipeline log", expanded=False):
        _summary_body(df, pp, target, final)
    st.success("Pre-processing validated. The models below use this pipeline.")
    return PrepResult(
        data=rows[features + [target]], target=target, features=features,
        kinds={c: column_kind(rows[c]) for c in features}, recipe=pp["recipe"],
        preview=final, sig=f"{sig}-{hashlib.md5(repr(pp['recipe']).encode()).hexdigest()[:8]}",
        log=_all_log(pp, df, target),
    )

__version__ = "9"