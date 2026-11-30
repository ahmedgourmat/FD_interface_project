import streamlit as st
import os

# Force the light theme even when the .streamlit/config.toml file is missing (tables and widgets follow it).
try:
    from streamlit import config as _st_config
    _changed = False
    for _k, _v in {"theme.base": "light", "theme.primaryColor": "#3182ce", "theme.backgroundColor": "#f8fafc",
                   "theme.secondaryBackgroundColor": "#eff6ff", "theme.textColor": "#1e293b"}.items():
        if _st_config.get_option(_k) != _v:
            _st_config.set_option(_k, _v)
            _changed = True
    if _changed:
        st.rerun()
except st.errors.StreamlitAPIException:
    pass
except Exception as _e:
    if type(_e).__name__ in ("RerunException", "ScriptControlException"):
        raise
import pandas as pd
from scipy.io import arff
import io
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
import seaborn as sns

_st_pyplot = st.pyplot


def _pyplot_and_close(fig=None, *args, **kwargs):
    """st.pyplot that also frees the figure (otherwise every rerun piles up open figures)."""
    out = _st_pyplot(fig, *args, **kwargs)
    if fig is not None:
        plt.close(fig)
    return out


st.pyplot = _pyplot_and_close
import streamlit.components.v1 as components
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist, squareform

def embed_html(html_str, height):
    """st.iframe on recent Streamlit, components.html on older versions."""
    if hasattr(st, "iframe"):
        st.iframe(html_str, height=height)
    else:
        components.html(html_str, height=height)


from ui_helpers import (short_label, show_table, keyed_container, section_header, pill_tabs,
                        _ICONS, stat_cards, panel_title, style_ax)

from preprocessing_pipeline import run_preprocessing_pipeline
from supervised_ui import render_supervised


def file_chip(name, size_bytes, n_rows, n_cols):
    import html as _html
    size = f"{size_bytes / 1024:.1f} KB" if size_bytes < 1024 ** 2 else f"{size_bytes / 1024 ** 2:.1f} MB"
    st.markdown(
        f'<div class="dm-file"><div class="dm-file-ic">{_ICONS["file"]}</div>'
        f'<div><div class="dm-file-name">{_html.escape(name)}</div>'
        f'<div class="dm-file-meta">{size} · {n_rows:,} rows · {n_cols} columns</div></div>'
        f'<span class="dm-chip ok">Loaded</span></div>',
        unsafe_allow_html=True,
    )


def top_nav(mode):
    label = "Unsupervised" if mode == "unsup" else "Supervised"
    st.markdown(
        '<div class="dm-nav"><a class="dm-nav-brand" href="#dm-top">DataMine Studio</a>'
        '<a href="#sec-overview">Explore</a><a href="#sec-target">Target</a>'
        + ('<a href="#sec-duplicates">Clean</a><a href="#sec-normalisation">Normalise</a>' if mode == "unsup"
           else '<a href="#sec-prep">Pre-process</a>')
        + '<a href="#sec-model">Model</a>'
        f'<span class="dm-nav-mode">{label}</span></div>',
        unsafe_allow_html=True,
    )




# ---------------------------------------------------------------------------------------
# Clustering helpers
# ---------------------------------------------------------------------------------------
HIER_MAX_ROWS = 3000        # AGNES / DIANA need a full distance matrix: above this, they run on a sample


@st.cache_data(show_spinner=False)
def run_kmeans(X, k):
    km = KMeans(n_clusters=int(k), random_state=42, n_init=5).fit(X)
    return km.labels_, float(km.inertia_)


@st.cache_data(show_spinner="Computing the elbow curve…")
def elbow_inertia(X, max_k):
    return [run_kmeans(X, k)[1] for k in range(1, int(max_k) + 1)]


def _hier_sample(X):
    """(rows used, their indices). Big datasets are sampled so the distance table stays small."""
    if len(X) <= HIER_MAX_ROWS:
        return X, None
    idx = np.random.default_rng(42).choice(len(X), HIER_MAX_ROWS, replace=False)
    return X[idx], idx


def _extend_labels(X, idx, labels_sample):
    """Give every row the cluster of its nearest sampled row (no-op when nothing was sampled)."""
    if idx is None:
        return labels_sample
    nearest = NearestNeighbors(n_neighbors=1).fit(X[idx]).kneighbors(X, return_distance=False)[:, 0]
    return np.asarray(labels_sample)[nearest]


@st.cache_data(show_spinner="Building the AGNES tree…")
def run_agnes(X, method):
    Xs, idx = _hier_sample(X)
    return linkage(Xs, method=method), idx


def _splinter(sub):
    """DIANA splinter group: start with the point farthest from the others, then move every point that is
    closer to the splinter group than to the rest."""
    m = len(sub)
    in_a = np.zeros(m, dtype=bool)
    first = int(np.argmax(sub.sum(axis=1)))
    in_a[first] = True
    sum_a = sub[:, first].copy()
    sum_b = sub.sum(axis=1) - sub[:, first]
    while True:
        n_a, n_b = int(in_a.sum()), int((~in_a).sum())
        if n_b <= 1:
            break
        gain = np.where(in_a, -np.inf, sum_b / (n_b - 1) - sum_a / n_a)
        j = int(np.argmax(gain))
        if gain[j] <= 0:
            break
        in_a[j] = True
        sum_a += sub[:, j]
        sum_b -= sub[:, j]
    return in_a


@st.cache_data(show_spinner="Building the DIANA tree…")
def run_diana(X, k, k_draw=12):
    """DIANA (divisive analysis): repeatedly split the cluster with the largest diameter.

    Returns (labels for k clusters, linkage-style matrix for the dendrogram, sampled indices or None)."""
    Xs, idx_s = _hier_sample(X)
    n = len(Xs)
    D = squareform(pdist(Xs))
    stop = int(min(n, max(k, k_draw)))
    nodes, diam, splits = {0: np.arange(n)}, {0: float(D.max())}, []
    leaves, labels_k, nxt = {0}, None, 1
    if k == 1:
        labels_k = np.zeros(n, dtype=int)
    while len(leaves) < stop:
        cand = [c for c in leaves if len(nodes[c]) > 1]
        if not cand:
            break
        c = max(cand, key=lambda i: diam[i])
        ids = nodes[c]
        in_a = _splinter(D[np.ix_(ids, ids)])
        for part in (ids[in_a], ids[~in_a]):
            nodes[nxt] = part
            diam[nxt] = float(D[np.ix_(part, part)].max()) if len(part) > 1 else 0.0
            nxt += 1
        splits.append((c, nxt - 2, nxt - 1, diam[c]))
        leaves.discard(c)
        leaves.update({nxt - 2, nxt - 1})
        if len(leaves) == k:
            labels_k = np.empty(n, dtype=int)
            for lab, leaf in enumerate(sorted(leaves)):
                labels_k[nodes[leaf]] = lab
    if labels_k is None:
        labels_k = np.zeros(n, dtype=int)
    # linkage-style matrix: complete linkage inside each final cluster, then the splits in reverse order
    rows, cluster_id, size, rep = [], [n], {i: 1 for i in range(n)}, {}
    for leaf in leaves:
        pts = nodes[leaf]
        if len(pts) == 1:
            rep[leaf] = (int(pts[0]), 0.0)
            continue
        zl = linkage(squareform(D[np.ix_(pts, pts)], checks=False), method="complete")
        ids = [int(p) for p in pts]
        for a, b, h, _c in zl:
            ga, gb = ids[int(a)], ids[int(b)]
            size[cluster_id[0]] = size[ga] + size[gb]
            rows.append([ga, gb, float(h), size[cluster_id[0]]])
            ids.append(cluster_id[0])
            cluster_id[0] += 1
        rep[leaf] = (ids[-1], float(zl[-1, 2]))
    for parent, a, b, h in reversed(splits):
        (ga, ha), (gb, hb) = rep[a], rep[b]
        h = max(h, ha, hb)
        size[cluster_id[0]] = size[ga] + size[gb]
        rows.append([ga, gb, h, size[cluster_id[0]]])
        rep[parent] = (cluster_id[0], h)
        cluster_id[0] += 1
    return labels_k, np.array(rows, dtype=float), idx_s


def numeric_matrix(frame, what):
    """The selected columns as a float array, or None (after saying why) when they cannot be used."""
    text = [c for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]
    if text:
        st.error(f"{what} needs numeric columns. These are text: {', '.join(map(str, text[:6]))}. "
                 "Remove them from the selection or encode them in the normalisation step.")
        return None
    gaps = frame.columns[frame.isna().any()]
    if len(gaps):
        st.error(f"{what} needs complete data. Fill or remove the missing values first. "
                 f"Columns with gaps: {', '.join(map(str, gaps[:6]))}.")
        return None
    return frame.to_numpy(dtype=float)


def draw_dendrogram(Z, k, title):
    palette = ['#3182ce', '#ed8936', '#38a169', '#e53e3e', '#805ad5']
    fig, ax = plt.subplots(figsize=(5, 3))
    cut = float(Z[-k, 2]) if 2 <= k <= len(Z) else None
    dendrogram(Z, truncate_mode='lastp', p=min(12, len(Z) + 1), show_leaf_counts=True, ax=ax,
               color_threshold=cut, above_threshold_color='#94a3b8',
               link_color_func=lambda i: palette[i % 5])
    if cut is not None:
        ax.axhline(y=cut, color='#e53e3e', linestyle='--', alpha=0.8)
    style_ax(ax, title, size=10)
    ax.tick_params(labelsize=7)
    plt.tight_layout()
    st.pyplot(fig)


def compute_inertia(X: np.ndarray, labels: np.ndarray) -> float:
    X = np.asarray(X, dtype=float)
    wcss = 0.0
    for k in np.unique(labels):
        if k == -1:
            continue
        pts = X[labels == k]
        mu  = pts.mean(axis=0)
        wcss += float(((pts - mu) ** 2).sum())
    return round(wcss, 4)


def compute_silhouette(X: np.ndarray, labels: np.ndarray) -> float | None:
    from sklearn.metrics import silhouette_score as _sil
    X = np.asarray(X, dtype=float)
    mask = labels != -1
    valid_labels = labels[mask]
    if len(set(valid_labels)) < 2 or mask.sum() < 2:
        return None
    try:
        sample = 5000 if mask.sum() > 5000 else None        # silhouette is O(n²): sample large datasets
        return round(float(_sil(X[mask], valid_labels, sample_size=sample, random_state=42)), 4)
    except Exception:
        return None


def compute_davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float | None:
    from sklearn.metrics import davies_bouldin_score as _db
    X = np.asarray(X, dtype=float)
    mask = labels != -1
    valid_labels = labels[mask]
    if len(set(valid_labels)) < 2:
        return None
    try:
        return round(float(_db(X[mask], valid_labels)), 4)
    except Exception:
        return None


def compute_calinski_harabasz(X: np.ndarray, labels: np.ndarray) -> float | None:
    from sklearn.metrics import calinski_harabasz_score as _ch
    X = np.asarray(X, dtype=float)
    mask = labels != -1
    valid_labels = labels[mask]
    if len(set(valid_labels)) < 2:
        return None
    try:
        return round(float(_ch(X[mask], valid_labels)), 4)
    except Exception:
        return None


def build_metrics_table(
    X: np.ndarray,
    clusterings: dict,
) -> pd.DataFrame:
    X = np.asarray(X, dtype=float)
    rows = []
    global_centroid = X.mean(axis=0)

    for method, labels in clusterings.items():
        labels = np.asarray(labels)
        bcss = 0.0
        for k in np.unique(labels):
            if k == -1:
                continue
            pts = X[labels == k]
            mu  = pts.mean(axis=0)
            bcss += len(pts) * float(((mu - global_centroid) ** 2).sum())

        rows.append({
            "Method":              method,
            "Inertie W ↓":         compute_inertia(X, labels),
            "Silhouette ↑":        compute_silhouette(X, labels),
            "Davies-Bouldin ↓":    compute_davies_bouldin(X, labels),
            "Calinski-Harabasz ↑": compute_calinski_harabasz(X, labels),
            "BCSS ↑":              round(bcss, 4),
        })

    return pd.DataFrame(rows).set_index("Method")

@st.cache_data(show_spinner="Computing the metrics…")
def cached_metrics_table(X, clusterings):
    return build_metrics_table(X, clusterings)


#  page config 
st.set_page_config(page_title="FD", layout="wide", page_icon="")

import sys as _sys
_need = {"ui_helpers": "8", "supervised_ui": "7", "supervised_models": "9", "preprocessing_pipeline": "9"}
_outdated = [m + ".py" for m, v in _need.items() if getattr(_sys.modules.get(m), "__version__", None) != v]
if _outdated:
    st.error("These files are out of date: " + ", ".join(_outdated) + ". Replace them with the latest versions "
             "(all files must be replaced together), then stop the app (Ctrl+C) and start it again.")
    st.stop()

#  global CSS 
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Chivo+Mono:ital,wght@0,300;0,400;0,500;0,700&family=Roboto:wght@300;400;500;600;700&display=swap');

/*  reset & base  */
html, body, [class*="css"] {
    font-family: 'Roboto', sans-serif;
    color: #1e293b;
}

/*  app background  */
[data-testid="stAppViewContainer"],
.stApp {
    background: linear-gradient(-45deg, #f8fafc, #f1f5f9, #e2e8f0, #ffffff) !important;
    background-size: 400% 400% !important;
    animation: gradientBG 20s ease infinite !important;
}

@keyframes gradientBG {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding-top: 0 !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1400px !important;
    margin: 0 auto !important;
}

/*  ALL TEXT dark / visible  */
p, span, label, div, li, h1, h2, h3, h4, h5, h6,
.stMarkdown, .stMarkdown p,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"],
.stText, .element-container {
    color: #1e293b !important;
}

/*  Metric cards  */
[data-testid="stMetric"] {
    background: #ffffff !important;
    border: 1px solid rgba(49,130,206,0.2) !important;
    border-radius: 16px !important;
    padding: 20px 24px !important;
    box-shadow: 0 4px 6px rgba(0,0,0,0.02);
    transition: transform 0.2s, box-shadow 0.2s;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(0,0,0,0.08);
}
[data-testid="stMetricLabel"] {
    color: #2b6cb0 !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    text-transform: uppercase !important;
    letter-spacing: 1px !important;
}
[data-testid="stMetricValue"] {
    color: #0f172a !important;
    font-family: 'Chivo Mono', monospace !important;
    font-size: 28px !important;
    font-weight: 700 !important;
}

/*  DROP ZONE  */
[data-testid="stFileUploader"],
[data-testid="stFileUploader"] div,
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] label {
    background-color: transparent !important;
}

[data-testid="stFileUploader"] {
    border: 2.5px dashed #3182ce !important;
    border-radius: 20px !important;
    padding: 32px 24px !important;
}

[data-testid="stFileUploader"]:hover {
    background-color: #f0f7ff !important;
}

[data-testid="stFileUploader"] * {
    color: #1e293b !important;
}

[data-testid="stFileUploader"] button {
    background: #3182ce !important;
    color: white !important;
    border-radius: 10px !important;
    border: none !important;
}

/*  Upload Header  */
.upload-header {
    margin-top: 2rem;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-direction: column;
}

.upload-title {
    font-family: 'Chivo Mono', monospace;
    font-size: 36px;
    font-weight: 800;
    color: #0f172a;
    margin-bottom: 6px;
}

.upload-subtitle {
    font-size: 15px;
    color: #475569;
    line-height: 1.5;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}

.upload-subtitle small {
    color: #94a3b8;
    font-size: 12px;
}

.highlight {
    color: #3182ce;
    font-weight: 600;
    cursor: pointer;
}

/*  section headers — CENTERED & LARGER  */
.section-title {
    font-family: 'Chivo Mono', monospace;
    font-size: 36px;
    font-weight: 800;
    color: #0f172a !important;
    margin: 56px 0 20px;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 12px;
    letter-spacing: -0.5px;
    text-align: center;
    width: 100%;
}

.section-title::before {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(49,130,206,0.5));
    border-radius: 2px;
}

.section-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(49,130,206,0.5), transparent);
    border-radius: 2px;
}

/*  Expanders  */
[data-testid="stExpander"] {
    background: #ffffff !important;
    border: 1px solid rgba(49,130,206,0.2) !important;
    border-radius: 16px !important;
    margin-bottom: 12px !important;
    box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    overflow: hidden;
}
[data-testid="stExpander"]:hover {
    border-color: rgba(49,130,206,0.4) !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary *,
[data-testid="stExpander"] > div > div > div > div:first-child {
    color: #1e293b !important;
    font-weight: 600 !important;
}
[data-testid="stExpander"] summary svg {
    fill: #3182ce !important;
}
/* ── EXPANDER: fully white ───────────────────────────────────────── */
[data-testid="stExpander"],
[data-testid="stExpander"] > div,
[data-testid="stExpander"] > div > div,
[data-testid="stExpander"] > div > div > div,
[data-testid="stExpander"] > div > div > div > div,
[data-testid="stExpander"] details,
[data-testid="stExpander"] details > summary,
[data-testid="stExpander"] section,
[data-testid="stExpander"] [data-testid="stVerticalBlock"],
[data-testid="stExpander"] [data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #ffffff !important;
    background: #ffffff !important;
    color: #1e293b !important;
}
[data-testid="stExpander"] summary {
    background-color: #f8fafc !important;
    color: #1e293b !important;
    border-bottom: 1px solid rgba(49,130,206,0.15) !important;
}
[data-testid="stExpander"] summary:hover {
    background-color: #eff6ff !important;
}
[data-testid="stExpander"] summary *,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span {
    color: #1e293b !important;
}
/* All children inside expander body */
[data-testid="stExpander"] * {
    --background-color: #ffffff;
}
[data-testid="stExpander"] [data-baseweb="select"] > div,
[data-testid="stExpander"] [data-baseweb="base-input"],
[data-testid="stExpander"] input,
[data-testid="stExpander"] textarea {
    background-color: #ffffff !important;
    color: #1e293b !important;
}

/*  success / info / warning  */
.stSuccess, [data-testid="stAlert"][kind="success"],
div[data-baseweb="notification"][kind="positive"] {
    background: rgba(72,187,120,0.1) !important;
    border: 1px solid rgba(72,187,120,0.4) !important;
    border-left: 4px solid #48bb78 !important;
    border-radius: 12px !important;
    color: #22543d !important;
}
.stWarning, [data-testid="stAlert"][kind="warning"],
div[data-baseweb="notification"][kind="warning"] {
    background: rgba(237,137,54,0.1) !important;
    border: 1px solid rgba(237,137,54,0.4) !important;
    border-left: 4px solid #ed8936 !important;
    border-radius: 12px !important;
    color: #7b341e !important;
}
.stInfo, [data-testid="stAlert"][kind="info"],
div[data-baseweb="notification"][kind="info"] {
    background: rgba(66,153,225,0.1) !important;
    border: 1px solid rgba(66,153,225,0.4) !important;
    border-left: 4px solid #4299e1 !important;
    border-radius: 12px !important;
    color: #2a4365 !important;
}
.stError, [data-testid="stAlert"][kind="error"] {
    background: rgba(245,101,101,0.1) !important;
    border: 1px solid rgba(245,101,101,0.4) !important;
    border-left: 4px solid #f56565 !important;
    border-radius: 12px !important;
    color: #742a2a !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] * {
    color: inherit !important;
}

/*  buttons  */
.stButton > button {
    background: linear-gradient(135deg, #3182ce, #4299e1) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Roboto', sans-serif !important;
    font-weight: 600 !important;
    padding: 10px 22px !important;
    transition: transform .15s, box-shadow .15s !important;
    box-shadow: 0 4px 10px rgba(49,130,206,.2) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 15px rgba(49,130,206,.35) !important;
    color: #ffffff !important;
}

/*  ── ALL FORM WIDGETS: white bg, dark text ─────────────────────── */

/* Selectbox & Multiselect — container */
[data-testid="stSelectbox"],
[data-testid="stMultiSelect"],
[data-testid="stSelectbox"] > div,
[data-testid="stMultiSelect"] > div,
[data-testid="stSelectbox"] > div > div,
[data-testid="stMultiSelect"] > div > div,
[data-testid="stSelectbox"] > label,
[data-testid="stMultiSelect"] > label {
    background-color: #ffffff !important;
    background: #ffffff !important;
    color: #1e293b !important;
}
[data-testid="stSelectbox"] *,
[data-testid="stMultiSelect"] * {
    background-color: #ffffff !important;
    color: #1e293b !important;
}
/* The visible input box */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
    background-color: #ffffff !important;
    border: 1px solid rgba(49,130,206,0.35) !important;
    border-radius: 10px !important;
    color: #1e293b !important;
}
/* Dropdown list panel */
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[data-baseweb="menu"] > ul,
[data-baseweb="select"] ul,
[role="listbox"],
[role="listbox"] > li {
    background-color: #ffffff !important;
    background: #ffffff !important;
    color: #1e293b !important;
}
[data-baseweb="popover"] [role="option"],
[data-baseweb="menu"] li,
[role="listbox"] li,
[role="option"] {
    background-color: #ffffff !important;
    color: #1e293b !important;
}
[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="menu"] li:hover,
[role="option"]:hover,
[aria-selected="true"] {
    background-color: rgba(49,130,206,0.1) !important;
    color: #1e293b !important;
}
/* Multiselect tags */
[data-baseweb="tag"] {
    background: rgba(49,130,206,0.15) !important;
    border: 1px solid rgba(49,130,206,0.3) !important;
    border-radius: 6px !important;
}
[data-baseweb="tag"] span { color: #2b6cb0 !important; }

/* Radio buttons */
[data-testid="stRadio"],
[data-testid="stRadio"] > div,
[data-testid="stRadio"] > div > div,
[data-testid="stRadio"] label,
[data-testid="stRadio"] * {
    background-color: transparent !important;
    color: #1e293b !important;
}

/* Checkbox */
[data-testid="stCheckbox"],
[data-testid="stCheckbox"] > label,
[data-testid="stCheckbox"] * {
    background-color: transparent !important;
    color: #1e293b !important;
}
/* …but keep the fill of a ticked box, otherwise checked and unchecked look the same */
[data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type,
[data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type {
    background-color: #3182ce !important;
    border-color: #3182ce !important;
}
[data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type svg,
[data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type polyline {
    stroke: #ffffff !important;
    color: #ffffff !important;
}

/* Number input */
[data-testid="stNumberInput"],
[data-testid="stNumberInput"] > div,
[data-testid="stNumberInput"] input {
    background-color: #ffffff !important;
    border: 1px solid rgba(49,130,206,0.3) !important;
    border-radius: 10px !important;
    color: #1e293b !important;
}
[data-testid="stNumberInput"] button {
    background-color: #eff6ff !important;
    color: #1e293b !important;
    border: none !important;
}

/* Text input */
[data-testid="stTextInput"],
[data-testid="stTextInput"] > div,
[data-testid="stTextInput"] input {
    background-color: #ffffff !important;
    border: 1px solid rgba(49,130,206,0.3) !important;
    border-radius: 10px !important;
    color: #1e293b !important;
}

/* Slider */
[data-testid="stSlider"] { background-color: transparent !important; }
[data-testid="stSlider"] * { color: #1e293b !important; }
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background: #3182ce !important;
}

/* Generic baseweb inputs */
[data-baseweb="base-input"],
[data-baseweb="input"],
[data-baseweb="input"] > div {
    background-color: #ffffff !important;
    color: #1e293b !important;
}

/* Kill any remaining dark backgrounds from baseweb theme */
[class*="st-"] { --background-color: #ffffff; }

/*  ── TABLES: white background, dark text ──────────────────────────── */
[data-testid="stDataFrame"] {
    border-radius: 12px !important;
    overflow: hidden !important;
    border: 1px solid rgba(49,130,206,0.3) !important;
    background-color: #ffffff !important;
}

/* All cells & text inside dataframes */
[data-testid="stDataFrame"] *,
[data-testid="stDataFrame"] div,
[data-testid="stDataFrame"] span,
[data-testid="stDataFrame"] p {
    color: #0f172a !important;
    background-color: transparent !important;
}

/* st.table (static HTML table) */
[data-testid="stTable"] {
    background-color: #ffffff !important;
    border-radius: 12px !important;
    overflow: hidden !important;
    border: 1px solid rgba(49,130,206,0.3) !important;
}

[data-testid="stTable"] table {
    background-color: #ffffff !important;
    color: #0f172a !important;
    width: 100% !important;
}

[data-testid="stTable"] th {
    background-color: #eff6ff !important;
    color: #1e40af !important;
    font-weight: 600 !important;
    padding: 10px 14px !important;
    border-bottom: 2px solid rgba(49,130,206,0.3) !important;
}

[data-testid="stTable"] td {
    background-color: #ffffff !important;
    color: #0f172a !important;
    padding: 8px 14px !important;
    border-bottom: 1px solid rgba(49,130,206,0.1) !important;
}

[data-testid="stTable"] tr:nth-child(even) td {
    background-color: #f8fafc !important;
}

[data-testid="stTable"] tr:hover td {
    background-color: #eff6ff !important;
}

/* Glide data grid (stDataFrame internals) */
.dvn-scroller,
.gdg-cell,
.dvn-stack,
[class*="dvn-"],
[class*="gdg-"] {
    background: #ffffff !important;
    color: #0f172a !important;
}
/* ──────────────────────────────────────────────────────────────────── */

/*  code blocks  */
code, pre, [data-testid="stCode"] {
    background: rgba(0,0,0,0.04) !important;
    color: #1e293b !important;
    border: 1px solid rgba(49,130,206,0.2) !important;
    border-radius: 8px !important;
}

/*  subheader / write  */
.stSubheader, h3 {
    color: #2b6cb0 !important;
    font-family: 'Chivo Mono', monospace !important;
}

/*  column spacing  */
[data-testid="column"] {
    padding: 0 8px !important;
}
</style>
""", unsafe_allow_html=True)


#  design system v2 
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* ═══════════ DESIGN SYSTEM v2 ═══════════ */
:root {
    --blue: #2b6cb0; --blue-500: #3182ce; --blue-50: #eff6ff;
    --orange: #dd6b20; --green: #2f9e5f;
    --ink: #0f172a; --ink-2: #475569; --ink-3: #94a3b8;
    --line: rgba(15,23,42,.08); --radius: 18px;
    --shadow-sm: 0 1px 2px rgba(15,23,42,.04), 0 4px 14px rgba(15,23,42,.04);
    --shadow-md: 0 10px 34px rgba(15,23,42,.10);
}
html, body, [class*="css"], .stApp { font-family: 'Inter', 'Roboto', sans-serif; }
html, [data-testid="stMain"], section.main { scroll-behavior: smooth; }

/* ── hero action buttons ── */
.st-key-mode_switch { margin: -6px 0 0; }
.st-key-mode_switch .stButton > button {
    height: 66px; font-size: 16px !important; font-weight: 700 !important; letter-spacing: -.01em;
    border-radius: 18px !important; transition: all .2s ease !important;
}
.st-key-mode_switch .stButton > button[kind="secondary"],
.st-key-mode_switch .stButton > button[data-testid="stBaseButton-secondary"] {
    background: #ffffff !important; color: var(--ink) !important;
    border: 1.5px solid rgba(49,130,206,.28) !important; box-shadow: var(--shadow-sm) !important;
}
.st-key-mode_switch .stButton > button[kind="secondary"] p,
.st-key-mode_switch .stButton > button[data-testid="stBaseButton-secondary"] p { color: var(--ink) !important; }
.st-key-mode_switch .stButton > button[kind="primary"] p,
.st-key-mode_switch .stButton > button[data-testid="stBaseButton-primary"] p { color: #ffffff !important; }
.st-key-mode_switch .stButton > button:hover { transform: translateY(-3px) !important; box-shadow: var(--shadow-md) !important; }
.mode-caption { display: flex; justify-content: center; flex-wrap: wrap; gap: 8px; margin: 18px 0 0; }

/* ── chips ── */
.dm-chip {
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px; border-radius: 999px;
    font-size: 12px; font-weight: 600; background: var(--blue-50); color: var(--blue) !important;
    border: 1px solid rgba(49,130,206,.2); margin: 0 4px 4px 0;
}
.dm-chip.ok   { background: #e9f9ef; color: #1f7a48 !important; border-color: rgba(47,158,95,.25); }
.dm-chip.warn { background: #fff4e8; color: #b5510f !important; border-color: rgba(221,107,32,.25); }

/* ── upload header ── */
.upload-header { margin-top: 7rem !important; gap: 10px; }
.upload-title { font-family: 'Inter', sans-serif !important; font-size: 40px !important; letter-spacing: -.03em; }

/* ── section header ── */
.sec-head { display: flex; align-items: center; gap: 18px; margin: 76px 0 24px; scroll-margin-top: 96px; }
.sec-step {
    font-family: 'Chivo Mono', monospace; font-size: 14px; font-weight: 700; letter-spacing: 1px;
    color: var(--blue-500) !important; background: var(--blue-50); border: 1px solid rgba(49,130,206,.25);
    border-radius: 14px; padding: 12px 14px;
}
.sec-title { font-size: 28px; font-weight: 700; letter-spacing: -.025em; color: var(--ink) !important; line-height: 1.15; }
.sec-sub { margin-top: 5px; font-size: 14.5px; color: var(--ink-2) !important; }
.dm-subhead {
    margin: 30px 0 12px; font-size: 12px; font-weight: 700; letter-spacing: 1.6px; text-transform: uppercase;
    color: var(--ink-3) !important; display: flex; align-items: center; gap: 12px;
}
.dm-subhead::after { content: ''; flex: 1; height: 1px; background: var(--line); }

/* ── stat cards ── */
.dm-stats { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 16px; margin-bottom: 20px; }
@media (max-width: 900px) { .dm-stats { grid-template-columns: repeat(2, minmax(0,1fr)); } }
.dm-stat {
    display: flex; align-items: center; gap: 16px; background: #fff; border: 1px solid var(--line);
    border-radius: var(--radius); padding: 20px 22px; box-shadow: var(--shadow-sm); transition: all .2s ease;
}
.dm-stat:hover { transform: translateY(-3px); box-shadow: var(--shadow-md); }
.dm-stat-ic {
    width: 48px; height: 48px; border-radius: 14px; display: grid; place-items: center; flex: none;
    background: var(--blue-50); color: var(--blue-500) !important;
}
.dm-stat-ic svg { width: 22px; height: 22px; }
.dm-stat.warn .dm-stat-ic { background: #fff4e8; color: var(--orange) !important; }
.dm-stat.ok   .dm-stat-ic { background: #e9f9ef; color: var(--green) !important; }
.dm-stat-label { font-size: 11.5px; font-weight: 600; letter-spacing: 1.2px; text-transform: uppercase; color: var(--ink-3) !important; }
.dm-stat-value { font-family: 'Chivo Mono', monospace; font-size: 30px; font-weight: 700; line-height: 1.15; color: var(--ink) !important; }
.dm-stat-sub { font-size: 12.5px; color: var(--ink-2) !important; }

/* ── file chip ── */
.dm-file {
    display: flex; align-items: center; gap: 14px; background: #fff; border: 1px solid var(--line);
    border-radius: 16px; padding: 14px 18px; box-shadow: var(--shadow-sm); margin: 18px 0 4px;
}
.dm-file-ic { width: 42px; height: 42px; border-radius: 12px; display: grid; place-items: center; background: var(--blue-50); color: var(--blue-500) !important; }
.dm-file-ic svg { width: 20px; height: 20px; }
.dm-file-name { font-weight: 600; color: var(--ink) !important; }
.dm-file-meta { font-size: 12.5px; color: var(--ink-3) !important; }
.dm-file .dm-chip { margin-left: auto; }

/* ── floating nav ── */
.dm-nav {
    position: fixed; top: 14px; left: 50%; transform: translateX(-50%); z-index: 9999;
    display: flex; align-items: center; gap: 4px; padding: 6px 8px 6px 20px;
    background: rgba(255,255,255,.82); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
    border: 1px solid var(--line); border-radius: 999px; box-shadow: var(--shadow-md);
}
.dm-nav-brand { font-family: 'Chivo Mono', monospace; font-weight: 700; font-size: 13px; margin-right: 12px; color: var(--ink) !important; }
.dm-nav a {
    padding: 8px 14px; border-radius: 999px; font-size: 13px; font-weight: 500;
    color: var(--ink-2) !important; text-decoration: none !important; transition: all .15s;
}
.dm-nav a:hover { background: var(--blue-50); color: var(--blue) !important; }
.dm-nav-mode {
    margin-left: 6px; padding: 8px 14px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: linear-gradient(135deg, #3182ce, #4299e1); color: #fff !important;
}
@media (max-width: 760px) { .dm-nav a, .dm-nav-brand { display: none; } }

/* ── tables ── */
.dm-table-wrap {
    max-height: 440px; overflow: auto; background: #fff; border: 1px solid var(--line) !important;
    border-radius: 14px; box-shadow: var(--shadow-sm); margin-bottom: 14px;
}
.dm-table-wrap .dm-table { width: 100%; border-collapse: separate !important; border-spacing: 0; font-size: 13px; border: none !important; }
.dm-table-wrap .dm-table th {
    position: sticky; top: 0; z-index: 1; text-align: left; white-space: nowrap;
    padding: 12px 16px !important; font-size: 11.5px; font-weight: 700; letter-spacing: .7px; text-transform: uppercase;
    background: #f8fafc !important; color: #334155 !important; border: none !important; border-bottom: 1px solid var(--line) !important;
}
.dm-table-wrap .dm-table td {
    padding: 10px 16px !important; white-space: nowrap; background: #fff !important; color: var(--ink) !important;
    border: none !important; border-bottom: 1px solid #f1f5f9 !important;
}
.dm-table-wrap .dm-table tbody tr:nth-child(even) td { background: #fbfcfe !important; }
.dm-table-wrap .dm-table tbody tr:hover td { background: var(--blue-50) !important; }
.dm-table-wrap .dm-table tr:last-child td { border-bottom: none !important; }
.dm-table-wrap .dm-table .num { text-align: right; font-family: 'Chivo Mono', monospace; font-variant-numeric: tabular-nums; }
.dm-table-wrap .dm-table .na { color: #cbd5e1 !important; }

/* ── expanders, alerts, dropzone polish ── */
[data-testid="stExpander"] { border: 1px solid var(--line) !important; border-radius: var(--radius) !important; box-shadow: var(--shadow-sm) !important; }
[data-testid="stExpander"] summary { padding: 14px 20px !important; font-size: 15px; }
[data-testid="stAlert"] { border-radius: 14px !important; }
[data-testid="stFileUploader"] { background: rgba(255,255,255,.75) !important; box-shadow: var(--shadow-sm); transition: all .2s ease; }
[data-testid="stFileUploader"]:hover { box-shadow: var(--shadow-md); transform: translateY(-2px); }

/* ── supervised: tabs ── */
[data-baseweb="tab-list"] {
    gap: 6px !important; background: #fff; border: 1px solid var(--line); border-radius: 16px;
    padding: 6px !important; box-shadow: var(--shadow-sm);
}
[data-baseweb="tab"] { height: 46px !important; border-radius: 11px !important; padding: 0 22px !important; background: transparent !important; }
[data-baseweb="tab"] * { color: var(--ink-2) !important; font-weight: 600 !important; }
[data-baseweb="tab"][aria-selected="true"] { background: linear-gradient(135deg, #3182ce, #4299e1) !important; box-shadow: 0 4px 12px rgba(49,130,206,.3); }
[data-baseweb="tab"][aria-selected="true"] * { color: #ffffff !important; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }
[data-baseweb="tab-panel"] { padding-top: 22px !important; }

/* ── supervised: algorithm card ── */
.dm-algo { background: #fff; border: 1px solid var(--line); border-radius: var(--radius); padding: 22px 24px; box-shadow: var(--shadow-sm); margin-bottom: 16px; }
.dm-algo-top { margin-bottom: 8px; }
.dm-algo-desc { font-size: 15px; line-height: 1.6; color: var(--ink) !important; margin-bottom: 12px; }
.dm-algo-best { display: flex; align-items: center; flex-wrap: wrap; gap: 4px; }
.dm-algo-best > span:first-child { font-size: 12px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; color: var(--ink-3) !important; margin-right: 10px; }

/* ── supervised: target distribution ── */
.dm-bars { margin: 14px 0 6px; max-width: 560px; }
.dm-bars-t { font-size: 12px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; color: var(--ink-3) !important; margin-bottom: 8px; }
.dm-bar { display: grid; grid-template-columns: 110px 1fr 46px; align-items: center; gap: 12px; margin: 5px 0; font-size: 13px; }
.dm-bar-l { color: var(--ink) !important; font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.dm-bar-t { height: 10px; background: #eef2f7; border-radius: 99px; overflow: hidden; }
.dm-bar-t i { display: block; height: 100%; border-radius: 99px; background: linear-gradient(90deg, #3182ce, #63b3ed); }
.dm-bar-v { font-family: 'Chivo Mono', monospace; color: var(--ink-2) !important; text-align: right; }

/* ── supervised: network preview & result skeleton ── */
.dm-net { background: linear-gradient(180deg, #fbfdff, #f4f8fd); border: 1px solid var(--line); border-radius: 16px; padding: 14px; margin-top: 12px; }
.dm-net svg { width: 100%; height: auto; max-height: 270px; }
.dm-kpis { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 14px; margin-bottom: 14px; }
@media (max-width: 900px) { .dm-kpis { grid-template-columns: repeat(2, minmax(0,1fr)); } }
.dm-kpi { background: #fff; border: 1px solid var(--line); border-radius: 16px; padding: 16px 20px; box-shadow: var(--shadow-sm); }
.dm-kpi .l { font-size: 11.5px; font-weight: 600; letter-spacing: 1.2px; text-transform: uppercase; color: var(--ink-3) !important; }
.dm-kpi .v { font-family: 'Chivo Mono', monospace; font-size: 28px; font-weight: 700; color: #cbd5e1 !important; }
.dm-panel {
    min-height: 230px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px;
    border: 1.5px dashed rgba(49,130,206,.35); border-radius: 16px; text-align: center;
    background: repeating-linear-gradient(45deg, rgba(255,255,255,.7), rgba(255,255,255,.7) 12px, rgba(239,246,255,.7) 12px, rgba(239,246,255,.7) 24px);
}
.dm-panel b { font-size: 15px; color: var(--ink) !important; }
.dm-panel span { font-size: 12.5px; color: var(--ink-3) !important; }
</style>
""", unsafe_allow_html=True)

#  design system v2.1 fixes 
st.markdown("""
<style>
/* ═══════════ v2.1 — light-only, clean borders, long-text handling ═══════════ */
:root, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { color-scheme: light; }
.block-container { padding-left: 2.5rem !important; padding-right: 2.5rem !important; }

/* never clip shadows / borders of custom cards */
[data-testid="stMarkdownContainer"], [data-testid="stMarkdown"], [data-testid="stElementContainer"] { overflow: visible !important; }
.dm-stats, .dm-kpis { padding: 2px 2px 12px; }
.dm-file { margin-bottom: 14px; }

/* expanders: ONE clean rounded border (Streamlit also draws one on <details>) */
[data-testid="stExpander"] {
    border: none !important; box-shadow: none !important; border-radius: 0 !important;
    background: transparent !important; overflow: visible !important; margin-bottom: 14px !important;
}
[data-testid="stExpander"] details {
    border: 1px solid var(--line) !important; border-radius: 18px !important; overflow: hidden !important;
    background: #ffffff !important; box-shadow: var(--shadow-sm) !important;
}
[data-testid="stExpander"] details > summary { border-bottom: none !important; border-radius: 0 !important; }
[data-testid="stExpander"] details[open] > summary { border-bottom: 1px solid var(--line) !important; }
[data-testid="stExpanderDetails"] { padding: 12px 22px 22px !important; }
[data-testid="stExpander"] summary p {
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 100%;
}

/* dropzone: remove the inner duplicate border that looks cut */
[data-testid="stFileUploaderDropzone"] { border: none !important; background: transparent !important; }
[data-testid="stFileUploader"] { overflow: visible !important; }

/* alerts: a rounded box with a coloured left bar looks cropped — use a plain tinted box */
[data-testid="stAlert"] { border-left-width: 1px !important; overflow: hidden; }

/* tabs: room for the shadow */
[data-baseweb="tabs"] { overflow: visible !important; padding: 2px 2px 10px; }

/* buttons and tab bars: the same card look as the mode switch */
.stButton > button, [data-testid="stDownloadButton"] > button {
    background: #ffffff !important; color: var(--ink) !important;
    border: 1.5px solid rgba(49,130,206,.28) !important; border-radius: 14px !important;
    box-shadow: var(--shadow-sm) !important; font-weight: 600 !important; padding: 10px 22px !important;
    transition: transform .15s, box-shadow .15s, border-color .15s !important;
}
.stButton > button p, [data-testid="stDownloadButton"] > button p { color: var(--ink) !important; }
.stButton > button:hover { transform: translateY(-2px) !important; box-shadow: var(--shadow-md) !important; border-color: #3182ce !important; }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #3182ce, #4299e1) !important; border-color: transparent !important;
    box-shadow: 0 6px 16px rgba(49,130,206,.3) !important;
}
.stButton > button[kind="primary"] p, .stButton > button[data-testid="stBaseButton-primary"] p { color: #ffffff !important; }
.stButton > button:disabled { opacity: .45; transform: none !important; box-shadow: none !important; }
[data-baseweb="tab-list"] { background: transparent !important; border: none !important; box-shadow: none !important; padding: 2px !important; gap: 10px !important; }
[data-baseweb="tab"] {
    height: 52px !important; padding: 0 24px !important; background: #ffffff !important;
    border: 1.5px solid rgba(49,130,206,.28) !important; border-radius: 14px !important;
    box-shadow: var(--shadow-sm) !important; transition: transform .15s, box-shadow .15s !important;
}
[data-baseweb="tab"]:hover { transform: translateY(-2px); box-shadow: var(--shadow-md) !important; }
[data-baseweb="tab"][aria-selected="true"] { background: linear-gradient(135deg, #3182ce, #4299e1) !important; border-color: transparent !important; box-shadow: 0 6px 16px rgba(49,130,206,.3) !important; }

/* buttons: also match the newer Streamlit markup (data-testid) */
button[data-testid="stBaseButton-secondary"], [data-testid="stButton"] button[kind="secondary"] {
    background: #ffffff !important; background-color: #ffffff !important; color: var(--ink) !important;
    border: 1.5px solid rgba(49,130,206,.28) !important; border-radius: 14px !important;
    box-shadow: var(--shadow-sm) !important; font-weight: 600 !important;
}
button[data-testid="stBaseButton-secondary"] *, [data-testid="stButton"] button[kind="secondary"] * { color: var(--ink) !important; }
button[data-testid="stBaseButton-secondary"]:hover { border-color: #3182ce !important; box-shadow: var(--shadow-md) !important; }
button[data-testid="stBaseButton-primary"], [data-testid="stButton"] button[kind="primary"] {
    background: linear-gradient(135deg, #3182ce, #4299e1) !important; color: #ffffff !important;
    border: none !important; border-radius: 14px !important; box-shadow: 0 6px 16px rgba(49,130,206,.3) !important; font-weight: 600 !important;
}
button[data-testid="stBaseButton-primary"] *, [data-testid="stButton"] button[kind="primary"] * { color: #ffffff !important; }

/* tab selector: pill buttons with comfortable spacing */
[class*="st-key-pilltabs_"] { margin: 6px 0 16px; }
[class*="st-key-pilltabs_"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 12px !important; justify-content: flex-start !important; }
[class*="st-key-pilltabs_"] [data-testid="stColumn"] { width: auto !important; flex: 0 0 auto !important; min-width: 0 !important; }
[class*="st-key-pilltabs_"] button {
    height: 44px !important; padding: 0 24px !important; border-radius: 999px !important;
    font-size: 15px !important; font-weight: 700 !important; white-space: nowrap !important;
    box-shadow: none !important; transition: background .15s, box-shadow .15s, transform .15s !important;
}
[class*="st-key-pilltabs_"] button[data-testid="stBaseButton-secondary"], [class*="st-key-pilltabs_"] button[kind="secondary"] {
    background: #eff6ff !important; border: 1px solid rgba(49,130,206,.30) !important; color: #2b6cb0 !important;
}
[class*="st-key-pilltabs_"] button[data-testid="stBaseButton-secondary"] *, [class*="st-key-pilltabs_"] button[kind="secondary"] * { color: #2b6cb0 !important; }
[class*="st-key-pilltabs_"] button[data-testid="stBaseButton-secondary"]:hover { background: #dbeafe !important; border-color: #3182ce !important; transform: translateY(-1px) !important; }
[class*="st-key-pilltabs_"] button[data-testid="stBaseButton-primary"], [class*="st-key-pilltabs_"] button[kind="primary"] {
    background: linear-gradient(135deg, #3182ce, #4299e1) !important; border: 1px solid transparent !important;
    box-shadow: 0 6px 16px rgba(49,130,206,.30) !important;
}
[class*="st-key-pilltabs_"] button[data-testid="stBaseButton-primary"] *, [class*="st-key-pilltabs_"] button[kind="primary"] * { color: #ffffff !important; }

/* pill selector (replaces the tab bar: no underline at all) */
[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pills"], [data-testid="stButtonGroup"] button[data-testid="stBaseButton-pillsActive"] {
    height: 44px !important; padding: 0 22px !important; border-radius: 999px !important;
    background: var(--blue-50) !important; border: 1px solid rgba(49,130,206,.25) !important; box-shadow: none !important;
}
[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pills"] * { color: var(--blue) !important; font-weight: 700 !important; font-size: 15px !important; }
[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pills"]:hover { background: #dbeafe !important; }
[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pillsActive"] {
    background: linear-gradient(135deg, #3182ce, #4299e1) !important; border-color: transparent !important;
    box-shadow: 0 4px 12px rgba(49,130,206,.3) !important;
}
[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pillsActive"] * { color: #ffffff !important; font-weight: 700 !important; font-size: 15px !important; }
[data-testid="stButtonGroup"] { gap: 10px !important; flex-wrap: wrap !important; }

/* tabs as pills (same look as the algorithm chips) */
[role="tablist"], [data-baseweb="tab-list"] {
    background: transparent !important; border: none !important; box-shadow: none !important;
    padding: 2px 0 !important; gap: 10px !important; flex-wrap: wrap !important;
}
[role="tab"], [data-baseweb="tab"] {
    height: 44px !important; padding: 0 22px !important; border-radius: 999px !important;
    background: var(--blue-50) !important; border: 1px solid rgba(49,130,206,.25) !important;
    box-shadow: none !important; transform: none !important; transition: background .15s, box-shadow .15s !important;
}
[role="tab"] *, [data-baseweb="tab"] * { color: var(--blue) !important; font-weight: 700 !important; font-size: 15px !important; }
[role="tab"]:hover, [data-baseweb="tab"]:hover { background: #dbeafe !important; transform: none !important; box-shadow: none !important; }
[role="tab"][aria-selected="true"], [data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #3182ce, #4299e1) !important; border-color: transparent !important;
    box-shadow: 0 4px 12px rgba(49,130,206,.3) !important;
}
[role="tab"][aria-selected="true"] *, [data-baseweb="tab"][aria-selected="true"] * { color: #ffffff !important; }
[role="tablist"]::after, [role="tablist"]::before, [role="tab"]::after, [role="tab"]::before { display: none !important; content: none !important; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; background: transparent !important; height: 0 !important; }
[role="tablist"] > :not([role="tab"]) { display: none !important; }
[role="tablist"] { border-bottom: 0 !important; }
[role="tab"][aria-selected="true"] { border-bottom: 1px solid transparent !important; text-decoration: none !important; }

/* widgets: only the input box is white. Labels and wrappers stay transparent on the page background */
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *,
[data-testid="stSelectbox"], [data-testid="stMultiSelect"], [data-testid="stNumberInput"], [data-testid="stTextInput"],
[data-testid="stSelectbox"] > div, [data-testid="stMultiSelect"] > div, [data-testid="stNumberInput"] > div, [data-testid="stTextInput"] > div,
[data-testid="stSelectbox"] [data-baseweb="select"], [data-testid="stMultiSelect"] [data-baseweb="select"] {
    background: transparent !important; background-color: transparent !important; border: none !important; box-shadow: none !important;
}
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] * { color: var(--ink-2) !important; font-weight: 600 !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-testid="stNumberInput"] [data-baseweb="input"], [data-testid="stTextInput"] [data-baseweb="input"] {
    background: #ffffff !important; background-color: #ffffff !important;
    border: 1px solid rgba(49,130,206,.35) !important; border-radius: 10px !important; overflow: hidden;
}
[data-testid="stNumberInput"] [data-baseweb="base-input"], [data-testid="stTextInput"] [data-baseweb="base-input"],
[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input {
    background: transparent !important; background-color: transparent !important; border: none !important; box-shadow: none !important;
}
[data-testid="stNumberInput"] button { background: #eff6ff !important; border: none !important; }

/* widgets (stronger): everything inside a widget is transparent, then only the input box is painted white */
.stApp [data-testid="stSelectbox"], .stApp [data-testid="stSelectbox"] *,
.stApp [data-testid="stMultiSelect"], .stApp [data-testid="stMultiSelect"] *,
.stApp [data-testid="stNumberInput"], .stApp [data-testid="stNumberInput"] *,
.stApp [data-testid="stTextInput"], .stApp [data-testid="stTextInput"] *,
.stApp [data-testid="stSlider"], .stApp [data-testid="stCheckbox"], .stApp [data-testid="stRadio"],
.stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stWidgetLabel"] * {
    background: transparent !important; background-color: transparent !important; box-shadow: none !important;
}
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div,
.stApp [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
.stApp [data-testid="stNumberInput"] [data-baseweb="input"],
.stApp [data-testid="stTextInput"] [data-baseweb="input"] {
    background: #ffffff !important; background-color: #ffffff !important;
    border: 1px solid rgba(49,130,206,.35) !important; border-radius: 10px !important;
}
.stApp [data-testid="stNumberInput"] button { background: #eff6ff !important; }

/* leftover dark spots */
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] * { background: #ffffff !important; color: var(--ink) !important; }
[data-testid="stFileUploaderFile"] { border: 1px solid var(--line) !important; border-radius: 12px !important; margin-top: 8px; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: var(--ink-2) !important; }
[data-testid="stSlider"] [data-testid="stSliderThumbValue"],
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] { background: transparent !important; color: var(--ink-2) !important; }
[data-baseweb="input"][aria-disabled="true"], [data-baseweb="input"][aria-disabled="true"] > div,
[data-baseweb="select"][aria-disabled="true"] > div, input:disabled, textarea:disabled {
    background-color: #f1f5f9 !important; color: #64748b !important; -webkit-text-fill-color: #64748b !important;
}
[data-baseweb="tooltip"], [data-baseweb="tooltip"] > div, [data-testid="stTooltipContent"] { background: #ffffff !important; color: var(--ink) !important; }
pre, [data-testid="stCode"], [data-testid="stCode"] * { background: #f8fafc !important; color: var(--ink) !important; }

/* long / meaningless text → readable */
[data-testid="stMarkdownContainer"] code { white-space: pre-wrap !important; word-break: break-word; overflow-wrap: anywhere; }
.dm-table-wrap .dm-table th { max-width: 220px; overflow: hidden; text-overflow: ellipsis; }
.dm-table-wrap .dm-table td { max-width: 300px; overflow: hidden; text-overflow: ellipsis; }
.dm-table .clip { cursor: help; border-bottom: 1px dotted #cbd5e1; }
.dm-fullname {
    display: flex; align-items: center; gap: 10px; margin-bottom: 10px; padding: 10px 14px;
    background: #f8fafc; border: 1px solid var(--line); border-radius: 12px; font-size: 13px;
}
.dm-fullname span { color: var(--ink-3) !important; font-weight: 700; font-size: 11px; letter-spacing: 1px; text-transform: uppercase; }
.dm-fullname code { background: transparent !important; border: none !important; padding: 0 !important; color: var(--ink) !important; }

/* nav: home */
.dm-nav a.home { display: inline-flex; align-items: center; gap: 6px; color: var(--blue) !important; background: var(--blue-50); }
.dm-nav a.home svg { width: 15px; height: 15px; }
a.dm-nav-brand { text-decoration: none !important; }
</style>
""", unsafe_allow_html=True)
st.markdown('<div id="dm-top"></div>', unsafe_allow_html=True)

#  matplotlib global look 
plt.rcParams.update({
    "figure.dpi": 130, "figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e2e8f0", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.labelsize": 9,
    "axes.prop_cycle": plt.cycler(color=["#3182ce", "#ed8936", "#38a169", "#805ad5", "#e53e3e", "#319795"]),
})


#  HERO avec full width + plus de hauteur 
embed_html("""
<link href="https://fonts.googleapis.com/css2?family=Chivo+Mono:ital,wght@0,300;0,400;0,500;0,700&family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    background: transparent !important;
    overflow: hidden;
    font-family: 'Inter', sans-serif;
    padding: 0 !important;
    width: 100vw !important;
    height: 100% !important;
  }

  .hero-wrap {
    width: 100vw !important;
    max-width: none !important;
    height: 100% !important;
    min-height: 100vh;
    max-height: none !important;
    background: transparent !important;
    border-radius: 0 !important;
    padding: 56px 40px 36px !important;
    position: relative;
    overflow: hidden;
    border: none !important;
    border-bottom: 1px solid rgba(0, 0, 0, 0.05);
    margin: 0 !important;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    left: 0 !important;
    right: 0 !important;
  }

  @media (max-width: 768px) {
    .hero-wrap {
      padding: 30px 15px !important;
      min-height: 300px !important;
      max-height: 400px !important;
    }
    .hero-title {
      font-size: clamp(32px, 7vw, 52px) !important;
    }
  }

  .hero-eyebrow {
    font-family: 'Chivo Mono', monospace;
    font-size: 13px; font-weight: 600;
    letter-spacing: 4px; text-transform: uppercase;
    color: #2b6cb0;
    margin-bottom: 20px;
    position: relative; z-index: 10;
    display: inline-block;
    background: rgba(49, 130, 206, 0.1);
    padding: 6px 14px;
    border-radius: 8px;
    border: 1px solid rgba(49, 130, 206, 0.2);
  }

  .hero-title {
    font-family: 'Chivo Mono', monospace;
    font-size: clamp(48px, 8vw, 96px);
    font-weight: 800; color: #0f172a;
    line-height: 1.1; margin: 0 0 24px;
    position: relative; z-index: 10;
    letter-spacing: -1.5px;
  }

  #typed-text {
    background: linear-gradient(90deg, #2b6cb0, #dd6b20);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
  }

  #cursor {
    display: inline-block;
    width: 4px; height: 1em;
    background: #dd6b20;
    margin-left: 6px;
    vertical-align: text-bottom;
    border-radius: 2px;
    animation: blink 1s step-end infinite;
  }

  @keyframes blink { 0%,100%{opacity:1} 50%{opacity:0} }

  .blob { position:absolute; border-radius:50%; filter:blur(70px); opacity:.55; z-index:0;
          animation: float 14s ease-in-out infinite; }
  .blob.b1 { width:420px; height:420px; right:-80px; top:-60px;
             background: radial-gradient(circle, #bee3f8, transparent 70%); }
  .blob.b2 { width:360px; height:360px; right:18%; bottom:-120px; animation-delay:-6s;
             background: radial-gradient(circle, #fed7aa, transparent 70%); }
  @keyframes float { 0%,100%{transform:translate(0,0)} 50%{transform:translate(-30px,24px)} }

  .hero-sub { font-family:'Inter',sans-serif; font-size: clamp(15px,1.6vw,19px); color:#475569;
              max-width:660px; line-height:1.6; margin: -6px 0 28px; position:relative; z-index:10; }

  .hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    position: relative; z-index: 10;
    justify-content: flex-start;
  }

  .pill {
    font-family: 'Inter', sans-serif;
    background: rgba(0,0,0,0.03);
    border: 1px solid rgba(0,0,0,0.08);
    border-radius: 8px;
    padding: 8px 14px;
    font-size: 13px; font-weight: 500;
    color: rgba(15,23,42,0.9);
    backdrop-filter: blur(10px);
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    cursor: default;
  }

  .pill:hover {
    background: rgba(0,0,0,0.06);
    transform: translateY(-2px) scale(1.02);
    border-color: rgba(0,0,0,0.15);
    box-shadow: 0 4px 10px rgba(0,0,0,0.05);
  }
</style>

<div class="hero-wrap" id="dm-top">
  <div class="blob b1"></div><div class="blob b2"></div>
  <div class="hero-eyebrow"> DataMine Studio</div>
  <div class="hero-title">
    <span id="typed-text">Data Mining</span><span id="cursor"></span><br>
    Made Visual.
  </div>
  <div class="hero-sub">Import a dataset, clean it, and explore clustering and classification algorithms — step by step, visually.</div>
  <div class="hero-pills">
    <span class="pill">Exploratory Analysis</span>
    <span class="pill">Data Cleaning</span>
    <span class="pill">Normalisation</span>
    <span class="pill">K-Means</span>
    <span class="pill">AGNES</span>
    <span class="pill">DIANA</span>
    <span class="pill">k-NN</span>
    <span class="pill">C4.5</span>
    <span class="pill">CART</span>
    <span class="pill">Linear regression</span>
    <span class="pill">MLP</span>
  </div>
</div>

<script>
(function(){
  const words = [
    "Data Mining","Fouille de Données","Data Cleaning",
    "K-Means","AGNES","DIANA",
    "Normalisation","Clustering","Classification","k-NN","C4.5","CART","MLP"
  ];
  let wi=0, ci=0, deleting=false, pause=0;
  function tick(){
    const el = document.getElementById('typed-text');
    if(!el){ setTimeout(tick,100); return; }
    const word = words[wi];
    if(pause > 0){ pause--; setTimeout(tick, 80); return; }
    if(!deleting){
      ci++;
      el.textContent = word.slice(0, ci);
      if(ci === word.length){ pause = 35; deleting = true; }
      setTimeout(tick, 80);
    } else {
      ci--;
      el.textContent = word.slice(0, ci);
      if(ci === 0){ deleting = false; wi = (wi+1) % words.length; pause = 10; }
      setTimeout(tick, 35);
    }
  }
  tick();
})();
</script>
""", height=630)

#  MODE SWITCH (inside the hero section) 
if "app_mode" not in st.session_state:
    st.session_state.app_mode = "unsup"

def _set_mode(m):
    st.session_state.app_mode = m

with keyed_container("mode_switch"):
    _, _c1, _c2, _ = st.columns([1, 2, 2, 1])
    _c1.button("Unsupervised algorithms", key="btn_unsup", use_container_width=True,
               type="primary" if st.session_state.app_mode == "unsup" else "secondary",
               on_click=_set_mode, args=("unsup",))
    _c2.button("Supervised algorithms", key="btn_sup", use_container_width=True,
               type="primary" if st.session_state.app_mode == "sup" else "secondary",
               on_click=_set_mode, args=("sup",))

mode = st.session_state.app_mode
_MODE_ALGOS = {
    "unsup": ["K-Means", "AGNES", "DIANA"],
    "sup": ["k-NN", "Naive Bayes", "C4.5", "CART", "Linear regression", "MLP"],
}
st.markdown(
    '<div class="mode-caption">' + "".join(f'<span class="dm-chip">{a}</span>' for a in _MODE_ALGOS[mode]) + "</div>",
    unsafe_allow_html=True,
)

#  FILE UPLOAD 
st.markdown("""
<div class="upload-header">
  <span class="dm-chip">Get started</span>
  <div class="upload-title">Import your dataset</div>
  <div class="upload-subtitle">
    Drag and drop a file, or browse
    <small>CSV or ARFF, up to 200 MB</small>
  </div>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload a CSV or ARFF file",
    type=["csv", "arff"],
    label_visibility="visible"
)

# Values that mean "no data" in real-world files. pandas only knows a few of them.
MISSING_TOKENS = {
    "", "?", "-", "--", "---", "na", "n/a", "n.a.", "n.a", "#n/a", "#na", "nan",
    "null", "nil", "none", "missing", "unknown", "undefined", "not available", "not applicable",
    "no data", "empty", "blank", "#value!", "#div/0!", "<na>", "inf", "-inf", "+inf",
}


def normalize_missing(frame):
    """Turn every common "no data" marker into NaN, then re-detect numeric columns."""
    frame = frame.copy()
    for col in frame.columns:
        s = frame[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            frame[col] = s.replace([np.inf, -np.inf], np.nan) if pd.api.types.is_float_dtype(s) else s
            continue
        cleaned = s.map(lambda v: v.strip() if isinstance(v, str) else v)
        is_missing = cleaned.map(lambda v: isinstance(v, str) and v.lower() in MISSING_TOKENS)
        cleaned = cleaned.mask(is_missing, np.nan)
        # a numeric column that held "?" was read as text: convert it back when every other value is a number
        as_num = pd.to_numeric(cleaned, errors="coerce")
        if cleaned.notna().any() and as_num.notna().sum() == cleaned.notna().sum():
            cleaned = as_num
        frame[col] = cleaned
    return frame


def find_zero_candidates(frame):

    out = []
    for col in frame.columns:
        s = frame[col]
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        d = s.dropna()
        zeros = int((d == 0).sum())
        if zeros == 0 or d.nunique() <= 2 or zeros / max(len(d), 1) >= 0.6:
            continue
        nonzero = d[d != 0]
        likely = bool((nonzero > 0).all() and nonzero.nunique() >= 20 and zeros / len(d) < 0.55)
        out.append({"Column": str(col), "Zeros": zeros, "% of rows": round(100 * zeros / len(d), 1),
                    "Likely missing": "Yes" if likely else ""})
    return out


#  LOAD DATA 
df = None
if uploaded_file is not None:
    filename = uploaded_file.name
    if filename.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    elif filename.endswith('.arff'):
        decoded = uploaded_file.read().decode('utf-8')
        data, _meta = arff.loadarff(io.StringIO(decoded))
        df = pd.DataFrame(data)
        for _c in df.columns:  # nominal attributes come back as bytes
            if not pd.api.types.is_numeric_dtype(df[_c]):
                df[_c] = df[_c].apply(lambda v: v.decode('utf-8') if isinstance(v, bytes) else v)
    if df is not None:
        df = normalize_missing(df)
        # zeros that may really mean "no value" (e.g. blood pressure = 0): the user decides, column by column
        _zero_info = find_zero_candidates(df)
        if st.session_state.get("zero_file") != filename:
            st.session_state["zero_file"] = filename
            st.session_state["zero_cols"] = []
        for _zc in st.session_state.get("zero_cols", []):
            if _zc in df.columns:
                df[_zc] = df[_zc].replace(0, np.nan)
    else:
        st.error("This file type isn't supported. Upload a CSV or ARFF file.")

# ─────────────────────── Exploration helpers ───────────────────────
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

_BLUE, _ORANGE = "#3182ce", "#ed8936"
_DIV_CMAP = LinearSegmentedColormap.from_list("dm_div", ["#2b6cb0", "#93c5fd", "#ffffff", "#fdba74", "#dd6b20"])
_MISS_CMAP = ListedColormap(["#eff6ff", "#ed8936"])   # light = present, orange = missing

st.markdown("""
<style>
/* KPI cards (st.metric) — light, bordered, same look as the rest of the app */
[data-testid="stMetric"] {
    background: #ffffff !important; border: 1px solid var(--line); border-radius: 14px;
    padding: 12px 16px; box-shadow: var(--shadow-sm); margin-bottom: 8px;
}
[data-testid="stMetric"] *, [data-testid="stMetricValue"] * { background: transparent !important; color: var(--ink) !important; }
[data-testid="stMetricLabel"] * { color: var(--ink-2) !important; font-size: 12px !important; font-weight: 600 !important; }
[data-testid="stMetricValue"] { font-size: 1.45rem !important; }
/* ── alerts (st.success / info / warning / error): light tinted boxes, always readable ──
   Newer Streamlit renders them as [data-testid="stAlertContainer"] and no longer sets a `kind`
   attribute, so the old [kind=...] rules missed them and the dark default theme showed through. */
[data-testid="stAlertContainer"] {
    background: #eff6ff !important; border: 1px solid #93c5fd !important; border-radius: 14px !important; color: #1e3a8a !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) { background: #ecfdf5 !important; border-color: #86efac !important; color: #14532d !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"])    { background: #eff6ff !important; border-color: #93c5fd !important; color: #1e3a8a !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) { background: #fffbeb !important; border-color: #fcd34d !important; color: #78350f !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"])   { background: #fef2f2 !important; border-color: #fca5a5 !important; color: #7f1d1d !important; }
[data-testid="stAlertContainer"] * { background: transparent !important; color: inherit !important; }
[data-testid="stAlert"] { background: transparent !important; }
/* small uppercase title above each panel */
.dm-ptitle { font-size: 11.5px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase;
             color: var(--ink-3) !important; margin: 4px 0 6px; }
/* tabs: allow many tabs without ugly overflow */
[data-baseweb="tab-list"] { flex-wrap: wrap; }
</style>
""", unsafe_allow_html=True)


def small_multiples(n, ncols, cell_w, cell_h):
    """One figure holding n small charts in a grid → fewer, shorter, side-by-side plots."""
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell_w * ncols, cell_h * nrows), squeeze=False)
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def label_map(names, n=14):
    """Short, *unique* axis labels: strip prefix/suffix shared by all names, ellipsise, de-duplicate."""
    names = [str(x) for x in names]
    work = names
    if len(names) > 1:
        pre = os.path.commonprefix(names)
        suf = os.path.commonprefix([x[::-1] for x in names])[::-1]
        cut = [x[len(pre): len(x) - len(suf)].strip("_-. ") for x in names]
        if (len(pre) + len(suf)) > 3 and all(cut):
            work = cut
    lab = [short_label(x, n) for x in work]
    if len(set(lab)) < len(lab):
        lab = [f"{i + 1}·{short_label(x, max(n - 3, 6))}" for i, x in enumerate(work)]
    return dict(zip(names, lab))


def hbox(ax, data, **kw):
    """Horizontal boxplot that works on old and new Matplotlib (vert= is deprecated in 3.10+)."""
    try:
        return ax.boxplot(data, orientation="horizontal", **kw)
    except TypeError:
        return ax.boxplot(data, vert=False, **kw)


def _num(v):
    """Readable number for class names: 33,780 / 2,027 / 12.5 / 0.034 (no scientific notation)."""
    a = abs(v)
    return f"{v:,.0f}" if a >= 100 else f"{v:,.1f}" if a >= 10 else f"{v:.2f}" if a >= 1 else f"{v:.3g}"


def to_categorical(s):
    """Turn any column into text labels (1.0 → '1'), keeping missing values missing."""
    def _f(v):
        if pd.isna(v):
            return np.nan
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            return str(int(v))
        return str(v)
    return s.map(_f).astype(object)


def is_plain_numeric(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def text_to_numeric(s):
    """Read text as numbers: tolerates spaces, %, currency signs and a decimal comma ("1 250,5" -> 1250.5)."""
    if is_plain_numeric(s):
        return s
    t = s.astype("string").str.strip().str.replace(r"[\s\u00a0%$€£]", "", regex=True)
    plain = pd.to_numeric(t, errors="coerce").astype(float)
    comma = pd.to_numeric(t.str.replace(",", ".", regex=False), errors="coerce").astype(float)
    return plain.fillna(comma)


def target_distribution(ax, s, title, color, order=None):
    """Histogram for continuous targets, bars for classes."""
    style_ax(ax, title)
    d = s.dropna()
    if d.empty:
        ax.text(.5, .5, "no data", ha="center", va="center", transform=ax.transAxes, color="#94a3b8")
        return
    if is_plain_numeric(d) and d.nunique() > 15:
        ax.hist(d, bins=min(30, max(8, int(np.sqrt(len(d))))), color=color, edgecolor="white", linewidth=.5)
        ax.axvline(d.median(), color="#334155", ls="--", lw=1.2)
        return
    vc = d.value_counts()
    if order:
        vc = vc.reindex([o for o in order if o in vc.index])
    elif is_plain_numeric(d):
        vc = vc.sort_index()
    vc = vc.head(12)
    ax.bar(range(len(vc)), vc.values, color=color, width=.65)
    ax.set_xticks(range(len(vc)))
    ax.set_xticklabels([short_label(v, 17) for v in vc.index], rotation=30 if len(vc) > 2 else 0, ha="right" if len(vc) > 2 else "center", fontsize=7.5)
    if len(vc) <= 8:
        for i, v in enumerate(vc.values):
            ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7.5, color="#475569")
        ax.set_ylim(0, vc.max() * 1.18)


def _cluster_default(d):
    """Clustering features: every column except the chosen target (if any)."""
    t = globals().get("target_col")
    numeric = [c for c in d.columns if pd.api.types.is_numeric_dtype(d[c])]
    return [c for c in numeric if c != t] or numeric or d.columns.tolist()


def column_health(data):
    n = max(len(data), 1)
    out = pd.DataFrame({
        "Type": data.dtypes.astype(str),
        "Missing": data.isna().sum(),
        "Missing %": (data.isna().mean() * 100).round(2),
        "Unique": data.nunique(dropna=True),
    })
    out["Unique %"] = (out["Unique"] / n * 100).round(1)
    return out


def quality_flags(data):
    n, nun = len(data), data.nunique(dropna=True)
    const = [c for c in data.columns if nun[c] <= 1]
    id_like = [c for c in data.columns if n > 20 and nun[c] >= 0.98 * n and not pd.api.types.is_float_dtype(data[c])]
    mostly_empty = [c for c in data.columns if data[c].isna().mean() > 0.3]
    return const, id_like, mostly_empty


def fast_corr(data):
    """Pairwise-complete Pearson correlation, same result as DataFrame.corr() but vectorised (pandas is very slow with NaNs on wide data)."""
    x = data.to_numpy(dtype=float)
    with np.errstate(all="ignore"):
        x = x - np.nanmean(x, axis=0)            # centre columns for numerical stability
        ok = np.isfinite(x)
        f = ok.astype(float)
        x0 = np.where(ok, x, 0.0)
        n = f.T @ f
        sx = x0.T @ f
        sxx = (x0 ** 2).T @ f
        cov = x0.T @ x0 - sx * sx.T / n
        var = sxx - sx ** 2 / n
        corr = cov / np.sqrt(var * var.T)
    corr = np.clip(corr, -1, 1)
    np.fill_diagonal(corr, np.where(np.isfinite(np.diag(corr)), 1.0, np.nan))
    return pd.DataFrame(corr, index=data.columns, columns=data.columns)


def numeric_profile(data, cols):
    rows = {}
    for c in cols:
        s = data[c].dropna()
        if s.empty:
            rows[c] = {"Count": 0}
            continue
        q1, med, q3 = s.quantile([.25, .5, .75])
        iqr = q3 - q1
        n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
        skew = s.skew() if len(s) > 2 else np.nan
        shape = "—" if pd.isna(skew) else "right-skewed" if skew > 1 else "left-skewed" if skew < -1 else "≈ symmetric"
        rows[c] = {"Count": len(s), "Mean": s.mean(), "Std": s.std(), "Min": s.min(), "Q1": q1,
                   "Median": med, "Q3": q3, "Max": s.max(), "Skew": skew,
                   "Outliers": n_out, "Outliers %": round(n_out / len(s) * 100, 1), "Shape": shape}
    return pd.DataFrame.from_dict(rows, orient="index")



# 
# EXPLORATION
# 
if df is not None:

    top_nav(mode)
    file_chip(uploaded_file.name, uploaded_file.size, df.shape[0], df.shape[1])

    section_header("Dataset overview", "Preview the data, check its quality, and explore distributions and relationships.", 1, "sec-overview")
    numcols = df.select_dtypes(include="number").columns.tolist()
    catcols = [c for c in df.columns if c not in numcols]
    _n_num = len(numcols)
    _n_miss = int(df.isna().sum().sum())
    _n_dup = int(df.duplicated().sum())
    stat_cards([
        ("rows", "Rows", f"{df.shape[0]:,}", "observations", ""),
        ("cols", "Columns", f"{df.shape[1]}", "attributes", ""),
        ("num", "Numeric columns", f"{_n_num}", f"{_n_num/max(df.shape[1],1):.0%} of columns", ""),
        ("warn" if _n_miss else "ok", "Missing values", f"{_n_miss:,}", "cells missing", "warn" if _n_miss else "ok"),
    ])

    if _zero_info:
        with st.container(border=True):
            st.markdown("**Zeros found in numeric columns**")
            
            show_table(pd.DataFrame(_zero_info))
            _opts = [r["Column"] for r in _zero_info]
            _likely = [r["Column"] for r in _zero_info if r["Likely missing"]]
            z1, z2 = st.columns([4, 1.4])
            z1.multiselect("Treat 0 as missing in", _opts, key="zero_cols", placeholder="No column selected")
            if _likely:
                z2.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
                z2.button("Select the likely ones", key="zero_likely_btn",
                          on_click=lambda: st.session_state.__setitem__("zero_cols", _likely))

    glance_tab, *eda_tabs = pill_tabs(["At a glance", "Preview", "Quality", "Numeric", "Categorical", "Relationships", "Column explorer"], "eda_tabs")
    _eda_sel = st.session_state.get("eda_tabs_sel", "At a glance")

    # ─────────────────────────── At a glance ───────────────────────────
    if _eda_sel == "At a glance":      # only the chosen tab is computed
        with glance_tab:
            all_cols = list(df.columns)
            per_page, page = 24, 0
            if len(all_cols) > per_page:
                n_pages = int(np.ceil(len(all_cols) / per_page))
                page = st.select_slider("Columns shown", options=list(range(1, n_pages + 1)), key="glance_page",
                                        format_func=lambda p: f"{(p - 1) * per_page + 1}–{min(p * per_page, len(all_cols))} of {len(all_cols)}") - 1
            show_cols = all_cols[page * per_page:(page + 1) * per_page]
            _tgt = st.session_state.get("tgt_col_sel")
            fig, axes = small_multiples(len(show_cols), 4, 3.0, 2.1)
            for ax, col in zip(axes, show_cols):
                s = df[col]
                d = s.dropna()
                style_ax(ax, short_label(col, 20) + ("  (target)" if col == _tgt else ""), 8.5)
                if col == _tgt:
                    ax.title.set_color("#c05621")
                if d.empty:
                    ax.text(.5, .5, "all missing", ha="center", va="center", transform=ax.transAxes, color="#94a3b8", fontsize=8)
                elif is_plain_numeric(s):
                    ax.hist(d, bins=min(20, max(6, int(np.sqrt(len(d))))), color="#4299e1", edgecolor="white", linewidth=.4)
                else:
                    vc = d.astype("string").value_counts().head(5)[::-1]
                    ax.barh([short_label(v, 12) for v in vc.index], vc.values, color="#38a169", height=.65)
                    ax.set_xlim(0, vc.max() * 1.3)
                    for yy_, v in enumerate(vc.values):
                        ax.text(v, yy_, f" {v:,}", va="center", fontsize=7, color="#475569")
                ax.tick_params(labelsize=7)
                if s.isna().any():
                    ax.text(.99, 1.02, f"{s.isna().mean():.0%} missing", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#c05621")
            fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            st.caption("Blue bars are numeric columns and green bars are categorical (top 5 values). Orange text shows missing values, and an orange title marks the target.")


    # ───────────────────────────── Preview ─────────────────────────────
    if _eda_sel == "Preview":      # only the chosen tab is computed
        with eda_tabs[0]:
            prev_cols = list(df.columns)
            if len(prev_cols) > 10:
                prev_cols = st.multiselect("Columns to show", list(df.columns), default=list(df.columns[:10]),
                                           key="eda_prev_cols", format_func=lambda c: short_label(c, 30))
            if prev_cols:
                view = df[prev_cols]
                show_table(pd.concat([view.head(5), view.tail(5)]) if len(view) > 10 else view)
                if len(view) > 10:
                    st.caption("First 5 and last 5 rows.")
            else:
                st.info("Pick at least one column to preview.")

    # ───────────────────────────── Quality ─────────────────────────────
    if _eda_sel == "Quality":      # only the chosen tab is computed
        with eda_tabs[1]:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Missing cells", f"{_n_miss:,}")
            k2.metric("Complete rows", f"{(~df.isna().any(axis=1)).mean():.1%}")
            k3.metric("Duplicate rows", f"{_n_dup:,}")
            k4.metric("Memory", f"{df.memory_usage(deep=True).sum()/1024:.1f} KB")

            q1, q2, q3 = st.columns([1.3, 1, 1])
            with q1:
                panel_title("Missing values by column")
                miss = df.isna().mean().mul(100)
                miss = miss[miss > 0].sort_values(ascending=False)
                if miss.empty:
                    st.success("No missing values.")
                else:
                    top = miss.head(12)[::-1]
                    fig, ax = plt.subplots(figsize=(4.6, max(2.2, 0.32 * len(top) + 0.9)))
                    _lm = label_map(top.index, 22)
                    ax.barh([_lm[str(c)] for c in top.index], top.values, color=_ORANGE, height=0.65)
                    for yy_, v in enumerate(top.values):
                        ax.text(v, yy_, f" {v:.1f}%", va="center", fontsize=7, color="#475569")
                    ax.set_xlim(0, max(top.max() * 1.25, 5))
                    ax.set_xlabel("% of rows missing", fontsize=8)
                    style_ax(ax)
                    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
                    if len(miss) > 12:
                        st.caption(f"+{len(miss) - 12} more columns with missing values.")
            with q2:
                panel_title("Column types")
                dtcols = [c for c in catcols if pd.api.types.is_datetime64_any_dtype(df[c])]
                kinds = {"Numeric": len(numcols), "Categorical": len(catcols) - len(dtcols), "Date/time": len(dtcols)}
                kinds = {k: v for k, v in kinds.items() if v}
                fig, ax = plt.subplots(figsize=(3.4, 3.0))
                ax.pie(list(kinds.values()), labels=[f"{k} ({v})" for k, v in kinds.items()],
                       colors=["#3182ce", "#ed8936", "#38a169"][:len(kinds)], startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2), textprops=dict(fontsize=8, color="#334155"))
                ax.text(0, 0, f"{df.shape[1]}\ncolumns", ha="center", va="center", fontsize=9, fontweight="bold", color="#0f172a")
                fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            with q3:
                panel_title("Things to check")
                const, id_like, mostly_empty = quality_flags(df)
                def _names(cols):
                    shown = ", ".join(f"`{short_label(c, 18)}`" for c in cols[:4])
                    return shown + (f" +{len(cols) - 4} more" if len(cols) > 4 else "")
                if _n_dup:
                    st.markdown(f"- **{_n_dup:,} duplicate rows**")
                if const:
                    st.markdown(f"- **Constant** (no information): {_names(const)}")
                if id_like:
                    st.markdown(f"- **ID-like** (almost all unique): {_names(id_like)}")
                if mostly_empty:
                    st.markdown(f"- **>30% missing**: {_names(mostly_empty)}")
                if not (_n_dup or const or id_like or mostly_empty):
                    st.success("No issues found.")

            with st.expander("Per-column quality table", expanded=False):
                show_table(column_health(df))
            if _n_miss:
                with st.expander("Missing-value map (orange = missing)", expanded=False):
                    miss_mat = df.isna()
                    if len(miss_mat) > 500:
                        miss_mat = miss_mat.iloc[np.linspace(0, len(miss_mat) - 1, 500).astype(int)]
                    fig, ax = plt.subplots(figsize=(max(7, min(14, len(df.columns) * .45)), 3.6))
                    sns.heatmap(miss_mat, xticklabels=False, yticklabels=False, cbar=False, cmap=_MISS_CMAP, ax=ax, linewidths=0)
                    _cols = list(miss_mat.columns)
                    _lm = label_map(_cols, 16)
                    _pos = np.arange(0, len(_cols), max(1, len(_cols) // 40))  # thin labels when there are many columns
                    ax.set_xticks(_pos + 0.5)
                    ax.set_xticklabels([_lm.get(str(_cols[i]), str(_cols[i])) for i in _pos], rotation=45, ha="right", fontsize=7)
                    ax.set_ylabel("rows (sampled)", fontsize=8)
                    fig.tight_layout(); st.pyplot(fig); plt.close(fig)

    # ───────────────────────────── Numeric ─────────────────────────────
    if _eda_sel == "Numeric":      # only the chosen tab is computed
        with eda_tabs[2]:
            if not numcols:
                st.info("No numeric columns.")
            else:
                n1, n2 = st.columns([3, 1.2])
                chosen = n1.multiselect("Columns to plot", numcols, default=numcols[:9], key="eda_num",
                                        format_func=lambda c: short_label(c, 32))
                view = n2.radio("Chart", ["Histogram", "Boxplot"], horizontal=True, key="eda_num_view")
                if len(chosen) > 24:
                    st.caption("Showing the first 24 selected columns.")
                    chosen = chosen[:24]
                if chosen:
                    fig, axes = small_multiples(len(chosen), 3, 3.5, 2.3)
                    for ax, col in zip(axes, chosen):
                        s = df[col].dropna()
                        style_ax(ax, short_label(col, 30))
                        if s.empty:
                            ax.text(.5, .5, "no data", ha="center", va="center", transform=ax.transAxes, color="#94a3b8")
                            continue
                        if view == "Histogram":
                            ax.hist(s, bins=min(30, max(8, int(np.sqrt(len(s))))), color="#4299e1", edgecolor="white", linewidth=.5)
                            ax.axvline(s.median(), color=_ORANGE, ls="--", lw=1.4)
                            ax.text(.98, .95, f"median {s.median():.3g}", transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#c05621")
                        else:
                            hbox(ax, s, patch_artist=True, widths=.5,
                                       boxprops=dict(facecolor="#bfdbfe", color="#2b6cb0"), medianprops=dict(color=_ORANGE, linewidth=2),
                                       whiskerprops=dict(color="#2b6cb0"), capprops=dict(color="#2b6cb0"),
                                       flierprops=dict(marker="o", markersize=3, markerfacecolor=_ORANGE, markeredgecolor="none", alpha=.6))
                            ax.set_yticks([]); ax.grid(axis="y", visible=False)
                    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
                else:
                    st.info("Select at least one column.")
                with st.expander("Numeric summary (five-number summary, skew and outliers)", expanded=True):
                    show_table(numeric_profile(df, numcols))
                    st.caption("Outliers follow the 1.5 × IQR rule. A column is flagged as skewed when |skew| is above 1.")

    # ──────────────────────────── Categorical ────────────────────────────
    if _eda_sel == "Categorical":      # only the chosen tab is computed
        with eda_tabs[3]:
            if not catcols:
                st.info("No categorical columns.")
            else:
                chosen = st.multiselect("Columns to plot", catcols, default=catcols[:6], key="eda_cat",
                                        format_func=lambda c: short_label(c, 32))
                if len(chosen) > 12:
                    st.caption("Showing the first 12 selected columns.")
                    chosen = chosen[:12]
                if chosen:
                    fig, axes = small_multiples(len(chosen), 2, 4.9, 2.8)
                    for ax, col in zip(axes, chosen):
                        vc = df[col].astype("string").fillna("(Missing)").value_counts()
                        top = vc.head(8)[::-1]
                        ax.barh([short_label(v, 22) for v in top.index], top.values, height=.65,
                                color=[_ORANGE if v == "(Missing)" else "#4299e1" for v in top.index])
                        for yy_, v in enumerate(top.values):
                            ax.text(v, yy_, f" {v:,} · {v / max(len(df), 1):.0%}", va="center", fontsize=8, color="#475569")
                        ax.set_xlim(0, top.max() * 1.4)
                        style_ax(ax, f"{short_label(col, 28)}  ·  {len(vc)} values")
                        if len(vc) > 8:
                            ax.set_xlabel(f"top 8 of {len(vc)} values", fontsize=7)
                    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
                with st.expander("Categorical summary", expanded=True):
                    rows = {}
                    for c in catcols:
                        vc = df[c].value_counts(dropna=True)
                        rows[c] = {"Unique": int(df[c].nunique(dropna=True)), "Most common": short_label(vc.index[0], 30) if len(vc) else "—",
                                   "Top share %": round(vc.iloc[0] / vc.sum() * 100, 1) if len(vc) else np.nan,
                                   "Missing": int(df[c].isna().sum())}
                    show_table(pd.DataFrame.from_dict(rows, orient="index"))

    # ──────────────────────────── Relationships ────────────────────────────
    if _eda_sel == "Relationships":      # only the chosen tab is computed
        with eda_tabs[4]:
            if len(numcols) < 2:
                st.info("Relationships need at least two numeric columns.")
            else:
                corr = fast_corr(df[numcols])
                r1, r2 = st.columns([1.3, 1])
                with r1:
                    panel_title("Correlation matrix")
                    sub = corr
                    if len(numcols) > 20:
                        keep = corr.abs().mean().sort_values(ascending=False).head(20).index
                        sub = corr.loc[keep, keep]
                        st.caption("Showing the 20 most correlated columns.")
                    side = max(4.0, min(6.5, len(sub) * .42))
                    fig, ax = plt.subplots(figsize=(side * 1.15, side))
                    sns.heatmap(sub, mask=np.triu(np.ones(sub.shape, dtype=bool), k=1), cmap=_DIV_CMAP, vmin=-1, vmax=1, center=0,
                                annot=len(sub) <= 10, fmt=".2f", annot_kws=dict(size=7), linewidths=.6, linecolor="white",
                                cbar_kws=dict(shrink=.8), ax=ax)
                    _lm = label_map(sub.columns, 14)
                    ax.set_xticklabels([_lm[str(c)] for c in sub.columns], rotation=45, ha="right", fontsize=7)
                    ax.set_yticklabels([_lm[str(c)] for c in sub.index], rotation=0, fontsize=7)
                    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
                with r2:
                    panel_title("Strongest relationships")
                    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().dropna()
                    top = pairs.reindex(pairs.abs().sort_values(ascending=False).head(10).index)[::-1]
                    if top.empty:
                        st.info("No correlations could be computed.")
                    else:
                        fig, ax = plt.subplots(figsize=(4.6, max(3.0, 0.38 * len(top) + 1.0)))
                        _lm = label_map(numcols, 14)
                        labels = [f"{_lm[str(a)]} ↔ {_lm[str(b)]}" for a, b in top.index]
                        ax.barh(labels, top.values, color=[_BLUE if v >= 0 else _ORANGE for v in top.values], height=.65)
                        for yy_, v in enumerate(top.values):
                            ax.text(v + (.03 if v >= 0 else -.03), yy_, f"{v:.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=7, color="#475569")
                        ax.axvline(0, color="#94a3b8", lw=.8); ax.set_xlim(-1.2, 1.2)
                        style_ax(ax); ax.tick_params(axis="y", labelsize=7)
                        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
                        st.caption("Blue: the columns rise together. Orange: one rises as the other falls." + (" Labels show only the part of each name that differs. Full names are in the Column explorer." if any(k != v for k, v in _lm.items()) else ""))

                panel_title("Compare two attributes")
                s1, s2 = st.columns(2)
                xx = s1.selectbox("X axis", numcols, key="eda_scx", format_func=lambda c: short_label(c, 30))
                yy = s2.selectbox("Y axis", [c for c in numcols if c != xx], key="eda_scy", format_func=lambda c: short_label(c, 30))
                hue = "None"
                pdat = df[[xx, yy] + ([hue] if hue != "None" else [])].dropna()
                if len(pdat) > 5000:
                    pdat = pdat.sample(5000, random_state=0)
                p1, p2 = st.columns(2)
                with p1:
                    fig, ax = plt.subplots(figsize=(5.2, 3.6))
                    if hue == "None":
                        ax.scatter(pdat[xx], pdat[yy], alpha=.65, color="#4299e1", edgecolors="#2b6cb0", linewidth=.4, s=30)
                    else:
                        for g, sub_ in pdat.groupby(hue):
                            ax.scatter(sub_[xx], sub_[yy], alpha=.7, s=30, label=short_label(g, 18), edgecolors="white", linewidth=.4)
                        ax.legend(title=short_label(hue, 20), fontsize=7, title_fontsize=7, frameon=False, loc="best")
                    r_txt = ""
                    if len(pdat) > 2 and pdat[xx].nunique() > 1:
                        m, b = np.polyfit(pdat[xx], pdat[yy], 1)
                        xs = np.array([pdat[xx].min(), pdat[xx].max()])
                        ax.plot(xs, m * xs + b, color=_ORANGE, lw=1.6, ls="--")
                        r_txt = f"  ·  r = {pdat[xx].corr(pdat[yy]):.2f}"
                    ax.set_xlabel(short_label(xx, 28), fontsize=8); ax.set_ylabel(short_label(yy, 28), fontsize=8)
                    style_ax(ax, f"Scatter{r_txt}")
                    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
                with p2:
                    if hue == "None":
                        fig, (ba, bb) = plt.subplots(1, 2, figsize=(5.2, 3.6))
                        for ax, col, color in ((ba, xx, "#bfdbfe"), (bb, yy, "#fed7aa")):
                            ax.boxplot(pdat[col], patch_artist=True, widths=.5, boxprops=dict(facecolor=color, color="#475569"),
                                       medianprops=dict(color="#c05621", linewidth=2),
                                       flierprops=dict(marker="o", markersize=3, markerfacecolor=_ORANGE, markeredgecolor="none", alpha=.6))
                            ax.set_xticks([]); style_ax(ax, short_label(col, 18), 9)
                    else:
                        fig, ax = plt.subplots(figsize=(5.2, 3.6))
                        groups = [(g, s_[yy].values) for g, s_ in pdat.groupby(hue)]
                        bp = ax.boxplot([v for _, v in groups], patch_artist=True, widths=.6, medianprops=dict(color="#c05621", linewidth=2),
                                        flierprops=dict(marker="o", markersize=3, markeredgecolor="none", alpha=.5))
                        cyc = plt.rcParams["axes.prop_cycle"].by_key()["color"]
                        for i, patch in enumerate(bp["boxes"]):
                            patch.set_facecolor(cyc[i % len(cyc)]); patch.set_alpha(.45); patch.set_edgecolor("#475569")
                        ax.set_xticks(range(1, len(groups) + 1))
                        ax.set_xticklabels([short_label(g, 12) for g, _ in groups], rotation=30, ha="right")
                        style_ax(ax, f"{short_label(yy, 22)} by {short_label(hue, 16)}")
                    fig.tight_layout(); st.pyplot(fig); plt.close(fig)

    # ──────────────────────────── Column explorer ────────────────────────────
    if _eda_sel == "Column explorer":      # only the chosen tab is computed
        with eda_tabs[5]:
            sel = st.selectbox("Choose a column", list(df.columns), key="eda_col",
                               format_func=lambda c: f"{short_label(c, 44)}  ·  {df[c].dtype}")
            s = df[sel]
            is_num = sel in numcols
            if len(str(sel)) > 40:
                st.markdown(f'<div class="dm-fullname"><span>Full name</span><code>{__import__("html").escape(str(sel))}</code></div>', unsafe_allow_html=True)
            left, right = st.columns([1, 1.5])
            with left:
                modes = s.mode(dropna=True)
                m1, m2 = st.columns(2)
                m1.metric("Distinct values", f"{s.nunique(dropna=True):,}")
                m2.metric(f"Missing · {s.isna().mean():.1%}", f"{int(s.isna().sum()):,}")
                m3, m4 = st.columns(2)
                m3.metric("Mode" + (f" (+{len(modes) - 1} tied)" if len(modes) > 1 else ""), short_label(modes.iloc[0], 16) if len(modes) else "—")
                vc = s.value_counts(dropna=True)
                if is_num:
                    m4.metric("Mean", f"{s.mean():.4g}" if s.notna().any() else "—")
                    if s.notna().any():
                        q = s.quantile([0, .25, .5, .75, 1])
                        show_table(pd.DataFrame({"Statistic": ["Minimum", "Q1", "Median", "Q3", "Maximum", "Std dev"],
                                                 "Value": [q[0], q[.25], q[.5], q[.75], q[1], s.std()]}))
                else:
                    m4.metric("Top share", f"{vc.iloc[0] / vc.sum():.0%}" if len(vc) else "—")
                    if len(vc):
                        top_tbl = vc.head(8).rename_axis("Value").reset_index(name="Count")
                        top_tbl["Share %"] = (top_tbl["Count"] / vc.sum() * 100).round(1)
                        top_tbl["Value"] = top_tbl["Value"].astype(str)
                        show_table(top_tbl)
            with right:
                if s.notna().sum() == 0:
                    st.info("All values are missing in this column.")
                elif is_num:
                    d = s.dropna()
                    fig, (axb, axh) = plt.subplots(2, 1, figsize=(6.2, 4.2), sharex=True, gridspec_kw={"height_ratios": [1, 4], "hspace": .06})
                    hbox(axb, d, patch_artist=True, widths=.6, boxprops=dict(facecolor="#bfdbfe", color="#2b6cb0"),
                                medianprops=dict(color=_ORANGE, linewidth=2), whiskerprops=dict(color="#2b6cb0"), capprops=dict(color="#2b6cb0"),
                                flierprops=dict(marker="o", markersize=3, markerfacecolor=_ORANGE, markeredgecolor="none", alpha=.6))
                    axb.set_yticks([]); axb.grid(axis="y", visible=False); style_ax(axb)
                    axh.hist(d, bins=min(40, max(8, int(np.sqrt(len(d))))), color="#4299e1", edgecolor="white", linewidth=.5)
                    axh.axvline(d.mean(), color="#2b6cb0", lw=1.6, label=f"mean {d.mean():.3g}")
                    axh.axvline(d.median(), color=_ORANGE, lw=1.6, ls="--", label=f"median {d.median():.3g}")
                    axh.legend(fontsize=7, frameon=False); style_ax(axh)
                    axb.set_title(short_label(sel, 40), fontsize=10, color="#0f172a", loc="left", pad=6)
                    st.pyplot(fig); plt.close(fig)
                else:
                    top = vc.head(12)[::-1]
                    fig, ax = plt.subplots(figsize=(6.2, max(2.6, 0.34 * len(top) + 1.0)))
                    ax.barh([short_label(v, 28) for v in top.index.astype(str)], top.values, color="#4299e1", height=.65)
                    for yy_, v in enumerate(top.values):
                        ax.text(v, yy_, f" {v:,}", va="center", fontsize=7, color="#475569")
                    ax.set_xlim(0, top.max() * 1.15)
                    style_ax(ax, f"{short_label(sel, 36)} — top {len(top)} of {len(vc)} values", 10)
                    fig.tight_layout(); st.pyplot(fig); plt.close(fig)



# ═══════════════════════════════════════════════════════════════
# TARGET & DATA TYPES
# ═══════════════════════════════════════════════════════════════
target_col = None
if df is not None:
    section_header("Target & data types",
                   "Choose the column to predict ",
                   2, "sec-target")
    work = df.copy()
    NONE = "— none —"
 
    _tgt_pre = st.session_state.get("tgt_col_sel")
    if _tgt_pre not in [NONE] + list(df.columns):
        _tgt_pre = list(df.columns)[-1] if mode == "sup" else NONE
    tab_tgt, tab_types = pill_tabs(["Target variable", "Column types"], "tgt_tabs")

    # ── Column types (computed first: the target is converted on the retyped data) ──
    with tab_types:
        cols_list = [c for c in df.columns if c != _tgt_pre]      # the target is typed in "Target variable"
        

        def _kind(s):
            if pd.api.types.is_datetime64_any_dtype(s):
                return "Datetime"
            return "Numeric" if is_plain_numeric(s) else "Categorical"
        types_df = pd.DataFrame({
            "Column": [str(c) for c in cols_list],
            "Current": [str(df[c].dtype) for c in cols_list],
    
            "Example values": [", ".join(short_label(v, 12) for v in df[c].dropna().unique()[:3]) for c in cols_list],
        })
        show_table(types_df)

        _opts = ["Keep", "Numeric", "Integer", "Numeric (label-encode)", "Categorical", "Datetime"]
        _fk = uploaded_file.name
        if st.session_state.get("types_file") != _fk:
            st.session_state.update(types_file=_fk, types_choice={}, types_ver=0)
        _choice, _ver = st.session_state["types_choice"], st.session_state["types_ver"]

        # quick "apply to all" controls (same idea as the pre-processing steps)
        q1, q2, q3, _sp = st.columns([2.2, 1.2, 1.2, 2.6])
        all_t = q1.selectbox("Type for every column", _opts[1:], index=2, key="types_all",
                             help="Numeric / Integer / label-encode are applied to the text columns, "
                                  "Categorical to the numeric ones, Datetime to the text ones.")
        q2.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        q3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if q2.button("Apply to all", key="types_apply_all", type="primary", width="stretch"):
            _from = "Numeric" if all_t == "Categorical" else "Categorical"
            st.session_state["types_choice"] = {**_choice, **{c: all_t for c in cols_list if _kind(df[c]) == _from}}
            st.session_state["types_ver"] += 1
            st.rerun()
        if q3.button("Reset", key="types_reset", width="stretch"):
            st.session_state["types_choice"] = {}
            st.session_state["types_ver"] += 1
            st.rerun()

        panel_title("Type per column")
        _grid = st.columns(3)
        chosen = {}
        for i, c in enumerate(cols_list):
            chosen[c] = _grid[i % 3].selectbox(f"{short_label(c, 24)} · {df[c].dtype}", _opts,
                                               index=_opts.index(_choice.get(c, "Keep")),
                                               key=f"types_sel_{_fk}_{_ver}_{c}")

        notes, type_maps = [], {}
        for c, to in chosen.items():
            if to == "Keep":
                continue
            before_na = int(work[c].isna().sum())
            if to == "Numeric":
                num = text_to_numeric(work[c])
                if not is_plain_numeric(work[c]) and num.notna().sum() < 0.5 * max(work[c].notna().sum(), 1):
                    # the text isn't numbers (e.g. "tested_positive"): label-encode instead of blanking the column
                    cat = pd.Categorical(work[c])
                    num = pd.Series(np.where(cat.codes >= 0, cat.codes, np.nan), index=work.index)
                    type_maps[c] = pd.DataFrame({"Value": [str(v) for v in cat.categories], "Code": range(len(cat.categories))})
                    to = "Numeric (label-encode)"
                work[c] = num
            elif to == "Integer":
                num = text_to_numeric(work[c]).round()
                work[c] = num.astype("int64") if num.notna().all() else num  # stays float if some values are missing
            elif to == "Numeric (label-encode)":
                cat = pd.Categorical(work[c])
                work[c] = pd.Series(np.where(cat.codes >= 0, cat.codes, np.nan), index=work.index)
                type_maps[c] = pd.DataFrame({"Value": [str(v) for v in cat.categories], "Code": range(len(cat.categories))})
            elif to == "Categorical":
                work[c] = to_categorical(work[c])
            elif to == "Datetime":
                work[c] = pd.to_datetime(work[c], errors="coerce")
            notes.append((c, to, int(work[c].isna().sum()) - before_na))
        if notes:
            st.success(f"{len(notes)} column(s) converted: " + ", ".join(f"`{short_label(c, 20)}` → {t}" for c, t, _ in notes))
            for c, t, lost in notes:
                if lost > 0:
                    st.warning(f"`{short_label(c, 30)}`: {lost:,} value(s) could not be read as {t.lower()} and are now missing. "
                               "For text categories, try “Numeric (label-encode)”.")
        else:
            st.caption("Pick a type for a column, or use “Apply to all” to convert every text column at once.")

    # ── Target variable ──
    with tab_tgt:
        cols_work = list(work.columns)
        c_sel, c_vis = st.columns([1, 1.5])
        with c_sel:
            tgt_name = st.selectbox("Target column", [NONE] + cols_work, index=(len(cols_work) if mode == "sup" else 0),
                                    key="tgt_col_sel", format_func=lambda c: c if c == NONE else short_label(c, 36))
            if tgt_name == NONE:
                st.info("No target selected. Clustering doesn't need one. For supervised learning, choose the column to predict.")
            else:
                src = work[tgt_name]
                src_num = is_plain_numeric(src)
                n_uni = int(src.nunique(dropna=True))
                st.caption(f"Detected: **{'continuous' if src_num and n_uni > 15 else 'classes'}** · {n_uni} distinct values · {int(src.isna().sum()):,} missing")
                T_KEEP, T_CONT, T_INT, T_LABEL, T_CLASS, T_BIN = (
                    "Keep as is", "Continuous (numeric)", "Integer", "Numeric (label-encode)",
                    "Classes (categorical)", "Binary (0/1)")
                type_opts = [T_KEEP, T_CONT, T_INT, T_LABEL, T_CLASS, T_BIN]
                ttype = st.selectbox("Target type", type_opts, key="tgt_type")
                new_t, mapping, order, rule = src.copy(), None, None, None

                def _label_encode(s_):
                    cat = pd.Categorical(s_)
                    codes = pd.Series(np.where(cat.codes >= 0, cat.codes, np.nan), index=s_.index)
                    return codes, pd.DataFrame({"Value": [str(v) for v in cat.categories], "Code": range(len(cat.categories))})

                if ttype in (T_CONT, T_INT, T_LABEL):                       # numeric targets
                    if ttype == T_LABEL:
                        new_t, mapping = _label_encode(src)
                        rule = "Values label-encoded (sorted order)."
                    elif src_num:
                        pass
                    elif pd.api.types.is_bool_dtype(src):
                        new_t = src.astype(float)
                    else:
                        num = text_to_numeric(src)
                        if num.notna().sum() >= 0.5 * max(src.notna().sum(), 1):
                            new_t, rule = num, "Text values read as numbers."
                        else:
                            new_t, mapping = _label_encode(src)
                            rule = "Text categories label-encoded (alphabetical order)."
                    if ttype == T_INT:
                        new_t = new_t.round()
                        if new_t.notna().all():
                            new_t = new_t.astype("int64")
                        rule = ((rule + " ") if rule else "") + "Rounded to whole numbers."

                elif ttype == T_CLASS:                                 # classes
                    binned_done = False
                    if src_num and n_uni > 10:
                        how = st.radio("Make classes by", ["Grouping values into bins", "Each distinct value is a class"],
                                       key="tgt_how", horizontal=True)
                        if how.startswith("Grouping"):
                            b1, b2 = st.columns(2)
                            nb = b1.slider("Number of classes", 2, 10, 3, key="tgt_nbins")
                            meth = b2.radio("Bin method", ["Equal width", "Equal frequency"], key="tgt_binm")
                            names_txt = st.text_input("Class names (optional, comma-separated)", key="tgt_names", placeholder="e.g. Low, Medium, High")
                            try:
                                binned = pd.cut(src, bins=nb) if meth == "Equal width" else pd.qcut(src, q=nb, duplicates="drop")
                            except ValueError as e:
                                binned = None
                                st.error(f"Could not make bins: {e}")
                            if binned is not None:
                                cats = list(binned.cat.categories)
                                labels = [f"{_num(iv.left)} – {_num(iv.right)}" for iv in cats]
                                custom = [x.strip() for x in names_txt.split(",") if x.strip()]
                                if custom:
                                    if len(custom) == len(cats) and len(set(custom)) == len(custom):
                                        labels = custom
                                    else:
                                        st.warning(f"You gave {len(custom)} name(s) but there are {len(cats)} unique classes, so automatic names were used.")
                                new_t = binned.cat.rename_categories(labels).astype(object)
                                order, binned_done = labels, True
                                mapping = pd.DataFrame({"Class": labels, "Range": [f"{_num(iv.left)} → {_num(iv.right)}" for iv in cats]})
                                rule = f"{len(cats)} classes by {meth.lower()} binning."
                    if not binned_done:
                        new_t = to_categorical(src)
                        order = [x for x in to_categorical(pd.Series(sorted(src.dropna().unique()))).tolist()]
                        rule = "Each distinct value is its own class."
                    if st.checkbox("Merge rare classes into “Other”", key="tgt_merge"):
                        thr = st.slider("Merge classes below (% of rows)", 1, 20, 5, key="tgt_thr")
                        shares = new_t.value_counts(normalize=True)
                        rare = shares[shares * 100 < thr].index
                        if 0 < len(rare) < len(shares):
                            new_t = new_t.where(~new_t.isin(rare), "Other")
                            order = [o for o in (order or shares.index.tolist()) if o not in set(rare)] + ["Other"]
                            rule = (rule or "") + f" {len(rare)} rare class(es) merged into “Other”."

                elif ttype == T_BIN:                                 # binary
                    if src_num and n_uni > 2:
                        span = float(src.max() - src.min())
                        # form: the page reruns once on "Apply", not on every keystroke / ▲▼ click
                        with st.form(f"thr_form_{tgt_name}", border=False):
                            thr_v = st.number_input("Values ≥ threshold become 1", value=float(src.median()),
                                                    step=(span / 100 if span > 0 else 1.0), format="%.4g",
                                                    key=f"tgt_thr_{tgt_name}")
                            st.form_submit_button("Apply threshold")
                        new_t = (src >= thr_v).astype(float).where(src.notna())
                        rule = f"1 = value ≥ {thr_v:.4g}, 0 = otherwise."
                    else:
                        uniq = sorted(src.dropna().unique(), key=str)
                        pos = st.selectbox("Class that becomes 1", uniq, key=f"tgt_pos_{tgt_name}", format_func=lambda v: short_label(v, 30)) if uniq else None
                        new_t = (src == pos).astype(float).where(src.notna())
                        rule = f"1 = “{short_label(pos, 24)}”, 0 = every other class."
                    if new_t.notna().all():
                        new_t = new_t.astype(int)
                    order = [0, 1]

                work[tgt_name] = new_t
                target_col = tgt_name

        with c_vis:
            if tgt_name != NONE:
                panel_title("Target distribution before and after")
                fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.1))
                target_distribution(a1, src, "Before", _BLUE)
                target_distribution(a2, new_t, "After" if ttype != T_KEEP else "After (unchanged)", _ORANGE, order)
                fig.tight_layout(); st.pyplot(fig); plt.close(fig)

                is_cont = is_plain_numeric(new_t) and (new_t.nunique(dropna=True) > 15 or ttype == T_CONT)
                chips = [f"Task · {'Regression' if is_cont else 'Classification'}",
                         "continuous target" if is_cont else f"{int(new_t.nunique(dropna=True))} classes",
                         f"{int(new_t.isna().sum()):,} missing"]
                st.markdown(" ".join(f'<span class="dm-chip">{c}</span>' for c in chips), unsafe_allow_html=True)
                if rule:
                    st.caption(rule)
                if not is_cont:
                    sh = new_t.value_counts(normalize=True)
                    if len(sh) > 1 and (sh.min() < .05 or sh.max() / sh.min() >= 5):
                        st.warning(f"Imbalanced classes: the smallest holds {sh.min():.1%} of rows. "
                                   "Consider merging rare classes or using a stratified split.")
                if mapping is not None:
                    with st.expander("Mapping used", expanded=False):
                        show_table(mapping)

    df = work

# 
# DUPLICATES
# 
df_no_duplicates = None
if df is not None and mode == "unsup":
    section_header('Duplicate detection', 'Find and remove repeated rows.', 3, 'sec-duplicates')
    duplicated_rows = df[df.duplicated()]
    n_duplicates = duplicated_rows.shape[0]

    if n_duplicates == 0:
        st.success("No duplicate rows detected.")
        df_no_duplicates = df.copy()
    else:
        st.warning(f"{n_duplicates} duplicate row(s) detected.")
        show_table(duplicated_rows)
        remove_dups = st.checkbox("Remove duplicate rows", value=True)
        if remove_dups:
            df_no_duplicates = df.drop_duplicates().reset_index(drop=True)
            st.info("Duplicates removed.")
        else:
            df_no_duplicates = df.copy()
            st.info("Duplicates kept.")

# ADDITIONAL CLEANING
if df_no_duplicates is not None:
    section_header("Additional cleaning", "Trim whitespace and remove unwanted columns.", 4, "sec-additional-cleaning")
    with st.expander("Text cleanup and column removal", expanded=False):
        work = df_no_duplicates.copy()
        text_cols = work.select_dtypes(include=["object", "string"]).columns.tolist()
        if text_cols and st.checkbox("Trim leading/trailing whitespace", key="trim_whitespace"):
            for col in text_cols:
                work[col] = work[col].map(lambda v: v.strip() if isinstance(v, str) else v)
        drop_cols = st.multiselect("Columns to remove", work.columns.tolist(), key="clean_drop_cols")
        if drop_cols:
            work = work.drop(columns=drop_cols)
        df_no_duplicates = work

# 
# MISSING VALUES
# 
df_cleaned = None
if df_no_duplicates is not None:
    section_header('Missing values', 'Choose how to handle missing values in each column.', 5, None)
    with st.expander("Handle missing values", expanded=True):
        missing_info = df_no_duplicates.isnull().sum()
        missing_cols = missing_info[missing_info > 0]

        if missing_cols.empty:
            st.success("No missing values detected.")
            df_cleaned = df_no_duplicates.copy()
        else:
            st.warning("Missing values detected.")
            show_table(missing_cols.reset_index().rename(columns={'index':'Column', 0:'Missing count'}))
            df_cleaned = df_no_duplicates.copy()

            for col in missing_cols.index:
                st.markdown(f"### Column: `{col}`")
                choice = st.radio(
                    f"How should missing values in `{col}` be handled?",
                    ("Do nothing", "Drop rows", "Drop column", "Replace with mean", "Replace with mode"),
                    key=f"missing_{col}"
                )
                if choice == "Drop rows":
                    df_cleaned = df_cleaned.dropna(subset=[col])
                    st.info(f"Rows with missing `{col}` dropped.")
                elif choice == "Drop column":
                    df_cleaned = df_cleaned.drop(columns=[col])
                    st.info(f"Column `{col}` dropped.")
                elif choice == "Replace with mean":
                    if pd.api.types.is_numeric_dtype(df_cleaned[col]):
                        mean_value = df_cleaned[col].mean()
                        df_cleaned[col] = df_cleaned[col].fillna(mean_value)
                        st.success(f"`{col}` filled with mean ({mean_value:.2f}).")
                    else:
                        st.error("Mean only applies to numeric columns.")
                elif choice == "Replace with mode":
                    modes = df_cleaned[col].mode(dropna=True)
                    if not modes.empty:
                        fill_value = modes.iloc[0]
                        df_cleaned[col] = df_cleaned[col].fillna(fill_value)
                        st.success(f"`{col}` filled with mode: `{fill_value}`.")
                    else:
                        st.warning(f"No mode available for `{col}`.")
                else:
                    st.info(f"No action on `{col}`.")

        if df_cleaned is not None:
            st.markdown("### Data after cleaning")
            show_table(df_cleaned.head())
            if df_cleaned.isnull().sum().sum() == 0 and df_cleaned.duplicated().sum() == 0:
                st.success("No missing values or duplicates left.")

# 
# NORMALISATION
# 
df_normalized = None
if df_cleaned is not None:
    section_header('Normalisation', 'Scale numeric columns so they can be compared.', 6, 'sec-normalisation')
    with st.expander("Manage normalisation", expanded=True):
        non_numeric_cols = [col for col in df_cleaned.columns if not pd.api.types.is_numeric_dtype(df_cleaned[col])]
        numeric_cols = [col for col in df_cleaned.columns if pd.api.types.is_numeric_dtype(df_cleaned[col])]

        if non_numeric_cols:
            st.warning("Non-numeric columns detected.")
            if st.checkbox("Label-encode non-numeric columns?"):
                for col in non_numeric_cols:
                    df_cleaned[col] = df_cleaned[col].astype('category').cat.codes.replace(-1, np.nan)
                numeric_cols = [col for col in df_cleaned.columns if pd.api.types.is_numeric_dtype(df_cleaned[col])]
                st.success("Columns encoded.")
        else:
            st.success("All columns are already numeric.")

        if numeric_cols:
            remaining_cols = numeric_cols.copy()
            minmax_cols = st.multiselect("Min-Max columns:", remaining_cols, key="minmax")
            remaining_cols = [c for c in remaining_cols if c not in minmax_cols]
            zscore_cols = st.multiselect("Z-Score columns:", remaining_cols, key="zscore")
            remaining_cols = [c for c in remaining_cols if c not in zscore_cols]
            no_norm_cols = st.multiselect("No normalisation:", remaining_cols, key="no_norm")

            df_normalized = df_cleaned.copy()
            for col in minmax_cols:
                mn, mx = df_cleaned[col].min(), df_cleaned[col].max()
                if mx != mn:
                    df_normalized[col] = (df_cleaned[col] - mn) / (mx - mn)
                else:
                    st.warning(f"'{col}' has a single value, so Min-Max was skipped.")
            for col in zscore_cols:
                mean, std = df_cleaned[col].mean(), df_cleaned[col].std()
                if std != 0:
                    df_normalized[col] = (df_cleaned[col] - mean) / std
                else:
                    st.warning(f"'{col}' has a single value, so Z-Score was skipped.")

            st.subheader("Preview after normalisation")
            show_table(df_normalized)
        else:
            st.info("No numeric columns available.")

# 
# ELBOW METHOD
# 
inertia = None
K = None
if df_normalized is not None and mode == "unsup":
    section_header('Number of clusters', 'Use the elbow method to find a starting value for k.', 7, 'sec-model')
    with st.expander("Elbow Method", expanded=True):
        clustering_cols = st.multiselect(
            "Columns for clustering:",
            df_normalized.columns.tolist(),
            default=_cluster_default(df_normalized)
        )
        if clustering_cols:
            X_e = numeric_matrix(df_normalized[clustering_cols], "The elbow curve")
            if X_e is None:
                pass
            elif len(X_e) < 3:
                st.warning("At least 3 rows are needed.")
            else:
                max_k = st.slider("Max clusters to test (K)", min_value=2, max_value=min(20, len(X_e) - 1),
                                  value=min(10, len(X_e) - 1))
                if len(X_e) > 20000:        # the elbow shape does not need every row
                    X_e = X_e[np.random.default_rng(42).choice(len(X_e), 20000, replace=False)]
                inertia = elbow_inertia(X_e, max_k)
                K = range(1, max_k + 1)
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.plot(list(K), inertia, 'o-', color='#3182ce', linewidth=2, markersize=8, markerfacecolor='#ed8936',
                        markeredgecolor='#ffffff', markeredgewidth=1.5)
                ax.set_xlabel('Number of clusters (k)', color='#2b6cb0')
                ax.set_ylabel('Inertia', color='#2b6cb0')
                style_ax(ax, 'Elbow method', size=13)
                ax.grid(axis='y', alpha=0.5, color='#cbd5e0')
                st.pyplot(fig)
        else:
            st.warning("Select at least one column.")

if inertia is not None and len(inertia) >= 3:
    deltas = np.diff(inertia)
    second_deltas = np.diff(deltas)
    k_optimal_index = np.argmax(second_deltas) + 2
    k_optimal = list(K)[k_optimal_index - 1]
    st.success(f"Suggested number of clusters: **{k_optimal}**")

# 
# CLUSTERING
# 
if df_normalized is not None and mode == "unsup":
    section_header('Clustering', 'Pick the algorithms to run, adjust their settings and compare the results.', 8, None)
    st.markdown("#### Settings")

    clustering_cols_2 = st.multiselect(
        "Columns for clustering:",
        df_normalized.columns.tolist(),
        default=_cluster_default(df_normalized),
        key=f"clustering_cols2_{target_col}"
    )

    if clustering_cols_2:
        Xv = numeric_matrix(df_normalized[clustering_cols_2], "Clustering")
        if Xv is None:
            st.stop()
        n_rows = len(Xv)
        if n_rows < 3:
            st.warning("At least 3 rows are needed for clustering.")
            st.stop()
        apply_methods = st.multiselect("Clustering methods:", ["KMeans", "AGNES", "DIANA"], default=["KMeans", "AGNES"])
        needs_k = len(apply_methods) > 0
        k_top = min(20, n_rows - 1)
        nb_clusters = int(st.number_input("Number of clusters:", min_value=2, max_value=k_top, value=min(3, k_top), step=1)) if needs_k else 3
        if n_rows > HIER_MAX_ROWS and any(m in apply_methods for m in ("AGNES", "DIANA")):
            st.info(f"AGNES and DIANA need a table of all pairwise distances, so they run on a random sample of "
                    f"{HIER_MAX_ROWS:,} rows. The other rows join the cluster of their nearest sampled row.")
        X_pca = PCA(n_components=2).fit_transform(Xv) if Xv.shape[1] >= 2 else np.column_stack([Xv[:, 0], np.zeros(n_rows)])
        clusterings = {}

        if "KMeans" in apply_methods:
            clusterings['KMeans'] = run_kmeans(Xv, nb_clusters)[0]

        if "AGNES" in apply_methods:
            st.subheader("AGNES")
            method_agnes = st.selectbox("Linkage", ["average", "complete", "single", "ward"], key="agnes_linkage",
                                        help="How the distance between two groups is measured.")
            Z_agnes, idx_agnes = run_agnes(Xv, method_agnes)
            lab = fcluster(Z_agnes, nb_clusters, criterion='maxclust') - 1
            clusterings['AGNES'] = _extend_labels(Xv, idx_agnes, lab)
            draw_dendrogram(Z_agnes, nb_clusters, f"AGNES dendrogram ({method_agnes})")

        if "DIANA" in apply_methods:
            st.subheader("DIANA")
            lab, Z_diana, idx_diana = run_diana(Xv, nb_clusters)
            clusterings['DIANA'] = _extend_labels(Xv, idx_diana, lab)
            draw_dendrogram(Z_diana, nb_clusters, "DIANA dendrogram")

        if not clusterings:
            st.info("Choose at least one clustering method.")
            st.stop()

        #  Results in a 2-column grid 
        section_header('Cluster visualisations', 'Each partition projected on the first two principal components.', 9, None)

        method_items = list(clusterings.items())
        for i in range(0, len(method_items), 2):
            cols = st.columns(2)
            for j, (m_name, labels) in enumerate(method_items[i:i+2]):
                with cols[j]:
                    fig, ax = plt.subplots(figsize=(5, 3.5))
                    scatter = ax.scatter(
                        X_pca[:, 0], X_pca[:, 1],
                        c=labels, cmap='tab10',
                        alpha=0.8, edgecolors='#ffffff',
                        linewidth=0.6, s=40
                    )
                    ax.set_title(f"{m_name} — PCA", fontsize=11, color='#0f172a', pad=8)
                    ax.set_facecolor('#f8fafc')
                    fig.patch.set_facecolor('#ffffff')
                    ax.tick_params(colors='#475569', labelsize=7)
                    ax.spines['bottom'].set_color('#cbd5e0')
                    ax.spines['top'].set_color('#cbd5e0')
                    ax.spines['right'].set_color('#cbd5e0')
                    ax.spines['left'].set_color('#cbd5e0')
                    cbar = plt.colorbar(scatter, ax=ax)
                    cbar.set_label('Cluster', color='#2b6cb0', fontsize=8)
                    cbar.ax.yaxis.set_tick_params(color='#475569', labelsize=7)
                    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='#475569', fontsize=7)
                    plt.tight_layout()
                    st.pyplot(fig)

                    n_found = len(set(labels)) - (1 if -1 in labels else 0)
                    st.caption(f"Clusters found: **{n_found}**")
                    show_table(pd.Series(labels).value_counts().rename_axis('Cluster').reset_index(name='Points'))

        #  Critères d'évaluation du clustering 
        st.subheader("Clustering metrics")
        metrics_df = cached_metrics_table(Xv, clusterings)
        show_table(metrics_df)

        #  Graphiques comparatifs 
        metric_cols  = metrics_df.columns.tolist()
        method_names = metrics_df.index.tolist()
        n_metrics    = len(metric_cols)
        colors       = ["#3182ce", "#ed8936", "#38a169", "#805ad5", "#e53e3e"]

        fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 5))
        if n_metrics == 1:
            axes = [axes]

        fig.patch.set_facecolor("#ffffff")

        for ax, col, color in zip(axes, metric_cols, colors):
            vals = pd.to_numeric(metrics_df[col], errors="coerce")
            valid_mask = ~vals.isna()
            y  = vals[valid_mask].values
            xm = np.array(method_names)[valid_mask]

            bars = ax.bar(xm, y, color=color, alpha=0.85, edgecolor="white", linewidth=0.8)
            ax.set_title(col, fontsize=10, color="#0f172a", pad=8)
            ax.set_facecolor("#f8fafc")
            ax.tick_params(axis="x", rotation=30, labelsize=8, colors="#475569")
            ax.tick_params(axis="y", labelsize=8, colors="#475569")
            for spine in ax.spines.values():
                spine.set_color("#cbd5e0")
            for bar, v in zip(bars, y):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.02,
                    f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7, color="#1e293b"
                )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.warning("Please select at least one column for clustering.")

# 
# SUPERVISED LEARNING — guided pre-processing pipeline, then real models
# 
if df is not None and mode == "sup":
    prep_result = run_preprocessing_pipeline(df, target_col, uploaded_file.name, step_no=3)
    if prep_result is not None:
        render_supervised(prep_result, step_no=4)