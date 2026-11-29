"""Shared UI building blocks used by app.py and the supervised-learning modules."""

import numpy as np
import pandas as pd
import streamlit as st


def short_label(text, n=30):
    """Middle-ellipsis for long / cryptic names: keeps both ends readable."""
    s = str(text)
    if len(s) <= n:
        return s
    k = (n - 1) // 2
    return s[:n - k - 1] + "…" + s[-k:]


def show_table(df_input, use_container_width=True, max_rows=500):
    """Render a DataFrame as a styled HTML table (styles live in .dm-table CSS)."""
    import html as _html
    if isinstance(df_input, pd.Series):
        df_input = df_input.to_frame()

    total_rows = len(df_input)
    if total_rows > max_rows:
        df_input = df_input.head(max_rows)

    show_index = bool(df_input.index.name) or not isinstance(df_input.index, pd.RangeIndex)
    cols = ([df_input.index.name or ""] + list(df_input.columns)) if show_index else list(df_input.columns)
    num_flags = ([False] if show_index else []) + [pd.api.types.is_numeric_dtype(t) for t in df_input.dtypes]

    def _fmt(v):
        try:
            if pd.isna(v):
                return '<span class="na">—</span>'
        except (TypeError, ValueError):
            pass
        if isinstance(v, (float, np.floating)):
            s = f"{v:.4f}".rstrip("0").rstrip(".")
            return _html.escape("0" if s in ("", "-0") else s)
        s = str(v)
        if len(s) > 40:
            return f'<span class="clip" title="{_html.escape(s, quote=True)}">{_html.escape(short_label(s, 40))}</span>'
        return _html.escape(s)

    header_cells = "".join(
        f'<th class="{"num" if n else ""}" title="{_html.escape(str(c), quote=True)}">{_html.escape(short_label(c, 28))}</th>'
        for c, n in zip(cols, num_flags)
    )
    body_rows = []
    for idx, row in zip(df_input.index, df_input.itertuples(index=False, name=None)):
        values = ([idx] if show_index else []) + list(row)
        cells = "".join(
            f'<td class="{"num" if n else ""}">{_fmt(v)}</td>' for v, n in zip(values, num_flags)
        )
        body_rows.append(f"<tr>{cells}</tr>")

    st.markdown(
        '<div class="dm-table-wrap"><table class="dm-table">'
        f"<thead><tr>{header_cells}</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>",
        unsafe_allow_html=True,
    )
    if total_rows > max_rows:
        st.caption(f"Showing the first {max_rows:,} of {total_rows:,} rows.")


# ─────────────────────────── UI building blocks ───────────────────────────
def keyed_container(key):
    """st.container(key=...) when supported (Streamlit ≥ 1.39), plain container otherwise."""
    try:
        return st.container(key=key)
    except TypeError:
        return st.container()


def pill_tabs(labels, key):
    """Row of card buttons with one pane per label (replaces st.tabs: no underline).

    Returns one container per label, like st.tabs. Only the chosen pane is shown."""
    sel = f"{key}_sel"
    if st.session_state.get(sel) not in labels:
        st.session_state[sel] = labels[0]
    chosen = st.session_state[sel]
    with keyed_container(f"pilltabs_{key}"):
        for col, name in zip(st.columns(len(labels), gap="small"), labels):
            if col.button(name, key=f"{key}_btn_{name}", type="primary" if name == chosen else "secondary",
                          width="stretch"):
                st.session_state[sel] = name
                st.rerun()
    hidden = [f".st-key-{key}_pane{i}" for i, name in enumerate(labels) if name != chosen]
    if hidden:
        st.markdown(f"<style>{','.join(hidden)} {{ display: none !important; }}</style>", unsafe_allow_html=True)
    return [keyed_container(f"{key}_pane{i}") for i in range(len(labels))]


def section_header(title, subtitle="", step=None, anchor=None):
    step_html = f'<span class="sec-step">{step:02d}</span>' if step else ""
    id_attr = f' id="{anchor}"' if anchor else ""
    sub = f'<div class="sec-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="sec-head"{id_attr}>{step_html}'
        f'<div><div class="sec-title">{title}</div>{sub}</div></div>',
        unsafe_allow_html=True,
    )


_ICONS = {
    "rows": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 6h16M4 12h16M4 18h16"/></svg>',
    "cols": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 4v16M12 4v16M18 4v16"/></svg>',
    "num": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M5 9h14M5 15h14M10 4 8 20M16 4l-2 16"/></svg>',
    "warn": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16.5v.5"/></svg>',
    "ok": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="m8 12.5 3 3 5-6"/></svg>',
    "file": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/></svg>',
}


def stat_cards(items):
    """items: list of (icon, label, value, sub, tone) — tone in '', 'ok', 'warn'."""
    cards = "".join(
        f'<div class="dm-stat {tone}"><div class="dm-stat-ic">{_ICONS[icon]}</div>'
        f'<div><div class="dm-stat-label">{label}</div><div class="dm-stat-value">{value}</div>'
        f'<div class="dm-stat-sub">{sub}</div></div></div>'
        for icon, label, value, sub, tone in items
    )
    st.markdown(f'<div class="dm-stats">{cards}</div>', unsafe_allow_html=True)


def panel_title(text):
    import html as _html
    st.markdown(f'<div class="dm-ptitle">{_html.escape(text)}</div>', unsafe_allow_html=True)


def style_ax(ax, title=None, size=9):
    ax.set_facecolor("#f8fafc")
    for sp in ax.spines.values():
        sp.set_color("#cbd5e0")
    ax.tick_params(colors="#475569", labelsize=8)
    if title:
        ax.set_title(title, fontsize=size, color="#0f172a", pad=6, loc="left")
    return ax


# ───────────────────── supervised pipeline / models: shared styling ─────────────────────
_SUP_CSS = """
<style>
.pp-stepper { display: flex; gap: 8px; flex-wrap: wrap; margin: 4px 0 18px; }
.pp-step { flex: 1 1 140px; display: flex; align-items: center; gap: 10px; padding: 10px 14px; border-radius: 14px;
           background: #fff; border: 1px solid var(--line); box-shadow: var(--shadow-sm); }
.pp-step .n { flex: none; width: 26px; height: 26px; border-radius: 50%; display: grid; place-items: center;
              font-size: 12px; font-weight: 700; background: #eef2f7; color: var(--ink-2) !important; }
.pp-step .t { font-size: 13px; font-weight: 600; color: var(--ink-3) !important; }
.pp-step.done .n { background: #e9f9ef; color: #1f7a48 !important; }
.pp-step.done .t { color: var(--ink-2) !important; }
.pp-step.cur { border-color: rgba(49,130,206,.55); box-shadow: 0 0 0 3px rgba(49,130,206,.12); }
.pp-step.cur .n { background: #3182ce; color: #fff !important; }
.pp-step.cur .t { color: var(--ink) !important; }
.pp-card { background: #fff; border: 1px solid var(--line); border-radius: var(--radius); padding: 18px 22px;
           box-shadow: var(--shadow-sm); margin: 0 0 14px; }
.pp-card .h { font-size: 17px; font-weight: 700; color: var(--ink) !important; margin-bottom: 4px; }
.pp-card .p { font-size: 14px; line-height: 1.6; color: var(--ink-2) !important; }
.pp-card ol { margin: 8px 0 0 18px; padding: 0; }
.pp-card li { font-size: 14px; line-height: 1.7; color: var(--ink-2) !important; }
.pp-card li b { color: var(--ink) !important; }
.pp-done { display: flex; align-items: center; gap: 10px; min-height: 40px; padding: 8px 14px; border-radius: 12px;
           background: #f6fbf8; border: 1px solid rgba(47,158,95,.22); font-size: 13.5px; }
.pp-done b { color: #1f7a48 !important; white-space: nowrap; }
.pp-done span { color: var(--ink-2) !important; }
.dm-log { font-family: 'Chivo Mono', monospace; font-size: 12.5px; line-height: 1.7; background: #ffffff; border: 1px solid var(--line);
          border-radius: 14px; padding: 16px 18px; white-space: pre-wrap; max-height: 480px; overflow: auto; }
.dm-log, .dm-log * { color: #334155 !important; }
.dm-log .h { color: #2b6cb0 !important; font-weight: 700; }
.dm-log .ok { color: #1f7a48 !important; }
.dm-log .w { color: #b7791f !important; }
.dm-log .m { color: #64748b !important; }
.dm-kpi.on .v { color: var(--ink) !important; }
.dm-kpi .s { font-size: 12px; color: var(--ink-3) !important; margin-top: 2px; }
.dm-best { display: inline-flex; gap: 8px; align-items: center; padding: 8px 14px; border-radius: 12px;
           background: #eff6ff; border: 1px solid rgba(49,130,206,.25); font-size: 14px; margin: 4px 0 8px; }
.dm-best b { color: var(--blue) !important; }
</style>
"""


def inject_supervised_css():
    st.markdown(_SUP_CSS, unsafe_allow_html=True)


def render_log(lines, height=None):
    """Dark, monospace log panel.

    Line prefixes: '## ' heading · 'ok: ' success · 'warn: ' warning · 'note: ' muted · anything else plain.
    """
    import html as _html
    out = []
    for ln in lines:
        s = str(ln)
        for prefix, cls in (("## ", "h"), ("ok: ", "ok"), ("warn: ", "w"), ("note: ", "m")):
            if s.startswith(prefix):
                out.append(f'<span class="{cls}">{_html.escape(s[len(prefix):])}</span>')
                break
        else:
            out.append(_html.escape(s))
    style = f' style="max-height:{height}px"' if height else ""
    st.markdown(f'<div class="dm-log"{style}>' + "\n".join(out) + "</div>", unsafe_allow_html=True)


def kpi_cards(items):
    """items: list of (label, value, sub) — real values (dark), unlike the grey placeholders."""
    import html as _html
    st.markdown(
        '<div class="dm-kpis">' + "".join(
            f'<div class="dm-kpi on"><div class="l">{_html.escape(l)}</div><div class="v">{_html.escape(v)}</div>'
            f'<div class="s">{_html.escape(s)}</div></div>' for l, v, s in items
        ) + "</div>",
        unsafe_allow_html=True,
    )


def fmt_num(v, digits=4):
    """Compact number: 0.8532 / 34.5 / 1,250 / 1.2e-05."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if np.isnan(v):
        return "—"
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e6):
        return f"{v:.2e}"
    if float(v).is_integer() and abs(v) >= 1:
        return f"{int(v):,}"
    return f"{v:.{digits}g}"

__version__ = "8"