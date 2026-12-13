import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =====================================================================
# CONFIG
# =====================================================================
st.set_page_config(page_title="Metropolitan Adelaide Crime Explorer", layout="wide")

DATA = Path(__file__).parent / "data"
DEBUG = True                       # set False before deploying

FYS = ['2023-24', '2024-25', '2025-26']
BASE, PREV, CUR = FYS
RECLASS_FY = CUR                   # classification changed from 1 July 2025
RECLASS_DATE = pd.Timestamp('2025-07-01')
BASE_END = pd.Timestamp('2024-07-01')

RECLASS_SPLIT = {'Retail theft', 'Other theft'}
STEP_FLAG = {'Common assault', 'Deception', 'Receive/handle proceeds', 'Harm/endanger persons'}

LINKEDIN_URL = "https://www.linkedin.com/in/your-profile"          # TODO
GITHUB_URL = "https://github.com/your-username/sa-crime-dashboard"  # TODO
REPORT_URL = GITHUB_URL + "/blob/main/docs/assessment.pdf"         # TODO
SOURCE_URL = "https://data.sa.gov.au"
AUTHOR = "Jon M"                                                    # TODO: how you want to be credited

# Map settings
MAP_CENTER = {"lat": -34.92, "lon": 138.62}
MAP_ZOOM = 8.9
MAP_STYLE = "carto-darkmatter"
MAP_OPACITY = 0.8
FOCUS_OPACITY = 0.9
FADE_OPACITY = 0.18
MIN_BASE_PCT = 20                  # min offences in comparison year for % change
LQ_FLAG, LQ_MIN_N = 1.5, 10        # over-representation threshold and minimum count

# Concentration settings
MIN_CONC_N = 200                   # min offences in the year for an offence type to be classified
PLACE_MAX, DIFFUSE_MIN = 12.5, 15.0
DEFAULT_CURVE = ['Common assault', 'Retail theft', 'Motor vehicle theft', 'Residential burglary']
CURVE_X_MAX = 60                   # curves converge beyond this; zoom shows the separation
TOP_TREND_N = 6

# Colours (dark-surface steps)
SEQ_BANDS = ['#0e3d7e', '#1b64be', '#338ced', '#84b9f3', '#cce3fd']
NONE_COL = '#303030'
DIVERGING = [[0.0, '#338ced'], [0.5, '#3a3a3a'], [1.0, '#eb6263']]
STATUS_COL = {'Persistent hotspot': '#338ced', 'Emerging (+100 or more)': '#e76624',
              'Declining (-100 or more)': '#00a888', 'Other': NONE_COL}
LISA_COL = {'Cluster of increase (High-High)': '#eb6263', 'Cluster of decrease (Low-Low)': '#338ced',
            'High-Low outlier': '#e76624', 'Low-High outlier': '#00a888', 'Not significant': NONE_COL}
LINE_COLS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23']  # categorical slots, fixed order
CONC_COL = {'Place-based': '#338ced', 'Mixed': '#9c9c9c', 'Diffuse': '#e76624'}
SELECT_OUTLINE = '#ffffff'
METRO_COL = '#9c9c9c'
REF_COL = '#474747'
YEAR_COLS = {'now': '#338ced', 'then': '#9c9c9c'}
HIGHLIGHT_ROW = 'background-color: rgba(51, 140, 237, 0.35)'

# Shared chart layout: legend sits above the plot area, never over data
LEGEND_TOP = dict(orientation='h', yanchor='bottom', y=1.02, x=0, title=None)

# =====================================================================
# DATA + HELPERS
# =====================================================================
@st.cache_data
def load_data():
    sub_cat = pd.read_parquet(DATA / 'suburb_fy_category.parquet')
    sub_month = pd.read_parquet(DATA / 'suburb_month.parquet')
    with open(DATA / 'suburbs_metro.geojson', encoding='utf-8') as f:
        geojson = json.load(f)
    props = pd.DataFrame([ft['properties'] for ft in geojson['features']])
    outlook = pd.read_csv(DATA / 'outlook.csv', index_col=0)
    return sub_cat, sub_month, geojson, props, outlook

sub_cat, sub_month, geojson, props, outlook = load_data()
ALL_CATS = sorted(sub_cat['category'].unique())
TREND_OF = sub_cat.drop_duplicates('category').set_index('category')['trend_cat'].to_dict()
MONTHS = pd.DatetimeIndex(sorted(sub_month['month'].unique()))
MAP_SUBURBS = sorted(props['suburb'])

def concentration(s):
    """Share of suburbs (with any crime) needed to reach 50% of offences."""
    s = s[s > 0].sort_values(ascending=False)
    if s.sum() == 0:
        return np.nan, 0
    cum = s.cumsum() / s.sum()
    n50 = int((cum < 0.5).sum() + 1)
    return n50 / len(s) * 100, n50

def lorenz(s):
    """Cumulative % of offences against % of suburbs (with any crime), ranked high to low."""
    s = s[s > 0].sort_values(ascending=False)
    n = len(s)
    x = np.r_[0, np.arange(1, n + 1) / n * 100]
    y = np.r_[0, s.cumsum().values / s.sum() * 100]
    return x, y

def quantile_bands(s, k=5, fmt="{:,.0f}"):
    """Quantile bands for values > 0; zeros get their own band."""
    out = pd.Series("None recorded", index=s.index, dtype=object)
    pos = s[s > 0]
    if pos.empty:
        return out, ["None recorded"]
    cuts = pd.qcut(pos, q=k, duplicates='drop')
    labels = [f"{fmt.format(pos.min() if i == 0 else iv.left)}–{fmt.format(iv.right)}"
              for i, iv in enumerate(cuts.cat.categories)]
    out.loc[pos.index] = cuts.cat.rename_categories(labels).astype(str)
    return out, ["None recorded"] + labels

def monthly(df):
    """Monthly totals over the full period, zero-filled."""
    return df.groupby('month')['count'].sum().reindex(MONTHS, fill_value=0).astype(float)

def shape_series(tr, smooth, indexed):
    """Apply 3-month smoothing and/or index to the first financial year = 100."""
    if smooth:
        tr = tr.rolling(3, min_periods=1).mean()
    if indexed:
        base = tr[tr.index < BASE_END].mean().replace(0, np.nan)
        tr = tr.div(base) * 100
    return tr

def add_break(fig):
    """Dotted line at the July 2025 classification change, labelled at its foot."""
    fig.add_shape(type='line', x0=RECLASS_DATE, x1=RECLASS_DATE, y0=0, y1=1, yref='paper',
                  line=dict(color=METRO_COL, width=1, dash='dot'))
    fig.add_annotation(x=RECLASS_DATE, y=0, yref='paper', text="Classification change",
                       showarrow=False, xanchor='left', yanchor='bottom', xshift=4,
                       font=dict(size=10, color=METRO_COL))

def widget_selection(key, field):
    """Read a chart/table selection from session state (set before the rerun)."""
    state = st.session_state.get(key)
    try:
        return list(state["selection"][field])
    except (TypeError, KeyError):
        return []

def picked(source_key, value):
    """Update the shared selected suburb only when this source's pick has changed."""
    last_key = f"_last_{source_key}"
    if value and value != st.session_state.get(last_key):
        st.session_state['suburb'] = value
        st.session_state['focus'] = True
    st.session_state[last_key] = value

def from_explorer():
    st.session_state['suburb'] = st.session_state['explorer_suburb']
    st.session_state['focus'] = True

def clear_focus():
    st.session_state['focus'] = False

# =====================================================================
# SIDEBAR: FILTERS + ABOUT
# =====================================================================
with st.sidebar:
    st.markdown("### Filters")
    sel_cats = st.multiselect("Offence types", ALL_CATS, placeholder="All offences")
    cats = sel_cats or ALL_CATS
    fy = st.selectbox("Year", FYS, index=FYS.index(CUR))
    cmp_options = [y for y in FYS if y != fy]
    cmp_default = FYS[FYS.index(fy) - 1] if FYS.index(fy) > 0 else cmp_options[0]
    cmp = st.selectbox("Compare with", cmp_options, index=cmp_options.index(cmp_default))

    st.divider()
    st.markdown("### About")
    st.markdown(
        "Recorded offences in metropolitan Adelaide (postcodes 5000–5199), July 2023 to June 2026. "
        "Sexual offences are excluded because their location is suppressed in the source data. "
        "Independent work from open data; not a SAPOL product."
    )
    st.markdown(f"**Data:** SAPOL via [data.sa.gov.au]({SOURCE_URL})")
    st.markdown(f"**Full assessment:** [PDF report]({REPORT_URL})")
    st.markdown(f"**Code:** [GitHub]({GITHUB_URL}) · **Author:** [{AUTHOR}]({LINKEDIN_URL})")

# =====================================================================
# FILTERED DATA (everything the page needs, before anything is drawn)
# =====================================================================
f = sub_cat[sub_cat['category'].isin(cats)]
sub_tot = (f.pivot_table(index='suburb', columns='fy', values='count', aggfunc='sum', fill_value=0)
             .reindex(columns=FYS, fill_value=0))
tot = sub_tot.sum()
chg_pct = (tot[fy] / tot[cmp] - 1) * 100 if tot[cmp] else np.nan
pct50, n50 = concentration(sub_tot[fy])
top_sub = sub_tot[fy].idxmax()
top_share = sub_tot[fy].max() / tot[fy] * 100 if tot[fy] else np.nan
label = ("All offences" if not sel_cats else ", ".join(sel_cats) if len(sel_cats) <= 2
         else f"{len(sel_cats)} offence types")

md = props[['suburb', 'postcode', 'area_km2', 'status', 'lisa_abs', 'yrs_in_top']].merge(
    sub_tot[[fy, cmp]], left_on='suburb', right_index=True, how='left')
md[[fy, cmp]] = md[[fy, cmp]].fillna(0).astype(int)
md['Suburb'] = md['suburb'].str.title()
md['now'] = md[fy]
md['then'] = md[cmp]
md['chg'] = md['now'] - md['then']
md['chg_pct'] = np.where(md['then'] >= MIN_BASE_PCT,
                         (md['now'] / md['then'].replace(0, np.nan) - 1) * 100, np.nan)
md['density'] = md['now'] / md['area_km2']
md['rank'] = md['now'].rank(ascending=False, method='min').astype(int)
md['share'] = md['now'] / tot[fy] * 100 if tot[fy] else 0.0

search = st.session_state.get('search', '').strip()
rk = md[(md['now'] > 0) | (md['then'] > 0)].sort_values('rank')
if search:
    if search.isdigit():
        rk = rk[rk['postcode'].astype(str).str.startswith(search)]
    else:
        rk = rk[rk['Suburb'].str.contains(search, case=False, regex=False, na=False)]
rk = rk.reset_index(drop=True)
TABLE_KEY = f"ranking|{search}|{fy}|{cmp}|{'+'.join(sel_cats)}"   # new key = selection reset

# =====================================================================
# RESOLVE SELECTION (map click, table click, explorer dropdown)
# =====================================================================
map_pts = widget_selection('map', 'points')
picked('map', map_pts[0].get('location') if map_pts else None)

tbl_rows = widget_selection(TABLE_KEY, 'rows')
picked('table', rk.loc[tbl_rows[0], 'suburb'] if tbl_rows and tbl_rows[0] < len(rk) else None)

sel_sub = st.session_state.get('suburb') or top_sub
if sel_sub not in MAP_SUBURBS:
    sel_sub = top_sub
st.session_state['suburb'] = sel_sub
focus = st.session_state.get('focus', False)
compare_now = [s for s in st.session_state.get('explorer_compare', []) if s != sel_sub]

# =====================================================================
# HEADER + HEADLINE FIGURES
# =====================================================================
st.title("Metropolitan Adelaide crime explorer")
st.caption(f"Recorded offences {BASE} to {CUR} · Open data · "
           f"[Read the full written assessment]({REPORT_URL})")
st.markdown(f"**Showing:** {label} · {fy} compared with {cmp}")

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Offences {fy}", f"{tot[fy]:,}", f"{chg_pct:+.1f}% vs {cmp}", delta_color="inverse")
c2.metric(f"Offences {cmp}", f"{tot[cmp]:,}")
c3.metric("Suburbs holding half", f"{pct50:.0f}%",
          help="Share of suburbs with recorded crime that together account for 50% of offences. "
               "Low = concentrated by place; high = spread widely.")
c3.caption(f"{n50} suburbs")
c4.metric("Top suburb", top_sub.title())
c4.caption(f"{top_share:.1f}% of offences")

# =====================================================================
# DATA WARNINGS (guardrails)
# =====================================================================
crosses_break = RECLASS_FY in (fy, cmp)
selected = set(cats)
warnings_out = []

if crosses_break and (selected & RECLASS_SPLIT) and not RECLASS_SPLIT <= selected:
    warnings_out.append(
        "**Retail theft and other theft** were reclassified in July 2025 and offences moved between them. "
        f"Changes involving {RECLASS_FY} are only reliable with both selected together.")
if crosses_break and (selected & STEP_FLAG) and sel_cats:
    flagged = ", ".join(sorted(selected & STEP_FLAG))
    warnings_out.append(
        f"**{flagged}** stepped up in July 2025 when the classification changed. "
        f"Increases involving {RECLASS_FY} are largely a recording artefact, not a rise in offending.")
if 'Receive/handle proceeds' in selected and sel_cats:
    warnings_out.append(
        "**Receive/handle proceeds** is mostly detected by police activity, so it reflects enforcement "
        "as much as offending.")

for w in warnings_out:
    st.warning(w, icon="⚠️")

# =====================================================================
# MAP
# =====================================================================
st.subheader("Map")

MEASURES = ["Offences", "Per km²", "Change (count)", "Change (%)", "Hotspot status", "Change clusters"]
measure = st.radio("Measure", MEASURES, horizontal=True, label_visibility="collapsed", key='map_measure')

hover_cols = {'suburb': False, 'now': ':,', 'then': ':,', 'chg': ':+,', 'chg_pct': ':+.1f', 'rank': True}
hover_labels = {'now': f'Offences {fy}', 'then': f'Offences {cmp}', 'chg': 'Change',
                'chg_pct': 'Change %', 'rank': f'Rank {fy}', 'density': 'Per km²',
                'band': f'Offences {fy}', 'status': 'Status', 'lisa_abs': 'Cluster'}

common = dict(geojson=geojson, locations='suburb', featureidkey='properties.suburb',
              map_style=MAP_STYLE, center=MAP_CENTER, zoom=MAP_ZOOM, opacity=MAP_OPACITY,
              hover_name='Suburb', hover_data=hover_cols, labels=hover_labels)

if measure in ("Offences", "Per km²"):
    col = 'now' if measure == "Offences" else 'density'
    fmt = "{:,.0f}" if measure == "Offences" else "{:,.1f}"
    md['band'], order = quantile_bands(md[col], fmt=fmt)
    cmap = {"None recorded": NONE_COL, **dict(zip(order[1:], SEQ_BANDS[-(len(order) - 1):]))}
    hover_labels['band'] = measure if measure == "Per km²" else f'Offences {fy}'
    fig = px.choropleth_map(md, color='band', color_discrete_map=cmap,
                            category_orders={'band': order}, **common)
    map_note = f"Quantile bands: each colour holds about a fifth of suburbs with recorded offences in {fy}."

elif measure in ("Change (count)", "Change (%)"):
    col = 'chg' if measure == "Change (count)" else 'chg_pct'
    lim = float(np.nanpercentile(md[col].abs(), 95)) or 1.0
    fig = px.choropleth_map(md, color=col, color_continuous_scale=DIVERGING,
                            range_color=(-lim, lim), **common)
    fig.update_coloraxes(colorbar=dict(title=None, thickness=12, len=0.5, x=0.99, y=0.5))
    map_note = (f"Change from {cmp} to {fy}. Red = increase, blue = decrease. "
                f"Colour range capped at ±{lim:,.0f}" + ("%" if col == 'chg_pct' else "") + ".")
    if col == 'chg_pct':
        map_note += f" Suburbs with fewer than {MIN_BASE_PCT} offences in {cmp} are left blank."

elif measure == "Hotspot status":
    fig = px.choropleth_map(md, color='status', color_discrete_map=STATUS_COL,
                            category_orders={'status': list(STATUS_COL)}, **common)
    map_note = ("Persistent = top 25 suburbs in all three years. Emerging/declining = change of 100+ "
                f"offences {BASE} to {CUR}. Precomputed for all offences.")

else:  # Change clusters
    fig = px.choropleth_map(md, color='lisa_abs', color_discrete_map=LISA_COL,
                            category_orders={'lisa_abs': list(LISA_COL)}, **common)
    map_note = (f"Local Moran's I on change {BASE} to {CUR} (p < 0.05). A cluster of increase is a "
                "rising suburb surrounded by rising suburbs. Precomputed for all offences.")

fig.update_traces(marker_line_width=0.3, marker_line_color='#191919')

outlined = {}
if focus:
    outlined[sel_sub] = SELECT_OUTLINE
for i, s in enumerate(compare_now):
    outlined[s] = LINE_COLS[i + 1]          # same colour as its line in the suburb trend chart

if outlined:
    keep = set(outlined)
    for trace in fig.data:
        if trace.type == 'choroplethmap' and trace.locations is not None:
            trace.marker.opacity = [FOCUS_OPACITY if loc in keep else FADE_OPACITY
                                    for loc in trace.locations]

for s, colr in outlined.items():
    fig.add_trace(go.Choroplethmap(
        geojson=geojson, featureidkey='properties.suburb', locations=[s], z=[1],
        colorscale=[[0, 'rgba(0,0,0,0)'], [1, 'rgba(0,0,0,0)']], showscale=False,
        marker_line_width=3, marker_line_color=colr, hoverinfo='skip', showlegend=False))

fig.update_layout(height=620, margin=dict(l=0, r=0, t=0, b=0),
                  legend=dict(title=None, x=0.01, y=0.99, bgcolor='rgba(25,25,25,0.85)',
                              font=dict(size=11)))

st.plotly_chart(fig, use_container_width=True, on_select="rerun", selection_mode="points", key="map")

mc1, mc2 = st.columns([5, 1])
mc1.caption(map_note + " Click a suburb to focus on it.")
if focus:
    mc2.button("Clear selection", on_click=clear_focus, use_container_width=True)
if measure in ("Hotspot status", "Change clusters") and (sel_cats or (fy, cmp) != (CUR, PREV)):
    st.caption("ℹ️ This layer ignores the offence and year filters.")

# =====================================================================
# SUBURB RANKING
# =====================================================================
st.subheader("Suburb ranking")

st.text_input("Search", key="search", placeholder="Search by suburb name or postcode",
              label_visibility="collapsed")

sel_row = md[md['suburb'] == sel_sub].iloc[0]
n_with = int((md['now'] > 0).sum())
st.markdown(f"**Selected: {sel_row['Suburb']}** ({sel_row['postcode']}) · rank {sel_row['rank']} of {n_with} · "
            f"{sel_row['now']:,} offences in {fy}")

table = rk[['suburb', 'rank', 'Suburb', 'postcode', 'now', 'then', 'chg', 'chg_pct',
            'share', 'yrs_in_top', 'status']]
styled = table.style.apply(
    lambda r: [HIGHLIGHT_ROW if r['suburb'] == sel_sub else ''] * len(r), axis=1)

st.dataframe(
    styled,
    hide_index=True,
    use_container_width=True,
    height=420,
    on_select="rerun",
    selection_mode="single-row",
    key=TABLE_KEY,
    column_config={
        'suburb': None,
        'rank': st.column_config.NumberColumn("Rank", format="%d", width="small"),
        'Suburb': st.column_config.TextColumn("Suburb"),
        'postcode': st.column_config.TextColumn("Postcode", width="small"),
        'now': st.column_config.NumberColumn(f"Offences {fy}", format="%d"),
        'then': st.column_config.NumberColumn(f"Offences {cmp}", format="%d"),
        'chg': st.column_config.NumberColumn("Change", format="%+d"),
        'chg_pct': st.column_config.NumberColumn("Change %", format="%+.1f%%",
                                                 help=f"Blank where fewer than {MIN_BASE_PCT} offences in {cmp}"),
        'share': st.column_config.ProgressColumn("Share of metro", format="%.2f%%",
                                                 min_value=0, max_value=max(float(rk['share'].max()) if len(rk) else 0, 0.01)),
        'yrs_in_top': st.column_config.NumberColumn("Top-25 years", format="%d",
                                                    help=f"Years in the top 25, all offences, {BASE} to {CUR}"),
        'status': st.column_config.TextColumn("Status (all offences)"),
    },
)
st.caption(f"{len(rk):,} suburbs. Search by name or postcode (a postcode can cover several suburbs). "
           "Click a column header to sort, or a row to select it.")

# =====================================================================
# SUBURB EXPLORER
# =====================================================================
st.subheader("Suburb explorer")

st.session_state['explorer_suburb'] = sel_sub
e1, e2 = st.columns([1, 2])
e1.selectbox("Suburb", MAP_SUBURBS, key='explorer_suburb', format_func=str.title, on_change=from_explorer)
compare = e2.multiselect("Compare with (up to 3)", [s for s in MAP_SUBURBS if s != sel_sub],
                         format_func=str.title, max_selections=3, key='explorer_compare')

k1, k2, k3, k4 = st.columns(4)
k1.metric(f"Offences {fy}", f"{sel_row['now']:,}", f"{sel_row['chg']:+,} vs {cmp}", delta_color="inverse")
k2.metric(f"Rank {fy}", f"{sel_row['rank']} of {n_with}")
k3.metric("Share of metro", f"{sel_row['share']:.2f}%")
k4.metric("Status (all offences)", sel_row['status'].split(' (')[0])
k4.caption(f"Cluster: {sel_row['lisa_abs']}")

left, right = st.columns(2)

with left:
    s_now = sub_cat[(sub_cat['suburb'] == sel_sub) & (sub_cat['fy'] == fy)].groupby('category')['count'].sum()
    s_then = sub_cat[(sub_cat['suburb'] == sel_sub) & (sub_cat['fy'] == cmp)].groupby('category')['count'].sum()
    metro_now = sub_cat[sub_cat['fy'] == fy].groupby('category')['count'].sum()

    mix = pd.DataFrame({'now': s_now, 'then': s_then}).fillna(0)
    mix = mix[(mix['now'] > 0) | (mix['then'] > 0)]
    if mix.empty:
        st.info("No recorded offences for this suburb in the selected years.")
    else:
        mix['lq'] = ((mix['now'] / mix['now'].sum()) /
                     (metro_now.reindex(mix.index) / metro_now.sum())) if mix['now'].sum() else np.nan
        order = mix.sort_values('now', ascending=False).index.tolist()
        long = (mix.reset_index(names='category')
                   .melt(id_vars=['category', 'lq'], value_vars=['now', 'then'],
                         var_name='year', value_name='offences'))
        long['year'] = long['year'].map({'now': fy, 'then': cmp})

        mfig = px.bar(long, x='offences', y='category', color='year', orientation='h', barmode='group',
                      color_discrete_map={fy: YEAR_COLS['now'], cmp: YEAR_COLS['then']},
                      category_orders={'category': order, 'year': [fy, cmp]},
                      hover_data={'lq': ':.2f', 'category': False},
                      labels={'offences': 'Offences', 'category': '', 'year': '', 'lq': 'Over-representation'})
        mfig.update_layout(height=max(280, 34 * len(order)), margin=dict(l=0, r=10, t=60, b=0),
                           legend=LEGEND_TOP,
                           title=dict(text="Offence mix, all offence types", font=dict(size=14), y=0.98))
        st.plotly_chart(mfig, use_container_width=True, key="mix")

        over = mix[(mix['lq'] >= LQ_FLAG) & (mix['now'] >= LQ_MIN_N)].sort_values('lq', ascending=False)
        if len(over):
            st.caption("Over-represented here compared with metro Adelaide: " +
                       ", ".join(f"{c} ({v:.1f}×)" for c, v in over['lq'].items()))
        st.caption("Over-representation: 2.0 means this offence makes up twice as large a share of the suburb's "
                   "crime as it does across metro Adelaide.")

with right:
    o1, o2 = st.columns(2)
    smooth = o1.toggle("Smooth (3-month average)", value=True, key='sub_smooth')
    indexed = o2.toggle(f"Index to {BASE} = 100", value=False, key='sub_index')

    trend_sel = sorted({TREND_OF[c] for c in cats})
    ms = sub_month[sub_month['trend_cat'].isin(trend_sel)]

    areas = [sel_sub] + compare
    lines = {s.title(): monthly(ms[ms['suburb'] == s]) for s in areas}
    if indexed:
        lines['Metro Adelaide'] = monthly(ms)
    tr = shape_series(pd.DataFrame(lines), smooth, indexed)

    tlong = tr.reset_index(names='month').melt(id_vars='month', var_name='Area', value_name='value')
    colmap = {s.title(): LINE_COLS[i] for i, s in enumerate(areas)}
    colmap['Metro Adelaide'] = METRO_COL
    tfig = px.line(tlong, x='month', y='value', color='Area', color_discrete_map=colmap,
                   labels={'month': '', 'value': 'Index' if indexed else 'Offences per month', 'Area': ''})
    tfig.update_traces(line=dict(width=2))
    add_break(tfig)
    tfig.update_layout(height=380, margin=dict(l=0, r=10, t=40, b=0), legend=LEGEND_TOP,
                       yaxis=dict(rangemode='tozero'), hovermode='x unified')
    st.plotly_chart(tfig, use_container_width=True, key="suburb_trend")
    note = "Follows the offence filter."
    if sel_cats and (set(sel_cats) & RECLASS_SPLIT):
        note += " Retail theft and other theft are shown combined, because they were reclassified."
    st.caption(note)

# =====================================================================
# METRO TRENDS + OUTLOOK
# =====================================================================
st.subheader("Metro trends")

t1, t2, t3 = st.columns([2, 1, 1])
view = t1.radio("View", ["Combined", "By offence type"], horizontal=True,
                label_visibility="collapsed", key='trend_view')
m_smooth = t2.toggle("Smooth (3-month average)", value=True, key='metro_smooth')
m_index = t3.toggle(f"Index to {BASE} = 100", value=False, key='metro_index')

trend_sel = sorted({TREND_OF[c] for c in cats})
mm = sub_month[sub_month['trend_cat'].isin(trend_sel)]

show = []
if view == "Combined":
    mlines = {label: monthly(mm)}
    if m_index and sel_cats:
        mlines['All offences'] = monthly(sub_month)
else:
    vol = mm[mm['month'] >= RECLASS_DATE].groupby('trend_cat')['count'].sum().sort_values(ascending=False)
    show = vol.index[:TOP_TREND_N].tolist()
    mlines = {(f"{tc} ⚠" if tc in STEP_FLAG else tc): monthly(mm[mm['trend_cat'] == tc]) for tc in show}
    if m_index:
        mlines['All offences'] = monthly(sub_month)

mt = shape_series(pd.DataFrame(mlines), m_smooth, m_index)
mlong = mt.reset_index(names='month').melt(id_vars='month', var_name='Series', value_name='value')
series_names = [s for s in mt.columns if s != 'All offences']
mcolmap = {s: LINE_COLS[i % len(LINE_COLS)] for i, s in enumerate(series_names)}
mcolmap['All offences'] = METRO_COL

mtfig = px.line(mlong, x='month', y='value', color='Series', color_discrete_map=mcolmap,
                labels={'month': '', 'value': 'Index' if m_index else 'Offences per month', 'Series': ''})
mtfig.update_traces(line=dict(width=2))
add_break(mtfig)
mtfig.update_layout(height=440, margin=dict(l=0, r=10, t=50, b=0), legend=LEGEND_TOP,
                    yaxis=dict(rangemode='tozero'), hovermode='x unified')
st.plotly_chart(mtfig, use_container_width=True, key="metro_trend")

tnote = "Follows the offence filter."
if view == "By offence type":
    tnote += (f" Shows the {min(TOP_TREND_N, len(show))} largest offence types in the selection. "
              "⚠ = recorded volume stepped up at the July 2025 classification change.")
    if not m_index:
        tnote += " Turn on indexing to compare offence types of different sizes."
st.caption(tnote)

with st.expander("Outlook for 2026-27", expanded=False):
    ol = outlook.reset_index().rename(columns={outlook.index.name or 'index': 'series'})
    ol['break_flag'] = ol['break_flag'].map({True: 'Yes', False: ''})
    st.dataframe(
        ol[['series', 'actual_2025-26', 'yoy_2025-26_%', 'break_flag', 'momentum_H2vH1', 'direction_2026-27']],
        hide_index=True,
        use_container_width=True,
        column_config={
            'series': st.column_config.TextColumn("Series"),
            'actual_2025-26': st.column_config.NumberColumn("Offences 2025-26 (baseline)", format="%d"),
            'yoy_2025-26_%': st.column_config.NumberColumn("Change 2025-26", format="%+.1f%%"),
            'break_flag': st.column_config.TextColumn("Step at July 2025?",
                                                      help="Recorded level jumped at the classification change; "
                                                           "the 2025-26 change is unreliable"),
            'momentum_H2vH1': st.column_config.NumberColumn("Momentum", format="%.2f",
                                                            help="Second half of 2025-26 against the normal seasonal "
                                                                 "pattern. 1.10 or more = upward pressure."),
            'direction_2026-27': st.column_config.TextColumn("Outlook 2026-27"),
        },
    )
    st.caption("Baseline: 2026-27 repeats 2025-26 month for month. Direction comes from momentum, which compares the "
               "two halves of 2025-26 (both under the new classification) against the seasonal pattern of earlier "
               "years. A model-based forecast was tested and did not beat this baseline, so it is not used. "
               "Low to moderate confidence: three years of data, with a classification change in the last year.")

# =====================================================================
# PLACE-BASED OR DIFFUSE
# =====================================================================
st.subheader("Is this offence place-based or diffuse?")
st.caption("Place-based offences cluster in a few suburbs and suit location-focused tasking. "
           "Diffuse offences are spread widely and suit offender-focused approaches and prevention.")

cat_fy = (sub_cat[sub_cat['fy'] == fy]
          .pivot_table(index='suburb', columns='category', values='count', aggfunc='sum', fill_value=0))

crow = []
for c in cat_fy.columns:
    s = cat_fy[c]
    if s.sum() < MIN_CONC_N:
        continue
    p, n = concentration(s)
    crow.append({'category': c, 'pct50': p, 'n50': n, 'offences': int(s.sum()), 'suburbs': int((s > 0).sum())})
cc = pd.DataFrame(crow).sort_values('pct50')
cc['type'] = np.select([cc['pct50'] < PLACE_MAX, cc['pct50'] < DIFFUSE_MIN],
                       ['Place-based', 'Mixed'], 'Diffuse')
conc_height = max(360, 30 * len(cc) + 80)

cl, cr = st.columns(2)

with cl:
    cfig = px.bar(cc, x='pct50', y='category', color='type', orientation='h',
                  color_discrete_map=CONC_COL, category_orders={'category': cc['category'].tolist(),
                                                                'type': list(CONC_COL)},
                  text=cc['pct50'].map(lambda v: f"{v:.1f}%"),
                  hover_data={'n50': True, 'suburbs': True, 'offences': ':,', 'type': False, 'category': False},
                  labels={'pct50': 'Suburbs holding half of offences (%)', 'category': '', 'type': '',
                          'n50': 'Suburbs needed', 'suburbs': 'Suburbs with any', 'offences': 'Offences'})
    if sel_cats:
        for trace in cfig.data:
            trace.marker.opacity = [1.0 if y in sel_cats else 0.35 for y in trace.y]
    cfig.update_traces(textposition='outside', cliponaxis=False)
    for xv in (PLACE_MAX, DIFFUSE_MIN):
        cfig.add_vline(x=xv, line=dict(color=REF_COL, width=1, dash='dot'))
    cfig.update_layout(height=conc_height, margin=dict(l=0, r=40, t=40, b=0), legend=LEGEND_TOP,
                       xaxis=dict(range=[0, max(cc['pct50'].max() * 1.15, DIFFUSE_MIN + 3)]))
    st.plotly_chart(cfig, use_container_width=True, key="conc_bar")
    st.caption(f"{fy}. Offence types with at least {MIN_CONC_N} offences. Cut-offs ({PLACE_MAX}% and "
               f"{DIFFUSE_MIN:.0f}%) are a rule of thumb set where the offence types naturally split. "
               "Selected offence types are highlighted.")

with cr:
    curve_cats = [c for c in (sel_cats or DEFAULT_CURVE) if c in cat_fy.columns][:len(LINE_COLS)]
    lfig = go.Figure()
    lfig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode='lines', name='Even spread',
                              line=dict(color=REF_COL, width=1, dash='dash'), hoverinfo='skip'))
    ax, ay = lorenz(cat_fy.sum(axis=1))
    lfig.add_trace(go.Scatter(x=ax, y=ay, mode='lines', name='All offences',
                              line=dict(color=METRO_COL, width=2),
                              hovertemplate="%{x:.1f}% of suburbs hold %{y:.1f}% of offences<extra>All offences</extra>"))
    for i, c in enumerate(curve_cats):
        x, y = lorenz(cat_fy[c])
        lfig.add_trace(go.Scatter(x=x, y=y, mode='lines', name=c,
                                  line=dict(color=LINE_COLS[i], width=2),
                                  hovertemplate="%{x:.1f}% of suburbs hold %{y:.1f}% of offences"
                                                f"<extra>{c}</extra>"))
    lfig.add_hline(y=50, line=dict(color=REF_COL, width=1, dash='dot'))
    lfig.update_layout(height=conc_height, margin=dict(l=0, r=10, t=10, b=0),
                       legend=dict(orientation='h', yanchor='top', y=-0.16, x=0, title=None),
                       xaxis=dict(title='Suburbs, ranked from most to fewest offences (%)',
                                  range=[0, CURVE_X_MAX]),
                       yaxis=dict(title='Share of offences (%)', range=[0, 100]))
    st.plotly_chart(lfig, use_container_width=True, key="conc_curve")
    st.caption(f"The higher and steeper a curve rises, the more the offence is concentrated in a few suburbs. "
               f"Where a curve crosses the dotted 50% line gives the figure on the left. Zoomed to the first "
               f"{CURVE_X_MAX}% of suburbs, where the curves separate; drag to pan or double-click to reset.")

# =====================================================================
# ABOUT THIS DATA
# =====================================================================
st.divider()
st.subheader("About this data")

tab_method, tab_limits, tab_warn = st.tabs(["Method", "Limitations", "Data warnings explained"])

with tab_method:
    st.markdown(f"""
**Source.** SAPOL recorded crime statistics by suburb, offence and reported date, {BASE} to {CUR}, from
[data.sa.gov.au]({SOURCE_URL}). Suburb boundaries: SA suburbs and localities (GDA2020).

**Scope.** Metropolitan Adelaide is defined as postcodes 5000–5199, as a proxy for the four metropolitan
police districts. Sexual offences are excluded from all location analysis because their suburb is suppressed.

**Reclassification.** From July 2025 the source data uses a revised offence classification: 21 categories were
retired and 20 introduced. Old and new categories were mapped into 19 consistent categories. Each mapping was
checked against totals, and suburb rankings were compared across the change to confirm that like is being
compared with like.

| Question | Method |
| --- | --- |
| How concentrated is crime? | Share of suburbs that account for 50% of offences |
| Which hotspots persist? | Suburbs ranked in the top 25 in all three years |
| Is change geographically clustered? | Local Moran's I on change {BASE} to {CUR}, p < 0.05, 999 permutations |
| What kind of crime does a suburb have? | Over-representation index: the suburb's offence mix compared with metro Adelaide's |
| Was there a classification step? | Level-shift test at July 2025 against the same transition a year earlier |
| What comes next? | Seasonal baseline plus within-year momentum, adjusted for seasonality |

The analysis was done in Python (pandas, geopandas, PySAL, statsmodels). The full method and code are in the
[GitHub repository]({GITHUB_URL}), and the written assessment is in the [PDF report]({REPORT_URL}).
""")

with tab_limits:
    st.markdown("""
- **Recorded, not actual, crime.** The data reflects reporting and police activity as well as offending.
  Under-reported offences are under-represented.
- **Reported date.** Offences are dated when reported, not when they occurred, so time-of-day patterns can't be analysed.
- **Three usable years.** The 2022-23 file could not be used, and the classification changed in the final year.
- **Counts, not rates.** Population isn't used. Large or busy suburbs rank higher, and counts in growth areas rise with population.
- **Suburb level only.** The data doesn't say where in a suburb an offence occurred. A single shopping centre,
  custodial facility or event venue can drive a suburb's figures.
- **Metropolitan boundary.** Postcodes 5000–5199 include some Adelaide Hills fringe suburbs, and three fringe
  suburbs with 4 offences between them have no matching boundary polygon.
- **Spatial statistics.** Hotspot status and change clusters are calculated for all offences, 2023-24 to 2025-26,
  and don't respond to the filters.
""")

with tab_warn:
    st.markdown(f"""
Some apparent changes in this data come from how offences are recorded, not from changes in offending. The page
shows a warning when your selection is affected.

- **Retail theft and other theft.** In July 2025 offences moved between these two categories. Retail theft
  appears to rise 28% while other theft falls 35%, but together they fell. Compare them across {RECLASS_FY} only
  when both are selected together.
- **Common assault, deception, receive/handle proceeds, harm/endanger persons.** Each steps up sharply at July
  2025 and is flat afterwards, which is the signature of a definition change rather than a real increase. Their
  {RECLASS_FY} growth shouldn't be read as more offending.
- **Receive/handle proceeds.** Mostly detected through police activity, so it tracks enforcement effort.
- **Small numbers.** Percentage changes are hidden where a suburb had fewer than {MIN_BASE_PCT} offences in the
  comparison year, because they would be meaningless.
""")

st.caption(f"Built by {AUTHOR} from SAPOL open data. Independent work; not a SAPOL product and not endorsed by "
           f"SAPOL. · [GitHub]({GITHUB_URL}) · [LinkedIn]({LINKEDIN_URL}) · [Full assessment (PDF)]({REPORT_URL})")

# =====================================================================
# DEV DIAGNOSTICS
# =====================================================================
if DEBUG:
    with st.expander("Data checks (dev only)"):
        st.write("Selected categories:", cats if sel_cats else "ALL")
        st.write("Filtered totals by FY:", tot.to_dict())
        st.write(f"Map total ({fy}):", int(md['now'].sum()), "| should equal", int(tot[fy]))
        st.write("Session state:", {k: v for k, v in st.session_state.items()
                                    if k in ('suburb', 'focus', '_last_map', '_last_table',
                                             'explorer_suburb', 'explorer_compare', 'search')})
        st.write(f"Metro trend total (all months, combined): {int(monthly(mm).sum()):,} "
                 f"| should equal {int(tot.sum()):,}")
        st.write("Outlook table columns:", list(ol.columns))