# Metropolitan Adelaide Crime Explorer

An interactive tool for exploring recorded crime in metropolitan Adelaide, July 2023 to June 2026, built from SAPOL open data.

**Live app:** [adelaide-crime-explorer.streamlit.app](https://adelaide-crime-explorer.streamlit.app)

**Written assessment:** [docs/assessment.pdf](docs/assessment.pdf)

![Dashboard screenshot](docs/screenshot.png)

> Independent analysis by Jonathan Markey using open data. Not a SAPOL product.

## What it does

The dashboard lets users explore where crime is concentrated, how it is changing and what kind of crime each suburb has, so they can draw their own conclusions. Individual suburbs and offence types can be selected for drill-through analysis. The companion written assessment sets out the analyst's key observations and recommended next steps.

- **Map** of offence counts, density, change, hotspot status and statistically tested clusters of change
- **Suburb ranking**, searchable by suburb name or postcode
- **Suburb explorer** showing each suburb's offence mix, over-representation compared with metro Adelaide and monthly trend, with side-by-side comparison of up to four suburbs
- **Metro trends** by offence type, with the 2026-27 outlook
- **Place-based or diffuse**: whether each offence type is concentrated in a small number of suburbs or spread widely across metropolitan Adelaide
- **Data guardrails**: warnings appear when a selection is affected by the July 2025 offence reclassification or by enforcement-driven offence types

## Data

- SAPOL recorded crime statistics by suburb, offence and reported date, 2023-24 to 2025-26 ([data.sa.gov.au](https://data.sa.gov.au/data/dataset/crime-statistics))
- SA suburb and locality boundaries, GDA2020

Raw files are not included in this repo. To rerun the notebook, download them from data.sa.gov.au and place them in `raw/`.

**Offence reclassification.** From July 2025 the source data uses a revised offence classification (21 categories retired, 20 introduced). Old and new categories were mapped into 19 consistent categories, and each mapping was checked against totals and against suburb rank stability across the change. Categories whose recorded volumes jumped at the change are flagged in the app.

## Repo structure

```
streamlit_app.py          Streamlit app
requirements.txt          Python dependencies
data/                     Analysis outputs the app reads (parquet, GeoJSON, CSV)
notebooks/analysis.ipynb  Data preparation, harmonisation, spatial statistics, outlook
docs/assessment.pdf       Written assessment
```

## Run locally

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Tools

Python · pandas · geopandas · PySAL (libpysal, esda) · statsmodels · Plotly · Streamlit

## Author

Jonathan Markey · [LinkedIn](https://www.linkedin.com/in/jonathan-markey-28b359172/)
