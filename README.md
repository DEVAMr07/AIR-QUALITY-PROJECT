# Air Quality Analysis and Forecast for Indian Cities

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

An end-to-end data analysis and forecasting project that examines Indian urban air quality from 2015 to 2020. It combines cleaned CPCB data, reproducible Jupyter notebooks, scalable Parquet/DuckDB analytics, and an interactive Streamlit dashboard.

## Problem Statement
Air pollution is one of the most serious public health problems in India, contributing to respiratory and cardiovascular illnesses across major urban centers. In this project, we analyze multi-year air quality records to identify which Indian cities are most polluted, when pollution is worst (across seasons, winter, and Diwali), and how well future daily AQI can be forecast on a standard laptop. We use the Central Pollution Control Board (CPCB)-based **Air Quality Data in India (2015–2020)** dataset (`data/city_day.csv`), combined with Parquet and DuckDB for fast local analytics and a Streamlit dashboard for interactive exploration.

---

## Dataset Source
- **File:** `data/city_day.csv` (29,531 daily rows across 26 Indian cities from `2015-01-01` to `2020-07-01`).
- **Source:** CPCB-based *Air Quality Data in India (2015–2020)* dataset.
- **Columns:** `City`, `Date`, `PM2.5`, `PM10`, `NO`, `NO2`, `NOx`, `NH3`, `CO`, `SO2`, `O3`, `Benzene`, `Toluene`, `Xylene`, `AQI`, `AQI_Bucket`.

---

## Project Structure
```text
air-quality-project/
├── data/
│   ├── city_day.csv
│   ├── city_day_cleaned.csv
│   ├── city_day_cleaned.parquet
│   └── city_coverage.csv
├── notebooks/
│   ├── 01_cleaning.ipynb
│   ├── 02_analysis.ipynb
│   ├── 03_forecasting.ipynb
│   └── 04_scalability.ipynb
├── app.py
├── requirements.txt
├── README.md
└── report.md
```

---

## Setup Steps
1. Ensure **Python 3.10+** is installed on your laptop (no Hadoop, MapReduce, or cluster setup required).
2. Navigate to the project folder and install dependencies:
   ```bash
   cd air-quality-project
   pip install -r requirements.txt
   ```

---

## How to Run
### 1. Run the Jupyter Notebooks (in order)
```bash
jupyter notebook notebooks/
```
Execute `01_cleaning.ipynb` → `02_analysis.ipynb` → `03_forecasting.ipynb` → `04_scalability.ipynb`.
*(Or run via CLI with `python -m nbconvert --to notebook --execute --inplace notebooks/<notebook>.ipynb`.)*

### 2. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
Then open the local URL shown in your terminal (typically `http://localhost:8501`).

---

## Key Findings (From Executed Notebooks)
- **Data Cleaning & Coverage:** Out of **29,531** raw rows, `Xylene` (61.32% missing) was dropped, short gaps up to 7 days were linearly interpolated per city, **3,479** rows with unresolved AQI were removed, and **578** extreme rows with AQI > 500 (up to 2,049.0) were capped at 500, yielding **26,052** clean rows. Seven cities are flagged as low coverage (`<50%` days covered or `<365` rows): **Mumbai** (39.17% days, 787 rows), **Chandigarh** (303), **Bhopal** (285), **Shillong** (234), **Kochi** (161), **Ernakulam** (159), and **Aizawl** (112).
- **Most & Least Polluted Cities (with Ahmedabad Caveat):** **Delhi** (mean AQI **257.20**, median **257.0**), **Patna** (**239.74**, median **216.0**), **Gurugram** (**226.33**, median **210.0**), and **Lucknow** (**216.49**, median **197.0**) are the highest-polluted cities among reliable records, while **Aizawl** (**34.62**, low coverage), **Shillong** (**53.55**, low coverage), **Coimbatore** (**73.40**), and **Thiruvananthapuram** (**75.25**) are cleanest. Although **Ahmedabad** ranks #1 numerically (mean **355.97**, median **379.0**), it had **412** raw days > 500 (`2018: 184`, `2019: 129`) and yearly means above 400 (*Severe* range); these values look implausible and may reflect sensor/data issues, so Ahmedabad is not claimed as the most polluted city.
- **Seasonal & Winter Pattern:** Average AQI peaks in **Winter (212.97)** and **Post-Monsoon (202.48)**, and drops to its lowest in **Monsoon (114.24)**. North Indian cities show severe winter surges (Patna **+78.5%**, Lucknow **+76.4%**, Delhi **+49.9%** over non-winter).
- **Diwali Sanity Check & Lockdown:** All 3-day Diwali windows contain **3/3 real (non-interpolated) observations**, and **Kolkata 2018** (`79.0 → 377.7`) has **27/27 real points** (not an interpolation artifact). A **7-day Diwali window** confirms the same upward shift (Delhi **+69.0**, Kolkata **+182.9**, Mumbai **+41.8**, Bengaluru **+11.8**; note that **Mumbai** has low overall coverage of **39.17%**). During Mar–Jun 2020 vs Mar–Jun 2019, AQI dropped across almost all cities, led by Ahmedabad (**-62.2%**), Lucknow (**-42.0%**), Delhi (**-38.4%**), and Amaravati (**-38.4%**).
- **Primary AQI Drivers:** **PM10** (`r = 0.82`) and **PM2.5** (`r = 0.75`) correlate most strongly with AQI.
- **Fair Forecast Comparisons (3 Rolling-Origin 30-Day Windows):**
  - *30-Day-Ahead:* In **Delhi**, `SARIMAX (Plain)` (**MAE 26.06, RMSE 34.01**) and `Log-SARIMAX` (**28.45 / 36.79**) beat all 30-day baselines (`Hold Last Value` **34.21**, `Last 7-Day Avg Held` **35.17**, `Seasonal Naive` **41.33**). In **Bengaluru** (`Hold Last Value` **6.51** vs `Log-SARIMAX` **9.05**) and **Mumbai** (low coverage; `Last 7-Day Avg Held` **8.41** vs `Log-SARIMAX` **9.71**), simple persistence baselines still win.
  - *1-Day-Ahead:* Updating `SARIMAX` day-by-day slightly beats `Naive (Yesterday)` in **Delhi** (MAE **19.05** vs **19.74**) and **Bengaluru** (**6.06** vs **6.23**), and matches it in **Mumbai** (**6.28** vs **6.26**, better RMSE **8.46** vs **8.90**).
- **Scalability (Parquet & DuckDB):** Parquet (**864.73 KB**) is **2.79x smaller** than CSV (**2,413.26 KB**) and **3.34x faster** to read (**12.68 ms** vs **42.33 ms**). DuckDB SQL aggregation on Parquet runs in **8.42 ms** vs **20.68 ms** in pandas (**2.46x faster**).

---

## Dashboard Screenshots
> *Placeholder: Replace the links below with screenshots after running `streamlit run app.py`.*
- `![Overview Tab](screenshots/overview.png)`
- `![Seasonal Heatmap](screenshots/seasonal_heatmap.png)`
- `![Diwali & Lockdown Effect](screenshots/diwali_lockdown.png)`
- `![30-Day AQI Forecast](screenshots/forecast.png)`
