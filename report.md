# Air Quality Analysis and Forecast for Indian Cities — Project Report

## Problem Statement
Air pollution is a severe public health crisis in India, driving respiratory and cardiovascular disease across densely populated cities. This project investigates which Indian cities suffer the worst air quality, when pollution peaks (by season, winter, and Diwali), and how accurately future daily AQI can be forecast on a standard laptop. Using the CPCB-based **Air Quality Data in India (2015–2020)** dataset (`city_day.csv`), we build an end-to-end cleaning, analysis, forecasting, and local big-data benchmarking pipeline paired with an interactive Streamlit dashboard.

---

## 1. Abstract
This study presents a complete, laptop-friendly data analytics and forecasting pipeline for Indian urban air quality using daily CPCB measurements from 2015 to mid-2020 (29,531 raw records across 26 cities; 26,052 records after cleaning). Exploratory analysis reveals that **PM10** (`r = 0.82`) and **PM2.5** (`r = 0.75`) are the strongest drivers of AQI, with northern cities such as Ahmedabad (mean AQI 355.97), Delhi (257.20), Patna (239.74), Gurugram (226.33), and Lucknow (216.49) experiencing chronic *Poor* to *Severe* air. Pollution exhibits strong seasonality—peaking in Winter (mean AQI 212.97) and Post-Monsoon (202.48) and falling during Monsoon (114.24)—alongside sharp 3-day post-Diwali spikes and a 20%–62% AQI decline in most cities during March–June 2020. For 30-day forecasting, a seasonal ARIMA (`SARIMAX`) fallback model achieves an RMSE of 32.59 in Delhi and 6.72 in Mumbai. Finally, storage and query benchmarks show that **Parquet** reduces file size by **2.79x** and read time by **3.0x** over CSV, while **DuckDB** executes aggregations **2.86x faster** than `pandas`.

---

## 2. Dataset
- **Source:** CPCB-based *Air Quality Data in India (2015–2020)* (`data/city_day.csv`).
- **Scope:** 29,531 daily city-level observations across **26 cities** from `2015-01-01` to `2020-07-01`.
- **Features:** `City`, `Date`, 12 pollutant concentrations (`PM2.5`, `PM10`, `NO`, `NO2`, `NOx`, `NH3`, `CO`, `SO2`, `O3`, `Benzene`, `Toluene`, `Xylene`), `AQI`, and `AQI_Bucket`.

---

## 3. Methodology
1. **Data Cleaning (`01_cleaning.ipynb`):**
   - Parsed `Date` to `datetime64`, sorted by `(City, Date)`, and verified zero duplicate `(City, Date)` rows.
   - Dropped `Xylene` due to **61.32%** missingness.
   - Applied per-city linear interpolation for short sensor gaps (`limit=7` days) and dropped **3,479** rows where `AQI` remained unresolved, retaining **26,052** rows across all 26 cities.
   - Verified zero negative values; capped **578** extreme rows with `AQI > 500` (raw max 2,049.0) at the official CPCB upper bound of **500**.
   - Recomputed `AQI_Bucket` deterministically from `AQI` using official CPCB thresholds (`Good`: 0–50, `Satisfactory`: 51–100, `Moderate`: 101–200, `Poor`: 201–300, `Very Poor`: 301–400, `Severe`: 401–500).
   - Exported cleaned data to both CSV and Parquet.
2. **Exploratory Analysis (`02_analysis.ipynb`):** Evaluated city rankings, 2015–2020 yearly trends, seasonal/monthly cycles, Diwali 3-day before/after windows, winter vs non-winter differences, March–June 2020 vs 2019 lockdown comparisons, pollutant-AQI correlations, and CPCB category shares.
3. **Time-Series Forecasting (`03_forecasting.ipynb`):** Used a strictly chronological train/test split (last 30 days held out for testing) for Delhi and Mumbai, attempting Prophet with automatic `SARIMAX (1,1,1)x(1,0,1,7)` fallback and comparing against Naive (yesterday's AQI) and 7-day moving average baselines.
4. **Scalability Benchmarking (`04_scalability.ipynb`):** Averaged 10 repeated runs for CSV vs Parquet file size/read time and `pandas` vs `DuckDB` SQL aggregation (`AVG(PM2.5)` by `City` and `Year`).
5. **Interactive Dashboard (`app.py`):** Built a 6-tab Streamlit + Plotly dashboard backed by `@st.cache_data` over `city_day_cleaned.parquet`.

---

## 4. Results (Key Findings & Charts)
*(All charts are generated and saved inside `notebooks/02_analysis.ipynb`.)*

### 4.1 Most and Least Polluted Cities & Ahmedabad Coverage Check
| Rank | City | Days | Mean AQI | Median AQI | Mean PM2.5 (µg/m³) | Low Coverage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | Ahmedabad | 1,421 | 355.97 | 379.0 | 68.58 | No |
| 2 | Delhi | 2,009 | 257.20 | 257.0 | 117.10 | No |
| 3 | Patna | 1,561 | 239.74 | 216.0 | 123.58 | No |
| 4 | Gurugram | 1,590 | 226.33 | 210.0 | 118.07 | No |
| 5 | Lucknow | 1,920 | 216.49 | 197.0 | 109.00 | No |
| ... | ... | ... | ... | ... | ... | ... |
| 25 | Shillong | 234 | 53.55 | 49.0 | 32.23 | Yes |
| 26 | Aizawl | 112 | 34.62 | 23.0 | 16.71 | Yes |

Re-ranking by **Median AQI** keeps the top 5 order unchanged, while Jorapokhar (median **128.0**) moves ahead of Talcher (**124.5**). However, Ahmedabad's valid AQI days per year are uneven (**2015: 291, 2016: 137, 2017: 80, 2018: 365, 2019: 365, 2020: 183**), and it has **412** raw days > 500 (`2015: 40, 2016: 11, 2017: 31, 2018: 184, 2019: 129, 2020: 17`), pushing its 2018 (443.48) and 2019 (412.96) yearly means into the *Severe* range. Because these values look implausible and may reflect sensor or data issues, **Ahmedabad is not claimed as the most polluted city**.

### 4.2 Yearly Trend (Top 5 Polluted Cities)
From 2018 to 2020, Delhi (248.37 → 230.72 → 181.67), Patna (234.51 → 216.19 → 162.25), Gurugram (232.86 → 194.69 → 158.66), and Lucknow (233.77 → 202.56 → 157.13) show a downward trajectory, with 2020 lower due to both the COVID-19 lockdown and partial-year data ending July 2020.

### 4.3 Seasonal & Winter Effect
- **All-City Seasonal Mean AQI:** Winter (**212.97**) > Post-Monsoon (**202.48**) > Summer (**144.56**) > Monsoon (**114.24**).
- **Winter Surge (Winter vs Non-Winter):** Patna (**+78.5%**, 349.9 vs 196.0), Lucknow (**+76.4%**, 323.7 vs 183.5), and Delhi (**+49.9%**, 342.1 vs 228.2) suffer steep winter inversions.

### 4.4 Diwali Effect & Sanity Check
- **3-Day Windows (2015–2019):** Every 3-day before/after window has **3/3 real (non-interpolated) observations**. **Delhi** rose in 2015 (422.7 → 441.7), 2017 (311.0 → 413.0), 2018 (357.7 → 456.3), and 2019 (327.0 → 429.3); **Kolkata** surged in 2018 (79.0 → 377.7) and 2019 (76.7 → 268.3).
- **Kolkata 2018 Verification (`2018-10-25` to `2018-11-20`):** All **27/27** daily points are real CPCB observations (0 interpolated), confirming the jump is real data, not an interpolation artifact.
- **7-Day Window Robustness:** Repeating with `[D-7, D-1]` vs `[D+1, D+7]` confirms the same upward pattern: Delhi (**364.8 → 433.8**, +69.0), Kolkata (**107.8 → 290.8**, +182.9), Mumbai (**98.8 → 140.6**, +41.8), and Bengaluru (**87.3 → 99.1**, +11.8).

### 4.5 COVID-19 Lockdown Period (Mar–Jun 2020 vs Mar–Jun 2019)
Nearly all cities recorded lower AQI in Mar–Jun 2020, led by **Ahmedabad (-62.2%)**, **Lucknow (-42.0%)**, **Delhi (-38.4%)**, **Amaravati (-38.4%)**, and **Gurugram (-34.4%)**.

### 4.6 Pollutant Drivers & AQI Category Shares
- **Top Correlations with AQI:** `PM10` (**0.82**), `PM2.5` (**0.75**), `NO2` (**0.51**), `NOx` (**0.50**), `CO` (**0.47**).
- **Severe/Very Poor Days:** Ahmedabad spent **47.1%** of days in *Severe* and **16.7%** in *Very Poor*; Delhi spent **11.9%** in *Severe* and **25.9%** in *Very Poor*. In contrast, Aizawl had **75.0%** *Good* and **25.0%** *Satisfactory* days.

---

## 5. Forecasting (Fair Horizon Comparisons)
Because Prophet's `cmdstanpy` binary encountered a Windows DLL relocation error (`WinError 623`), we evaluated **Plain `SARIMAX (1,1,1)x(1,0,1,7)`** and **Log-Transformed `SARIMAX`** (`log1p(AQI)`) across **3 rolling-origin 30-day windows** in Delhi, Mumbai (low overall coverage: 39.17%), and Bengaluru, comparing models strictly at the same forecast horizon:

### Table A: 30-Day-Ahead Fair Comparison (Average MAE / RMSE)
| City | SARIMAX (Plain) | SARIMAX (Log AQI) | Hold Last Value (30d) | Last 7-Day Avg Held (30d) | Seasonal Naive (30d cycle) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Delhi** | **26.06 / 34.01** | 28.45 / 36.79 | 34.21 / 43.13 | 35.17 / 43.13 | 41.33 / 50.88 |
| **Mumbai** | 11.57 / 14.08 | 9.71 / 12.22 | 9.46 / 12.74 | **8.41 / 10.50** | 9.89 / 12.26 |
| **Bengaluru** | 10.50 / 12.14 | 9.05 / 10.82 | **6.51 / 8.36** | 8.46 / 10.46 | 9.51 / 11.89 |

### Table B: 1-Day-Ahead Fair Comparison (Average MAE / RMSE)
| City | SARIMAX (1-Day-Ahead) | Naive (Yesterday) | 7-Day Moving Avg (1d) |
| :--- | :---: | :---: | :---: |
| **Delhi** | **19.05 / 24.43** | 19.74 / 25.83 | 23.48 / 31.72 |
| **Mumbai** | 6.28 / **8.46** | **6.26** / 8.90 | 7.61 / 9.61 |
| **Bengaluru** | **6.06 / 7.60** | 6.23 / 7.89 | 6.67 / 8.67 |

**Honest Assessment:** At the **30-day-ahead** horizon, SARIMAX clearly outperforms all 30-day baselines in **Delhi** (26.06 vs. 34.21+ MAE), whereas simple persistence (`Hold Last Value` / `Last 7-Day Avg`) wins in lower-variance **Bengaluru** and **Mumbai**. At the **1-day-ahead** horizon, rolling `SARIMAX` slightly outperforms `Naive (Yesterday)` in Delhi and Bengaluru and matches it in Mumbai. Overall, univariate models remain limited by the lack of meteorological predictors (wind, temperature, humidity, rainfall).

---

## 6. Scalability (No Hadoop / MapReduce)
Benchmarked over 10 repeated runs on `city_day_cleaned`:

| Benchmark | Metric | CSV / pandas | Parquet / DuckDB | Speedup / Reduction |
| :--- | :--- | :---: | :---: | :---: |
| **File Size** | KB | 2,413.26 KB | 864.73 KB | **2.79x smaller** |
| **Read Time** | Avg ms (10 runs) | 42.33 ms | 12.68 ms | **3.34x faster** |
| **City x Year PM2.5 Avg** | Avg ms (10 runs) | 20.68 ms (`pandas`) | 8.42 ms (`DuckDB`) | **2.46x faster** |

If the dataset grew **1000x** (~26M+ rows), storing data as **Year/City-partitioned Parquet** and querying via **DuckDB** (out-of-core vectorized SQL) or **PySpark local mode (`local[*]`)** enables full-scale processing on a single laptop without a cluster.

---

## 7. Limitations
1. **Uneven City Coverage & Missing Data:** `Xylene` (61.32% missing) was dropped and 3,479 rows with unresolved AQI were removed after 7-day linear interpolation. Seven cities are flagged as low coverage (`<50%` days covered or `<365` rows), including **Mumbai** (39.17% days covered) and newer cities like **Aizawl** (112 rows).
2. **Ahmedabad's Implausible Values:** Ahmedabad had only 137 valid days in 2016 and 80 in 2017, plus **412** raw days > 500 (`2018: 184, 2019: 129`), producing yearly means above 400 (*Severe* range); these values look implausible and may reflect sensor or data issues, so Ahmedabad is not claimed as the most polluted city.
3. **Small Diwali Sample:** The primary Diwali check uses 3 days before and 3 days after per year—a small sample per event, though confirmed with a 7-day window and verified to contain 100% real (non-interpolated) observations.
4. **Forecast Limits:** At a 30-day horizon, SARIMAX beats 30-day baselines in Delhi but loses to persistence baselines in Bengaluru and Mumbai; at a 1-day horizon, rolling SARIMAX only slightly edges out `Naive (Yesterday)` in Delhi and Bengaluru because univariate models lack weather inputs (wind, temperature, humidity, rainfall).
5. **Dataset Ends in July 2020:** All records end on `2020-07-01`, so post-2020 trends and Diwali 2020 (`2020-11-14`) are absent.
6. **Heterogeneous Monitoring Stations & Correlation vs. Causation:** Stations vary per city and year, and observed drops during March–June 2020 cannot be attributed solely to the COVID-19 lockdown because meteorological conditions also matter.

---

## 8. Conclusion
Indian urban air quality is dominated by particulate matter (`PM10` and `PM2.5`) and exhibits stark geographic and seasonal disparities, with North Indian cities experiencing severe winter and post-Diwali pollution episodes. Using columnar **Parquet** storage, **DuckDB**, **statsmodels SARIMAX**, and **Streamlit**, this project demonstrates that meaningful big-data analytics and interactive forecasting can be executed cleanly on a standard laptop.

---

## 9. Future Work
- Integrate meteorological data (wind speed, temperature, humidity, rainfall) into multivariate forecasting models (e.g., XGBoost or LightGBM with lag features).
- Extend the dataset with post-2020 CPCB observations via the CPCB/OpenAQ API.
- Add station-level spatial mapping (`station_day.csv`) to analyze intra-city pollution hotspots.
