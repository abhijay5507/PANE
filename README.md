# 📈 PANE-Predictive Analytics Engine

**PANE** is an end-to-end machine learning and market intelligence application built with Python and Streamlit. It combines historical equity market data, public-attention metrics from Wikipedia, and real-time news sentiment analysis into a leakage-free, chronological forecasting pipeline.

> [!NOTE]
> This project is intended for educational and research purposes only and does **not** constitute financial or investment advice.

---

## 🧠 Overview & Architecture

Financial time-series models often suffer from **temporal data leakage** when future values or random train/test splits are accidentally used during training. PANE addresses this by:

1. **Ingesting multi-source signals** (`data_fetcher.py`, `sentiment_engine.py`):
   - **Market Data:** Daily closing prices and trading volumes fetched via `yfinance`.
   - **Public Attention:** Daily English Wikipedia article pageviews fetched via the Wikimedia REST API.
   - **News Sentiment:** Live headlines retrieved from Google News RSS and scored with NLTK's **VADER** (`SentimentIntensityAnalyzer`).
2. **Engineering strictly lagged features** (`model_pipeline.py`):
   - All predictors are shifted by at least one trading day (`t - 1`) before predicting day `t`'s closing price (`Target_Close`).
   - 7-day and 14-day rolling moving averages are computed exclusively on lagged closing prices (`Prev_Close`).
3. **Training & evaluating chronologically** (`model_pipeline.py`):
   - The dataset is split strictly in time order (default `80%` earliest records for training, `20%` most recent records for out-of-sample testing) using a `RandomForestRegressor` (`n_estimators=100`, `random_state=42`).
   - Evaluated using **RMSE** (Root Mean Squared Error) and **MAPE** (Mean Absolute Percentage Error).
4. **Presenting interactive diagnostics** (`app.py`):
   - A tabbed Streamlit dashboard with quick presets, configurable split/news parameters, interactive Plotly charts, feature importance analysis, headline-level sentiment scoring, and CSV exports.

---

## 📂 Project Structure

```text
.
├── app.py                # Streamlit web UI, interactive Plotly charts, and CSV export
├── data_fetcher.py       # Yahoo Finance stock data & Wikimedia REST pageview fetchers
├── model_pipeline.py     # Lagged feature engineering & chronological RandomForest pipeline
├── sentiment_engine.py   # Google News RSS scraper & NLTK VADER sentiment scoring
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

---

## 🚀 Key Features

- **Multi-Source Data Ingestion:**
  - `fetch_stock_data(ticker, start_date, end_date)` downloads historical `Close` and `Volume` data from Yahoo Finance.
  - `fetch_wikipedia_views(article_title, start_date, end_date)` retrieves daily user pageviews from Wikimedia's REST API.
- **Temporal-Leakage-Free Feature Matrix:**
  - `create_lagged_features(stock_df, wiki_df)` aligns trading dates with Wikipedia views (forward-filling gaps) and constructs lagged predictors.
- **Chronological ML Pipeline:**
  - `train_chronological_model(df, train_ratio=0.8)` trains a `RandomForestRegressor` without shuffling time order and outputs `RMSE` and `MAPE (%)` on the unseen test window.
- **Real-Time News Sentiment Engine:**
  - `fetch_news_headlines(query, max_results)` pulls recent headlines from Google News RSS.
  - `analyze_sentiment(texts)` computes average `compound` (`-1.0` to `+1.0`), `pos`, `neg`, `neu` ratios, and classifies overall sentiment as `Bullish/Positive`, `Bearish/Negative`, or `Neutral`.
- **Interactive Streamlit Dashboard:**
  - Quick company presets (`TSLA`, `AAPL`, `NVDA`, `MSFT`, `AMZN`) or custom ticker + Wikipedia slug inputs.
  - Session-state persistence so switching tabs or toggling chart overlays does not re-run the pipeline.
  - Four dedicated tabs: **Forecast & Performance**, **Feature Insights & Attention**, **Live News Sentiment**, and **Raw Data & Export**.

---

## 🔬 Engineered Features

| Column | Role | Description |
| :--- | :--- | :--- |
| `Prev_Close` | Predictor | Previous trading day's closing price (`Close.shift(1)`) |
| `Prev_Volume` | Predictor | Previous trading day's trading volume (`Volume.shift(1)`) |
| `Prev_Wiki_Views` | Predictor | Previous day's English Wikipedia article pageviews (`wiki_views.shift(1)`) |
| `MA_7_Close` | Predictor | 7-day rolling mean of `Prev_Close` |
| `MA_14_Close` | Predictor | 14-day rolling mean of `Prev_Close` |
| `Target_Close` | Target | Current trading day's closing price (`Close` at day `t`) |

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone <repository_url>
cd pane
```

### 2. Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

> [!TIP]
> `sentiment_engine.py` automatically checks for and downloads NLTK's `vader_lexicon` on first import if it is not already present locally.

---

## 🖥️ Usage

### Run the Streamlit Web App
```bash
streamlit run app.py
```

#### Dashboard Guide
1. **Sidebar Parameters:**
   - **Quick Preset:** Pick a pre-configured ticker and Wikipedia slug (e.g., `TSLA` / `Tesla,_Inc.`) or select `Custom`.
   - **Stock Ticker & Wikipedia Article Slug:** Enter any Yahoo Finance ticker and the exact English Wikipedia URL slug (case-sensitive, e.g. `Apple_Inc.` from `https://en.wikipedia.org/wiki/Apple_Inc.`).
   - **Date & Model Settings:** Choose the historical date range (at least 60–90+ days recommended), the chronological train/test split percentage (`60%–90%`), and the number of Google News headlines (`5–30`).
2. **Tabs:**
   - **📈 Forecast & Performance:** View `RMSE`, `MAPE`, train/test sample windows, Actual vs. Predicted price chart with optional 7-day & 14-day MA overlays, and the next-day (`t+1`) live forecast.
   - **🧠 Feature Insights & Attention:** Inspect Random Forest feature importances and a dual-axis chart comparing stock price against lagged Wikipedia pageviews.
   - **📰 Live News Sentiment:** Review overall VADER compound score, positive/negative ratios, and per-headline sentiment scores.
   - **🔍 Raw Data & Export:** Browse recent test predictions with dollar/percentage errors, inspect the feature matrix, and download CSVs.

### Run Standalone Module Tests
Each backend module includes a `__main__` test block for quick CLI verification:

```bash
python data_fetcher.py
python model_pipeline.py
python sentiment_engine.py
```

---

## ⚠️ Known Limitations

- **Tree-Based Extrapolation:** `RandomForestRegressor` averages leaf values observed during training and therefore cannot extrapolate prices far above or below the historical training range.
- **Wikipedia Slug Matching:** Wikimedia's REST API requires the exact case-sensitive page title (underscores instead of spaces). If an article is not found, `Prev_Wiki_Views` gracefully falls back to `0`.
- **Network Dependency:** Live execution requires internet access for Yahoo Finance, Wikimedia REST API, and Google News RSS.
