# AI Bubble Contagion Dashboard

## Thesis

AI stock valuations are increasingly driven by synchronized institutional flows, ETF concentration, and thematic market contagion rather than isolated firm fundamentals.

---

# Project Overview

This project analyzes whether AI-related equities exhibit synchronized market behaviour associated with speculative momentum and sector-wide contagion.

The dashboard investigates:

- AI stock correlations
- NVIDIA-driven market contagion
- Semiconductor ETF synchronization
- Rolling correlation dynamics
- Bubble risk scoring

The goal is not to predict stock prices, but to identify whether AI-linked assets display bubble-like synchronization patterns.

---

# Features

## Market Data Pipeline
- Historical AI stock data collection
- ETF tracking
- Daily returns generation

## Correlation Analysis
- Correlation heatmaps
- Rolling correlation detection
- AI sector synchronization analysis

## Contagion Detection
- NVIDIA shock-event analysis
- ETF contagion monitoring
- Cross-asset synchronization tracking

## Bubble Risk Engine
- Bubble score calculation
- Momentum analysis
- Rolling synchronization scoring

## Interactive Dashboard
- Bubble risk gauge
- Correlation visualization
- ETF synchronization charts
- Rolling contagion analysis

---

# AI Stocks & ETFs Tracked

## AI & Semiconductor Stocks
- NVDA
- AMD
- AVGO
- TSM
- ARM
- PLTR
- MSFT

## ETFs
- SMH
- SOXX
- QQQ
- SPY

---

# Tech Stack

## Languages & Libraries
- Python
- pandas
- numpy

## Financial Data
- yFinance

## Visualization
- Streamlit
- Plotly
- Matplotlib
- Seaborn

## Machine Learning & Analytics
- scikit-learn

---

# Machine Learning

## Stress-event classifier (`src/drawdown_model.py`)
- **Target:** SMH falls at least 10% below today's close within the next 20 trading days
- **Features (`src/features.py`):** 18 point-in-time signals — rolling correlations, average semiconductor correlation, PCA absorption ratio, momentum, distance from moving averages, volatility and beta
- **Models:** logistic regression and gradient boosting, compared against a base-rate baseline
- **Validation:** walk-forward (expanding window, quarterly retraining, 20-day purge so no label leaks into a test period)
- **Metrics:** ROC AUC, PR AUC, Brier score and Brier skill vs the base rate

## Market regimes (`src/regime_model.py`)
- Gaussian mixture on synchronization, volatility and momentum features
- Labels each day as a regime (e.g. calm/dispersed, synchronized selloff); descriptive, fitted in-sample

See `HANDOVER.md` for results and limitations.

---

# Running

```bash
pip install -r requirements.txt
python run_pipeline.py            # download prices, run analysis and ML
python run_pipeline.py --skip-download   # reuse data/raw/stock_prices.csv
streamlit run dashboard/app.py
```

---

# Project Structure

```text
ai-bubble/
│
├── run_pipeline.py          # runs every step in order
├── HANDOVER.md              # current state, results, next steps
│
├── data/
│   ├── raw/                 # downloaded prices (gitignored)
│   └── processed/           # returns, scores, ML features/predictions/metrics, regimes
│
├── src/
│   ├── paths.py             # project-root-relative paths
│   ├── data_collection.py
│   ├── correlation_engine.py
│   ├── heatmap_analysis.py
│   ├── rolling_correlation.py
│   ├── event_analysis.py
│   ├── bubble_score.py
│   ├── features.py          # ML feature engineering + target
│   ├── drawdown_model.py    # walk-forward stress-event classifier
│   └── regime_model.py      # Gaussian-mixture market regimes
│
├── dashboard/
│   └── app.py
│
├── figures/                 # saved plots (gitignored)
├── models/                  # trained models (gitignored)
├── requirements.txt
└── .gitignore
```
