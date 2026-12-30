# Market Data Quality Pipeline

An automated Python pipeline for validating, cleaning, and scoring daily OHLCV market data before it enters downstream research, backtesting, or portfolio optimization models.

## Why This Matters
Data quality is the foundation of quantitative modeling:
- **Unadjusted corporate actions** (e.g., a 4:1 stock split) look like massive artificial crashes and distort returns.
- **Missing trading days** bias realized volatility and correlation estimates.
- **Standard z-scores** fail on fat-tailed financial return distributions, missing genuine anomalies or over-flagging normal volatility.

This pipeline enforces strict execution order—**validate → adjust → fill → compute returns → detect outliers → score**—so errors never silently propagate downstream.

## Pipeline Architecture
1. **Structural Validation (`validate_ohlcv`)**: Catches impossible OHLCV relationships (e.g., `High < Low`, `High < Open/Close`, `Low > Open/Close`, negative volume).
2. **Corporate Actions (`adjust_for_splits`, `adjust_for_dividends`)**: Applies split adjustments (prices and volumes in opposite directions) and multiplicative dividend adjustments prior to return calculations.
3. **Gap Detection & Filling (`forward_fill_prices`)**: Counts missing closes against the trading calendar and forward-fills prices without introducing look-ahead bias (handling volume separately).
4. **Return Computation (`add_simple_returns`, `add_log_returns`)**: Calculates simple returns for PnL/attribution and log returns for statistical modeling, plus rolling realized volatility.
5. **Anomaly Detection (`detect_outliers_mad`)**: Flags return outliers using rolling Median Absolute Deviation (MAD) and modified z-scores to adapt to regime changes and fat tails.
6. **Quality Scoring (`run_quality_pipeline`, `generate_quality_summary`)**: Computes validity, completeness, and outlier scores, combines them multiplicatively into an overall score, and outputs a letter grade (`A`–`F`) with human-readable issue and action summaries.

## Repository Structure
```text
market_data_pipeline/
├── market_data_pipeline.py   # Core modular pipeline functions
├── market-data-analysis.ipynb   # Research notebook with real market data & visualizations
└── README.md

Quick Start
Python
import pandas as pd
from market_data_pipeline import run_quality_pipeline, generate_quality_summary

# Run the full pipeline on raw OHLCV data
result = run_quality_pipeline(
    df,
    splits={"2024-06-10": 10},       # optional
    dividends={"2024-05-15": 0.25},  # optional
    outlier_window=63,
    outlier_threshold=3.5,
)

# Generate a readable report card
summary = generate_quality_summary(result)
print(summary)

Example Output
Python
{
    "overall_grade": "A",
    "quality_score": 1.0,
    "issues": [],
    "actions_taken": []
}

Tech Stack
- Python 3
- pandas & NumPy
