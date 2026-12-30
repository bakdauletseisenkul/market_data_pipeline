# Build a Live Market Data Pipeline: your build
#
# Every function below is your own code, exactly as it passed its checks in
# the QuantFrame Project Engine, in the order you built it. Saved 2026-12-29.
# https://www.quantframe.io/knowledge-hub/projects/market-data-pipeline


import numpy as np
import pandas as pd


# ==========================================================================
# Section 0 · Why Data Infrastructure Comes First
# ==========================================================================

# Task 0.1 · count_missing
def count_missing(closes):
    return np.isnan(closes).sum()


# ==========================================================================
# loaders.py · Section 1 · Loading and Structuring Price Data
# ==========================================================================

# Task 1.1 · build_price_dataframe
def build_price_dataframe(dates, open_prices, high_prices, low_prices, close_prices, volume):
    index = pd.to_datetime(dates)
    index.name = 'Date'
    return pd.DataFrame({'Open': open_prices, 'High': high_prices, 'Low': low_prices, 'Close': close_prices, 'Volume': volume}, index = index)


# Task 1.2 · add_simple_returns
def add_simple_returns(df):
    df['simple_return'] = df['Close'].pct_change()
    return df


# Task 1.3 · add_log_returns
def add_log_returns(df):
    df['log_return'] = np.log(df['Close']/df['Close'].shift(1))
    return df


# Task 1.4 · add_realized_vol
def add_realized_vol(df, window=20):
    df['realized_vol_20d'] = df['log_return'].rolling(window).std()*np.sqrt(252)
    return df


# Task 1.5 · validate_ohlcv
def validate_ohlcv(df):
    # 1. Create a True/False mask for each sanity check
    high_below_low = df['High'] < df['Low']
    high_below_open = df['High'] < df['Open']
    high_below_close = df['High'] < df['Close']
    low_above_open = df['Low'] > df['Open']
    low_above_close = df['Low'] > df['Close']
    negative_volume = df['Volume'] < 0

    # 2. Count how many rows failed each individual check
    violations = {
        'high_below_low': int(high_below_low.sum()),
        'high_below_open': int(high_below_open.sum()),
        'high_below_close': int(high_below_close.sum()),
        'low_above_open': int(low_above_open.sum()),
        'low_above_close': int(low_above_close.sum()),
        'negative_volume': int(negative_volume.sum()),
    }

    # 3. Combine with | (OR) so a row failing 2 checks is only counted once
    any_violation = (
        high_below_low
        | high_below_open
        | high_below_close
        | low_above_open
        | low_above_close
        | negative_volume
    )
    n_violations = int(any_violation.sum())

    return {
        'valid': n_violations == 0,
        'n_violations': n_violations,
        'violations': violations,
    }


# ==========================================================================
# gaps.py · Section 2 · Detecting and Handling Missing Data
# ==========================================================================

# Task 2.1 · detect_gaps
def detect_gaps(dates):
  """
  Detect gaps in a time series of dates.

  A 'gap' is any spacing of 5+ calendar days between consecutive dates.
  (Normal weekdays = 1 day, weekends = 3 days, holiday weekends = 4 days)

  Args:
      dates: pd.DatetimeIndex of trading dates

  Returns:
      list of dicts with 'start', 'end', 'calendar_days'
  """
  # TODO: Compute calendar-day differences between consecutive dates
  # TODO: Find where gap exceeds 4 days
  # TODO: Build list of gap records
  diffs = dates.diff()
  gaps = []

  for i in range(1, len(dates)):
      days = diffs[i].days
      if days>6:
         gaps.append({'start': dates[i-1], 'end': dates[i], 'calendar_days': int(days)})
  return gaps


# Task 2.2 · forward_fill_prices
def forward_fill_prices(df):
  """
  Forward-fill missing values in price columns.
  Volume is filled with 0 instead (no trading occurred).

  Args:
      df: DataFrame with Open, High, Low, Close, Volume columns

  Returns:
      DataFrame with missing prices forward-filled and volume zero-filled
  """
  # TODO: Forward-fill the price columns (Open, High, Low, Close)
  # TODO: Fill Volume with 0
  price_cols = ['Close']
  df[price_cols] = df[price_cols].ffill()
  df['Volume'] = df['Volume'].fillna(0)
  return df


# Task 2.3 · build_fill_report
def build_fill_report(df_before, df_after):
  """
  Compare DataFrames before and after filling to produce a report.

  Args:
      df_before: DataFrame before filling (may contain NaN)
      df_after: DataFrame after filling (NaN replaced)

  Returns:
      dict with:
          'total_filled': int total NaN values filled
          'filled_per_column': dict mapping column name to fill count
  """
  # TODO: For each column, count how many NaN values were in df_before
  # TODO: Sum up the total
  filled_per_column = {}
  total_filled = 0

  for col in df_before.columns:
      filled = int(df_before[col].isna().sum() - df_after[col].isna().sum())
      filled_per_column[col] = filled 
      total_filled += filled
  return {
     'total_filled': total_filled,
     'filled_per_column': filled_per_column
  }


# ==========================================================================
# outliers.py · Section 3 · Outlier Detection for Fat-Tailed Data
# ==========================================================================

# Task 3.1 · compute_mad
def compute_mad(series):
  """
  Compute the Median Absolute Deviation (MAD) of a series.

  MAD = median(|x_i - median(x)|)

  Args:
      series: pd.Series of values

  Returns:
      float: the MAD value
  """
  # TODO: Compute the median of the series
  # TODO: Compute absolute deviations from the median
  # TODO: Return the median of those deviations
  med = series.median()
  abs_deviations = (series - med).abs()
  return float(abs_deviations.median())


# Task 3.2 · modified_z_scores
def modified_z_scores(series):
  """
  Compute modified z-scores using MAD.

  M_t = (x_t - median(x)) / (1.4826 * MAD)

  Args:
      series: pd.Series of values

  Returns:
      pd.Series of modified z-scores
  """
  # TODO: Compute median
  # TODO: Compute MAD
  # TODO: Scale MAD by 1.4826
  # TODO: Return (series - median) / scaled_MAD
  
  med = series.median()
  abs_deviations = (series-med).abs()
  MAD = abs_deviations.median()
  return (series - med)/(MAD*1.4826)


# Task 3.3 · detect_outliers_mad
def detect_outliers_mad(returns, window=63, threshold=3.5):
  """
  Detect outliers using rolling MAD-based modified z-scores.

  For each return r_t:
  1. rolling_median = median of returns in [t-window, t-1]
  2. rolling_mad = median of |r_i - rolling_median| in [t-window, t-1]
  3. modified_z = (r_t - rolling_median) / (1.4826 * rolling_mad)
  4. is_outlier = |modified_z| > threshold

  Args:
      returns: pd.Series of returns
      window: rolling window size (default 63)
      threshold: modified z-score threshold (default 3.5)

  Returns:
      dict with 'modified_z' (Series), 'is_outlier' (Series), 'n_outliers' (int)
  """
  # TODO: Compute rolling median
  # TODO: Compute rolling MAD
  # TODO: Scale and compute modified z-scores
  # TODO: Flag outliers
  rolling_median = returns.rolling(window).median()
  rolling_mad = returns.rolling(window).apply(compute_mad, raw = False)
  modified_z = (returns-rolling_median)/(1.4826*rolling_mad.replace(0, np.nan))
  is_outlier = modified_z.abs() > threshold
  return {
        "modified_z": modified_z,
        "is_outlier": is_outlier,
        "n_outliers": int(is_outlier.sum()),
    }


# ==========================================================================
# corporate_actions.py · Section 4 · Corporate Actions and Price Adjustments
# ==========================================================================

# Task 4.1 · adjust_for_splits
def adjust_for_splits(df, splits):
  """
  Adjust price data for stock splits.

  For each split: divide prices before the split date by the ratio,
  multiply volume before the split date by the ratio.

  Args:
      df: DataFrame with Open, High, Low, Close, Volume and DatetimeIndex
      splits: list of dicts [{'date': 'YYYY-MM-DD', 'ratio': N}]

  Returns:
      DataFrame with adjusted prices and volume
  """
  # TODO: For each split, create a mask for dates before the split
  # TODO: Divide price columns by ratio
  # TODO: Multiply volume by ratio
  
  for i in splits:
     mask = df.index < i['date']
     split_ratio = i['ratio']
     df.loc[mask, 'Close'] = df.loc[mask, 'Close'] / split_ratio
     df.loc[mask, 'Volume'] = df.loc[mask, 'Volume'] * split_ratio
  return df


# Task 4.2 · adjust_for_dividends
def adjust_for_dividends(df, dividends):
  """
  Adjust price data for cash dividends.

  For each dividend on ex-date t_d with amount D:
      factor = 1 - D / Close_{t_d - 1}
  Multiply all prices before t_d by this factor.
  Volume is NOT adjusted for dividends.

  Args:
      df: DataFrame with at least a 'Close' column and DatetimeIndex
      dividends: list of dicts [{'ex_date': 'YYYY-MM-DD', 'amount': N}]

  Returns:
      DataFrame with dividend-adjusted prices
  """
  # TODO: For each dividend, find the closing price the day before
  # TODO: Compute adjustment factor
  # TODO: Multiply price columns before ex-date by the factor
  
  for i in dividends:
      mask = df.index < i['ex_date']
      df.loc[mask, 'Close'] = df.loc[mask, 'Close']*(1 - i['amount']/df.loc[mask, 'Close'].iloc[-1])
  return df


# ==========================================================================
# pipeline.py · Section 5 · Building Your Data Quality Framework
# ==========================================================================

# Task 5.1 · run_quality_pipeline
def run_quality_pipeline(df, splits=None, dividends=None, outlier_window=63, outlier_threshold=3.5):
    report = {}
    n_rows = len(df)
    clean_df = df.copy()

    # Step 1: structural validation of the raw bars (validate_ohlcv, Section 1)
    validation = validate_ohlcv(clean_df)
    report['violations'] = validation['violations']
    report['total_violations'] = validation['n_violations']
    total_violations = validation['n_violations']

    # Step 2: corporate actions, splits first, then dividends (Section 4)
    if splits:
        clean_df = adjust_for_splits(clean_df, splits)
    if dividends:
        clean_df = adjust_for_dividends(clean_df, dividends)

    # Step 3: count the missing closes, then fill the gaps (forward_fill_prices, Section 2)
    gaps_filled = int(clean_df['Close'].isna().sum())
    clean_df = forward_fill_prices(clean_df)
    report['gaps_filled'] = gaps_filled

    # Step 4: simple and log returns (Section 1)
    clean_df = add_simple_returns(clean_df)
    clean_df = add_log_returns(clean_df)

    # Step 5: outliers on the log returns, NaN dropped (detect_outliers_mad, Section 3)
    # Step 5: outliers on the log returns, NaN dropped (detect_outliers_mad, Section 3)
    valid_returns = clean_df['log_return'].dropna()
    outlier_result = detect_outliers_mad(
        valid_returns,
        window=outlier_window,
        threshold=outlier_threshold
    )

    if isinstance(outlier_result, dict):
        # Pull the boolean Series out of the dict (checks common key names first)
        is_outlier_series = None
        for key in ('is_outlier', 'outliers', 'mask', 'flags'):
            if key in outlier_result and isinstance(outlier_result[key], pd.Series):
                is_outlier_series = outlier_result[key]
                break
        if is_outlier_series is None:
            # Fallback: grab the first pd.Series found in the dict
            is_outlier_series = next(
                (v for v in outlier_result.values() if isinstance(v, pd.Series)),
                None
            )
    else:
        is_outlier_series = outlier_result

    if is_outlier_series is not None:
        clean_df['is_outlier'] = is_outlier_series.reindex(clean_df.index, fill_value=False)
    else:
        clean_df['is_outlier'] = False

    outliers_detected = int(clean_df['is_outlier'].sum())
    report['outliers_detected'] = outliers_detected

    # Step 6: the validity, completeness and outlier scores, and their product
    if n_rows > 0:
        validity_score = max(0.0, 1.0 - (total_violations / n_rows))
        completeness_score = max(0.0, 1.0 - (gaps_filled / n_rows))
        outlier_score = max(0.0, 1.0 - (outliers_detected / n_rows))
    else:
        validity_score = completeness_score = outlier_score = 0.0

    quality_score = round(validity_score * completeness_score * outlier_score, 4)

    report['validity_score'] = validity_score
    report['completeness_score'] = completeness_score
    report['outlier_score'] = outlier_score

    return {
        'clean_data': clean_df,
        'quality_score': quality_score,
        'report': report
    }


# Task 5.2 · generate_quality_summary
def generate_quality_summary(pipeline_result):
    """
    Generate a readable quality summary from pipeline output.

    Grades: A (>=0.99), B (>=0.95), C (>=0.90), F (<0.90)

    Args:
        pipeline_result: dict from run_quality_pipeline

    Returns:
        dict with 'overall_grade', 'quality_score', 'issues' (list), 'actions_taken' (list)
    """
    quality_score = pipeline_result['quality_score']
    report = pipeline_result['report']

    # 1. Determine grade from quality score
    if quality_score >= 0.99:
        overall_grade = 'A'
    elif quality_score >= 0.95:
        overall_grade = 'B'
    elif quality_score >= 0.90:
        overall_grade = 'C'
    else:
        overall_grade = 'F'

    # 2. Build list of issues found & actions taken
    issues = []
    actions_taken = []

    total_violations = report.get('total_violations', 0)
    if total_violations > 0:
        issues.append(f"{total_violations} structural OHLCV violation(s) found")

    gaps_filled = report.get('gaps_filled', 0)
    if gaps_filled > 0:
        issues.append(f"{gaps_filled} missing price gap(s) found")
        actions_taken.append(f"Forward-filled {gaps_filled} missing price gap(s)")

    outliers_detected = report.get('outliers_detected', 0)
    if outliers_detected > 0:
        issues.append(f"{outliers_detected} return outlier(s) detected")
        actions_taken.append(f"Flagged {outliers_detected} return outlier(s)")

    return {
        'overall_grade': overall_grade,
        'quality_score': quality_score,
        'issues': issues,
        'actions_taken': actions_taken,
    }
