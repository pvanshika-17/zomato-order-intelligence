"""Cleaning, outlier flagging and imputation for the raw orders file (Part A).

Every statistic that is *learned* (outlier fences, medians, mode) is computed on the
training set only and then applied to both training and test sets.
"""
import numpy as np
import pandas as pd

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHERS = ["clear", "rain", "heavy_rain"]
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE_COLS = ["distance_km", "prep_time_min", "rider_load"]
TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")


def load_raw(path="data/orders.csv"):
    """Load the raw file keeping the text 'NA' as text (so cleaning step 2 can act on it)."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_cells(df):
    """Total missing cells across the four columns that can be missing."""
    return int(df[MISSING_COLS].isna().sum().sum())


def _parse_value(v):
    """'INR 1,240' -> 1240.0 ; 1240 -> 1240.0"""
    if isinstance(v, str):
        v = v.replace("INR", "").replace(",", "").strip()
    return float(v)


def _parse_ts(s):
    """Parse each of the two text formats with its own explicit format string."""
    s = s.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    day_first = s.str.contains("/", regex=False)
    out[~day_first] = pd.to_datetime(s[~day_first], format="%Y-%m-%d %H:%M")
    out[day_first] = pd.to_datetime(s[day_first], format="%d/%m/%Y %H:%M")
    return out


def clean_orders(df):
    """Apply cleaning steps 1-4 in order.

    Returns (clean_df, log) where log is a list of dicts with the row count and the
    missing-cell count after each step (the first entry is the raw file).
    """
    log = [{"step": "0. raw file", "rows": len(df), "missing_cells": missing_cells(df)}]
    df = df.copy()

    # step 1: exact duplicate rows
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    log.append({"step": "1. remove exact duplicates", "rows": len(df), "missing_cells": missing_cells(df)})

    # step 2: standardise strings
    df["city"] = df["city"].astype(str).str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].astype(object).where(df["weather"].astype(str).str.strip() != "NA", np.nan)
    df["weather"] = df["weather"].map(lambda w: w.strip() if isinstance(w, str) else w)
    df["payment_mode"] = df["payment_mode"].astype(str).str.strip().str.lower()
    log.append({"step": "2. standardise strings (city, NA weather)", "rows": len(df), "missing_cells": missing_cells(df)})

    # step 3: correct types
    df["order_value_inr"] = df["order_value_inr"].map(_parse_value).astype(float)
    df["order_ts"] = _parse_ts(df["order_ts"])
    log.append({"step": "3. correct types (value, timestamp)", "rows": len(df), "missing_cells": missing_cells(df)})

    # step 4: impossible values (a missing distance is NOT removed, only a negative one)
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df.loc[~bad].reset_index(drop=True)
    log.append({"step": "4. remove impossible values (items=0, distance<0)", "rows": len(df), "missing_cells": missing_cells(df)})
    return df, log


def check_clean(df):
    """Assertion checks that fail loudly after cleaning."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items < 1 found"
    d = df["distance_km"].dropna()
    assert (d > 0).all(), "non-positive distance found"
    assert df["order_ts"].notna().all(), "unparsed timestamps"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "timestamp outside window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    assert set(df["weather"].dropna().unique()) <= set(WEATHERS)
    return True


def flag_outliers(train, test, col="order_value_inr"):
    """Add is_value_outlier using IQR fences learned on the training set only."""
    q1, q3 = train[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d[col] < lo) | (d[col] > hi)).astype(int)
    return train, test, {"q1": float(q1), "q3": float(q3), "iqr": float(iqr), "lower": float(lo), "upper": float(hi)}


def impute_train_test(train, test):
    """Medians (numeric) and mode (weather) learned on the training set, applied to both."""
    medians = {c: float(train[c].median()) for c in NUMERIC_IMPUTE_COLS}
    mode = train["weather"].mode().iloc[0]
    out = []
    for d in (train, test):
        d = d.copy()
        for c, m in medians.items():
            d[c] = d[c].fillna(m)
        d["weather"] = d["weather"].fillna(mode)
        assert d.isna().sum().sum() == 0, "missing values remain after imputation"
        out.append(d)
    return out[0], out[1], {"medians": medians, "weather_mode": mode}
