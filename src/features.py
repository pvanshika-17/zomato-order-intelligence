"""Feature engineering shared by training (Part B) and serving (Part E).

build_features(df, freq_counts) is the FIRST step of every saved pipeline, wrapped as
FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}); the training-set
restaurant frequency counts therefore travel inside the pickled pipeline and are never
recomputed from new data.
"""
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REST_PATH = os.path.join(_ROOT, "data", "restaurants.csv")
_REST = None

# Columns of orders.csv that are never model inputs (see the leakage register in the Part B reports).
TARGET_ETA = "delivery_time_min"
TARGET_CANCEL = "cancelled"
# Decision: prep_time_min is the *measured* kitchen time, known only after the food is ready -> excluded;
# the restaurant's historical avg_prep_min (joined from restaurants.csv) is used instead.
# rider_load (orders already assigned to the rider) is known to dispatch when the estimate is shown -> kept.
RAW_INPUT_COLS = ["order_id", "customer_id", "restaurant_id", "order_ts", "city", "items", "order_value_inr",
                  "distance_km", "rider_load", "weather", "payment_mode", "promo_used"]

NUM_FEATURES = ["distance_km", "rider_load", "items", "order_value_inr", "promo_used", "rating",
                "avg_prep_min", "price_tier", "hour_sin", "hour_cos", "is_peak", "rest_freq",
                "distance_x_rain"]
CAT_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
DIST_BINS = [0, 2, 5, 10, np.inf]
DIST_LABELS = ["0-2km", "2-5km", "5-10km", "10km+"]


def _restaurants():
    global _REST
    if _REST is None:
        _REST = pd.read_csv(_REST_PATH)[["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]]
    return _REST


def compute_freq_counts(train):
    """{restaurant_id: number of training orders}; computed once on the training set (uses no target)."""
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().to_dict().items()}


def build_features(df, freq_counts):
    """Raw order rows -> engineered feature frame (NUM_FEATURES + CAT_FEATURES)."""
    df = pd.DataFrame(df).copy()
    df = df.merge(_restaurants(), on="restaurant_id", how="left")                     # (a) join restaurants
    ts = pd.to_datetime(df["order_ts"])
    hour = ts.dt.hour                                                                 # (b) hour + peak flag
    df["is_peak"] = ((hour >= 19) & (hour <= 21)).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)                                    # (c) cyclical hour
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["rest_freq"] = df["restaurant_id"].map(lambda r: freq_counts.get(int(r), 0)).astype(float)  # (d)
    w = df["weather"].astype(object)
    rainy = w.isin(["rain", "heavy_rain"]).astype(float)
    df["distance_x_rain"] = df["distance_km"].astype(float) * rainy                  # (e) interaction
    band = pd.cut(df["distance_km"].astype(float), bins=DIST_BINS, labels=DIST_LABELS, right=False)
    df["distance_band"] = band.astype(object).where(band.notna(), np.nan)            # (e) binned feature
    df["weather"] = w.where(w.notna(), np.nan)
    for c in CAT_FEATURES:
        df[c] = df[c].astype(object)
    for c in NUM_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df[NUM_FEATURES + CAT_FEATURES]


def make_preprocessor(linear):
    """Imputation + scaling + one-hot. drop='first' for the linear family (full column rank)."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    ohe = OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False)
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", ohe)])
    return ColumnTransformer([("num", num, NUM_FEATURES), ("cat", cat, CAT_FEATURES)], verbose_feature_names_out=True)


def make_pipeline(model, freq_counts, linear, sampler=None):
    """build_features -> preprocessing -> (optional sampler) -> model."""
    steps = [("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
             ("prep", make_preprocessor(linear))]
    if sampler is not None:
        from imblearn.pipeline import Pipeline as ImbPipeline
        return ImbPipeline(steps + [("sampler", sampler), ("model", model)])
    return Pipeline(steps + [("model", model)])


def eta_validation_split(train):
    """The single ETA validation split used everywhere in Stage 1 (80/20 of the training set, seed 42)."""
    return train_test_split(train, test_size=0.2, random_state=42)


def load_split():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    return train, test
