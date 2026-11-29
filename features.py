# features.py
import numpy as np
import pandas as pd

def build_features(df, sku_truth=None):
    df = df.sort_values(["sku_id", "date"]).copy()
    g = df.groupby("sku_id")["units_sold"]

    df["lag_7"]  = g.shift(7)
    df["lag_30"] = g.shift(30)
    df["roll_7_mean"]  = g.transform(lambda s: s.rolling(7,  min_periods=3).mean())
    df["roll_7_std"]   = g.transform(lambda s: s.rolling(7,  min_periods=3).std())
    df["roll_30_mean"] = g.transform(lambda s: s.rolling(30, min_periods=7).mean())
    df["roll_30_std"]  = g.transform(lambda s: s.rolling(30, min_periods=7).std())

    # calendar features (very cheap to compute, high signal)
    df["dow"]   = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["doy"]   = df["date"].dt.dayofyear

    # inventory health
    df["days_on_hand"]  = df["stock_on_hand"] / df["roll_30_mean"].replace(0, np.nan)
    df["stock_ratio"]   = df["stock_on_hand"] / df["reorder_point"]
    df["sales_z"]       = (df["units_sold"] - df["roll_30_mean"]) / df["roll_30_std"].replace(0, np.nan)

    # target: stockout in next 7 days
    # For missing stockout column: Use stockout_risk from sku_inventory_flags.csv as the target
    if sku_truth is not None:
        df["stockout_next_7"] = df["sku_id"].map(
            sku_truth.set_index("sku_id")["stockout_risk"]
        )
    else:
        df["stockout_next_7"] = 0
    return df