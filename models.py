# models.py
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import IsolationForest
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, precision_score,
                             recall_score, f1_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "lag_7", "lag_30", "roll_7_mean", "roll_7_std",
    "roll_30_mean", "roll_30_std", "dow", "month",
    "days_on_hand", "stock_ratio",
]

# ---------- 1. Demand seasonality (LightGBM) ----------
def fit_seasonality_model(df, target="units_sold"):
    train = df.dropna(subset=FEATURE_COLS + [target])
    X, y = train[FEATURE_COLS], train[target]

    model = lgb.LGBMRegressor(
        n_estimators=100, max_depth=5, num_leaves=31,
        learning_rate=0.05, n_jobs=1, verbose=-1,
    )
    model.fit(X, y)
    return model


# ---------- 2. Slow-moving / dead stock (rule + KMeans) ----------
def classify_slow_dead(df, sku_flags_truth=None):
    stats = (
        df.groupby("sku_id")
        .agg(avg_daily_sales=("units_sold", "mean"),
             sales_std=("units_sold", "std"),
             avg_stock=("stock_on_hand", "mean"))
        .reset_index()
    )
    stats["days_on_hand"] = stats["avg_stock"] / stats["avg_daily_sales"].replace(0, np.nan)

    # rule-based flag
    stats["dead_flag"] = (
        (stats["avg_daily_sales"] < 1.5) & (stats["days_on_hand"] > 90) & (stats["avg_stock"] > 0) # Ignore items that just have 0 stock
    ).astype(int)
    stats["slow_flag"] = (
        (stats["avg_daily_sales"] < 5) & (stats["days_on_hand"] > 45)
        & (stats["dead_flag"] == 0)
    ).astype(int)

    if sku_flags_truth is not None:
        merged = stats.merge(sku_flags_truth[["sku_id", "dead_stock"]], on="sku_id")
        p = precision_score(merged["dead_stock"], merged["dead_flag"], zero_division=0)
        r = recall_score(merged["dead_stock"], merged["dead_flag"], zero_division=0)
        print(f"  Dead-stock detection  → Precision: {p:.2f}  Recall: {r:.2f}")
    return stats


# ---------- 3. Stockout risk (Logistic Regression) ----------
def fit_stockout_classifier(df):
    train = df.dropna(subset=FEATURE_COLS + ["stockout_next_7"])
    X, y = train[FEATURE_COLS], train["stockout_next_7"].astype(int)

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    # shallow — keeps it lightweight and interpretable
    clf = LogisticRegression(max_iter=300, C=1.0)
    clf.fit(Xs, y)

    # report
    y_hat = clf.predict(Xs)
    print("  Stockout classifier   →")
    print(classification_report(y, y_hat, digits=2, zero_division=0))
    return clf, scaler


# ---------- 4. Anomaly detection (Isolation Forest, unsupervised) ----------
def fit_anomaly_detector(df):
    # Purely unsupervised: sku_inventory_flags.csv holds SKU-level dead /
    # stockout flags, not transaction-level anomalies, so we must not use it
    # as a target. Instead we build statistical proxy features and let
    # Isolation Forest surface statistical outliers.
    feats = ["units_sold", "stock_on_hand", "days_on_hand", "sales_z"]
    data = df[feats].copy()

    # ---- statistical proxy features (per-SKU robust z-scores) ----
    g = data.groupby(df["sku_id"])
    # median / MAD based modified z-score (robust to outliers themselves)
    med = g.transform("median")
    mad = g.transform(lambda s: np.median(np.abs(s - np.median(s)))).replace(0, np.nan)
    data["sales_modz"] = 0.6745 * (data["units_sold"] - med["units_sold"]) / mad["units_sold"]
    data["stock_modz"] = 0.6745 * (data["stock_on_hand"] - med["stock_on_hand"]) / mad["stock_on_hand"]

    # IQR-based outlier score per SKU
    q1 = g.transform(lambda s: s.quantile(0.25))
    q3 = g.transform(lambda s: s.quantile(0.75))
    iqr = (q3 - q1).replace(0, np.nan)
    data["sales_iqr_score"] = np.maximum(
        (q1["units_sold"] - 1.5 * iqr["units_sold"] - data["units_sold"]),
        (data["units_sold"] - (q3["units_sold"] + 1.5 * iqr["units_sold"])),
    ).clip(lower=0)
    data["stock_iqr_score"] = np.maximum(
        (q1["stock_on_hand"] - 1.5 * iqr["stock_on_hand"] - data["stock_on_hand"]),
        (data["stock_on_hand"] - (q3["stock_on_hand"] + 1.5 * iqr["stock_on_hand"])),
    ).clip(lower=0)

    proxy_cols = ["sales_z", "stock_modz", "sales_modz", "sales_iqr_score", "stock_iqr_score"]
    model_data = data[proxy_cols].replace([np.inf, -np.inf], np.nan).dropna()

    iso = IsolationForest(
        n_estimators=200, contamination="auto",
        max_samples="auto", n_jobs=1, random_state=42,
    )
    iso.fit(model_data)

    idx = model_data.index
    df = df.loc[idx].copy()
    df["anomaly_score"] = iso.decision_function(model_data)
    df["anomaly_flag"] = (iso.predict(model_data) == -1).astype(int)

    n_flag = int(df["anomaly_flag"].sum())
    n_total = len(df)
    print(f"  Anomaly detection     → flagged {n_flag}/{n_total} "
          f"({100 * n_flag / max(n_total, 1):.2f}%) as statistical outliers")
    return df, iso


# ---------- 5. SKU clustering (PCA + MiniBatch KMeans) ----------
def cluster_skus(df, n_clusters=4):
    # Build per-SKU time-series profile (weekly mean profile)
    profile = (
        df.assign(week=df["date"].dt.isocalendar().week)
          .groupby(["sku_id", "week"])["units_sold"].mean()
          .unstack(fill_value=0)
    )
    # PCA for low-rank compression (Lecture Notes §6.3)
    scaler = StandardScaler()
    Z = scaler.fit_transform(profile)
    pca = PCA(n_components=min(5, Z.shape[1]), random_state=42)
    Zp = pca.fit_transform(Z)
    print(f"  PCA variance retained: {pca.explained_variance_ratio_.sum():.2%}")

    km = MiniBatchKMeans(
        n_clusters=n_clusters, random_state=42,
        batch_size=256, n_init=5,
    )
    labels = km.fit_predict(Zp)

    profile_out = pd.DataFrame({"sku_id": profile.index, "cluster": labels})
    sil = silhouette_score(Zp, labels)
    print(f"  Silhouette score      : {sil:.3f}")

    # summary
    summary = (
        profile_out.merge(
            df.groupby("sku_id").agg(
                avg_sales=("units_sold", "mean"),
                avg_stock=("stock_on_hand", "mean"),
            ).reset_index(),
            on="sku_id",
        )
        .groupby("cluster")[["avg_sales", "avg_stock"]]
        .mean().round(2)
    )
    print("  Cluster profile:\n", summary.to_string())
    return profile_out, km, pca