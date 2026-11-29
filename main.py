# main.py
import sys
import time
import tracemalloc
import pandas as pd

# Ensure UTF-8 output so model print statements (e.g. "→") work on cp1252 consoles
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
from data_layer import load_kaggle_inventory
from features   import build_features
from models     import (fit_seasonality_model, classify_slow_dead,
                        fit_stockout_classifier, fit_anomaly_detector,
                        cluster_skus)

def main():
    print("=" * 60)
    print("LIGHTWEIGHT INVENTORY PATTERN DETECTION")
    print("=" * 60)

    tracemalloc.start()
    t0 = time.time()

    # 1. data
    df, sku_truth = load_kaggle_inventory(
        sales_path="data/retail_contaminated_dataset/sales_transactions.csv",
        inventory_path="data/retail_contaminated_dataset/inventory_snapshot.csv",
        flags_path="data/retail_contaminated_dataset/sku_inventory_flags.csv",
        sample_frac=0.15,
    )
    
    print(f"\n[Data] {len(df):,} rows | {df.sku_id.nunique()} SKUs")

    # 2. features
    df = build_features(df, sku_truth)
    print("\n FIRST 5 ROWS:")
    print(df.head())

    # 3. models
    print("\n[1] Seasonality model")
    season_model = fit_seasonality_model(df)
    print(f"    LightGBM fitted | trees={season_model.n_estimators_}")

    print("\n[2] Slow / dead stock")
    sd = classify_slow_dead(df, sku_truth)

    print("\n ----- Stockout next 7 ---")
    print(df["stockout_next_7"].value_counts(dropna=False))

    print("\n[3] Stockout risk classifier")
    stock_clf, scaler = fit_stockout_classifier(df)

    print("\n[4] Anomaly detection")
    df_out, iso = fit_anomaly_detector(df)

    print("\n[5] SKU clustering")
    clusters, km, pca = cluster_skus(df, n_clusters=4)

    elapsed = time.time() - t0
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print("\n" + "=" * 60)
    print("RESOURCE FOOTPRINT (Lecture Notes §3 metrics)")
    print("=" * 60)
    print(f"  Wall-clock time : {elapsed:6.2f} s")
    print(f"  Peak memory     : {peak / 1e6:6.1f} MB")
    print(f"  Model params    : LightGBM~{season_model.n_estimators_} trees, "
          f"IsoForest~100 trees, KMeans K={km.n_clusters}, "
          f"PCA components={pca.n_components_}")
    print(f"  Hardware        : CPU only (no GPU)")

    return df_out, clusters


if __name__ == "__main__":
    main()