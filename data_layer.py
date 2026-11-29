# data_layer.py
import numpy as np
import pandas as pd
import os

def load_kaggle_inventory(
    sales_path="data/retail_contaminated_dataset/sales_transactions.csv",
    inventory_path="data/retail_contaminated_dataset/inventory_snapshot.csv",
    flags_path="data/retail_contaminated_dataset/sku_inventory_flags.csv",
    sample_frac=0.15,
    random_state=42,
):
    """
    Loads and samples the Kaggle Synthetic Retail Dataset. (Anomalies version).

    Returns:
        merged_df: transaction-level DataFrame with inventory context
        sku_truth: SKU-Level ground-truth flags for evaluation
    """
    print("[1/5] Loading raw files...")

    # Read only needed columns, use dtype hints
    sales_cols = ["date", "store_id", "sku_id", "quantity"]
    optional_cols = ["unit_price", "total_value", "discount_pct"]

    # Peek at header to avoid KeyError if optional cols are absent
    header = pd.read_csv(sales_path, nrows=0).columns.tolist()
    usecols = sales_cols + [c for c in optional_cols if c in header]

    sales = pd.read_csv(sales_path, usecols=usecols, parse_dates=["date"], dtype={"store_id": "category", "sku_id": "category", "quantity": "int32"}) #halves memory vs int64
    inv = pd.read_csv(inventory_path, parse_dates=["last_restock_date"])
    flags = pd.read_csv(flags_path)
    print(f"flags columns: {list(flags.columns)}")

    # Locate the SKU id column
    sku_col = next((c for c in flags.columns if c.lower() in ("sku_id", "sku", "sku_code")), None)
    if sku_col is None:
        raise ValueError(f"No SKU id column in {flags_path}. Columns: {list(flags.columns)}")
    if sku_col != "sku_id":
        flags = flags.rename(columns={sku_col: "sku_id"})

    # Locate the dead-stock column (any of these common spellings)
    dead_candidates = ["dead_stock", "dead_stocks", "is_dead", "dead", "dead_stock_flag"]
    dead_col = next((c for c in flags.columns if c in dead_candidates), None)

    # Build sku_truth — one row per SKU
    sku_truth = flags[["sku_id"]].copy()

    if dead_col is not None:
        # Normalise to 0/1
        sku_truth["dead_stock"] = (
            pd.to_numeric(flags[dead_col], errors="coerce").fillna(0).astype(int).clip(0, 1)
        )
    else:
        # Fallback: if no dead column, treat "flagged with any affected store" as anomalous
        print(f"      [WARN] no dead_stock column found; using affected_stores > 0 as proxy")
        if "affected_stores" in flags.columns:
            sku_truth["dead_stock"] = (flags["affected_stores"] > 0).astype(int)
        else:
            sku_truth["dead_stock"] = 0

    # ---------- CLEANING: sales_transactions ----------
    print("[2/5] Cleaning sales_transactions...")
    sales = sales.drop_duplicates()
    sales = sales.dropna(subset=["date", "sku_id", "quantity", "store_id"])

    # Drop non-positive or absurd quantities (entry errors, returns)
    sales = sales[sales["quantity"] > 0]
    sales = sales[sales["quantity"] < 1000]  # outliers beyond realistic single-line qty

    # Coerce numeric columns
    for col in ["quantity", "unit_price", "total_value", "discount_pct"]:
        if col in sales.columns:
            sales[col] = pd.to_numeric(sales[col], errors="coerce")
    sales = sales.dropna(subset=["quantity"])

    sales["quantity"] = sales["quantity"].astype(int)
    sales["date"] = sales["date"].dt.normalize()  # strip time component

    # Standardize column names to match our pipeline
    sales = sales.rename(columns={"quantity": "units_sold"})

    # ---------- CLEANING: inventory_snapshot ----------
    print("[3/5] Cleaning inventory_snapshot...")
    inv = inv.drop_duplicates(subset=["store_id", "sku_id"], keep="last")
    inv = inv.dropna(subset=["sku_id", "stock_on_hand"])

    # Impute missing reorder_point: use 7-day average demand proxy
    if inv["reorder_point"].isna().any():
        median_rop = inv["reorder_point"].median()
        inv["reorder_point"] = inv["reorder_point"].fillna(median_rop)
    inv["reorder_point"] = inv["reorder_point"].clip(lower=1)

    # Drop negative stock (data entry error)
    inv = inv[inv["stock_on_hand"] >= 0]

    # ---------- MERGE: snapshot onto transactions ----------
    print("[4/5] Merging snapshot onto transactions...")
    # Each transaction row carries the CURRENT inventory state for that SKU/store

    merged = sales.merge(
        inv[["store_id", "sku_id", "stock_on_hand", "reorder_point", "safety_stock", "last_restock_date"]],
        on=["store_id", "sku_id"],
        how="left",
    )


    # ---------- SAMPLE Frac for laptop memory -----------
    if sample_frac < 1.0 and len(merged) > 500_000:
        # Stratified by sku to pressure SKU diversity
        merged = (
            merged.groupby("sku_id", group_keys=False)
            .sample(frac=sample_frac, random_state=random_state)
            .reset_index(drop=True)
        )

        print(f"Sampled to {len(merged):,} rows ({sample_frac:.0%} per SKU)")

    # ---------- DERIVE anomaly labels from flags ----------
    print("[5/5] Building ground truth flags...")
    # The flag-type column is not always named "flag" (in this dataset the
    # flag type lives in the "dead_stock" column). Detect whichever column
    # actually holds the STOCKOUT_RISK / SLOW_MOVER labels.
    flag_type_col = next(
        (c for c in flags.columns
         if flags[c].astype(str).str.contains("STOCKOUT_RISK|SLOW_MOVER", case=False).any()),
        None,
    )
    if flag_type_col is None:
        raise ValueError(
            f"No flag-type column (STOCKOUT_RISK/SLOW_MOVER) in {flags_path}. "
            f"Columns: {list(flags.columns)}"
        )

    sku_truth = (
        flags.groupby("sku_id")
        .agg(
            flag_types=(flag_type_col, lambda x: "|".join(sorted(set(x.astype(str))))),
            n_flags=(flag_type_col, "size"),
        )
        .reset_index()
    )
    sku_truth["dead_stock"] = sku_truth["flag_types"].str.contains("SLOW_MOVER")
    sku_truth["stockout_risk"] = sku_truth["flag_types"].str.contains("STOCKOUT_RISK").astype(int)

    # For merged df attach anomaly label per row (If SKU is flagged, mark relevant rows)
    # Note: flags contain store-specific windows - for simplicity, label entire SKU

    merged["anomaly_label"] = pd.Series(np.nan, index=merged.index, dtype="object")
    flagged_skus = sku_truth["sku_id"].unique()
    merged.loc[merged["sku_id"].isin(flagged_skus), "anomaly_label"] = "flagged_sku"

    print(f"Ground truth:  {sku_truth['dead_stock'].sum()} dead SKUs, {sku_truth['stockout_risk'].sum()} stockout-risk SKUs")
    
    return merged, sku_truth


"""
def generate_synthetic_inventory(n_skus=500, n_days=730, seed=42):
    # Generates a lightweight synthetic inventory dataset with:
    #  - seasonality (weekly + yearly)
    #  - slow/dead stock SKUs
    #  - stockouts
    #  - anomalies (shrinkage / entry errors)
    # Mirrors the structure of the Kaggle Synthetic Retail Dataset.

    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")

    # --- SKU-level archetypes ---
    sku_ids = [f"SKU_{i:04d}" for i in range(n_skus)]
    archetype = rng.choice(
        ["fast", "seasonal", "slow", "dead"],
        size=n_skus,
        p=[0.40, 0.25, 0.25, 0.10],
    )
    base_demand = np.where(
        archetype == "fast", rng.uniform(20, 60, n_skus),
        np.where(archetype == "seasonal", rng.uniform(10, 30, n_skus),
        np.where(archetype == "slow", rng.uniform(1, 5, n_skus),
                 rng.uniform(0, 1, n_skus)))
    )

    rows = []
    for i, sku in enumerate(sku_ids):
        # weekly seasonality (weekend boost)
        dow_factor = np.array([1.2, 0.9, 0.95, 1.0, 1.1, 1.3, 1.25])
        weekly = dow_factor[dates.dayofweek]

        # yearly seasonality (sinusoid, phase-shifted per SKU)
        phase = rng.uniform(0, 2 * np.pi)
        yearly = 1 + 0.35 * np.sin(2 * np.pi * dates.dayofyear / 365 + phase)

        # noise
        noise = rng.normal(1.0, 0.15, n_days)

        demand = base_demand[i] * weekly * yearly * noise
        demand = np.clip(np.round(demand), 0, None).astype(int)

        # inventory simulation - Use LOWER initial stock and tighter restock policy (Stockouts can happen)
        stock = rng.integers(20, 80)
        reorder_point = max(5, int(base_demand[i] * 3)) # was 7

        for d in range(n_days):
            sold = min(demand[d], stock)
            stockout_flag = int(demand[d] > stock)
            stock -= sold

            # restock every ~30 days - restock less aggressively, and only when stock is below reorder point 
            if d % 30 == 0 or stock < reorder_point:
                stock += rng.integers(30, 120) # Was 300 - 700

            # inject anomalies (~0.5% of rows)
            anomaly_type = None
            if rng.random() < 0.05:
                anomaly_type = rng.choice(["shrinkage", "entry_error", "return_mispost"])
                if anomaly_type == "shrinkage":
                    stock = max(0, stock - rng.integers(50, 200))
                elif anomaly_type == "entry_error":
                    sold = sold * rng.integers(3, 8)

            rows.append({
                "date": dates[d],
                "sku_id": sku,
                "archetype": archetype[i],
                "units_sold": sold,
                "stock_on_hand": stock,
                "reorder_point": reorder_point,
                "stockout": stockout_flag,
                "anomaly_label": anomaly_type,
            })

    df = pd.DataFrame(rows)


    # --- ground-truth SKU flags (for evaluation) ---
    sku_flags = (
        df.groupby("sku_id")
        .agg(
            total_sold=("units_sold", "sum"),
            stockout_days=("stockout", "sum"),
            anomaly_days=("anomaly_label", lambda x: x.notna().sum()),
            archetype=("archetype", "first"),
        )
        .reset_index()
    )
    sku_flags["dead_stock"] = (sku_flags["archetype"] == "dead").astype(int)
    sku_flags["slow_moving"] = (sku_flags["archetype"] == "slow").astype(int)
    return df, sku_flags

"""