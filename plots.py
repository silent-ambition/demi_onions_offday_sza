# plots.py
"""
Study-oriented plotting for the lightweight inventory pipeline.

Reuses the existing data_layer / features / models functions WITHOUT modifying
them. Produces figures aligned with the Lightweight Modelling lecture notes:
  - §3  efficiency metrics (params, peak memory, latency)
  - §4  accuracy-efficiency trade-off / Pareto view
  - §10 practical workflow (report accuracy AND resource cost)
  - §12 common mistakes (don't report accuracy without cost)

Outputs are written to ./plots/*.png
"""
import os
import sys
import time
import tracemalloc

# Ensure UTF-8 output so model print statements (e.g. "→") work on cp1252 consoles
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless: save files, no window
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix,
    roc_curve, auc, precision_recall_curve, average_precision_score,
)
from sklearn.preprocessing import StandardScaler

from data_layer import load_kaggle_inventory
from features import build_features
from models import (
    FEATURE_COLS, fit_seasonality_model, classify_slow_dead,
    fit_stockout_classifier, fit_anomaly_detector, cluster_skus,
)

OUTDIR = "plots"
os.makedirs(OUTDIR, exist_ok=True)

# collect efficiency stats here for the summary figure
EFF = {"stage_times": {}, "params": {}}


def _save(fig, name):
    path = os.path.join(OUTDIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved {path}")


def _pr_bar(ax, labels, precisions, recalls):
    x = np.arange(len(labels))
    ax.bar(x - 0.2, precisions, width=0.4, label="Precision")
    ax.bar(x + 0.2, recalls, width=0.4, label="Recall")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("score")
    ax.set_title("Precision / Recall vs ground-truth flags")
    ax.legend()


def _confusion(ax, y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="black", fontsize=9)
    fig = ax.figure
    fig.colorbar(im, ax=ax, fraction=0.046)


# ----------------------------------------------------------------------
def main():
    tracemalloc.start()
    t_all = time.time()

    print("[load] data...")
    t = time.time()
    df, sku_truth = load_kaggle_inventory(
        sales_path="data/retail_contaminated_dataset/sales_transactions.csv",
        inventory_path="data/retail_contaminated_dataset/inventory_snapshot.csv",
        flags_path="data/retail_contaminated_dataset/sku_inventory_flags.csv",
        sample_frac=0.15,
    )
    EFF["stage_times"]["load"] = time.time() - t

    t = time.time()
    df = build_features(df, sku_truth)
    EFF["stage_times"]["features"] = time.time() - t

    summary = []  # rows for the accuracy/cost table

    # ---------------- 1. Seasonality (LightGBM) ----------------
    print("[plot] seasonality...")
    t = time.time()
    season_model = fit_seasonality_model(df)
    EFF["stage_times"]["seasonality"] = time.time() - t
    EFF["params"]["LightGBM trees"] = season_model.n_estimators_

    # feature importance
    imp = pd.Series(season_model.feature_importances_, index=FEATURE_COLS).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    imp.plot.barh(ax=ax, color="steelblue")
    ax.set_title("LightGBM feature importance (demand seasonality)")
    _save(fig, "01_seasonality_feature_importance.png")

    # predicted vs actual (sampled for readability)
    train = df.dropna(subset=FEATURE_COLS + ["units_sold"])
    samp = train.sample(min(20000, len(train)), random_state=42)
    pred = season_model.predict(samp[FEATURE_COLS])
    fig, ax = plt.subplots(figsize=(5, 5))
    hb = ax.hexbin(samp["units_sold"], pred, gridsize=60, cmap="Greens",
                   mincnt=1, linewidths=0.2, edgecolors="white")
    fig.colorbar(hb, ax=ax, label="count")
    lim = max(samp["units_sold"].max(), pred.max())
    ax.plot([0, lim], [0, lim], "r--", linewidth=1)
    ax.set_xlabel("actual units_sold")
    ax.set_ylabel("predicted")
    ax.set_title("Seasonality model: predicted vs actual")
    _save(fig, "02_seasonality_pred_vs_actual.png")

    # ---------------- 2. Slow / dead stock ----------------
    print("[plot] slow/dead stock...")
    stats = classify_slow_dead(df, sku_truth)
    merged = stats.merge(sku_truth[["sku_id", "dead_stock"]], on="sku_id")
    p = precision_score(merged["dead_stock"], merged["dead_flag"], zero_division=0)
    r = recall_score(merged["dead_stock"], merged["dead_flag"], zero_division=0)
    f = f1_score(merged["dead_stock"], merged["dead_flag"], zero_division=0)
    summary.append(("Dead stock (rule)", p, r, f))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    _confusion(axes[0], merged["dead_stock"], merged["dead_flag"],
               "Dead-stock confusion matrix")
    # days_on_hand vs avg_daily_sales, coloured by truth
    sc = axes[1].scatter(merged["avg_daily_sales"], merged["days_on_hand"],
                         c=merged["dead_stock"], cmap="coolwarm", s=10, alpha=0.6)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("avg daily sales (log)")
    axes[1].set_ylabel("days on hand")
    axes[1].set_title("Dead-stock: sales vs days-on-hand")
    fig.colorbar(sc, ax=axes[1], label="ground-truth dead")
    _save(fig, "03_deadstock_confusion_and_scatter.png")

    # ---------------- 3. Stockout classifier ----------------
    print("[plot] stockout classifier...")
    t = time.time()
    clf, scaler = fit_stockout_classifier(df)
    EFF["stage_times"]["stockout"] = time.time() - t

    tr = df.dropna(subset=FEATURE_COLS + ["stockout_next_7"])
    Xs = scaler.transform(tr[FEATURE_COLS])
    y = tr["stockout_next_7"].astype(int).to_numpy()
    y_hat = clf.predict(Xs)
    y_proba = clf.predict_proba(Xs)[:, 1]
    p = precision_score(y, y_hat, zero_division=0)
    r = recall_score(y, y_hat, zero_division=0)
    f = f1_score(y, y_hat, zero_division=0)
    summary.append(("Stockout (LogReg)", p, r, f))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    _confusion(axes[0], y, y_hat, "Stockout confusion matrix")

    fpr, tpr, _ = roc_curve(y, y_proba)
    axes[1].plot(fpr, tpr, label=f"AUC={auc(fpr, tpr):.3f}")
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[1].set_xlabel("false positive rate")
    axes[1].set_ylabel("true positive rate")
    axes[1].set_title("Stockout ROC")
    axes[1].legend()

    prec, rec, _ = precision_recall_curve(y, y_proba)
    axes[2].plot(rec, prec,
                 label=f"AP={average_precision_score(y, y_proba):.3f}")
    axes[2].set_xlabel("recall")
    axes[2].set_ylabel("precision")
    axes[2].set_title("Stockout PR curve")
    axes[2].legend()
    _save(fig, "04_stockout_confusion_roc_pr.png")

    # ---------------- 4. Anomaly detection ----------------
    print("[plot] anomaly detection...")
    t = time.time()
    df_out, iso = fit_anomaly_detector(df)
    EFF["stage_times"]["anomaly"] = time.time() - t

    flag = df_out["anomaly_flag"].to_numpy()
    n_flag = int(flag.sum())
    n_total = len(flag)
    anomaly_pct = round(100 * n_flag / max(n_total, 1), 2)
    print(f"  Anomaly (IsoForest)   → {n_flag}/{n_total} flagged "
          f"({anomaly_pct}%)")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(["normal", "flagged"],
                [n_total - n_flag, n_flag],
                color=["steelblue", "darkorange"])
    axes[0].set_ylabel("count")
    axes[0].set_title(f"Anomaly flags ({100*n_flag/max(n_total,1):.2f}% flagged)")
    # anomaly score distribution (unsupervised — no ground truth)
    scores = df_out["anomaly_score"].to_numpy()
    axes[1].hist(scores, bins=60, color="steelblue", alpha=0.7, edgecolor="white")
    axes[1].axvline(np.percentile(scores, 1), color="red", linestyle="--",
                    label="1st percentile cutoff")
    axes[1].set_xlabel("isolation-forest decision score")
    axes[1].set_ylabel("count")
    axes[1].set_title("Anomaly score distribution (unsupervised)")
    axes[1].legend()
    _save(fig, "05_anomaly_flags_and_scores.png")

    # ---------------- 5. Clustering ----------------
    print("[plot] clustering...")
    t = time.time()
    profile_out, km, pca = cluster_skus(df, n_clusters=4)
    EFF["stage_times"]["clustering"] = time.time() - t
    EFF["params"]["KMeans K"] = km.n_clusters
    EFF["params"]["PCA components"] = pca.n_components_

    # PCA explained variance
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(1, len(pca.explained_variance_ratio_) + 1),
           pca.explained_variance_ratio_, color="indigo")
    ax.set_xlabel("principal component")
    ax.set_ylabel("explained variance ratio")
    ax.set_title("PCA explained variance (SKU weekly profiles)")
    _save(fig, "06_pca_explained_variance.png")

    # 2D PCA scatter coloured by cluster
    profile = (
        df.assign(week=df["date"].dt.isocalendar().week)
          .groupby(["sku_id", "week"])["units_sold"].mean()
          .unstack(fill_value=0)
    )
    Z = pca.transform(StandardScaler().fit_transform(profile))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(Z[:, 0], Z[:, 1], c=profile_out["cluster"], cmap="tab10", s=15)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("SKU clusters (PCA projection)")
    _save(fig, "07_sku_clusters_pca.png")

    # ---------------- 6. Efficiency dashboard (Lecture §3/§10/§12) ----
    print("[plot] efficiency dashboard...")
    cur, peak = tracemalloc.get_traced_memory()

    # 6a. per-stage wall-clock time
    fig, ax = plt.subplots(figsize=(7, 4))
    pd.Series(EFF["stage_times"]).sort_values().plot.barh(ax=ax, color="teal")
    ax.set_xlabel("seconds")
    ax.set_title("Per-stage wall-clock time (§3 latency)")
    _save(fig, "08_stage_latency.png")

    # 6b. accuracy vs resource proxy (Pareto-style, §4.3)
    #     x = relative cost proxy, y = primary metric for each component
    cost = {
        "Dead stock (rule)": 0.05,
        "Stockout (LogReg)": 0.30,
        "Anomaly (IsoForest)": 0.60,
        "Seasonality (LightGBM)": 1.00,
    }
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, pr, rc, f1 in summary:
        ax.scatter(cost[name], f1, s=80)
        ax.annotate(name, (cost[name], f1),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("relative resource-cost proxy (arch. complexity)")
    ax.set_ylabel("primary metric (F1)")
    ax.set_title("Accuracy vs resource cost (§4.3 trade-off)")
    ax.grid(alpha=0.3)
    _save(fig, "09_accuracy_vs_cost.png")

    # 6c. resource footprint bars
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(list(EFF["params"].keys()), list(EFF["params"].values()),
                color="slateblue")
    axes[0].set_title("Model size proxies (§3 parameters)")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(["wall-clock (s)", "peak mem (MB)"],
                [time.time() - t_all, peak / 1e6], color=["teal", "coral"])
    axes[1].set_title("Footprint (§3 latency / peak memory)")
    _save(fig, "10_resource_footprint.png")

    # ---------------- summary table ----------------
    print("\n" + "=" * 60)
    print("ACCURACY SUMMARY vs GROUND TRUTH")
    print("=" * 60)
    print(f"{'component':<24}{'precision':>10}{'recall':>8}{'f1':>8}")
    for name, pr, rc, f1 in summary:
        print(f"{name:<24}{pr:>10.2f}{rc:>8.2f}{f1:>8.2f}")

    tracemalloc.stop()
    print(f"\nAll figures written to ./{OUTDIR}/")


if __name__ == "__main__":
    main()