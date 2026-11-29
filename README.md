# Synthetic Retail Inventory Pattern Detection

Lightweight inventory pattern detection pipeline over the Kaggle Synthetic Retail dataset (~10M transactions). Identifies seasonality, slow/dead stock, stockout risk, anomalies, and SKU clusters using CPU-only models (LightGBM, Isolation Forest, KMeans + PCA).

## Setup

### 1. Create virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install numpy pandas lightgbm scikit-learn
```

### 3. Download the Synthetic Retail dataset

Download from Kaggle: https://www.kaggle.com/datasets/mrayyanshehzad/synthetic-retail-dataset-10-million-transactions?resource=download

Extract the files into `data/retail_contaminated_dataset/` so the following exist:

- `data/retail_contaminated_dataset/sales_transactions.csv`
- `data/retail_contaminated_dataset/inventory_snapshot.csv`
- `data/retail_contaminated_dataset/sku_inventory_flags.csv`

Or via the Kaggle CLI:

```bash
kaggle datasets download -d mrayyanshehzad/synthetic-retail-dataset-10-million-transactions -p data --unzip
```

### 4. Run

```bash
python main.py
```
