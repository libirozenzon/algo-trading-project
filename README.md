# DeFi Whale-Arbitrage: Data Pipeline & ML Models

Detects whale transactions that skew the Uniswap V2 AMM pool and create temporary price inefficiencies vs. the global market price (Chainlink oracle). Trains Random Forest and XGBoost classifiers to predict profitable arbitrage opportunities.

## Setup

### 1. Install Python 3.12+

```powershell
winget install Python.Python.3.12
```

Refresh your terminal PATH after install:

```powershell
$env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
```

### 2. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Authenticate with Google Cloud

**Option A – gcloud CLI (recommended for local dev):**

```powershell
# Install gcloud SDK if needed: https://cloud.google.com/sdk/docs/install
gcloud auth application-default login
gcloud config set project YOUR_PROJECT_ID
gcloud auth application-default set-quota-project YOUR_PROJECT_ID
```

**Option B – Service Account JSON key:**

```powershell
$env:GOOGLE_APPLICATION_CREDENTIALS = "C:\path\to\service-account-key.json"
```

The BigQuery API must be enabled on your GCP project. Querying `bigquery-public-data` is free under the 1 TB/month free tier.

### 4. Verify Connection

```powershell
python test_bq_connection.py
```

You should see `✅ Got 5 rows` with Uniswap Sync event data.

## Usage

```powershell
# Full pipeline: fetch data from BigQuery → engineer features → train models
python main.py

# ML only (if training_data.parquet already exists)
python main.py --ml-only
```

## Project Structure

| File | Description |
|---|---|
| `data_pipeline.py` | Fetches Uniswap V2, Chainlink, and gas data from BigQuery; decodes hex logs; merges with look-ahead bias prevention; engineers whale features; saves `training_data.parquet` |
| `ml_pipeline.py` | Trains Random Forest & XGBoost classifiers with TimeSeriesSplit CV; reports accuracy, precision, recall, F1, and feature importances |
| `main.py` | CLI orchestrator for both stages |
| `test_bq_connection.py` | Smoke test for BigQuery authentication |
| `requirements.txt` | Python dependencies |
