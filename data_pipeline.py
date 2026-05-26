"""
Data Pipeline: Fetch on-chain data from BigQuery, decode logs, merge, and engineer features.

Fetches Uniswap V2 Sync events, Chainlink Oracle prices, and gas data,
then merges them with look-ahead bias prevention and engineers whale-impact features.
"""

import logging
import os

import numpy as np
import pandas as pd
from google.cloud import bigquery

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
UNISWAP_V2_ETH_USDC_POOL = "0xb4e16d0168e52d35cacd2c6185b44281ec28c9dc"
SYNC_EVENT_TOPIC = (
    "0x1c411e9a96e071241c2f21f7726b17ae89e3cab4c78be50e062b03a9fffbbad1"
)
CHAINLINK_ETH_USD_PROXY = "0x5f4eC3Df9cbd43714FE2740f5E3616155c5b8419"
ANSWER_UPDATED_TOPIC = (
    "0x0559884fd3a460db3073b7fc896cc77986f16e378210ded43186175bf646fc5f"
)

DATE_START = "2025-12-01"
DATE_END = "2026-03-31"

USDC_DECIMALS = 10**6
WETH_DECIMALS = 10**18
CHAINLINK_DECIMALS = 10**8
WEI_TO_GWEI = 10**9

# Uniswap V2 swap fee
UNISWAP_FEE_RATE = 0.003
# Estimated gas units for an arbitrage trade (swap + swap)
ESTIMATED_GAS_UNITS = 300_000

PARQUET_OUTPUT = "training_data.parquet"


def _get_bq_client() -> bigquery.Client:
    """Create a BigQuery client.

    Uses GOOGLE_APPLICATION_CREDENTIALS if set, otherwise falls back to
    Application Default Credentials (e.g. from `gcloud auth application-default login`).
    """
    creds_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if creds_path:
        if not os.path.isfile(creds_path):
            raise FileNotFoundError(
                f"Service-account key file not found: {creds_path}"
            )
        logger.info("Using service-account key: %s", creds_path)
    else:
        logger.info("GOOGLE_APPLICATION_CREDENTIALS not set – using Application Default Credentials.")
    return bigquery.Client()


# ── Step 1: Uniswap V2 Sync Events ────────────────────────────────────────────
def fetch_uniswap_sync_events(client: bigquery.Client) -> pd.DataFrame:
    """Fetch Sync events for the Uniswap V2 ETH/USDC pool from BigQuery."""
    query = f"""
        SELECT
            block_number,
            block_timestamp,
            transaction_hash,
            log_index,
            data
        FROM `bigquery-public-data.crypto_ethereum.logs`
        WHERE address = '{UNISWAP_V2_ETH_USDC_POOL}'
          AND topics[SAFE_OFFSET(0)] = '{SYNC_EVENT_TOPIC}'
          AND DATE(block_timestamp) BETWEEN '{DATE_START}' AND '{DATE_END}'
        ORDER BY block_number, log_index
    """
    logger.info("Fetching Uniswap V2 Sync events …")
    df = client.query(query).to_dataframe()
    logger.info("Fetched %d Uniswap Sync rows.", len(df))

    if df.empty:
        logger.warning("No Uniswap Sync events returned – check date range or address.")
        return df

    df = _decode_sync_events(df)
    return df


def _decode_sync_events(df: pd.DataFrame) -> pd.DataFrame:
    """Decode the Sync event data column into reserve0, reserve1, uniswap_price."""
    raw = df["data"].str.replace("0x", "", regex=False)

    # First 64 hex chars → reserve0 (USDC, 6 decimals)
    df["reserve0"] = raw.str[:64].apply(int, base=16) / USDC_DECIMALS
    # Next 64 hex chars → reserve1 (WETH, 18 decimals)
    df["reserve1"] = raw.str[64:128].apply(int, base=16) / WETH_DECIMALS
    # Price of ETH in USD from the pool
    df["uniswap_price"] = df["reserve0"] / df["reserve1"]

    logger.info(
        "Decoded reserves – price range: $%.2f – $%.2f",
        df["uniswap_price"].min(),
        df["uniswap_price"].max(),
    )
    return df


# ── Step 2: Chainlink Oracle Prices ───────────────────────────────────────────
def fetch_chainlink_prices(client: bigquery.Client) -> pd.DataFrame:
    """Fetch AnswerUpdated events from the Chainlink ETH/USD proxy."""
    query = f"""
        SELECT
            block_number,
            block_timestamp,
            data
        FROM `bigquery-public-data.crypto_ethereum.logs`
        WHERE address = '{CHAINLINK_ETH_USD_PROXY}'
          AND topics[SAFE_OFFSET(0)] = '{ANSWER_UPDATED_TOPIC}'
          AND DATE(block_timestamp) BETWEEN '{DATE_START}' AND '{DATE_END}'
        ORDER BY block_number
    """
    logger.info("Fetching Chainlink AnswerUpdated events …")
    df = client.query(query).to_dataframe()
    logger.info("Fetched %d Chainlink rows.", len(df))

    if df.empty:
        logger.warning("No Chainlink events returned.")
        return df

    raw = df["data"].str.replace("0x", "", regex=False)
    # The first 32-byte word in data is the new answer (price)
    df["chainlink_price"] = raw.str[:64].apply(int, base=16) / CHAINLINK_DECIMALS

    logger.info(
        "Chainlink price range: $%.2f – $%.2f",
        df["chainlink_price"].min(),
        df["chainlink_price"].max(),
    )

    df = df.rename(columns={"block_timestamp": "chainlink_timestamp"})
    return df[["block_number", "chainlink_timestamp", "chainlink_price"]]


# ── Step 3: Gas Prices ────────────────────────────────────────────────────────
def fetch_gas_prices(client: bigquery.Client) -> pd.DataFrame:
    """Fetch base_fee_per_gas for blocks in the target timeframe."""
    query = f"""
        SELECT
            number          AS block_number,
            timestamp       AS block_timestamp,
            base_fee_per_gas
        FROM `bigquery-public-data.crypto_ethereum.blocks`
        WHERE DATE(timestamp) BETWEEN '{DATE_START}' AND '{DATE_END}'
    """
    logger.info("Fetching gas prices …")
    df = client.query(query).to_dataframe()
    logger.info("Fetched %d block rows.", len(df))

    if df.empty:
        logger.warning("No block data returned.")
        return df

    # Convert Wei → Gwei
    df["base_fee_gwei"] = df["base_fee_per_gas"].astype(float) / WEI_TO_GWEI
    df = df.drop(columns=["base_fee_per_gas", "block_timestamp"])
    return df


# ── Step 4: Data Merging ─────────────────────────────────────────────────────
def merge_datasets(
    uniswap_df: pd.DataFrame,
    chainlink_df: pd.DataFrame,
    gas_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge all three datasets with look-ahead bias prevention."""
    # 4a. Exact merge with gas on block_number
    logger.info("Merging Uniswap ↔ Gas on block_number …")
    merged = pd.merge(uniswap_df, gas_df, on="block_number", how="left")

    # 4b. Time-series merge with Chainlink (backward only – no look-ahead)
    logger.info("Merging Uniswap ↔ Chainlink via merge_asof (backward) …")
    merged = merged.sort_values("block_timestamp").reset_index(drop=True)

    chainlink_sorted = (
        chainlink_df
        .sort_values("chainlink_timestamp")
        .reset_index(drop=True)
    )

    merged = pd.merge_asof(
        merged,
        chainlink_sorted[["chainlink_timestamp", "chainlink_price"]],
        left_on="block_timestamp",
        right_on="chainlink_timestamp",
        direction="backward",
    )

    logger.info("Merged dataset: %d rows × %d cols.", *merged.shape)
    return merged


# ── Step 5: Feature Engineering ──────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create whale-impact features and the target variable."""

    # ── Trade size / liquidity shift ──
    df["delta_reserve0"] = df["reserve0"].diff()
    df["delta_reserve1"] = df["reserve1"].diff()

    # ── Price impact of the latest trade ──
    df["price_impact_pct"] = df["uniswap_price"].pct_change() * 100

    # ── Arbitrage gap vs. Chainlink ──
    df["arb_gap"] = df["chainlink_price"] - df["uniswap_price"]
    df["arb_gap_pct"] = (df["arb_gap"] / df["chainlink_price"]) * 100

    # ── Rolling whale features ──
    df["abs_delta_reserve0"] = df["delta_reserve0"].abs()
    df["abs_delta_reserve1"] = df["delta_reserve1"].abs()

    for window in [5, 20]:
        df[f"rolling_mean_abs_dr0_{window}"] = (
            df["abs_delta_reserve0"].rolling(window, min_periods=1).mean()
        )
        df[f"rolling_mean_abs_dr1_{window}"] = (
            df["abs_delta_reserve1"].rolling(window, min_periods=1).mean()
        )
        df[f"rolling_std_price_{window}"] = (
            df["uniswap_price"].rolling(window, min_periods=1).std()
        )

    # ── Estimated transaction cost (in USD) ──
    # cost = gas_units × base_fee(Gwei) × 10^-9 × ETH_price
    df["est_tx_cost_usd"] = (
        ESTIMATED_GAS_UNITS
        * df["base_fee_gwei"]
        * 1e-9
        * df["uniswap_price"]
    )

    # ── Uniswap fee cost (0.3% of trade notional) ──
    # Approximate notional as abs(delta_reserve0) (USD side)
    df["uniswap_fee_cost"] = df["abs_delta_reserve0"] * UNISWAP_FEE_RATE

    # ── Total cost ──
    df["total_cost"] = df["est_tx_cost_usd"] + df["uniswap_fee_cost"]

    # ── Target variable: is_profitable ──
    df["is_profitable"] = (df["arb_gap"].abs() > df["total_cost"]).astype(int)

    # ── Cleanup ──
    df = df.drop(columns=["data", "abs_delta_reserve0", "abs_delta_reserve1"], errors="ignore")
    df = df.sort_values("block_timestamp").reset_index(drop=True)

    # Drop rows where diff-based features are NaN (first row)
    df = df.dropna(subset=["delta_reserve0"]).reset_index(drop=True)

    logger.info(
        "Feature engineering complete – %d rows, target balance: %s",
        len(df),
        df["is_profitable"].value_counts().to_dict(),
    )
    return df


# ── Orchestrator ─────────────────────────────────────────────────────────────
def build_dataset(output_path: str = PARQUET_OUTPUT) -> pd.DataFrame:
    """End-to-end pipeline: fetch → decode → merge → features → save."""
    client = _get_bq_client()

    uniswap_df = fetch_uniswap_sync_events(client)
    chainlink_df = fetch_chainlink_prices(client)
    gas_df = fetch_gas_prices(client)

    for name, frame in [("Uniswap", uniswap_df), ("Chainlink", chainlink_df), ("Gas", gas_df)]:
        if frame.empty:
            raise RuntimeError(f"{name} query returned no data. Cannot proceed.")

    merged = merge_datasets(uniswap_df, chainlink_df, gas_df)
    featured = engineer_features(merged)

    featured.to_parquet(output_path, index=False, engine="pyarrow")
    logger.info("Saved training data → %s  (%d rows)", output_path, len(featured))
    return featured


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    )
    build_dataset()
