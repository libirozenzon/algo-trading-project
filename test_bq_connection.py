"""Quick smoke test: verify BigQuery authentication and data access."""

import os
from google.cloud import bigquery

creds = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
print(f"GOOGLE_APPLICATION_CREDENTIALS = {creds or '(not set – using Application Default Credentials)'}")

client = bigquery.Client()
print(f"✅ Authenticated as project: {client.project}")

# Fetch 5 rows from the Uniswap logs table
query = """
    SELECT block_number, block_timestamp, data
    FROM `bigquery-public-data.crypto_ethereum.logs`
    WHERE address = '0xb4e16d0168e52d35cacd2c6185b44281ec28c9dc'
      AND topics[SAFE_OFFSET(0)] = '0x1c411e9a96e071241c2f21f7726b17ae89e3cab4c78be50e062b03a9fffbbad1'
      AND DATE(block_timestamp) BETWEEN '2025-12-01' AND '2026-03-31'
    ORDER BY block_number
    LIMIT 5
"""
print("Running test query (5 rows) …")
df = client.query(query).to_dataframe()
print(f"✅ Got {len(df)} rows")
print(df.to_string(index=False))
