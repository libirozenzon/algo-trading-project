"""
Main entry point: run the full data pipeline then the ML pipeline.

Usage:
    # Set your GCP service-account key
    export GOOGLE_APPLICATION_CREDENTIALS=/path/to/key.json

    # Run everything
    python main.py

    # Run only the ML step (if training_data.parquet already exists)
    python main.py --ml-only
"""

import argparse
import logging
import sys

from data_pipeline import build_dataset, PARQUET_OUTPUT
from ml_pipeline import run_ml_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="DeFi Whale-Arbitrage: data fetch → feature engineering → ML"
    )
    parser.add_argument(
        "--ml-only",
        action="store_true",
        help="Skip data fetching; load existing training_data.parquet directly.",
    )
    parser.add_argument(
        "--output",
        default=PARQUET_OUTPUT,
        help="Path for the parquet file (default: %(default)s).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    )

    if not args.ml_only:
        logging.info("═══ Stage 1: Data Pipeline ═══")
        build_dataset(output_path=args.output)

    logging.info("═══ Stage 2: ML Pipeline ═══")
    run_ml_pipeline(parquet_path=args.output)


if __name__ == "__main__":
    main()
