#!/usr/bin/env bash
# Downloads the public datasets used by the public-data benchmarks into benchmarks/data/.
# Raw data is not committed to git.
# Run from the repository root: bash benchmarks/download_data.sh
set -euo pipefail
cd "$(dirname "$0")" && mkdir -p data && cd data
curl -sSL -o sdn.csv https://www.treasury.gov/ofac/downloads/sdn.csv
curl -sSL -o alt.csv https://www.treasury.gov/ofac/downloads/alt.csv
curl -sSL -A "GuardSuite benchmark" -o sec_tickers.json https://www.sec.gov/files/company_tickers.json
curl -sSL -o yellow_tripdata_2025-01.parquet https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet
curl -sSL -o paysim.csv https://huggingface.co/datasets/theman10/paysim/resolve/main/paysim.csv
ls -la
