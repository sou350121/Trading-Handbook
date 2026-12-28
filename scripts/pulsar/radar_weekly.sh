#!/bin/bash
set -euo pipefail
cd /home/claudeuser/trading-handbook-work
export TRADING_DEEPSEEK_MODEL=deepseek-flash
export TRADING_DEEPSEEK_REPAIR_MODEL=deepseek-flash
exec /usr/bin/python3.11 scripts/pulsar/run_pipeline.py --job weekly --publish --allow-verified-partial
