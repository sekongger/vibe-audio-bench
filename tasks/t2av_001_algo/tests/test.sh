#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python /tests/test_outputs.py
