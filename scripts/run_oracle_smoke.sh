#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

JOB_NAME="oracle_smoke_$(date +%Y%m%d_%H%M%S)"

echo "[oracle_smoke] Running Harbor Oracle smoke test across all tasks/ (job=$JOB_NAME)..."
uv run python scripts/run_bench.py run \
  --agent oracle \
  --tasks-dir tasks \
  --n-concurrent 1 \
  --job-name "$JOB_NAME"

SUMMARY_JSON="jobs/${JOB_NAME}/summary.json"
echo "[oracle_smoke] Verifying all Oracle trials passed L1 gate..."
uv run python - "$SUMMARY_JSON" <<'PYEOF'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
lb = summary.get("leaderboard", [])
assert lb, "Empty leaderboard in summary.json"
row = lb[0]
print(json.dumps(row, indent=2))
assert row["n_trials"] >= 3, f"Expected >= 3 Oracle trials, got {row['n_trials']}"
assert row["l1_pass_rate"] == 1.0, f"Oracle L1 pass rate < 100%: {row['l1_pass_rate']}"
assert row["mean_reward"] >= 0.70, f"Oracle mean reward too low: {row['mean_reward']}"
print("[oracle_smoke] ALL 3 MVP ORACLE SMOKE CHECKS PASSED!")
PYEOF
