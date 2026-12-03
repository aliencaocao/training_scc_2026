#!/bin/bash
# Run MLPerf's official compliance linter over a run's MLPerf log.
#
# Usage: scripts/check_compliance.sh <result.txt> [ruleset]
#        scripts/check_compliance.sh results/student_system/llama2_70b_lora/result_0.txt
#
# Ruleset defaults to 6.0.0, which is what the SCC26 deck's own package_checker
# and rcp_checker invocations pin. 6.1.0 uses an identical
# closed_llama2_70b_lora.yaml but additionally requires the nine run-config
# keys in common.yaml (the precision/parallelism/micro_batch_size/config_filename
# set), so passing both keeps a v6.1 submission open at no cost.
#
# This checks ONE log. A submission also needs rcp_checker (convergence
# credibility across all 10 runs) and package_checker (counts, seeds, system
# JSON) -- see README.md for those invocations.
#
# The linter cannot run from the training venv: the mlperf-logging pinned there
# is the *emitter*, deliberately held at a release tag, while the checker half
# moves faster and is what we want to be judged by. So this keeps
# a separate, tiny venv holding mlcommons/logging @ master, created on first use
# under $COMPLIANCE_VENV (default: next to $BUILD_DIR, which defaults to
# $WORK_ROOT/build; both come from configs/site.env).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="${1:?usage: scripts/check_compliance.sh <mlperf log> [ruleset]}"
RULESET="${2:-6.0.0}"

# shellcheck source=/dev/null
[ -f "$ROOT/configs/site.env" ] && . "$ROOT/configs/site.env"
BUILD_DIR="${BUILD_DIR:-${WORK_ROOT:?set WORK_ROOT in configs/site.env}/build}"
COMPLIANCE_VENV="${COMPLIANCE_VENV:-$(dirname "$BUILD_DIR")/mlperf-logging-venv}"

if [ ! -x "$COMPLIANCE_VENV/bin/python" ]; then
  echo "Creating compliance venv at $COMPLIANCE_VENV" >&2
  uv venv --python 3.12 "$COMPLIANCE_VENV" >&2
  uv pip install --python "$COMPLIANCE_VENV/bin/python" \
    "git+https://github.com/mlcommons/logging.git" >&2
fi

exec "$COMPLIANCE_VENV/bin/python" -m mlperf_logging.compliance_checker \
  --usage training --ruleset "$RULESET" "$LOG"
