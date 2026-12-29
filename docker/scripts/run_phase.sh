#!/usr/bin/env bash
# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Run a phase (or any pytest selection) in the AVX2 container.
#
# Usage:
#   bash docker/scripts/run_phase.sh                 # all runnable phases
#   bash docker/scripts/run_phase.sh -m phase2       # one phase
#   bash docker/scripts/run_phase.sh -m "phase3 or phase4" -v
#   bash docker/scripts/run_phase.sh --service gold -m gpu   # CUDA regression
set -e
cd "$(dirname "$0")/../.."

SERVICE="avx2"
if [ "$1" = "--service" ]; then
    SERVICE="$2"; shift 2
fi

docker compose -f docker/docker-compose.yml run --rm "$SERVICE" \
    python -m pytest tests/avx2 "$@"
