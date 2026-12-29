#!/usr/bin/env bash
# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Generate golden test cases with the untouched CUDA kernels (run once).
# Usage: bash docker/scripts/generate_goldens.sh
set -e
cd "$(dirname "$0")/../.."
docker compose -f docker/docker-compose.yml run --rm gold \
    python tests/avx2/goldens/generate.py
