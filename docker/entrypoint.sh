#!/usr/bin/env bash
# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Container entrypoint: builds the matching extension into the mounted repo
# on first use (or when NANOQUANT_FORCE_BUILD=1), then hands over to CMD.
#
#  EXT_KIND=cuda -> compile_kernel.sh  (untouched CUDA sources)
#  EXT_KIND=cpu  -> avx2/setup.py      (new AVX2 sources; optional at first —
#                                        missing setup.py only warns, the
#                                        phase tests skip with clear reasons)
set -e

cd /repo/src/nanoquant/kernel

so_present() {
    ls binary_kernels*.so >/dev/null 2>&1
}

case "${EXT_KIND:-cpu}" in
    cuda)
        if ! so_present || [ "${NANOQUANT_FORCE_BUILD:-0}" = "1" ]; then
            echo "[entrypoint] building CUDA extension (gold)..."
            bash compile_kernel.sh
        else
            echo "[entrypoint] CUDA extension already built."
        fi
        ;;
    cpu)
        if [ -f avx2/setup.py ]; then
            if ! so_present || [ "${NANOQUANT_FORCE_BUILD:-0}" = "1" ]; then
                echo "[entrypoint] building AVX2 extension..."
                (cd avx2 && python setup.py build_ext --inplace)
                cp avx2/binary_kernels*.so .
            else
                echo "[entrypoint] AVX2 extension already built."
            fi
        else
            echo "[entrypoint] WARNING: src/nanoquant/kernel/avx2/setup.py not"
            echo "             present yet — kernel tests will skip until the"
            echo "             AVX2 extension (Phase 0 deliverable) is written."
        fi
        ;;
    *)
        echo "[entrypoint] unknown EXT_KIND '${EXT_KIND}'" >&2
        exit 1
        ;;
esac

exec "$@"
