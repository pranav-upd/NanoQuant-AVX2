# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
#
# Builds the CPU (AVX2) variant of the binary_kernels extension.
#
# Usage (matches compile_kernel.sh in the parent directory):
#   cd src/nanoquant/kernel/avx2
#   python setup.py build_ext --inplace
#
# The produced binary_kernels*.so must be importable as `binary_kernels`;
# docker/entrypoint.sh copies it next to the CUDA extension location.

import platform
import sys

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

if sys.platform == "win32":
    cxx_args = ["/O2", "/std:c++20", "/arch:AVX2", "/EHsc"]
else:
    cxx_args = [
        "-O3", "-std=c++20",
        "-mavx2", "-mfma", "-mf16c", "-mbmi2",
        # keep the scalar fallback genuinely scalar: no auto-vectorization,
        # so it cannot drift from the hand-scheduled SIMD path
        "-fno-tree-vectorize", "-fno-tree-slp-vectorize",
    ]

setup(
    name="binary_kernels",
    ext_modules=[
        CppExtension(
            name="binary_kernels",
            sources=[
                "avx2_ops.cpp",
                "gemv_avx2.cpp",
                "marlin_avx2.cpp",
            ],
            extra_compile_args=cxx_args,
        ),
    ],
    options={"build_ext": {"parallel": 16}},
    cmdclass={"build_ext": BuildExtension},
)
