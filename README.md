<h1>NanoQuant: Efficient Sub-1-Bit Quantization<br>of Large Language Models</h1>
<h4>Authors: <a href="mailto:c42.hyochan@samsung.com">Hyochan Chong</a><sup>*</sup>, <a href="mailto:dongkyu.k@samsung.com">Dongkyu Kim</a><sup>*,&dagger;</sup>, <a href="mailto:c046385.kim@samsung.com">Changdong Kim</a>, <a href="mailto:manner.choi@samsung.com">Minseop Choi</a></h4>
<p><sup>*</sup>Equal Contribution, <sup>&dagger;</sup>Corresponding Author</p>

---

[![arXiv](https://img.shields.io/badge/arXiv-2602.06694-b31b1b.svg)](https://arxiv.org/abs/2602.06694)
[![Hugging Face – paper](https://img.shields.io/badge/Hugging%20Face-Paper-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/papers/2602.06694)
[![ICML](https://img.shields.io/badge/ICML-2026-blue.svg)](https://icml.cc/virtual/2026/poster/61392)


**NanoQuant** is a **post-training quantization** algorithm that enables **sub-1-bit** LLM weight quantization.

<div align="center">
<img src="media/ppl_bpw.png" width="600">
</div>

---

## Abstract

> **NanoQuant** is a state-of-the-art post-training quantization method that can compress LLMs to **sub-1-bit levels**. It introduces a novel non-factored/factored decomposition of weight matrices which, combined with learnable mixture-of-rank binary bases, achieves extreme compression while preserving model accuracy. By iteratively optimizing bases via ADMM and compensating per-layer quantization error, NanoQuant enables up to **over 3x faster decoding** and **10x smaller memory footprints**, pushing the frontier of practical ultra-low-bit LLM deployment.

---

## Key Features

### Method & Efficiency
* **Sub-1-bit Compression:** Pushes quantization below 1 bit per weight via mixture-of-rank binary bases.
* **Post-Training Quantization (PTQ):** No retraining required; calibration-only compression.
* **State-of-the-art Decoding Speed:** Up to **3x faster** inference via optimized binary GEMV/GEMM kernels.
* **Extreme Memory Reduction:** Up to **10x smaller** model footprints compared to FP16.

### Supported Models
The codebase currently supports the following architectures:
* **OPT**
* **Llama** (Llama-1, Llama-2, Llama-3)
* **Qwen** (Qwen-2.5, Qwen-3)
* **Gemma** (Gemma-2, Gemma-3)
* **Rnj-1**

### Custom GPU Kernels
* **GEMM (prefill):** CUDA
* **GEMV (decode):** CUDA

---

## AVX2 CPU Kernels

NanoQuant's kernels also run **entirely on CPU** with Intel AVX2 — no GPU, no CUDA
toolkit, no runtime dependency beyond PyTorch. The implementation lives in
`src/nanoquant/kernel/avx2/` and registers CPU dispatch impls for the same
`binary_kernels::` ops the CUDA backend uses, so tensors dispatch per-device
automatically (CUDA tensors → CUDA kernels, CPU tensors → AVX2 kernels).

### What runs where

| Inference phase | CUDA path | AVX2 path |
|---|---|---|
| Decode / generation (`gemv`) | `cuda/gemv_kernel.cu` | `avx2/gemv_avx2.cpp` |
| Prefill (`marlin` GEMM) | `cuda/gemm_kernel.cu` (Marlin) | `avx2/marlin_avx2.cpp` |

### How it works

The quantized math is *sign-matmul*: every weight is one bit, and
"dequantization" is an XOR of the packed sign bits into a float operand's
sign bits — no multiply is ever performed by the weight. The kernels exploit
this directly:

* **Sign expansion via a 256-entry LUT** of per-lane sign-bit masks
  (`0x80000000`), XORed into the activation/accumulator vectors with
  `_mm256_xor_si256` (a single `_pext_u32` BMI2 instruction gathers each row's
  8 sign bits, with a pre-permuted LUT absorbing `pext`'s bit ordering).
* **Row-blocking + operand hoisting** — the K-group loop is outermost and the
  fp32 operand (`scale_g ⊙ x` in stage 1, `interm` in stage 2) is hoisted once
  per K-group and shared across a block of 64 output rows (GEMV) / 12
  register-resident accumulators (GEMM), eliminating redundant loads and
  keeping 12 of AVX2's 16 ymm registers busy as accumulators.
* **fp32 accumulation** with CUDA-mirrored clamping semantics
  (`±64504` on the GEMV narrow, `±65504` on the GEMM narrow); the attention
  core can run in fp32 (torch CPU SDPA is fastest there).
* **Scalar fallback**: `NANOQUANT_CPU_FORCE_SCALAR=1` forces a lane-by-lane
  version of the identical algorithm — bitwise-equal to the SIMD path, which
  is exactly what the test suite asserts.
* The Marlin-packed bit layout (CUDA tile permutation + permuted scales) is
  consumed directly: a validated inverse permutation decodes packed weights
  once per weight tensor (content-hash verified cache), so both backends read
  the same checkpoint format.

### Build

```bash
# Linux (gcc/clang) — or use the Docker image (docker/Dockerfile.avx2)
cd src/nanoquant/kernel/avx2
python setup.py build_ext --inplace

# Windows (MSVC Build Tools 2022)
cl /O2 /std:c++20 /arch:AVX2 ...
```

Requires an AVX2 + FMA + F16C + BMI2 CPU (Intel Haswell 2013 or later, AMD
Zen or later).

### Verified parity

The port is held to the CUDA kernels as the gold reference — the CUDA sources
are untouched (a sha256 manifest enforces this) and a 6-phase test suite
(`tests/avx2/`, 142 tests) asserts:

* scalar-vs-SIMD **bitwise** equality, and bitwise invariance across
  `OMP_NUM_THREADS`
* packing-contract spike tests (exact bit positions of both packed layouts)
* fp64-oracle sweeps, shape sweeps, ~1,500 fuzz cases, CUDA golden parity
* end-to-end `NanoQuantLinear` integration, safetensors loading, and
  state-dict round-trips

### End-to-end demo

A quantized **Gemma-3-1B-it** checkpoint (calibrated on the
[RazorCal](https://huggingface.co/datasets/Nickyang/RazorCal) corpus) and a
turnkey chat Space run on free 2-vCPU CPU-only hardware:

* Checkpoint: [pranavupadhyaya52/gemma-3.2-1b-nanoquant](https://huggingface.co/pranavupadhyaya52/gemma-3.2-1b-nanoquant)
* Chat demo: [pranavupadhyaya52/nanoquant-gemma-cpu](https://huggingface.co/spaces/pranavupadhyaya52/nanoquant-gemma-cpu)

Measured on a 4-core Haswell desktop (i7-4770, DDR3): decode 0.67 → **2.96
tok/s** (GEMV path, 4.4×) and **0.21 → 1.86 tok/s** (GEMM path, 8.9×) through
row-blocking, operand hoisting, BMI2 bit-gathering, register-blocked
accumulators, and a per-weights unpack cache — all bitwise-verified.

---

## 📦 Installation

```bash
# create conda environment
conda create -n nanoquant python=3.12 -y
conda activate nanoquant

# Install dependencies
pip install .

# Compile CUDA kernels
cd src/nanoquant/kernel
bash compile_kernel.sh
```

---

## 🎯 Usage

### Basic Quantization

Compress a model using the main NanoQuant script. Below is an example for Llama-2-7b:

```bash
python -m nanoquant.main \
    --model_id meta-llama/Llama-2-7b-hf/ \
    --qmodel_path "Llama-2-7b-hf-1bit.pt" \
    --num_calib_samples 128 \
    --nonfact_epochs 8 \
    --fact_epochs 8 \
    --admm_outer_iters 400 \
    --ppl_task "wikitext2"
```

### Very Large Models (>70B)

For models that may not fit in CPU memory, use `--device_map auto` to enable GPU+CPU offloading:

```bash
python -m nanoquant.main \
    --model_id meta-llama/Llama-3-70B-Instruct \
    --device_map auto \
    --num_calib_samples 128 \
    --nonfact_epochs 8 \
    --fact_epochs 8 \
    --admm_outer_iters 400 \
    --ppl_task "wikitext2"
```

### Kernel Benchmarking

Run custom CUDA kernels for GEMV and GEMM decode-stage benchmarking. Save a 1-bit model (e.g., `Llama-3.2-1B-NQ-1bit.pt`) in the repo root, then:

```bash
# Run benchmark
cd src/nanoquant/kernel
bash bench_decode.sh
```

---

## Results

### Pareto Accuracy

We compare results across pretrained models in the Qwen3 family (0.6B, 1.7B, 4B, 8B, 14B):

<div align="center">
<img src="media/qwen3_pareto.png" width="600">
</div>

## GPU Kernel Performance

NanoQuant implements matmul-free GEMV kernels that do not require NVIDIA Tensor Cores. All tests are conducted with 128 input tokens.

### NanoQuant vs <a href="https://github.com/dropbox/gemlite">GemLite</a>

NanoQuant GEMV kernels outperform state-of-the-art binary Triton kernels from GemLite.

<div align="center">
<img src="media/h100_qwen3_gemlite_gemv.png" width="600">
</div>

### NanoQuant vs. Vector Quantization

NanoQuant GEMV kernels also outperform vector quantization kernels in both speed and memory efficiency.

<div align="center">
<img src="media/h100_gemv_nq_vs_vq.png" width="600">
</div>

---

## Citation

If you find NanoQuant useful or relevant to your research, please kindly cite our paper:

```bibtex
@article{chong2026nanoquant,
  title={NanoQuant: Efficient Sub-1-Bit Quantization of Large Language Models},
  author={Chong, Hyochan and Kim, Dongkyu and Kim, Changdong and Choi, Minseop},
  journal={arXiv preprint arXiv:2602.06694},
  year={2026}
}
```

## License

This project is licensed under the [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) license.
