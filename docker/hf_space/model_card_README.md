---
license: other
base_model: google/gemma-3-1b-it
tags:
- quantization
- 1-bit
- nanoquant
- low-rank
- cpu
- avx2
- gemma
- gemma3
library_name: custom
pipeline_tag: text-generation
---

# NanoQuant — Gemma 3 1B (1-bit, CPU-runnable)

A **1-bit quantized** [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it)
compressed with the **NanoQuant** pipeline: every linear layer is factorized into a
chain of two ±1 (binary) matrices with magnitudes carried by per-element scale
vectors, so each weight is a **single sign bit**.

- Original model: ~2.5 GB (bf16) → **checkpoint: 690 MB** (incl. bf16 embeddings)
- Quantized linears: 182 layers (26 blocks × q/k/v/o/gate/up/down)
- **Runs on a CPU with AVX2 — no GPU required** (validated on a 2013 4-core
  i7-4770 at ~3 tok/s decode, including the fp32 attention core)

## How the format works

Each quantized linear replaces `W (out × in)` with:

```
stage 1:  interm[r] = scale_mid[r] * Σ_k  s_pre[k] * sign(V[r,k]) * x[k]
stage 2:  y[m]      = scale_post[m] * Σ_r  sign(U[m,r]) * interm[r]
```

where `V (rank × in)` and `U (out × rank)` are **pure sign matrices** (one bit per
weight, packed 32-per-int32), and all magnitude lives in three vectors:
`scale_pre (in)`, `scale_mid (rank)`, `scale_post (out)`.

- `model.safetensors` stores the *packed* weights (`*_packed` bit tensors +
  `*_shape` metadata), the three scale vectors per layer, and the untouched
  bf16 embeddings/layernorms.
- The **unpack cache** + loader in NanoQuant restores these into
  `NanoQuantLinear` modules (see *Files* below).

## How it was made (this checkpoint)

| Stage | Setting |
|---|---|
| Calibration | **RazorCal** (`Nickyang/RazorCal`, 2,048 chat samples across 7 domains), rendered through Gemma's chat template |
| Importance | online cumulative preconditioning, 2,048 samples, seqlen 2048 |
| Factorization | ADMM (`admm_type: nanoquant`), 400 outer × 5 inner iterations, `linear` ρ scheduler, rank 1024 |
| Block tuning | smoke: **1 epoch** (non-factorized + factorized) |
| Model KD | smoke: **1 epoch**, on-the-fly teacher logits (fp model forward KL) |

This is a **smoke-grade** checkpoint: the pipeline is fully exercised end to
end, but only one tuning epoch. Text quality shows characteristic 1-bit
degeneration (repetition loops under greedy decoding); sampling with
`temperature ≈ 0.8`, `top_p ≈ 0.9`, `repetition_penalty ≈ 1.1` is recommended.
For research-grade quality, rerun the pipeline with full tuning defaults
(8 epochs each) — the codebase supports incremental checkpointing for long runs.

## Files

| File | Purpose |
|---|---|
| `model.safetensors` | packed binary weights + scales + embeddings (690 MB) |
| `nanoquant_config.json` | quantization configuration |
| `base_model.json` | original model id |
| `tokenizer.*` | Gemma tokenizer (gated upstream — the tokenizer itself is redistributed here for convenience) |

The `safetensors` metadata records duplicate-dropped keys (tied weights) per
the [official conversion script](https://github.com/safetensors/safetensors/blob/main/bindings/python/convert.py).

## Running it (CPU, AVX2)

Requires: PyTorch ≥ 2.6 (CPU), `transformers`, `accelerate`, `huggingface_hub`,
`safetensors`, and the **NanoQuant AVX2 extension** (`binary_kernels`) — the
C++ sources live in the [NanoQuant repo](https://github.com/) under
`src/nanoquant/kernel/avx2` and build with:

```bash
cd src/nanoquant/kernel/avx2
python setup.py build_ext --inplace   # gcc: -mavx2 -mfma -mf16c -mbmi2
```

Minimal Python:

```python
import sys, torch
sys.path[:0] = ["<repo>/src", "<repo>/src/nanoquant/kernel"]
import binary_kernels  # registers CPU dispatch for binary_kernels:: ops

from nanoquant.utils.load_utils import load_compressed_model, load_tokenizer

model = load_compressed_model(
    model_name_or_path="google/gemma-3-1b-it",          # config source
    checkpoint_path="model.safetensors",                # this repo's file
    seqlen=2048, device="cpu", dtype=torch.bfloat16,
)

# wire the AVX2 kernels into all quantized layers
for module in model.modules():
    if type(module).__name__ == "NanoQuantLinear":
        module._prepare_kernel(kernel_type="gemv", dtype=torch.bfloat16)

tok = load_tokenizer("google/gemma-3-1b-it")            # gated: needs HF access
ids = tok.apply_chat_template(
    [{"role": "user", "content": "Why is the sky blue?"}],
    add_generation_prompt=True, tokenize=False)
ids = tok(ids, add_special_tokens=False, return_tensors="pt").input_ids

with torch.no_grad():
    out = model.generate(ids, max_new_tokens=128, do_sample=True,
                         temperature=0.8, top_p=0.9, repetition_penalty=1.1)
print(tok.decode(out[0], skip_special_tokens=True))
```

Note: `model.safetensors` is the *packed* binary format, not a plain
transformers state dict — it needs the NanoQuant loader above. Alternatively,
there's a turnkey **chat Space** built on this checkpoint:
[pranavupadhyaya52/nanoquant-gemma-cpu](https://huggingface.co/spaces/pranavupadhyaya52/nanoquant-gemma-cpu).

## Numerics & verification

The CPU kernels are **bitwise-verified against the reference CUDA kernels**:
the port test suite covers scalar-vs-SIMD bitwise differentials, cross-thread
invariance (bitwise), CUDA golden parity, ~1,500 fuzz cases, and end-to-end
integration — the CUDA sources were untouched throughout. Accumulation is
fp32 (GEMM path) with CUDA-mirrored clamping semantics; the attention core
runs in fp32.

## Intended use & limitations

- **Use**: research on ultra-low-bit LLM quantization, edge/CPU inference
  experiments, and as a reference artifact of the NanoQuant pipeline.
- **Not for**: production assistant deployment at this tuning level; the
  smoke tuning means noticeably degraded fluency vs the base model.
- Gemma's original license and use restrictions apply downstream (gated
  base model).
- Calibration overlap with evaluation data was not audited (RazorCal is a
  calibration corpus, not a benchmark).

## Citation

If you use NanoQuant, please cite the original NanoQuant paper and the RAZOR
corpus paper (RazorCal):

```bibtex
@misc{nanoquant2026,
  title  = {NanoQuant: Efficient Sub-1-Bit Quantization of Large Language Models},
  author = {Samsung Electronics Co., Ltd.},
  year   = {2026},
  url    = {https://github.com/}
}

@misc{razor2026,
  title  = {RAZOR: Pruning Replaceable Experts in LLMs},
  author = {Song, Mingyang and Zheng, Mao},
  year   = {2026},
  eprint = {2609.30465},
  archivePrefix = {arXiv}
}
```
