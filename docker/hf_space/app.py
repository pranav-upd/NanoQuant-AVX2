# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Streamlit chat for NanoQuant on HF Spaces (docker SDK, CPU).

The checkpoint (model.safetensors) is downloaded once from the model repo;
the tokenizer comes from the gated Gemma repo (needs the HF_TOKEN Space
secret, set in Space settings or via HfApi.add_space_secret).
"""

import os
import sys
import time
from pathlib import Path

import streamlit as st

MODEL_REPO = os.environ.get("NANOQUANT_MODEL_REPO",
                            "pranavupadhyaya52/gemma-3.2-1b-nanoquant")
BASE_MODEL_ID = os.environ.get("NANOQUANT_BASE_MODEL", "google/gemma-3-1b-it")
KERNEL_TYPE = os.environ.get("NANOQUANT_KERNEL_TYPE", "gemv")
MAX_CTX = int(os.environ.get("NANOQUANT_MAX_CTX", "1024"))

_APP_DIR = Path(__file__).resolve().parent
_SRC = _APP_DIR / "src"
for _p in (str(_SRC), str(_SRC / "nanoquant" / "kernel")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


@st.cache_resource(show_spinner="Downloading checkpoint + loading AVX2 kernels...")
def get_engine():
    import torch

    import binary_kernels  # noqa: F401  (registers the CPU impls)

    def _enable_fp32_attention():
        """Run the SDPA attention core in fp32 (no quantized weights
        involved; torch's CPU fp32 kernels are the fast ones)."""
        orig_sdpa = torch.nn.functional.scaled_dot_product_attention

        def fp32_sdpa(query, key, value, attn_mask=None, *args, **kwargs):
            if query.dtype in (torch.bfloat16, torch.float16):
                if attn_mask is not None and attn_mask.is_floating_point():
                    attn_mask = attn_mask.to(query.dtype).float()
                out = orig_sdpa(query.float(), key.float(), value.float(),
                                attn_mask=attn_mask, *args, **kwargs)
                return out.to(query.dtype)
            return orig_sdpa(query, key, value, attn_mask=attn_mask,
                             *args, **kwargs)

        torch.nn.functional.scaled_dot_product_attention = fp32_sdpa

    torch.manual_seed(0)
    _enable_fp32_attention()

    from huggingface_hub import hf_hub_download
    from nanoquant.utils.load_utils import (load_compressed_model,
                                            load_tokenizer)

    t0 = time.time()
    ckpt = hf_hub_download(repo_id=MODEL_REPO, filename="model.safetensors")
    print(f"[space] checkpoint downloaded in {time.time() - t0:.1f}s",
          flush=True)

    model = load_compressed_model(
        model_name_or_path=BASE_MODEL_ID,
        checkpoint_path=ckpt,
        seqlen=2048,
        device="cpu",
        dtype=torch.bfloat16,
    )
    n_layers = 0
    for module in model.modules():
        if type(module).__name__ == "NanoQuantLinear":
            module._prepare_kernel(kernel_type=KERNEL_TYPE,
                                   dtype=torch.bfloat16)
            n_layers += 1
    tokenizer = load_tokenizer(BASE_MODEL_ID)
    print(f"[space] {n_layers} layers prepared ({KERNEL_TYPE}/AVX2) "
          f"in {time.time() - t0:.1f}s", flush=True)
    return model, tokenizer, n_layers


def _history_ids(tokenizer, history, max_ctx_tokens):
    """history: list of {"role": "user"|"assistant", "content": str}.
    Sliding-window truncation; gemma's template speaks the "model" role."""
    import torch

    turns = [{"role": ("model" if h["role"] == "assistant" else h["role"]),
              "content": h["content"]} for h in history]
    # transformers 5.x: render to text first, tokenize explicitly
    text = tokenizer.apply_chat_template(
        turns, add_generation_prompt=True, tokenize=False)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    while len(ids) > max_ctx_tokens and len(turns) > 1:
        turns = turns[1:]
        text = tokenizer.apply_chat_template(
            turns, add_generation_prompt=True, tokenize=False)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return torch.tensor([ids], dtype=torch.long), len(turns)


def main():
    st.set_page_config(page_title="NanoQuant CPU Chat", page_icon="🧮")
    st.title("NanoQuant — Gemma 3 1B (1-bit, AVX2 CPU, no GPU)")
    st.caption("Two-stage binary factorized weights running via AVX2 "
               "kernels + fp32 attention core. Smoke-grade quantization: "
               "responses may repeat — sampling knobs help.")

    with st.sidebar:
        st.header("Generation")
        max_new = st.slider("max new tokens", 16, 512, 192, 16)
        temperature = st.slider("temperature", 0.1, 2.0, 0.8, 0.05)
        top_p = st.slider("top-p", 0.1, 1.0, 0.9, 0.05)
        st.divider()
        st.markdown(
            "**Pipeline**\n"
            "- 1-bit two-stage factorized weights\n"
            "- AVX2 CPU kernels (no GPU)\n"
            "- fp32 attention core")

    model, tokenizer, n_layers = get_engine()
    st.caption(f"{n_layers} quantized layers prepared ({KERNEL_TYPE}/AVX2)")

    if "history" not in st.session_state:
        st.session_state.history = []

    for msg in st.session_state.history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    prompt = st.chat_input("Say something...")
    if prompt:
        st.session_state.history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        import torch

        input_ids, n_turns = _history_ids(tokenizer, st.session_state.history,
                                          MAX_CTX)
        torch.manual_seed(len(st.session_state.history) +
                          time.time_ns() % 2**31)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(
                input_ids,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=float(temperature),
                top_p=float(top_p),
                repetition_penalty=1.1,
                eos_token_id=tokenizer.eos_token_id,
            )
        n_new = out.shape[1] - input_ids.shape[1]
        dt = time.time() - t0
        text = tokenizer.decode(out[0, input_ids.shape[1]:],
                                skip_special_tokens=True).strip()
        if not text:
            text = "*(empty response — try again or raise temperature)*"
        speed = n_new / max(dt, 1e-9)
        print(f"[generate] {n_new} tokens in {dt:.1f}s ({speed:.2f} tok/s, "
              f"prompt {input_ids.shape[1]}, turns {n_turns})", flush=True)

        st.session_state.history.append({"role": "assistant", "content": text})
        with st.chat_message("assistant"):
            st.write(text)
            st.caption(f"{n_new} tokens · {dt:.1f}s · {speed:.2f} tok/s · "
                       f"prompt {input_ids.shape[1]} tok")


if __name__ == "__main__":
    main()
