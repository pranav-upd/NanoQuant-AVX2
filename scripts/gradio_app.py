# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Gradio chat UI for a NanoQuant-compressed model on CPU (AVX2 kernels).

Run inside the avx2 container (see the `chat` service in docker-compose.yml):
    python scripts/gradio_app.py \
        --checkpoint /repo/checkpoints/gemma-3-1b-it-nanoquant.pt \
        --model_id google/gemma-3-1b-it
Then open http://localhost:7860
"""

import argparse
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
for _p in (str(_REPO / "src"), str(_REPO / "src" / "nanoquant" / "kernel")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

import binary_kernels  # noqa: F401, E402  (registers the CPU impls)


def _enable_fp32_attention():
    """Run the SDPA attention core in fp32 (see run_cpu_inference.py)."""
    orig_sdpa = torch.nn.functional.scaled_dot_product_attention

    def fp32_sdpa(query, key, value, attn_mask=None, *args, **kwargs):
        if query.dtype in (torch.bfloat16, torch.float16):
            if attn_mask is not None and attn_mask.is_floating_point():
                attn_mask = attn_mask.to(query.dtype).float()
            out = orig_sdpa(query.float(), key.float(), value.float(),
                            attn_mask=attn_mask, *args, **kwargs)
            return out.to(query.dtype)
        return orig_sdpa(query, key, value, attn_mask=attn_mask, *args, **kwargs)

    torch.nn.functional.scaled_dot_product_attention = fp32_sdpa


class ChatEngine:
    """Loads the model once; renders chat history through the tokenizer's
    chat template; regenerates per turn (no KV reuse — decode is cheap
    relative to the 2-stage kernels)."""

    def __init__(self, checkpoint, model_id, kernel_type, max_ctx_tokens):
        torch.manual_seed(0)
        _enable_fp32_attention()

        from nanoquant.utils.load_utils import load_compressed_model, load_tokenizer

        t0 = time.time()
        self.model = load_compressed_model(
            model_name_or_path=model_id,
            checkpoint_path=checkpoint,
            seqlen=2048,
            device="cpu",
            dtype=torch.bfloat16,
        )
        print(f"[load] compressed model in {time.time() - t0:.1f}s")

        t0 = time.time()
        self.n_layers = 0
        for module in self.model.modules():
            if type(module).__name__ == "NanoQuantLinear":
                module._prepare_kernel(kernel_type=kernel_type,
                                       dtype=torch.bfloat16)
                self.n_layers += 1
        print(f"[kernels] {self.n_layers} layers prepared ({kernel_type}/AVX2) "
              f"in {time.time() - t0:.1f}s")

        self.tokenizer = load_tokenizer(model_id)
        self.max_ctx_tokens = max_ctx_tokens

    def _history_ids(self, history):
        """history: list of {"role": "user"|"assistant", "content": str}.
        Returns (input_ids, kept_turns) after sliding-window truncation."""
        # gemma's chat template speaks the "model" role
        turns = [{"role": ("model" if h["role"] == "assistant" else h["role"]),
                  "content": h["content"]} for h in history]
        ids = self.tokenizer.apply_chat_template(
            turns, add_generation_prompt=True, tokenize=True)
        while len(ids) > self.max_ctx_tokens and len(turns) > 1:
            turns = turns[1:]  # drop the oldest turn
            ids = self.tokenizer.apply_chat_template(
                turns, add_generation_prompt=True, tokenize=True)
        return torch.tensor([ids], dtype=torch.long), turns

    def reply(self, history, max_new_tokens, temperature, top_p):
        t0 = time.time()
        input_ids, turns = self._history_ids(history)
        torch.manual_seed(len(history) + time.time_ns() % 2**31)
        with torch.no_grad():
            out = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=float(temperature),
                top_p=float(top_p),
                repetition_penalty=1.1,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        n_new = out.shape[1] - input_ids.shape[1]
        text = self.tokenizer.decode(out[0, input_ids.shape[1]:],
                                     skip_special_tokens=True).strip()
        dt = time.time() - t0
        print(f"[generate] {n_new} tokens in {dt:.1f}s "
              f"({n_new / max(dt, 1e-9):.2f} tok/s, "
              f"prompt {input_ids.shape[1]}, turns {len(turns)})")
        return text if text else "(empty response — try again or raise temperature)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model_id", default="google/gemma-3-1b-it")
    ap.add_argument("--kernel_type", choices=["gemv", "gemm"], default="gemv")
    ap.add_argument("--max_ctx_tokens", type=int, default=1024)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    import gradio as gr

    engine = ChatEngine(args.checkpoint, args.model_id, args.kernel_type,
                        args.max_ctx_tokens)

    def chat_fn(message, history, max_new_tokens, temperature, top_p):
        msgs = [{"role": h["role"], "content": h["content"]} for h in history]
        msgs.append({"role": "user", "content": message})
        return engine.reply(msgs, max_new_tokens, temperature, top_p)

    with gr.Blocks(title="NanoQuant CPU Chat") as demo:
        gr.Markdown("## NanoQuant — Gemma 3 1B, 1-bit quantized "
                    "(AVX2 CPU kernels, no GPU)")
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.ChatInterface(
                    fn=chat_fn,
                    type="messages",
                    additional_inputs=[
                        gr.Slider(16, 512, value=192, step=16,
                                  label="max new tokens"),
                        gr.Slider(0.1, 2.0, value=0.8, step=0.05,
                                  label="temperature"),
                        gr.Slider(0.1, 1.0, value=0.9, step=0.05,
                                  label="top-p"),
                    ],
                    examples=["Write a haiku about the sea.",
                              "Give me three ideas for a weekend trip."],
                )
            with gr.Column(scale=1):
                gr.Markdown(
                    "**Pipeline**\n\n"
                    "- Gemma-3-1b-it compressed with NanoQuant "
                    "(1-bit, two-stage factorized weights)\n"
                    "- Runs on CPU only via AVX2 kernels\n"
                    "- fp32 attention core\n\n"
                    "*Smoke-grade quantization: responses may repeat. "
                    "Sampling knobs help.*")

    demo.queue(max_size=8).launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
