# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Convert a NanoQuant .pt checkpoint to safetensors.

Adapted from safetensors' official convert.py
(https://github.com/safetensors/safetensors/blob/main/bindings/python/convert.py),
simplified for a single local file: load with weights_only, resolve
shared/tied storage (tied lm_head/embed_tokens), force contiguous, save with
{"format": "pt"} metadata, and verify by roundtrip compare.

Usage:
    python scripts/convert_pt_to_safetensors.py \
        --pt checkpoints/gemma-3-1b-it-nanoquant.pt \
        [--sf  checkpoints/gemma-3-1b-it-nanoquant.safetensors]
"""

import argparse
import os
from collections import defaultdict

import torch
from safetensors.torch import (_find_shared_tensors, _is_complete, load_file,
                               save_file)


def _remove_duplicate_names(state_dict, discard_names=None):
    """Mirror of convert.py: for each group of tensors sharing storage, keep
    exactly one complete owner and record the drop in metadata."""
    discard_names = set(discard_names or [])
    shareds = _find_shared_tensors(state_dict)
    to_remove = defaultdict(list)
    for shared in shareds:
        complete_names = {name for name in shared
                          if _is_complete(state_dict[name])}
        if not complete_names:
            if len(shared) == 1:
                name = list(shared)[0]
                state_dict[name] = state_dict[name].clone()
                complete_names = {name}
            else:
                raise RuntimeError(
                    f"No complete owner among shared tensors: {shared}")
        keep_name = sorted(complete_names - discard_names)[0] \
            if (complete_names - discard_names) else sorted(complete_names)[0]
        for name in sorted(shared):
            if name != keep_name:
                to_remove[keep_name].append(name)
    return to_remove


def convert_file(pt_filename, sf_filename):
    loaded = torch.load(pt_filename, map_location="cpu", weights_only=True)
    if "state_dict" in loaded:
        loaded = loaded["state_dict"]

    to_removes = _remove_duplicate_names(loaded)
    metadata = {"format": "pt"}
    for kept_name, to_remove_group in to_removes.items():
        for to_remove in to_remove_group:
            if to_remove not in metadata:
                metadata[to_remove] = kept_name
            del loaded[to_remove]

    loaded = {k: v.contiguous() for k, v in loaded.items()}

    os.makedirs(os.path.dirname(sf_filename) or ".", exist_ok=True)
    save_file(loaded, sf_filename, metadata=metadata)

    # verify: roundtrip equality and size sanity
    reloaded = load_file(sf_filename)
    for k in loaded:
        if not torch.equal(loaded[k], reloaded[k]):
            raise RuntimeError(f"safetensors roundtrip mismatch for {k}")
    pt_size = os.stat(pt_filename).st_size
    sf_size = os.stat(sf_filename).st_size
    assert (sf_size - pt_size) / max(pt_size, 1) <= 0.01, \
        f"safetensors size anomaly: {sf_size} vs {pt_size}"
    print(f"[convert] {pt_filename} -> {sf_filename} "
          f"({sf_size / 1e6:.1f} MB, {len(loaded)} tensors, "
          f"duplicates dropped: {sum(len(v) for v in to_removes.values())})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True)
    ap.add_argument("--sf", default=None)
    args = ap.parse_args()
    sf = args.sf or os.path.splitext(args.pt)[0] + ".safetensors"
    convert_file(args.pt, sf)


if __name__ == "__main__":
    main()
