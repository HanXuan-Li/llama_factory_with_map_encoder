"""
Copy visual.* parameters to map_encoder.* and save the new model.

Usage:
    python copy_visual_to_map_encoder.py \
        --src_model_path /apdcephfs_wzj/share_304937439/huxley/codebase/models/Qwen/Qwen2.5-VL-7B-Instruct \
        --dst_model_path /apdcephfs_wzj/share_304937439/huxley/codebase/models/Qwen/Qwen2.5-VL-7B-with-map-encoder
"""

import argparse
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src_model_path",
        type=str,
        default="/apdcephfs_wzj/share_304937439/huxley/codebase/models/Qwen/Qwen2.5-VL-7B-Instruct",
    )
    parser.add_argument(
        "--dst_model_path",
        type=str,
        default="/apdcephfs_wzj/share_304937439/huxley/codebase/models/Qwen/Qwen2.5-VL-7B-Instruct-with-map-encoder",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    src = args.src_model_path
    dst = args.dst_model_path

    # ------------------------------------------------------------------ #
    # 1. Read the shard index
    # ------------------------------------------------------------------ #
    index_path = os.path.join(src, "model.safetensors.index.json")
    with open(index_path) as f:
        index = json.load(f)

    weight_map: dict = index["weight_map"]  # param_name -> shard_filename

    # Collect all visual.* keys
    visual_keys = [k for k in weight_map if k.startswith("visual.")]
    print(f"Found {len(visual_keys)} visual.* parameters to copy → map_encoder.*")

    # ------------------------------------------------------------------ #
    # 2. Build a mapping: shard_file -> list of (src_key, dst_key)
    # ------------------------------------------------------------------ #
    shard_to_pairs: dict[str, list[tuple[str, str]]] = {}
    for src_key in visual_keys:
        shard_file = weight_map[src_key]
        dst_key = "model.map_encoder." + src_key[len("visual."):]
        shard_to_pairs.setdefault(shard_file, []).append((src_key, dst_key))

    # ------------------------------------------------------------------ #
    # 3. Copy non-safetensors files first (config, tokenizer, etc.)
    # ------------------------------------------------------------------ #
    os.makedirs(dst, exist_ok=True)
    non_tensor_exts = {".json", ".txt", ".py", ".md", ".model"}
    for fname in os.listdir(src):
        if any(fname.endswith(ext) for ext in non_tensor_exts) and "safetensors" not in fname:
            shutil.copy2(os.path.join(src, fname), os.path.join(dst, fname))
            print(f"Copied config file: {fname}")

    # ------------------------------------------------------------------ #
    # 4. Process each shard: load → add map_encoder copies → save
    # ------------------------------------------------------------------ #
    # We will write new shards with the same filenames.
    # new_weight_map accumulates the full updated mapping.
    new_weight_map: dict[str, str] = {}

    all_shards = sorted(set(weight_map.values()))
    for shard_file in tqdm(all_shards, desc="Processing shards"):
        shard_path = os.path.join(src, shard_file)
        tensors: dict[str, torch.Tensor] = load_file(shard_path)

        # Add map_encoder copies for visual keys that live in this shard
        pairs = shard_to_pairs.get(shard_file, [])
        for src_key, dst_key in pairs:
            tensors[dst_key] = tensors[src_key].clone()

        # Save the updated shard
        dst_shard_path = os.path.join(dst, shard_file)
        save_file(tensors, dst_shard_path)

        # Update weight map
        for key in tensors:
            new_weight_map[key] = shard_file

    # ------------------------------------------------------------------ #
    # 5. Write the updated index file
    # ------------------------------------------------------------------ #
    new_index = {"metadata": index.get("metadata", {}), "weight_map": new_weight_map}
    new_index_path = os.path.join(dst, "model.safetensors.index.json")
    with open(new_index_path, "w") as f:
        json.dump(new_index, f, indent=2)
    print(f"\nDone! New model saved to: {dst}")
    print(f"Total parameters in new model: {len(new_weight_map)}")
    print(f"  - original: {len(weight_map)}")
    print(f"  - added map_encoder.*: {len(visual_keys)}")


if __name__ == "__main__":
    main()
