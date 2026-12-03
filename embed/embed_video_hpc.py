#!/usr/bin/env python3
"""
embed_video_hpc.py — Batch video embedding with Qwen3-VL-Embedding-8B via vLLM.

Uses vLLM's pooling runner for high-throughput offline embedding of the .mp4
videos in a .zip archive. Frames are decoded in parallel CPU threads, because
decoding (not the GPU) is the bottleneck for this stage.

Output: one compressed .npz file per archive containing
  - video_ids:  1-D array of video ID strings
  - embeddings: float16 matrix (N x 4096)

Resumability is at the archive level: if the output .npz already exists, the
archive is skipped; an interrupted archive starts over.

Usage:
    # With a config file (recommended; CLI args override config values):
    python embed_video_hpc.py --config configs/embed_config.json --zip-path videos.zip --output embeddings.npz

    # With CLI args only:
    python embed_video_hpc.py --zip-path videos.zip --output embeddings.npz

configs/embed_config.json holds the settings we used; README.md lists all
options. Text queries must be embedded with the same instruction to search
these embeddings. Set up the environment with `uv sync --locked` in this folder
(or: pip install -r requirements.txt).
"""

import argparse
import json
import os
import signal
import sys
import tempfile
import time
import traceback
import zipfile
import gc
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List
from decord import VideoReader
from concurrent.futures import ThreadPoolExecutor, as_completed


import numpy as np

# ---------------------------------------------------------------------------
# Graceful shutdown on SIGUSR1 (SLURM --signal=B:USR1@300)
# ---------------------------------------------------------------------------
_shutdown = False


def _handle_sigusr1(signum, frame):
    global _shutdown
    _shutdown = True
    print("\n*** SIGUSR1 received — will stop after current batch ***", flush=True)


signal.signal(signal.SIGUSR1, _handle_sigusr1)


# ---------------------------------------------------------------------------
# vLLM input preparation
# ---------------------------------------------------------------------------

def prepare_vllm_input(
    video_path: str,
    processor,
    instruction: str,
    fps: float,
    max_pixels: int,
) -> Dict[str, Any]:
    from qwen_vl_utils import process_vision_info

    messages = [
        {"role": "system", "content": [{"type": "text", "text": instruction}]},
        {"role": "user", "content": [
            {"type": "video", "video": f"file://{video_path}",
             "fps": fps, "max_pixels": max_pixels},
        ]},
    ]

    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    # Actually decode the video frames so vLLM receives pixel data
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages,
        image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True,
        return_video_metadata=True
    )

    mm_data = {}
    if image_inputs is not None:
        mm_data["image"] = image_inputs
    if video_inputs is not None:
        mm_data["video"] = video_inputs

    return {
        "prompt": prompt,
        "multi_modal_data": mm_data,
        "mm_processor_kwargs": video_kwargs
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Batch video embedding with Qwen3-VL-Embedding-8B via vLLM"
    )
    parser.add_argument("--config", help="JSON config file (CLI args override)")
    parser.add_argument("--zip-path", help="Path to zip containing .mp4 files")
    parser.add_argument("--output", help="Output .npz path")
    parser.add_argument("--model-id", help="Model name/path")
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--max-pixels", type=int)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--instruction", help="Task instruction for embedding")
    parser.add_argument("--embed-dim", type=int, help="MRL dimension truncation")
    parser.add_argument("--tensor-parallel-size", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float)
    args = parser.parse_args()

    # --- Merge: defaults → config file → CLI ---
    defaults = {
        "zip_path": None,
        "output": "embeddings.npz",
        "model_id": "Qwen/Qwen3-VL-Embedding-8B",
        "batch_size": 128,
        "fps": 1.0,
        "max_pixels": 360 * 420,
        "max_model_len": 8192,
        "max_videos": None,
        "instruction": "Retrieve videos relevant to the user's query.",
        "embed_dim": None,
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.92,
    }
    config = dict(defaults)

    if args.config:
        if not os.path.isfile(args.config):
            print(f"Error: config not found: {args.config}", file=sys.stderr)
            sys.exit(1)
        with open(args.config) as f:
            file_cfg = json.load(f)
        unknown = set(file_cfg) - set(defaults)
        if unknown:
            print(f"Warning: unknown config keys ignored: {unknown}", file=sys.stderr)
        config.update({k: v for k, v in file_cfg.items() if k in defaults})
        print(f"Loaded config from {args.config}")

    for key in defaults:
        cli_val = getattr(args, key, None)
        if cli_val is not None:
            config[key] = cli_val

    if not config["zip_path"]:
        parser.error("--zip-path is required (via CLI or config file)")
    if not os.path.isfile(config["zip_path"]):
        print(f"Error: zip not found: {config['zip_path']}", file=sys.stderr)
        sys.exit(1)

    print(f"Config: {json.dumps({k: v for k, v in config.items()}, indent=2)}")

    # --- Check if output already exists (zip-level resumability) ---
    if os.path.isfile(config["output"]):
        print(f"Output already exists: {config['output']} — skipping.")
        return

    # --- Discover .mp4 files ---
    with zipfile.ZipFile(config["zip_path"], "r") as zf:
        mp4_names = sorted(
            n for n in zf.namelist()
            if n.lower().endswith(".mp4") and not n.startswith("__MACOSX")
        )
    if config["max_videos"]:
        mp4_names = mp4_names[: config["max_videos"]]
    print(f"Found {len(mp4_names)} .mp4 files in zip.")
    if not mp4_names:
        print("Nothing to do.")
        return

    # --- Load model ---
    from vllm import LLM, EngineArgs, PoolingParams
    from transformers import AutoProcessor

    print(f"Loading {config['model_id']} ...")
    t_load = time.time()

    engine_args = EngineArgs(
        model=config["model_id"],
        runner="pooling",
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=config["max_model_len"],
        limit_mm_per_prompt={"video": 1},
        tensor_parallel_size=config["tensor_parallel_size"],
        gpu_memory_utilization=config["gpu_memory_utilization"],
        enable_chunked_prefill=True,
        enable_prefix_caching=True
    )
    llm = LLM(**asdict(engine_args))
    processor = AutoProcessor.from_pretrained(config["model_id"])
    print(f"Model loaded in {time.time() - t_load:.1f}s")

    pooling_params = PoolingParams(dimensions=config["embed_dim"]) if config["embed_dim"] else None

    # -------------------------------------------------------------------
    # Extract all videos upfront to local scratch (NVMe $TMPDIR)
    # -------------------------------------------------------------------
    scratch_dir = os.environ.get("TMPDIR", tempfile.gettempdir())
    mp4_dir = os.path.join(scratch_dir, "embed_mp4")
    os.makedirs(mp4_dir, exist_ok=True)

    print(f"Extracting {len(mp4_names)} videos to {mp4_dir} ...")
    t_extract = time.time()

    video_paths = {}  # video_id -> local path
    with zipfile.ZipFile(config["zip_path"], "r") as zf:
        for name in mp4_names:
            video_id = Path(name).stem
            local_path = os.path.join(mp4_dir, f"{video_id}.mp4")
            try:
                with zf.open(name) as src, open(local_path, "wb") as dst:
                    dst.write(src.read())
                video_paths[video_id] = local_path
            except Exception as e:
                print(f"  EXTRACT ERROR {name}: {e}")

    print(f"Extracted {len(video_paths)} videos in {time.time() - t_extract:.1f}s")

    # -------------------------------------------------------------------
    # Pre-validate videos with decord (skip corrupt/empty files early)
    # -------------------------------------------------------------------
    print("Validating videos ...")
    valid_items = []
    skipped = 0
    for video_id, vpath in video_paths.items():
        try:
            vr = VideoReader(vpath)
            if len(vr) == 0:
                print(f"  SKIP {video_id}: no video frames")
                skipped += 1
                continue
            del vr
            valid_items.append((video_id, vpath))
        except Exception as e:
            print(f"  SKIP {video_id}: {e}")
            skipped += 1

    print(f"Valid: {len(valid_items)}, Skipped: {skipped}")
    if not valid_items:
        print("Nothing to embed.")
        return

    # -------------------------------------------------------------------
    # Batch inference loop
    # -------------------------------------------------------------------
    batch_size = config["batch_size"]
    all_ids: List[str] = []
    all_embeddings: List[np.ndarray] = []
    errors = 0
    t_start = time.time()
    
    def _prep(item):
        video_id, vpath = item
        inp = prepare_vllm_input(
            vpath, processor,
            instruction=config["instruction"],
            fps=config["fps"],
            max_pixels=config["max_pixels"],
        )
        return video_id, inp

    for batch_start in range(0, len(valid_items), batch_size):
        if _shutdown:
            print("Graceful shutdown -- stopping early.", flush=True)
            break

        batch = valid_items[batch_start : batch_start + batch_size]
        batch_ids: List[str] = []
        batch_inputs: List[Dict] = []
        
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = {pool.submit(_prep, item): item for item in batch}
            for fut in as_completed(futures):
                video_id = futures[fut][0]
                try:
                    vid_id, inp = fut.result()
                    batch_ids.append(vid_id)
                    batch_inputs.append(inp)
                except Exception as e:
                    print(f"  PREP ERROR {video_id}: {e}")
                    traceback.print_exc()
                    errors += 1

        if not batch_inputs:
            continue

        t_batch = time.time()
        try:
            outputs = llm.embed(
                batch_inputs,
                **({"pooling_params": pooling_params} if pooling_params else {}),
            )
            emb = np.array([o.outputs.embedding for o in outputs], dtype=np.float32)

            all_ids.extend(batch_ids)
            all_embeddings.append(emb)

            rate = len(all_ids) / (time.time() - t_start)
            print(
                f"  Batch {batch_start // batch_size + 1}: "
                f"{len(batch_ids)} videos in {time.time() - t_batch:.1f}s -- "
                f"dim={emb.shape[1]} -- {rate:.1f} vid/s -- "
                f"Total: {len(all_ids)}/{len(valid_items)}"
            )
        except Exception as e:
            print(f"  EMBED ERROR (batch of {len(batch_ids)}): {e}")
            traceback.print_exc()
            errors += len(batch_ids)

    # Save
    if all_embeddings:
        os.makedirs(os.path.dirname(config["output"]) or ".", exist_ok=True)
        np.savez_compressed(
            config["output"],
            video_ids=all_ids,
            embeddings=np.vstack(all_embeddings).astype(np.float16)
        )

    elapsed = time.time() - t_start
    n = len(all_ids)
    print(f"\nDone. Embedded: {n}, Errors: {errors}, Time: {elapsed:.1f}s")
    if n > 0:
        print(f"Rate: {n / elapsed:.1f} videos/s")
        print(f"Output: {config['output']}")
        print(f"Shape: ({n}, {all_embeddings[0].shape[1]})")
    
    
    # Cleanup extracted files
    for vpath in video_paths.values():
        try:
            os.remove(vpath)
        except OSError:
            pass


if __name__ == "__main__":
    main()