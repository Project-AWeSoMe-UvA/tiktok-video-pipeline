#!/usr/bin/env python3
"""
describe_video_hpc.py — Describe the videos in a .zip archive with Qwen3-VL + vLLM.

Designed for SLURM array jobs on H100 GPU nodes (developed on Snellius).
Each run processes one archive: it extracts the .mp4 files to local scratch
($TMPDIR), runs vLLM offline batch inference with the prompt from a Markdown
file, and appends one JSON line per video to the output file. Re-running with
the same output file skips videos that were already described.

Usage:
    # With a config file (recommended; CLI args override config values):
    python describe_video_hpc.py --config configs/hpc_v2.json --zip-path videos.zip --output descriptions.jsonl

    # With CLI args only:
    python describe_video_hpc.py --zip-path videos.zip --prompt prompts/v5.md

configs/hpc_v2.json holds the settings we used; README.md lists all options.
Set up the environment with `uv sync --locked` in this folder (or: pip install -r requirements.txt).
"""

import argparse
import json
import os
import signal
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from decord import VideoReader

import torch

# ---------------------------------------------------------------------------
# vLLM + Qwen imports
# ---------------------------------------------------------------------------
from vllm import LLM, SamplingParams
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info


# ---------------------------------------------------------------------------
# Graceful shutdown
# ---------------------------------------------------------------------------
_shutdown = False

def _handle_signal(sig, frame):
    global _shutdown
    print(f"\nReceived signal {sig}, finishing current batch then exiting...")
    _shutdown = True

signal.signal(signal.SIGUSR1, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_processed_ids(output_path: str) -> set:
    """Read already-processed video IDs from existing JSONL for resumability."""
    processed = set()
    if os.path.exists(output_path):
        with open(output_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    processed.add(json.loads(line)["video_id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return processed


def prepare_vllm_input(video_path: str, prompt: str, fps: float, processor):
    """
    Build a single vLLM input dict for one video, following the official
    Qwen3-VL + vLLM pattern from https://github.com/QwenLM/Qwen3-VL
    """
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": f"file://{video_path}",
                    "fps": fps,
                    "max_pixels": 360 * 420,
                },
                {"type": "text", "text": prompt},
            ],
        }
    ]

    # Apply chat template
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    # Extract vision inputs using qwen_vl_utils (v0.0.14+)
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
        "prompt": text,
        "multi_modal_data": mm_data,
        "mm_processor_kwargs": video_kwargs
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Describe .mp4 videos inside a .zip using Qwen3-VL + vLLM (HPC)"
    )
    parser.add_argument("--config", help="Path to a JSON config file. CLI args override config values.")
    parser.add_argument("--zip-path", help="Path to input .zip containing .mp4 files")
    parser.add_argument("--output", help="Output JSONL path")
    parser.add_argument("--model-id", help="HuggingFace model ID")
    parser.add_argument("--fps", type=float, help="Frames per second to sample")
    parser.add_argument("--max-new-tokens", type=int, help="Max tokens to generate per description")
    parser.add_argument("--prompt", help="Path to a .md file containing the prompt")
    parser.add_argument("--max-videos", type=int, help="Process at most N videos (for testing)")

    # Generation hyperparameters
    parser.add_argument("--temperature", type=float, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, help="Top-p (nucleus) sampling")
    parser.add_argument("--top-k", type=int, help="Top-k sampling")

    # vLLM-specific settings
    parser.add_argument("--batch-size", type=int, help="Videos per vLLM batch call")
    parser.add_argument("--gpu-memory-utilization", type=float, help="vLLM GPU memory fraction")
    parser.add_argument("--tensor-parallel-size", type=int, help="Number of GPUs for tensor parallelism")
    parser.add_argument("--max-model-len", type=int, help="Max context length for vLLM")

    args = parser.parse_args()

    # --- Merge config file + CLI args ---
    defaults = {
        "zip_path": None,
        "output": "descriptions.jsonl",
        "model_id": "Qwen/Qwen3-VL-8B-Instruct-FP8",
        "fps": 1.0,
        "max_new_tokens": 512,
        "prompt": None,
        "max_videos": None,
        "temperature": 0.5,
        "top_p": 0.9,
        "top_k": 40,
        "repetition_penalty": 1.1,
        # vLLM-specific defaults (tuned for single H100 94GB)
        "batch_size": 128,
        "gpu_memory_utilization": 0.92,
        "tensor_parallel_size": 1,
        "max_model_len": 32768,
    }

    # Layer 1: defaults
    config = dict(defaults)

    # Layer 2: config file
    if args.config:
        if not os.path.isfile(args.config):
            print(f"Error: config file not found: {args.config}", file=sys.stderr)
            sys.exit(1)
        with open(args.config, "r") as f:
            file_config = json.load(f)
        unknown = set(file_config) - set(defaults)
        if unknown:
            print(f"Warning: unknown config keys ignored: {unknown}", file=sys.stderr)
        config.update({k: v for k, v in file_config.items() if k in defaults})
        print(f"Loaded config from {args.config}")

    # Layer 3: CLI overrides
    cli_mapping = {
        "zip_path": args.zip_path,
        "output": args.output,
        "model_id": args.model_id,
        "fps": args.fps,
        "max_new_tokens": args.max_new_tokens,
        "prompt": args.prompt,
        "max_videos": args.max_videos,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "batch_size": args.batch_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "tensor_parallel_size": args.tensor_parallel_size,
        "max_model_len": args.max_model_len,
    }
    for key, val in cli_mapping.items():
        if val is not None:
            config[key] = val

    # Validate required fields
    if not config["zip_path"]:
        parser.error("--zip-path is required (via CLI or config file)")
    if not config["prompt"]:
        parser.error("--prompt is required (via CLI or config file)")

    # Read prompt from .md file
    prompt_path = config["prompt"]
    if not os.path.isfile(prompt_path):
        print(f"Error: prompt file not found: {prompt_path}", file=sys.stderr)
        sys.exit(1)
    with open(prompt_path, "r") as f:
        config["prompt"] = f.read().strip()
    print(f"Loaded prompt from {prompt_path} ({len(config['prompt'])} chars)")

    # Print effective config
    print_config = {k: (v[:60] + "..." if isinstance(v, str) and len(v) > 60 else v)
                    for k, v in config.items()}
    print(f"Effective config: {json.dumps(print_config, indent=2)}")

    # Validate zip
    if not os.path.isfile(config["zip_path"]):
        print(f"Error: zip file not found: {config['zip_path']}", file=sys.stderr)
        sys.exit(1)

    # -------------------------------------------------------------------
    # Initialize vLLM engine
    # -------------------------------------------------------------------
    num_gpus = config["tensor_parallel_size"]
    print(f"Initializing vLLM with {num_gpus} GPU(s), "
          f"model={config['model_id']}, max_model_len={config['max_model_len']}...")

    # OMP_NUM_THREADS=1 avoids CPU contention (recommended by vLLM docs)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    llm = LLM(
        model=config["model_id"],
        tensor_parallel_size=num_gpus,
        gpu_memory_utilization=config["gpu_memory_utilization"],
        max_model_len=config["max_model_len"],
        max_num_seqs=config["batch_size"] * 2,   # allow headroom for scheduling
        limit_mm_per_prompt={"video": 1},
        dtype="auto",                              # bfloat16 on H100
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
    )

    sampling_params = SamplingParams(
        max_tokens=config["max_new_tokens"],
        temperature=config["temperature"],
        top_p=config["top_p"],
        top_k=config["top_k"],
        repetition_penalty=config.get("repetition_penalty", 1.0)
    )

    # Load the processor (for chat template + vision preprocessing)
    processor = AutoProcessor.from_pretrained(config["model_id"])

    # Load already-processed IDs for resumability
    processed = load_processed_ids(config["output"])
    if processed:
        print(f"Resuming — {len(processed)} videos already processed.")

    # -------------------------------------------------------------------
    # Discover videos in the zip
    # -------------------------------------------------------------------
    with zipfile.ZipFile(config["zip_path"], "r") as zf:
        mp4_names = sorted(
            n for n in zf.namelist()
            if n.lower().endswith(".mp4") and not n.startswith("__MACOSX")
        )

    total = len(mp4_names)
    if config["max_videos"]:
        mp4_names = mp4_names[: config["max_videos"]]

    # Filter out already-processed
    mp4_names = [n for n in mp4_names if Path(n).stem not in processed]
    print(f"Found {total} .mp4 files in zip. {len(processed)} already done. "
          f"Will process {len(mp4_names)}.")

    if not mp4_names:
        print("Nothing to do.")
        return

    # -------------------------------------------------------------------
    # Extract all videos to local scratch (NVMe $TMPDIR on Snellius)
    # -------------------------------------------------------------------
    # On Snellius scratch-node: $TMPDIR is fast NVMe with no inode limits.
    # Falls back to system temp if $TMPDIR is not set.
    scratch_dir = os.environ.get("TMPDIR", tempfile.gettempdir())
    extract_dir = os.path.join(scratch_dir, "videos")
    os.makedirs(extract_dir, exist_ok=True)

    print(f"Extracting {len(mp4_names)} videos to {extract_dir} ...")
    t_extract = time.time()

    video_paths = {}  # video_id -> local path
    with zipfile.ZipFile(config["zip_path"], "r") as zf:
        for name in mp4_names:
            video_id = Path(name).stem
            local_path = os.path.join(extract_dir, f"{video_id}.mp4")
            try:
                with zf.open(name) as src, open(local_path, "wb") as dst:
                    dst.write(src.read())
                video_paths[video_id] = local_path
            except Exception as e:
                print(f"  EXTRACT ERROR {name}: {e}")

    print(f"Extracted {len(video_paths)} videos in {time.time() - t_extract:.1f}s")

    # -------------------------------------------------------------------
    # Batch inference loop
    # -------------------------------------------------------------------
    batch_size = config["batch_size"]
    video_items = list(video_paths.items())  # [(video_id, path), ...]
    total_to_process = len(video_items)
    done, errors = 0, 0

    out_f = open(config["output"], "a")
    skip_log = open(config["output"].replace(".jsonl", "_skipped.log"), "a")


    for batch_start in range(0, total_to_process, batch_size):
        if _shutdown:
            print("Graceful shutdown requested, stopping after current batch.")
            break

        batch = video_items[batch_start : batch_start + batch_size]
        batch_ids = []
        batch_inputs = []

        # Prepare vLLM inputs for the batch
        for video_id, vpath in batch:
            try: # Quick check to avoid preparing inputs for unreadable videos
                vr = VideoReader(vpath)
                if len(vr) == 0:
                    errors += 1
                    msg = f"{video_id}\t{vpath}\tno_video_frames"
                    print(f"  SKIP {video_id}: no video frames")
                    skip_log.write(msg + "\n")
                    skip_log.flush()
                    continue
                del vr 
            except Exception as e:
                errors += 1
                msg = f"{video_id}\t{vpath}\tunreadable\t{e}"
                print(f"  SKIP {video_id}: {e}")
                skip_log.write(msg + "\n")
                skip_log.flush()
                continue
            
            try:
                inp = prepare_vllm_input(
                    vpath, config["prompt"], config["fps"], processor
                )
                batch_inputs.append(inp)
                batch_ids.append(video_id)
            except Exception as e:
                import traceback
                print(f"  PREP ERROR {video_id}: {e}")
                traceback.print_exc()
                errors += 1

        if not batch_inputs:
            continue

        # Run vLLM batch inference
        t0 = time.time()
        try:
            outputs = llm.generate(batch_inputs, sampling_params=sampling_params)
        except Exception as e:
            print(f"  BATCH INFERENCE ERROR (batch starting at {batch_start}): {e}")
            errors += len(batch_ids)
            continue

        elapsed = time.time() - t0

        # Write results
        for video_id, output in zip(batch_ids, outputs):
            description = output.outputs[0].text.strip()
            record = {
                "video_id": video_id,
                "filename": f"{video_id}.mp4",
                "description": description,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            done += 1

        out_f.flush()
        os.fsync(out_f.fileno())

        vids_per_sec = len(batch_ids) / elapsed if elapsed > 0 else 0
        print(f"  Batch {batch_start // batch_size + 1}: "
              f"{len(batch_ids)} videos in {elapsed:.1f}s "
              f"({vids_per_sec:.1f} vid/s) — "
              f"Total: {done}/{total_to_process}")

    out_f.close()
    skip_log.close()

    # -------------------------------------------------------------------
    # Cleanup extracted files (scratch-node auto-cleans, but be tidy)
    # -------------------------------------------------------------------
    for vpath in video_paths.values():
        try:
            os.remove(vpath)
        except OSError:
            pass

    print(f"\nDone. Processed: {done}, Errors: {errors}")
    print(f"Output: {config['output']}")


if __name__ == "__main__":
    main()
