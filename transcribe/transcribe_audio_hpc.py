#!/usr/bin/env python3
"""
transcribe_audio_hpc.py — Batch audio transcription using Qwen3-ASR + vLLM.

Extracts .mp4 videos from a zip, converts audio to 16kHz mono WAV,
and transcribes using Qwen3-ASR via the qwen_asr vLLM backend.
Outputs JSONL with video_id, language, and transcript.

Re-running with the same output file skips videos that were already transcribed.

Usage:
    python transcribe_audio_hpc.py --zip-path videos.zip --output transcripts.jsonl

Requires ffmpeg on PATH. Set up the Python environment with `uv sync --locked`
in this folder (or: pip install -r requirements.txt).
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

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
# Defaults
# ---------------------------------------------------------------------------
DEFAULTS = {
    "model_id": "Qwen/Qwen3-ASR-1.7B",
    "max_new_tokens": 4096,
    "max_videos": None,
    "batch_size": 128,
    "gpu_memory_utilization": 0.8,
    "sample_rate": 16000,
}


def convert_mp4_to_wav(mp4_path: str, wav_path: str, sr: int = 16000) -> bool:
    """Convert mp4 to 16kHz mono WAV using ffmpeg. Returns True on success."""
    try:
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", mp4_path,
                "-vn",                # no video
                "-acodec", "pcm_s16le",
                "-ar", str(sr),
                "-ac", "1",           # mono
                wav_path,
            ],
            capture_output=True,
            timeout=120,
            check=True,
        )
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
        return False


def main():
    parser = argparse.ArgumentParser(description="Batch audio transcription with Qwen3-ASR")
    parser.add_argument("--zip-path", required=True, help="Path to zip containing .mp4 files")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--model", default=DEFAULTS["model_id"], help="Model name/path")
    parser.add_argument("--max-videos", type=int, default=None, help="Max videos to process")
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--gpu-memory-utilization", type=float, default=DEFAULTS["gpu_memory_utilization"])
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULTS["max_new_tokens"])
    parser.add_argument("--sample-rate", type=int, default=DEFAULTS["sample_rate"])
    args = parser.parse_args()

    # Validate
    if not os.path.isfile(args.zip_path):
        print(f"Error: zip file not found: {args.zip_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Config: model={args.model}, batch_size={args.batch_size}, "
          f"gpu_mem={args.gpu_memory_utilization}, max_new_tokens={args.max_new_tokens}")

    # -------------------------------------------------------------------
    # Load already-processed IDs for resumability
    # -------------------------------------------------------------------
    processed = set()
    if os.path.isfile(args.output):
        with open(args.output, "r") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    processed.add(rec["video_id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    if processed:
        print(f"Resuming: {len(processed)} already transcribed.")

    # -------------------------------------------------------------------
    # Initialize Qwen3-ASR with vLLM backend
    # -------------------------------------------------------------------
    print(f"Initializing Qwen3-ASR ({args.model}) with vLLM backend...")
    t_init = time.time()

    from qwen_asr import Qwen3ASRModel

    model = Qwen3ASRModel.LLM(
        model=args.model,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_inference_batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    print(f"Model loaded in {time.time() - t_init:.1f}s")

    # -------------------------------------------------------------------
    # List mp4 files in zip
    # -------------------------------------------------------------------
    with zipfile.ZipFile(args.zip_path, "r") as zf:
        mp4_names = sorted(
            n for n in zf.namelist()
            if n.lower().endswith(".mp4") and not n.startswith("__MACOSX")
        )
    total = len(mp4_names)
    if args.max_videos:
        mp4_names = mp4_names[: args.max_videos]
    # Filter already processed
    mp4_names = [n for n in mp4_names if Path(n).stem not in processed]
    print(f"Found {total} .mp4 files in zip. {len(processed)} already done. "
          f"Will process {len(mp4_names)}.")
    if not mp4_names:
        print("Nothing to do.")
        return

    # -------------------------------------------------------------------
    # Extract mp4s and convert to WAV on local scratch
    # -------------------------------------------------------------------
    scratch_dir = os.environ.get("TMPDIR", tempfile.gettempdir())
    wav_dir = os.path.join(scratch_dir, "audio_wav")
    mp4_dir = os.path.join(scratch_dir, "mp4_tmp")
    os.makedirs(wav_dir, exist_ok=True)
    os.makedirs(mp4_dir, exist_ok=True)

    print(f"Extracting and converting {len(mp4_names)} videos to WAV in {wav_dir} ...")
    t_extract = time.time()
    audio_paths = {}  # video_id -> wav path
    convert_errors = 0

    with zipfile.ZipFile(args.zip_path, "r") as zf:
        for name in mp4_names:
            video_id = Path(name).stem
            mp4_path = os.path.join(mp4_dir, f"{video_id}.mp4")
            wav_path = os.path.join(wav_dir, f"{video_id}.wav")

            try:
                # Extract mp4
                with zf.open(name) as src, open(mp4_path, "wb") as dst:
                    dst.write(src.read())

                # Convert to WAV
                if convert_mp4_to_wav(mp4_path, wav_path, sr=args.sample_rate):
                    audio_paths[video_id] = wav_path
                else:
                    print(f"  CONVERT ERROR {video_id}: ffmpeg failed")
                    convert_errors += 1

                # Remove mp4 to save scratch space
                try:
                    os.remove(mp4_path)
                except OSError:
                    pass

            except Exception as e:
                print(f"  EXTRACT ERROR {name}: {e}")
                convert_errors += 1

    print(f"Converted {len(audio_paths)} audio files in {time.time() - t_extract:.1f}s "
          f"({convert_errors} errors)")

    # -------------------------------------------------------------------
    # Batch transcription loop
    # -------------------------------------------------------------------
    batch_size = args.batch_size
    items = list(audio_paths.items())  # [(video_id, wav_path), ...]
    total_to_process = len(items)
    done, errors = 0, 0

    out_f = open(args.output, "a")
    skip_log = open(args.output.replace(".jsonl", "_skipped.log"), "a")

    for batch_start in range(0, total_to_process, batch_size):
        if _shutdown:
            print("Graceful shutdown requested, stopping after current batch.")
            break

        batch = items[batch_start: batch_start + batch_size]
        batch_ids = [vid for vid, _ in batch]
        batch_paths = [path for _, path in batch]

        t_batch = time.time()
        try:
            results = model.transcribe(
                audio=batch_paths,
                language=None,  # auto-detect
            )

            for vid_id, result in zip(batch_ids, results):
                try:
                    record = {
                        "video_id": vid_id,
                        "language": result.language,
                        "transcript": result.text,
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    done += 1
                except Exception as e:
                    print(f"  PARSE ERROR {vid_id}: {e}")
                    skip_log.write(f"{vid_id}\tparse_error\t{e}\n")
                    errors += 1

            out_f.flush()

        except Exception as e:
            import traceback
            print(f"  BATCH ERROR at {batch_start}: {e}")
            traceback.print_exc()
            for vid_id in batch_ids:
                skip_log.write(f"{vid_id}\tbatch_error\t{e}\n")
            errors += len(batch)

        elapsed = time.time() - t_batch
        total_done = done + errors
        print(f"  Batch {batch_start // batch_size + 1}: "
              f"{len(batch)} items in {elapsed:.1f}s | "
              f"Progress: {total_done}/{total_to_process} "
              f"({done} ok, {errors} err)")

    out_f.close()
    skip_log.close()

    # -------------------------------------------------------------------
    # Cleanup WAV files
    # -------------------------------------------------------------------
    for wav_path in audio_paths.values():
        try:
            os.remove(wav_path)
        except OSError:
            pass

    print(f"\nDone. Processed: {done}, Errors: {errors}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
