#!/usr/bin/env python3
"""
benchmark_mp4_vs_wav.py — Compare Qwen3-ASR transcription from .mp4 vs .wav

Extracts the first N (= 256) videos from a zip and transcribes them twice:
  1. Directly from .mp4 files
  2. After converting to 16kHz mono .wav

Prints both results side-by-side for comparison.

Usage (inside SLURM job or interactive GPU session):
    python benchmark_mp4_vs_wav.py --zip-path /path/to/videos.zip
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

N = 256  # number of videos to test


def convert_mp4_to_wav(mp4_path, wav_path, sr=16000):
    try:
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", mp4_path, "-vn",
             "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "1", wav_path],
            capture_output=True, timeout=120, check=True,
        )
        return True
    except Exception as e:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip-path", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
    args = parser.parse_args()

    scratch = os.environ.get("TMPDIR", tempfile.gettempdir())
    mp4_dir = os.path.join(scratch, "test_mp4")
    wav_dir = os.path.join(scratch, "test_wav")
    os.makedirs(mp4_dir, exist_ok=True)
    os.makedirs(wav_dir, exist_ok=True)

    # --- Extract N mp4s ---
    with zipfile.ZipFile(args.zip_path, "r") as zf:
        mp4_names = sorted(
            n for n in zf.namelist()
            if n.lower().endswith(".mp4") and not n.startswith("__MACOSX")
        )[:N]

        video_ids = []
        for name in mp4_names:
            vid = Path(name).stem
            mp4_path = os.path.join(mp4_dir, f"{vid}.mp4")
            with zf.open(name) as src, open(mp4_path, "wb") as dst:
                dst.write(src.read())
            video_ids.append(vid)

    print(f"Extracted {len(video_ids)} mp4s\n")

    # --- Convert to wav ---
    print("Converting to WAV...")
    t0 = time.time()
    wav_ok = []
    for vid in video_ids:
        mp4_path = os.path.join(mp4_dir, f"{vid}.mp4")
        wav_path = os.path.join(wav_dir, f"{vid}.wav")
        if convert_mp4_to_wav(mp4_path, wav_path):
            wav_ok.append(vid)
        else:
            print(f"  WAV convert failed: {vid}")
    t_convert = time.time() - t0
    print(f"Converted {len(wav_ok)}/{len(video_ids)} in {t_convert:.1f}s\n")

    # Use only videos where wav conversion succeeded (for fair comparison)
    video_ids = wav_ok

    # --- Init model ---
    print(f"Loading model {args.model}...")
    from qwen_asr import Qwen3ASRModel
    model = Qwen3ASRModel.LLM(
        model=args.model,
        gpu_memory_utilization=0.92,
        max_inference_batch_size=N,
        max_new_tokens=4096,
    )
    print("Model ready.\n")

    # --- Transcribe from MP4 ---
    mp4_paths = [os.path.join(mp4_dir, f"{v}.mp4") for v in video_ids]
    print(f"=== Transcribing {len(mp4_paths)} MP4s ===")
    t0 = time.time()
    try:
        mp4_results = model.transcribe(audio=mp4_paths, language=None)
        t_mp4 = time.time() - t0
        print(f"MP4 transcription took {t_mp4:.1f}s\n")
    except Exception as e:
        print(f"MP4 transcription FAILED: {e}\n")
        mp4_results = None
        t_mp4 = None

    # --- Transcribe from WAV ---
    wav_paths = [os.path.join(wav_dir, f"{v}.wav") for v in video_ids]
    print(f"=== Transcribing {len(wav_paths)} WAVs ===")
    t0 = time.time()
    try:
        wav_results = model.transcribe(audio=wav_paths, language=None)
        t_wav = time.time() - t0
        print(f"WAV transcription took {t_wav:.1f}s\n")
    except Exception as e:
        print(f"WAV transcription FAILED: {e}\n")
        wav_results = None
        t_wav = None

    # --- Print comparison ---
    print("=" * 80)
    print(f"{'VIDEO ID':<25} {'LANG':>6}  TRANSCRIPT")
    print("=" * 80)

    for i, vid in enumerate(video_ids):
        print(f"\n--- {vid} ---")

        if mp4_results:
            r = mp4_results[i]
            txt = (r.text or "")[:120]
            print(f"  MP4: [{r.language:>8}]  {txt}")
        else:
            print(f"  MP4: FAILED")

        if wav_results:
            r = wav_results[i]
            txt = (r.text or "")[:120]
            print(f"  WAV: [{r.language:>8}]  {txt}")
        else:
            print(f"  WAV: FAILED")

    # --- Summary ---
    print("\n" + "=" * 80)
    print("TIMING SUMMARY")
    print(f"  WAV conversion:       {t_convert:.1f}s")
    if t_mp4 is not None:
        print(f"  MP4 transcription:    {t_mp4:.1f}s")
    if t_wav is not None:
        print(f"  WAV transcription:    {t_wav:.1f}s")
    if t_mp4 is not None and t_wav is not None:
        print(f"  WAV total (conv+asr): {t_convert + t_wav:.1f}s")
        print(f"  MP4 total:            {t_mp4:.1f}s")


if __name__ == "__main__":
    main()
