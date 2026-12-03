# Transcription: what is said

`transcribe_audio_hpc.py` turns the audio of every video in a `.zip` archive into text with [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), served through the vLLM backend of the `qwen-asr` package. The model detects the language of each video itself, so multilingual data needs no configuration. In our data it found English, Dutch and more than 20 other languages.

## How it works

1. **Resume.** The script lists the `.mp4` files in the archive and skips any video already present in the output file.
2. **Convert to WAV.** Each `.mp4` is extracted to node-local scratch (`$TMPDIR`), and ffmpeg converts its audio to a 16 kHz mono WAV file. The `.mp4` is deleted straight away to save scratch space.
3. **Transcribe.** The WAV files are transcribed in large batches (`--batch-size`, 2,048 in our runs) with automatic language detection.
4. **Write results.** One JSON line per video is appended to the output after every batch. The WAV files are deleted at the end.

**Why convert to WAV first?** Passing pre-converted 16 kHz mono WAV files to the model was faster than streaming the `.mp4` audio to it directly. `benchmark_mp4_vs_wav.py` compares the two on 256 videos. Loading data took most of the runtime, so larger batch sizes gave only marginal gains.

## Running

Run these from this folder, after the setup in the [main README](../README.md#setup):

| Script | What it does |
|---|---|
| `sbatch sh/test_transcribe.sh` | Smoke test on the first `N_VIDEOS` (default 256) videos of the test archive |
| `sbatch --array=0-<N-1>%32 sh/submit_transcribe.sh` | Full run: one array task per archive in `zip_list.txt` |
| `sbatch sh/benchmark_batch_size.sh` | Throughput at each batch size in `BATCH_SIZES` (default `512 1024 1536 2048`) |
| `sbatch sh/benchmark_mp4_vs_wav.sh` | Speed and output of `.mp4` input vs `.wav` input |

To process a single archive in an interactive GPU session:

```bash
source .venv/bin/activate
python transcribe_audio_hpc.py --zip-path /path/to/videos.zip --output transcripts.jsonl
```

ffmpeg must be on your `PATH`. The job scripts load it via `FFMPEG_MODULES` in `../config.sh`.

## Options

| Flag | Default | Full run | Meaning |
|---|---|---|---|
| `--zip-path` | required | | Archive of `.mp4` files |
| `--output` | required | | Output `.jsonl`. If it already exists, finished videos are skipped |
| `--model` | `Qwen/Qwen3-ASR-1.7B` | same | Hugging Face model ID or local path |
| `--batch-size` | 128 | 2048 | Maximum number of audio files per inference batch |
| `--gpu-memory-utilization` | 0.8 | 0.92 | Share of GPU memory vLLM may use |
| `--max-new-tokens` | 4096 | 4096 | Maximum transcript length in tokens |
| `--sample-rate` | 16000 | 16000 | Sample rate of the intermediate WAV files |
| `--max-videos` | all | | Only process the first N videos (for testing; 0 = all) |

## Output

`<archive>.jsonl` has one line per video:

```json
{"video_id": "7300000000000000001", "language": "English", "transcript": "Okay so today I'm trying ..."}
```

- **No speech.** Videos where no speech is detected usually get an empty `language` and `transcript`.
- **`<archive>_skipped.log`.** Lists videos lost to a failed inference batch, as tab-separated `video_id`, reason and error.
- **ffmpeg failures.** If ffmpeg cannot extract the audio (for example, the video has no audio track), no record is written. The failure is printed to the job's `.out` log.

## Performance and caveats

- **Speed.** Transcription took about 86 H100 GPU-hours per million videos, the cheapest of the three stages. That is roughly 18 minutes for an archive of ~3,500 videos.
- **Instrumental audio.** Videos with only instrumental music are often labeled as Chinese (sometimes Japanese), with a transcript of one word. Filter on transcript length before relying on language labels.
- **Interrupted runs.** On `SIGUSR1` the script finishes its current batch and stops. If a job is killed, resubmitting resumes from the videos already in the output file.
