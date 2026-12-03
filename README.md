# From donated TikToks to analyzable data

Open-source pipeline for turning millions of donated TikTok videos into text and vectors that researchers can analyze. It runs three automated stages on a GPU cluster:

| Stage | Captures | Model | Output per video |
|---|---|---|---|
| [Transcription](transcribe/) | what is said | Qwen3-ASR-1.7B | Transcript and detected language |
| [Description](describe/) | what is shown | Qwen3-VL-8B-Instruct (FP8) | Factual description of on-screen text, people, facial expressions, actions and scene layout |
| [Embedding](embed/) | what it's about | Qwen3-VL-Embedding-8B | 4,096-dimensional vector for finding videos by content rather than keywords |

We built it to process TikTok watch histories donated by 102 Dutch adolescents: 5.52 million videos (~25 TB) in 2,385 H100 GPU-hours on Snellius, the Dutch national supercomputer. All models are open-weight and served with [vLLM](https://github.com/vllm-project/vllm).

> Mikalauskas, K., Vondenhof, I., Beyens, I., Godard, R., & van der Wal, A. (2026). *Harnessing large-scale data donations: An open-source pipeline for turning millions of TikToks into analyzable data* [Poster]. New Directions in Social Media Research 2026, Cambridge.

## How it works

The videos stay in `.zip` archives throughout. Each stage is a SLURM job array with one task per archive, and each task gets one GPU:

```
zip_list.txt  ──►  array task i  (1 × H100, quarter of a node)
                     ├─ unzip archive i to node-local scratch
                     ├─ run the stage's model on the videos in large vLLM batches
                     ├─ write <archive>.jsonl or <archive>.npz to PROJECT_DIR
                     └─ delete the unzipped videos, mark the archive .done
```

The three stages are independent: each has its own folder, Python environment and job script, and they can run in any order or at the same time. Every output is keyed by `video_id`, so the results can be joined afterwards.

Keeping videos zipped matters on shared clusters. Our Snellius scratch allocation was limited to 10 TB and 1.5 million files, so 5 million loose `.mp4` files would not fit. Each job unpacks only its own archive onto the node's local NVMe disk.

## Repository layout

```
config.sh                 cluster paths and settings shared by all job scripts (edit once)
transcribe/               stage 1: audio → transcript
  transcribe_audio_hpc.py
  benchmark_mp4_vs_wav.py
  pyproject.toml          the stage's dependencies, pinned to the versions we ran
  uv.lock                 exact version of every package, used by `uv sync`
  requirements.txt        the same pins, for pip
  sh/                     SLURM scripts: submit_*, test_*, benchmark_*
  logs/                   SLURM logs (job scripts write here)
describe/                 stage 2: frames → description
  describe_video_hpc.py
  configs/                model and sampling settings (hpc_v2.json = what we used)
  prompts/                description prompt (v5.md)
  pyproject.toml, uv.lock, requirements.txt
  sh/, logs/
embed/                    stage 3: video → vector
  embed_video_hpc.py
  configs/embed_config.json
  pyproject.toml, uv.lock, requirements.txt
  sh/, logs/
tools/
  progress.sh             live progress of a running array job
  move_logs.sh            sort SLURM logs into one folder per job
```

## Requirements

- **A SLURM cluster with large GPUs.** We used the Snellius `gpu_h100` partition (4 × H100 94 GB, 64 CPU cores and 720 GB RAM per node). Each task asks for a quarter node: 1 GPU, 14 CPU cores and 180 GB RAM.
- **Node-local scratch** for unpacking videos (`#SBATCH --constraint=scratch-node` on Snellius).
- **[uv](https://docs.astral.sh/uv/)** to install the Python environments. Install it with `curl -LsSf https://astral.sh/uv/install.sh | sh`. uv also downloads the right Python version for each stage: 3.12 for transcription and embedding, 3.13 for description. pip works too (see Setup).
- **ffmpeg** for the transcription stage.

## Input data

The input is a set of `.zip` archives containing `.mp4` files named `<video_id>.mp4`. The file name without its extension becomes `video_id` in every output. Files may sit in subfolders inside the archive, and `__MACOSX` entries are ignored.

Our archives were 4CAT exports (`tiktok-videos-via-urls-dataset-<hash>.zip`) with about 3,300 videos each, which fits comfortably within the job time limits. Collecting the videos is not part of this repository. We retrieved metadata and videos with [Pyktok](https://github.com/dfreelon/pyktok) via [4CAT](https://github.com/digitalmethodsinitiative/4cat), plus a custom browser script for videos Pyktok missed.

## Setup

1. **Clone the repository on the cluster.**

   ```bash
   git clone https://github.com/Project-AWeSoMe-UvA/tiktok-video-pipeline.git
   cd tiktok-video-pipeline
   ```

2. **Edit `config.sh`.** Set `PROJECT_DIR` to the folder where outputs should go. If you are not on Snellius, also check `JOB_SCRATCH` (node-local scratch) and `FFMPEG_MODULES`.

3. **List the archives to process**, one absolute path per line:

   ```bash
   ls /scratch-shared/$USER/zips/*.zip > zip_list.txt
   ```

4. **Create one environment per stage.** Each stage has its own `pyproject.toml` and `uv.lock`, pinned to the exact package versions that produced our results. They are separate because each stage needs a different vLLM version: 0.14.0 for transcription, 0.15.1 for description and 0.16.0 for embedding.

   ```bash
   for stage in transcribe describe embed; do
       (cd "$stage" && uv sync --locked)
   done
   ```

   This creates a `.venv` in each stage folder, which the job scripts activate. `--locked` makes uv stop with an error instead of changing the lockfile, so you get exactly the versions we used. Run it on the cluster: the lockfiles only cover Linux x86_64, because vLLM has no GPU builds for other platforms.

   Without uv, create a `.venv` with the stage's Python version and run `.venv/bin/pip install -r requirements.txt`. These files hold the same pinned versions, exported from the lockfiles.

5. **Download the models once, on a login node.** They take about 30 GB. If your home quota is small, set `HF_HOME` to a folder in your project space (for example in `~/.bashrc`) so downloads and jobs both use it.

   ```bash
   source describe/.venv/bin/activate
   hf download Qwen/Qwen3-ASR-1.7B
   hf download Qwen/Qwen3-VL-8B-Instruct-FP8
   hf download Qwen/Qwen3-VL-Embedding-8B
   deactivate
   ```

   The embedding job runs with `HF_HUB_OFFLINE=1`, so it needs this step. The other stages can download on first use, but pre-downloading stops dozens of jobs from fetching the same model at once.

6. **Run a smoke test for each stage.** Each test processes the first 256 videos (1,024 for embedding) of the first archive in `zip_list.txt`, or of `TEST_ZIP` if you set it in `config.sh`:

   ```bash
   (cd transcribe && sbatch sh/test_transcribe.sh)
   (cd describe   && sbatch sh/test_describe.sh)
   (cd embed      && sbatch sh/test_embed.sh)
   ```

   Check `<stage>/logs/*_test_<jobid>.out` for the first few records.

## Running a full dataset

Submit job scripts **from the stage's own folder**. Log paths are relative to it, and the scripts refuse to run anywhere else.

```bash
cd describe
NUM_ZIPS=$(wc -l < ../zip_list.txt)
sbatch --array=0-$((NUM_ZIPS - 1))%32 sh/submit_describe.sh
```

The same pattern works with `transcribe/sh/submit_transcribe.sh` and `embed/sh/submit_embed.sh`.

- **Concurrency.** `%32` caps how many archives are processed at once (32 GPUs = 8 full nodes). Set it to what your budget and queue allow.
- **Monitoring.** `bash ../tools/progress.sh descriptions` (or `transcriptions` / `embeddings`) shows finished archives, written records and running jobs.
- **Retries.** Once the array has finished, submit the same command again. Archives with a `.done` marker exit immediately. Transcription and description pick up where they stopped, skipping videos already in the `.jsonl`. Embedding restarts unfinished archives from the beginning.
- **Logs.** Logs go to `logs/<job>_<arrayjob>_<task>.out/.err` in the stage folder. Run `bash ../tools/move_logs.sh` to sort them into one folder per job.
- **Large datasets.** If storage is tight, work in batches. We copied ~500 archives at a time to scratch, ran all three stages, deleted them and moved on. This also keeps each array below SLURM's maximum array size.

### Compute used

These figures come from our 5.52 million videos on H100 GPUs. Each array task uses one GPU, so GPU-hours ≈ the sum of task run times.

| Stage | GPU-hours | GPU-hours per 1M videos | Job time limit |
|---|---:|---:|---:|
| Transcription | 472 | 86 | 2 h |
| Description | 1,202 | 218 | 1 h |
| Embedding | 711 | 129 | 1 h |
| **Total** | **2,385** | **433** | |

That works out to about 1.6 GPU-seconds per video for all three stages. Archives that hit the time limit are picked up again when you resubmit. For larger archives, you can raise `#SBATCH --time` instead.

## Outputs

Each stage writes its outputs under `PROJECT_DIR`:

```
transcriptions/<archive>.jsonl        {"video_id", "language", "transcript"}
descriptions/<archive>.jsonl          {"video_id", "filename", "description"}
embeddings/<archive>.npz              video_ids (N,), embeddings (N, 4096) float16
<stage>/<archive>_skipped.log         videos that could not be processed, with the reason
<stage>/.done_<archive>               marker: archive finished
```

To load everything into one table plus an embedding matrix:

```python
import glob
import numpy as np
import pandas as pd

root = "/projects/<your-project>"

def read_jsonl(pattern):
    # Keep TikTok IDs as strings: they are 19-digit numbers.
    return pd.concat(pd.read_json(f, lines=True, dtype={"video_id": str})
                     for f in sorted(glob.glob(pattern)))

transcripts = read_jsonl(f"{root}/transcriptions/*.jsonl")
descriptions = read_jsonl(f"{root}/descriptions/*.jsonl")
videos = descriptions.merge(transcripts, on="video_id", how="left")

ids, vecs = [], []
for f in sorted(glob.glob(f"{root}/embeddings/*.npz")):
    d = np.load(f)
    ids.append(d["video_ids"])
    vecs.append(d["embeddings"])
ids, vecs = np.concatenate(ids), np.vstack(vecs)  # 5.5M videos ≈ 45 GB in float16
```

See [embed/README.md](embed/README.md#searching-the-embeddings) for searching the embeddings with a text query.

## Lessons learned

- **Download videos as soon as possible after retrieving their metadata.** Videos are deleted or made private quickly. Of 9.92M unique video IDs in our donations, 2.86M had no metadata left by the time we retrieved it.
- **Check quality after every processing step, not only at the end.**
- **Optimize throughput early.** Small savings per video add up to large ones at this scale. Our bottleneck was data loading, not the models. Converting audio to 16 kHz WAV first and decoding video frames in parallel gave the biggest speed-ups, and FP8 quantization nearly halved the description model's GPU memory with negligible loss in quality.
- **Most of the hard problems were engineering problems:** storage quotas, file-count limits, data loading and job-level caching. Concurrent jobs on one node conflict if they share PyTorch/Triton/vLLM cache folders, so `setup_job_scratch` in `config.sh` gives every job its own.

## Known issues

- **Instrumental audio is mislabeled.** Videos with instrumental music but no speech are often labeled as Chinese (2.8% of our videos), sometimes Japanese, with a one-word transcript. Filter on transcript length before relying on language labels.
- **Videos without usable audio get no transcript.** If ffmpeg cannot extract the audio (for example, the video has no audio track), the video gets no transcription record. The error appears in the job's `.out` log.
- **Videos without decodable frames are skipped.** In the description stage they are listed in `<archive>_skipped.log`. In the embedding stage they are only reported in the job log.
- **`uv sync` always reinstalls decord.** In the description and embedding stages, every `uv sync` (and every `--dry-run`) lists `~ decord==0.6.0` as a reinstall, even right after a fresh install. The decord 0.6.0 wheel is named for any Python 3, but its internal metadata says Python 3.6, so uv never treats the installed copy as up to date. The reinstall puts back identical files and is harmless.

## Citation

If you use this code, please cite the poster:

```bibtex
@misc{mikalauskas2026harnessing,
  author       = {Mikalauskas, Konrad and Vondenhof, Inga and Beyens, Ine and Godard, Rebecca and van der Wal, Amber},
  title        = {Harnessing large-scale data donations: An open-source pipeline for turning millions of TikToks into analyzable data},
  year         = {2026},
  howpublished = {Poster presented at New Directions in Social Media Research 2026, Cambridge}
}
```

The pipeline builds on [vLLM](https://github.com/vllm-project/vllm), [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [Qwen3-VL-Embedding](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B), [qwen-vl-utils](https://pypi.org/project/qwen-vl-utils/), [decord](https://github.com/dmlc/decord) and [FFmpeg](https://ffmpeg.org/).

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

This work used the Dutch national e-infrastructure with the support of the SURF Cooperative.
