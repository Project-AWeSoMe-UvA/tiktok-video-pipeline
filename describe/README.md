# Description: what is shown

`describe_video_hpc.py` writes a factual, visual-only description of every video in a `.zip` archive with [Qwen3-VL-8B-Instruct-FP8](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8), served with vLLM. The descriptions are designed to complement the transcripts. They cover what a viewer sees: on-screen text quoted exactly (including usernames), the people in the video, facial expressions, actions and scene layout. They leave out what can be heard.

## How it works

1. **Resume and extract.** The script lists the `.mp4` files in the archive, skips videos already present in the output file, and extracts the rest to node-local scratch (`$TMPDIR`).
2. **Check files.** For each batch of `batch_size` videos, every file is first opened with decord. Files that are unreadable or have no video frames are skipped and written to `<output>_skipped.log`.
3. **Sample frames.** qwen-vl-utils samples one frame per second and resizes each frame to at most 151,200 pixels (for example 360 × 420). The frames and the prompt are then wrapped in the Qwen3-VL chat template.
4. **Generate.** The whole batch is described in one vLLM call, with chunked prefill and prefix caching on. One JSON line per video is appended to the output and flushed to disk after every batch.

Despite the low resolution, the model reliably picked up fine detail such as on-screen text, TikTok usernames, facial expressions and clothing.

## The prompt

[`prompts/v5.md`](prompts/v5.md) is the final description prompt. We developed it iteratively: generate 64 test descriptions, adjust the prompt for mistakes, omissions and irrelevant detail, and repeat. We stopped once the descriptions were detailed enough and consistent across repeated runs. Its main rules:

- Describe what is **seen**, not what is heard or what it might mean.
- Quote all on-screen text exactly, early in the description.
- Write flowing prose, with no labels or bullet points.
- Do not speculate about intent, mood or purpose, and do not state what is absent.
- Do not assume gender unless it is clearly indicated visually or in text.
- Aim for about 400 characters, and at most 800 for complex videos.

To try a different prompt, save it as a new `.md` file in `prompts/`. Copy `configs/hpc_v2.json` to a new config that points `"prompt"` at your file, then run:

```bash
CONFIG_FILE=configs/my_config.json sbatch sh/test_describe.sh
```

## Running

Run these from this folder, after the setup in the [main README](../README.md#setup):

| Script | What it does |
|---|---|
| `sbatch sh/test_describe.sh` | Smoke test on the first `N_VIDEOS` (default 256) videos of the test archive |
| `sbatch --array=0-<N-1>%32 sh/submit_describe.sh` | Full run: one array task per archive in `zip_list.txt` |
| `sbatch sh/benchmark_batch_size.sh` | Throughput at each batch size in `BATCH_SIZES` (default `128 256 512`) |

Every script uses `configs/hpc_v2.json` unless you set `CONFIG_FILE`.

To process a single archive in an interactive GPU session:

```bash
source .venv/bin/activate
python describe_video_hpc.py --config configs/hpc_v2.json \
    --zip-path /path/to/videos.zip --output descriptions.jsonl
```

## Configs

| File | Use |
|---|---|
| `configs/hpc_v2.json` | Settings for our full run, and the default for all scripts |
| `configs/hpc_v1.json` | Earlier settings: temperature 0.4, batch size 16, no repetition penalty |
| `configs/age_prompt.json` with `prompts/age_prompt.md` | **Experimental, not used for our results.** Asks a different model (`Qwen/Qwen3.5-9B`) for each visible person's age category and apparent gender, as JSON. `describe_video_hpc.py` does not read its `min_p`, `presence_penalty` and `enable_thinking` keys; it prints a warning and ignores them. |

Config keys can also be passed as command-line flags (`--batch-size`, `--temperature`, …), which override the config file. The exception is `repetition_penalty`, which can only be set in the config file.

| Key | `hpc_v2.json` | Meaning |
|---|---|---|
| `prompt` | `prompts/v5.md` | Markdown file with the prompt |
| `model_id` | `Qwen/Qwen3-VL-8B-Instruct-FP8` | Hugging Face model ID or local path |
| `fps` | 1.0 | Frames sampled per second of video |
| `max_new_tokens` | 512 | Maximum description length in tokens |
| `temperature`, `top_p`, `top_k` | 0.5, 0.9, 40 | Sampling settings |
| `repetition_penalty` | 1.1 | Stops the model from repeating itself in a loop |
| `batch_size` | 128 | Videos per vLLM call |
| `gpu_memory_utilization` | 0.92 | Share of GPU memory vLLM may use |
| `tensor_parallel_size` | 1 | GPUs per model instance |
| `max_model_len` | 32768 | Maximum context length in tokens |
| `max_videos` | null | Only process the first N videos (for testing) |
| `zip_path`, `output` | | Normally passed on the command line by the job scripts |

The per-frame pixel limit (360 × 420) is set in `prepare_vllm_input()` in the script, not in the config.

## Output

`<archive>.jsonl` has one line per video:

```json
{"video_id": "7300000000000000001", "filename": "7300000000000000001.mp4", "description": "A woman stands in a kitchen holding a whisk. On-screen text reads \"day 3 of learning to bake\" ..."}
```

The median description in our data was about 156 words.

## Performance

- **Cost.** This is the most expensive stage, at about 218 H100 GPU-hours per million videos, roughly half of the total compute. A ~3,500-video archive took 47 minutes on average.
- **Time limit.** The job limit is 1 hour. Archives that run over it resume where they stopped when you resubmit.
- **FP8.** The FP8 model nearly halves GPU memory use compared with BF16, with negligible loss in description quality.
- **Batch size.** Throughput levelled off at a batch size of 256 (about 3–5 videos per second on one H100, depending on the archive). We use 128 to leave memory headroom.
- **Repetition penalty and token cap.** A repetition penalty of 1.1 stops the model from getting stuck repeating a phrase. The 512-token cap keeps runaway outputs from eating the compute budget.
