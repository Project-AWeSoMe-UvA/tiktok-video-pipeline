# Embedding: what it's about

`embed_video_hpc.py` turns every video in a `.zip` archive into a 4,096-dimensional vector with [Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B), using vLLM's pooling runner. Videos about similar things end up close together, so you can find videos on a topic with a text query or another video, even when they share no keywords.

## How it works

1. **Skip, extract and check.** If the output `.npz` already exists, the archive is skipped. Otherwise every `.mp4` is extracted to node-local scratch (`$TMPDIR`) and opened with decord, and videos without frames are dropped.
2. **Decode frames in parallel.** For each batch, 6 worker threads decode frames in parallel: one frame per second, at most 151,200 pixels per frame. Each video is paired with a system message holding the task **instruction**.
3. **Embed.** `llm.embed()` turns the batch into vectors.
4. **Save.** When all batches are done, all vectors are saved as float16 in one compressed `.npz` file.

**Why threads?** The model's forward pass is nearly instant, so decoding video frames on the CPU was the bottleneck. Running the decoding in parallel threads cut preparation time substantially. We settled on batches of 128 and 6 workers, because larger values caused occasional out-of-memory job kills.

## Running

Run these from this folder, after the setup in the [main README](../README.md#setup). The model must be downloaded beforehand, because the full run uses `HF_HUB_OFFLINE=1`.

| Script | What it does |
|---|---|
| `sbatch sh/test_embed.sh` | Smoke test on the first `N_VIDEOS` (default 1024) videos of the test archive; prints the output's shape |
| `sbatch --array=0-<N-1>%32 sh/submit_embed.sh` | Full run: one array task per archive in `zip_list.txt` |
| `sbatch sh/benchmark_batch_size.sh` | Throughput at each batch size in `BATCH_SIZES` (default `32 64 128 256 512`) |

To process a single archive in an interactive GPU session:

```bash
source .venv/bin/activate
python embed_video_hpc.py --config configs/embed_config.json \
    --zip-path /path/to/videos.zip --output embeddings.npz
```

## Options

Settings are read from `configs/embed_config.json`. Command-line flags override them.

| Key | Flag | Our value | Meaning |
|---|---|---|---|
| `model_id` | `--model-id` | `Qwen/Qwen3-VL-Embedding-8B` | Hugging Face model ID or local path |
| `instruction` | `--instruction` | `Retrieve videos relevant to the user's query.` | Task instruction given to the model as the system message. **Use the same instruction for queries.** |
| `batch_size` | `--batch-size` | 128 | Videos per `llm.embed()` call |
| `fps` | `--fps` | 1.0 | Frames sampled per second of video |
| `max_pixels` | `--max-pixels` | 151200 | Maximum pixels per frame (e.g. 360 × 420) |
| `embed_dim` | `--embed-dim` | null (4096) | Shorten vectors to fewer dimensions; the model supports Matryoshka truncation |
| `max_model_len` | `--max-model-len` | 32768 | Maximum context length in tokens |
| `gpu_memory_utilization` | `--gpu-memory-utilization` | 0.92 | Share of GPU memory vLLM may use |
| `tensor_parallel_size` | `--tensor-parallel-size` | 1 | GPUs per model instance |
| `max_videos` | `--max-videos` | null | Only process the first N videos (for testing) |

The number of decoding threads (6) is set in the script.

## Output

`<archive>.npz` contains two arrays:

```python
import numpy as np

d = np.load("embeddings/<archive>.npz")
d["video_ids"]    # shape (N,), video IDs as strings
d["embeddings"]   # shape (N, 4096), float16, unit length
```

## Searching the embeddings

To find videos about a topic, embed a text query with **the same model and the same instruction**, then rank videos by cosine similarity. The query is built the same way the pipeline builds its video inputs. This needs a GPU:

```python
import numpy as np
from transformers import AutoProcessor
from vllm import LLM

MODEL = "Qwen/Qwen3-VL-Embedding-8B"
INSTRUCTION = "Retrieve videos relevant to the user's query."  # must match configs/embed_config.json

llm = LLM(model=MODEL, runner="pooling", trust_remote_code=True, max_model_len=8192)
processor = AutoProcessor.from_pretrained(MODEL)

def embed_text(query: str) -> np.ndarray:
    messages = [
        {"role": "system", "content": [{"type": "text", "text": INSTRUCTION}]},
        {"role": "user", "content": [{"type": "text", "text": query}]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    vec = np.asarray(llm.embed([{"prompt": prompt}])[0].outputs.embedding, dtype=np.float32)
    return vec / np.linalg.norm(vec)

d = np.load("embeddings/<archive>.npz")
vecs = d["embeddings"].astype(np.float32)
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

scores = vecs @ embed_text("people testing a viral hair-curling hack")
for i in np.argsort(-scores)[:10]:
    print(d["video_ids"][i], round(float(scores[i]), 3))
```

## Performance and caveats

- **Cost.** Embedding took about 129 H100 GPU-hours per million videos, roughly 28 minutes for an archive of ~3,500 videos.
- **Restarts.** Results are written only once the whole archive is finished. If a job is killed or hits its 1-hour limit, that archive starts over on resubmission. Raise `#SBATCH --time` if your archives are much larger than ours.
- **Skipped videos.** Videos without decodable frames are reported in the job's `.out` log but not written to a separate log file.
