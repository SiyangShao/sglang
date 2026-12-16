# Qwen3.5-4B (AWQ int4 + MTP) on a 6 GB RTX 3060 Laptop

Single-user, latency-first OpenAI-compatible server on one RTX 3060 Laptop GPU
(sm_86, 6 GB, ~5.5 GB usable). The server's model name is `qwen3.5-4b` and it
listens on port 30000. Thinking is off by default; a request can turn it on.

| | |
|---|---|
| Model | `cyankiwi/Qwen3.5-4B-AWQ-4bit` (compressed-tensors W4A16, group 32, MTP head included), vision tower removed |
| Image | `lmsysorg/sglang:v1.0.0` plus one backported upstream fix (see `Dockerfile`) |
| Context | 32k tokens (KV pool is 33.4k tokens) |
| Concurrency | 2 requests |
| Batch-1 latency | ~100-110 tok/s decode; TTFT ~90 ms (60-token prompt), ~0.95 s (2k-token prompt) |
| gsm8k (sgl-eval, 200 questions, non-thinking) | 0.915 |

## First-time setup

```bash
cd deploy/local-3060

# 1. Download the 4-bit checkpoint (4 GB).
hf download cyankiwi/Qwen3.5-4B-AWQ-4bit

# 2. Make the text-only copy the server loads (stdlib only, ~10 s; adds 3.4 GB under
#    ~/.cache/huggingface/text-only/).
python3 make_text_only.py \
  ~/.cache/huggingface/hub/models--cyankiwi--Qwen3.5-4B-AWQ-4bit/snapshots/* \
  ~/.cache/huggingface/text-only/Qwen3.5-4B-AWQ-4bit-text

# 3. Build the image. This adds one layer to lmsysorg/sglang:v1.0.0 (16 GB pull).
#    Needs the local `default` builder (`docker buildx use default`): a
#    docker-container buildx builder would copy the 39 GB base image into itself.
docker compose build
```

## Start / stop / logs

```bash
docker compose up -d          # first start ~8 min (nvcc builds Marlin), later ~1.5 min
docker compose ps             # STATUS turns "healthy" once /health answers
docker compose logs -f
docker compose stop           # free the GPU; `docker compose start` to resume
docker compose down           # remove the container (JIT cache volume is kept)
```

The port is published only on `127.0.0.1` and this host's Tailscale address
(`TAILSCALE_IP`, default `100.72.111.51`), not on the LAN. There is no API key.
Docker must be able to bind the Tailscale address when the container starts, so
if the host reboots and the container comes up before `tailscale0` has its
address, start it again with `docker compose up -d`.

The `sglang-jit-cache` volume keeps the nvcc, triton, and autotune caches.
Deleting it makes the next start compile everything again.

## Calling it

```bash
curl -s http://127.0.0.1:30000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3.5-4b",
  "messages": [{"role": "user", "content": "Translate into English: 今天下午三点开项目评审会。"}],
  "temperature": 0.7, "top_p": 0.8, "max_tokens": 512
}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="none")
resp = client.chat.completions.create(
    model="qwen3.5-4b",
    messages=[{"role": "user", "content": "Summarize: ..."}],
    temperature=0.7, top_p=0.8, presence_penalty=1.5,  # Qwen3.5 non-thinking defaults
    # extra_body={"chat_template_kwargs": {"enable_thinking": True}},  # opt in to thinking
)
print(resp.choices[0].message.content)
```

With thinking on, the reasoning comes back in `message.reasoning_content`
(`--reasoning-parser qwen3`). Tool calls use `--tool-call-parser qwen3_coder`.

To measure latency: `python3 bench_latency.py --doc <some text file>`. It measures batch-1
TTFT and decode tok/s with streaming, and a nonce at the start of each prompt
keeps the prefix cache from hiding prefill time.

## Why each choice

**Checkpoint.** BF16 Qwen3.5-4B is 9.3 GB and the GPU has no FP8 tensor
cores, so the weights have to be int4. Two int4 checkpoints load on
SGLang v1.0.0 with sm_86 Marlin kernels:

| checkpoint | format | GPU weights | gsm8k no MTP | gsm8k MTP + bf16 SSM | decode tok/s (no MTP) |
|---|---|---|---|---|---|
| `cyankiwi/Qwen3.5-4B-AWQ-4bit` | compressed-tensors W4A16 g32, MTP int4 | 3.29 GB | 0.905 | **0.915** | 80.5 |
| `vastai-ais/Qwen3.5-4B-AutoRound-GPTQ-Int4` | GPTQ g128, MTP bf16 | 3.17 GB | 0.880 | 0.890 | 84.7 |

AWQ scored higher in both runs. With MTP on, both run at the same speed.
`RedHatAI/Qwen3.5-4B-quantized.w4a16` keeps GDN in BF16 (5.3 GB file) and is too large.
`QuantTrio/Qwen3.5-4B-AWQ` leaves every attention and GDN projection unquantized (6 GB).

**No vision tower.** `--language-model-only` is rejected for
`Qwen3_5ForConditionalGeneration` in v1.0.0, so the VLM would load its
0.67 GB vision tower anyway. `make_text_only.py` rewrites the checkpoint as
`Qwen3_5ForCausalLM` by renaming tensors only. It keeps the MTP head and the
quant config, and nothing is re-quantized. That 0.67 GB goes to the KV pool
(13.7k -> 25.7k tokens without MTP). Tokenization matches the
official tokenizer exactly. The transformers warning about "incorrect regex
pattern" on startup is a false positive.

**MTP (NEXTN, steps 2 / topk 1 / draft tokens 3).** At batch 1, decode is
limited by memory bandwidth. Each token reads about 3.3 GB: 2.0 GB of int4 layers
plus the 1.27 GB tied BF16 embedding/lm_head, against ~336 GB/s, so the ceiling
is ~100 tok/s and plain decode reaches 80-85. MTP raises decode to ~100-110 tok/s
(+25-35%) at an accept length of ~2.5. The cookbook default 3/1/4 is no faster
(each draft step reads the 1.27 GB lm_head again) and costs 4.7k more KV tokens.
1/1/2 is slower. MTP adds ~20 ms of TTFT on short prompts (the draft extend).

MTP needs the backported fix in the `Dockerfile` (upstream #46210, gated by
`SGLANG_ENABLE_EMBED_REPLICATION=1`, which changes nothing else at TP=1).
Without it, v1.0.0 shares the target embedding with the draft only after the KV
and mamba pools are sized. The draft's own temporary 1.27 GB embedding is counted
as used memory and startup fails with "Not enough GPU memory for hybrid state cache".

**`--mamba-ssm-dtype bfloat16`.** GDN state is fp32 by default, and each
request needs 5 state slots plus 3 intermediate MTP states (~49 MB each in fp32).
bf16 halves that, so the KV pool grows from 16.7k to 33.4k tokens and 32k
context fits. Speed is unchanged, and gsm8k did not drop (0.915).

**`--attention-backend triton`.** Its latency matches flashinfer (85.0 vs 84.7
tok/s, same TTFT), and it skips flashinfer's 384 MB workspace, which with MTP
on is the difference between starting and OOM.

**`--cuda-graph-backend-prefill disabled`.** The default prefill graph
captures up to 2048 tokens and OOMs. A 512-token cap cut short-prompt TTFT
from 91 to 65 ms but OOMed on a 2k-token prompt.

**`--sleep-on-idle`.** Without it the idle scheduler busy-polls: one CPU core
at ~95% and the GPU held in P0 (1425 MHz, ~27 W) with no requests. With it the
scheduler blocks on its request sockets (woken at once by a request): idle CPU
drops to ~2% and the GPU to P8 (210 MHz, ~17 W). Short-prompt TTFT after 15 s of
idle was 87-100 ms, no slower than back-to-back requests, and decode is unchanged.

**Memory.** `--mem-fraction-static 0.88` leaves room for the
triton autotuner's 256 MB scratch buffer and chunked-prefill activations.
With `--max-running-requests 2 --max-mamba-cache-size 10` (5 mamba slots per
request), a second concurrent request waits instead of OOMing.
`--cuda-graph-max-bs-decode 2` captures only the batch sizes it can use.

## Measurements (batch 1, 256 output tokens, median of 5-7, temperature 0.7)

"short" is a 61-token translate/explain prompt. "long" is a summary of a
2120-token markdown document. All numbers use thinking off, and every row uses
ignore_eos so the output length is fixed.

| config | KV tokens | short TTFT | short decode | long TTFT | long decode |
|---|---|---|---|---|---|
| AWQ, flashinfer, no MTP | 25.7k | 70 ms | 80.5 tok/s | 946 ms | 79.3 tok/s |
| GPTQ, flashinfer, no MTP | 26.5k | 69 ms | 84.7 | 829 ms | 82.6 |
| GPTQ, triton, no MTP | 26.5k | 69 ms | 85.0 | 841 ms | 82.3 |
| GPTQ, triton, MTP 3/1/4 | 11.9k | 98 ms | 100.1 | 882 ms | 107.4 |
| GPTQ, triton, MTP 2/1/3 | 16.7k | 91 ms | 105.2 | 888 ms | 106.5 |
| GPTQ, triton, MTP 1/1/2 | 21.4k | 85 ms | 102.4 | 871 ms | 99.1 |
| GPTQ, triton, MTP 2/1/3, bf16 SSM | 32.0k | 92 ms | 107.6 | 891 ms | 108.1 |
| GPTQ, ... + prefill graph <=512 | 16.7k | 66 ms | 92.5 | OOM | - |
| **AWQ, triton, MTP 2/1/3, bf16 SSM (deployed)** | **33.4k** | **92 ms** | **~100-103** | **~900-960 ms** | **~111-113** |

Deployed config, other checks: a 27.7k-token prompt has a 16.0 s TTFT and
decodes at 71.6 tok/s. Two concurrent ~9k-token summaries finish in 11.7 s.
GPU memory use is 5.79 / 6.14 GB.

Accuracy: sgl-eval 0.1.3 `gsm8k`, 200 questions, temperature 0.7, top_p 0.8,
`enable_thinking=false`, max_tokens 2048, seed 0 (Qwen3.5's non-thinking
settings; sgl-eval cannot send presence_penalty, so 2% of answers hit
max_tokens while looping). Scores are listed above. No BF16 reference was run,
because BF16 does not fit on this GPU.

## Differences from the Qwen3.5 cookbook

The cookbook (`docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`) for 4B on NVIDIA:
BF16 `Qwen/Qwen3.5-4B`, tp 1, `--mem-fraction-static 0.8`, default context
(262k), `--reasoning-parser qwen3 --tool-call-parser qwen3_coder`, optional
MTP `NEXTN 3/1/4` with `--mamba-radix-cache-strategy extra_buffer`.

- Third-party int4 checkpoint instead of BF16: BF16 needs 9.3 GB.
- Text-only copy of the checkpoint: frees 0.67 GB; v1.0.0 rejects `--language-model-only` for this arch.
- Context 32k instead of 262k (and not the >=128k the cookbook recommends for
  thinking): the KV pool holds 33k tokens. Long thinking traces can hit the limit.
- MTP 2/1/3 instead of 3/1/4: as fast, with 40% more KV.
- `--mamba-ssm-dtype bfloat16` (the cookbook sets it only for AMD): doubles the KV pool.
- `--attention-backend triton`, prefill CUDA graph off, mem fraction 0.88,
  2 running requests: 6 GB memory budget, see above.
- Thinking off by default (`--default-chat-template-kwargs`): the workload is
  translation and summarization. A request can still turn it on.
- `extra_buffer` is not set explicitly; it is already the v1.0.0 default here.
