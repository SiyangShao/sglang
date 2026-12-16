"""Batch-1 latency probe for a single-user OpenAI-compatible server.

Streams chat completions one at a time and reports TTFT and decode speed
(output tokens after the first / time after the first token).

  python3 bench_latency.py --base-url http://127.0.0.1:30000/v1 --doc some.md
"""

import argparse
import json
import statistics
import time
import uuid
import urllib.request

SHORT_PROMPT = (
    "Translate into Chinese: The quarterly report shows that revenue grew by "
    "twelve percent, mostly driven by subscriptions in Europe, while costs "
    "stayed flat. Then explain in three sentences why that matters to investors."
)


def _stream_chat(base_url, model, messages, max_tokens, extra_body):
    # A unique leading tag defeats the prefix cache, so TTFT is a cold prefill.
    nonce = f"[req {uuid.uuid4().hex[:8]}] "
    messages = [{**messages[0], "content": nonce + messages[0]["content"]}]
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.8,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
        **extra_body,
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    usage = None
    with urllib.request.urlopen(req) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                if t_first is None and (
                    delta.get("content") or delta.get("reasoning_content")
                ):
                    t_first = time.perf_counter()
    t_end = time.perf_counter()
    out_tokens = usage["completion_tokens"]
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": out_tokens,
        "ttft_ms": (t_first - t0) * 1000,
        "decode_tok_s": (out_tokens - 1) / (t_end - t_first),
        "e2e_s": t_end - t0,
    }


def _run_case(args, name, messages):
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
    _stream_chat(args.base_url, args.model, messages, 16, extra_body)  # warmup
    runs = [
        _stream_chat(args.base_url, args.model, messages, args.max_tokens, extra_body)
        for _ in range(args.repeats)
    ]
    med = {k: statistics.median(r[k] for r in runs) for k in runs[0]}
    print(
        f"{name:>6}: prompt={med['prompt_tokens']:.0f} tok, "
        f"out={med['output_tokens']:.0f} tok, TTFT={med['ttft_ms']:.1f} ms, "
        f"decode={med['decode_tok_s']:.1f} tok/s, e2e={med['e2e_s']:.2f} s "
        f"(median of {args.repeats})"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    p.add_argument("--model", default="default")
    p.add_argument("--doc", required=True, help="text file to summarize")
    p.add_argument("--doc-chars", type=int, default=8000)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()

    _run_case(args, "short", [{"role": "user", "content": SHORT_PROMPT}])
    with open(args.doc) as f:
        doc = f.read()[: args.doc_chars]
    _run_case(
        args,
        "long",
        [{"role": "user", "content": f"Summarize the following document:\n\n{doc}"}],
    )


if __name__ == "__main__":
    main()
