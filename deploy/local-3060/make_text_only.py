"""Strip the vision tower from a Qwen3.5 (dense) VLM checkpoint.

SGLang v1.0.0 rejects --language-model-only for Qwen3_5ForConditionalGeneration,
so the VLM always loads its ~0.67 GB vision tower. This writes a text-only copy
(arch Qwen3_5ForCausalLM, model_type qwen3_5_text) that keeps the MTP head and
the quantization config, by renaming safetensors entries byte-for-byte; no
tensor is dequantized or re-quantized. Needs only the Python stdlib.

  python3 make_text_only.py <src_snapshot_dir> <dst_dir>
"""

import json
import os
import shutil
import struct
import sys

_SRC_TEXT_PREFIX = "model.language_model."
_DST_TEXT_PREFIX = "model."
_COPY_FILES = (
    "chat_template.jinja",
    "generation_config.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


def _rename(name):
    if "visual" in name:
        return None
    if name.startswith(_SRC_TEXT_PREFIX):
        return _DST_TEXT_PREFIX + name[len(_SRC_TEXT_PREFIX) :]
    return name


def _rename_ignore_entry(entry):
    if "visual" in entry:
        return None
    return entry.replace(_SRC_TEXT_PREFIX, _DST_TEXT_PREFIX)


def _text_config(src_config):
    cfg = dict(src_config["text_config"])
    cfg["architectures"] = ["Qwen3_5ForCausalLM"]
    cfg["model_type"] = "qwen3_5_text"
    cfg["tie_word_embeddings"] = src_config.get(
        "tie_word_embeddings", cfg.get("tie_word_embeddings", False)
    )
    quant = src_config.get("quantization_config")
    if quant is not None:
        quant = dict(quant)
        if "ignore" in quant:
            quant["ignore"] = [
                r for r in map(_rename_ignore_entry, quant["ignore"]) if r is not None
            ]
        if "modules_to_not_convert" in quant:
            quant["modules_to_not_convert"] = [
                m for m in quant["modules_to_not_convert"] if m != "visual"
            ]
        cfg["quantization_config"] = quant
    return cfg


def _read_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n)), 8 + n


def _rewrite_safetensors(src_paths, dst_path):
    entries = []  # (new_name, meta, src_path, abs_begin, nbytes)
    for path in src_paths:
        header, data_start = _read_header(path)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            new_name = _rename(name)
            if new_name is None:
                continue
            begin, end = meta["data_offsets"]
            entries.append((new_name, meta, path, data_start + begin, end - begin))
    entries.sort(key=lambda e: e[0])

    new_header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for new_name, meta, _, _, nbytes in entries:
        new_header[new_name] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header_bytes = json.dumps(new_header, separators=(",", ":")).encode()
    header_bytes += b" " * (-len(header_bytes) % 8)

    handles = {p: open(p, "rb") for p in src_paths}
    try:
        with open(dst_path, "wb") as out:
            out.write(struct.pack("<Q", len(header_bytes)))
            out.write(header_bytes)
            for _, _, path, begin, nbytes in entries:
                f = handles[path]
                f.seek(begin)
                out.write(f.read(nbytes))
    finally:
        for f in handles.values():
            f.close()
    return len(entries), offset


def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(src, "config.json")) as f:
        src_config = json.load(f)
    if src_config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
        sys.exit(f"unexpected architectures: {src_config.get('architectures')}")
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(_text_config(src_config), f, indent=2)
    for name in _COPY_FILES:
        if os.path.exists(os.path.join(src, name)):
            shutil.copyfile(os.path.join(src, name), os.path.join(dst, name))

    shards = sorted(
        os.path.join(src, n) for n in os.listdir(src) if n.endswith(".safetensors")
    )
    count, nbytes = _rewrite_safetensors(shards, os.path.join(dst, "model.safetensors"))
    print(f"wrote {count} tensors, {nbytes / 1e9:.2f} GB to {dst}")


if __name__ == "__main__":
    main()
