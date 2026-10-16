"""Count parameters WITHOUT downloading the weights (reads checkpoint headers).

Counts the original checkpoint, which is what the 8B rule uses: quantisation
does not reduce the count, and LoRA adapters are added on top.

    python tools/count_params.py Qwen/Qwen2.5-7B-Instruct Qwen/Qwen3-4B google/gemma-3-4b-it
    python tools/count_params.py Qwen/Qwen2.5-7B-Instruct --adapter outputs/adapter

Gated models (Llama, Gemma): run `hf auth login` and accept the licence on
the model page first.
"""

from __future__ import annotations

import argparse
from pathlib import Path

LIMIT = 8_000_000_000


def hub_count(model_id: str, revision: str | None = None) -> int:
    from huggingface_hub import get_safetensors_metadata

    meta = get_safetensors_metadata(model_id, revision=revision)
    return sum(meta.parameter_count.values())


def local_count(folder: str) -> int:
    from safetensors import safe_open

    total = 0
    files = sorted(Path(folder).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {folder}")
    for f in files:
        with safe_open(str(f), framework="pt") as st:
            for name in st.keys():
                shape = st.get_slice(name).get_shape()
                n = 1
                for d in shape:
                    n *= d
                total += n
    return total


def count(source: str, revision: str | None = None) -> int:
    return local_count(source) if Path(source).is_dir() else hub_count(source, revision)


def tensor_sizes(source: str, revision: str | None = None) -> dict[str, int]:
    """{tensor name: number of parameters}, from the checkpoint headers only (no weights downloaded)."""
    sizes: dict[str, int] = {}
    if Path(source).is_dir():
        from safetensors import safe_open

        for f in sorted(Path(source).glob("*.safetensors")):
            with safe_open(str(f), framework="pt") as st:
                for name in st.keys():
                    n = 1
                    for d in st.get_slice(name).get_shape():
                        n *= d
                    sizes[name] = n
        return sizes
    from huggingface_hub import get_safetensors_metadata

    meta = get_safetensors_metadata(source, revision=revision)
    for fm in meta.files_metadata.values():
        for name, t in fm.tensors.items():
            n = 1
            for d in t.shape:
                n *= d
            sizes[name] = n
    return sizes


def part_of(name: str) -> str:
    """Which component a tensor belongs to (by name). Embeddings are split out because they can be large."""
    low = name.lower()
    if "vision" in low or "image" in low:
        return "vision"
    if "audio" in low:
        return "audio"
    if "per_layer" in low:
        return "text: per-layer embeddings"
    if "embed_tokens" in low or "lm_head" in low:
        return "text: token embeddings / lm_head"
    return "text: transformer layers + other"


def breakdown(source: str, revision: str | None = None) -> dict[str, int]:
    parts: dict[str, int] = {}
    for name, n in tensor_sizes(source, revision).items():
        parts[part_of(name)] = parts.get(part_of(name), 0) + n
    return parts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="HF model ids or local folders")
    ap.add_argument("--adapter", help="LoRA adapter folder, added to EACH model's count")
    ap.add_argument("--revision")
    ap.add_argument("--breakdown", action="store_true",
                    help="also split each model into text / vision / audio parts; the 'text-only' line is the "
                         "count when vision and audio encoders are not loaded (organisers: unused encoders do not count)")
    args = ap.parse_args(argv)

    adapter = local_count(args.adapter) if args.adapter else 0
    if adapter:
        print(f"adapter {args.adapter}: {adapter:,}")
    for m in args.models:
        try:
            n = count(m, args.revision) + adapter
        except Exception as e:  # keep going for the other models
            print(f"{m}: ERROR {type(e).__name__}: {e}")
            continue
        flag = "OK" if n <= LIMIT else "OVER 8B - NOT ALLOWED"
        print(f"{m}: {n:,} ({n / 1e9:.3f}B)  {flag}")
        if args.breakdown:
            try:
                parts = breakdown(m, args.revision)
            except Exception as e:
                print(f"  breakdown ERROR {type(e).__name__}: {e}")
                continue
            for k, v in sorted(parts.items()):
                print(f"  {k:36s} {v:>16,} ({v / 1e9:.3f}B)")
            text = sum(v for k, v in parts.items() if k.startswith("text")) + adapter
            flag = "OK" if text <= LIMIT else "OVER 8B - NOT ALLOWED"
            print(f"  text-only (+ adapter) {text:,} ({text / 1e9:.3f}B)  {flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
