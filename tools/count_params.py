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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="HF model ids or local folders")
    ap.add_argument("--adapter", help="LoRA adapter folder, added to EACH model's count")
    ap.add_argument("--revision")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
