"""Compare LoRA adapters (CPU only, no GPU needed).

usage: python tools/compare_adapters.py adapters/ft_gemma4_e4b_v3 adapters/ft_gemma4_e4b_real [more ...]
Each folder must hold adapter_model.safetensors (download from HF ape-llama-sinmmlu/<config> first).

Prints per adapter: number of LoRA modules, max |lora_B| (about 0 => never trained), mean ||delta W||_F.
Prints per pair: byte-identical?, cosine similarity of the full delta W (B @ A), and ratio of their norms.
 - identical / cosine 1.000  -> same adapter uploaded twice (copy mistake)
 - cosine ~ 0                -> different adapters; equal eval scores come from something else
 - cosine high, norms tiny   -> both barely moved from the seed-42 init (shared seed explains similar flips)
"""
import itertools
import sys

import torch
from safetensors.torch import load_file


def load(folder):
    return load_file(f"{folder}/adapter_model.safetensors")


def modules(sd):
    out = {}
    for k in sd:
        if ".lora_A." in k:
            out[k.split(".lora_A.")[0]] = (k, k.replace(".lora_A.", ".lora_B."))
    return out


def gram(sd, mods, m):
    a, b = mods[m]
    return sd[a].float(), sd[b].float()


def inner(x, y):
    """<B1 A1, B2 A2>_F = sum((B1^T B2) * (A1 A2^T)) - only r x r matrices, no full delta W."""
    (a1, b1), (a2, b2) = x, y
    return ((b1.T @ b2) * (a1 @ a2.T)).sum().item()


def main(folders):
    sds = {}
    for f in folders:
        print("loading", f, flush=True)
        sds[f] = load(f)
    for f, sd in sds.items():
        mods = modules(sd)
        bmax = max(sd[b].float().abs().max().item() for _, b in mods.values())
        norms = [inner(gram(sd, mods, m), gram(sd, mods, m)) ** 0.5 for m in mods]
        print(f"{f}: {len(mods)} modules | max|lora_B| = {bmax:.3e} | mean ||dW||_F = {sum(norms)/len(norms):.3e}", flush=True)
    for f1, f2 in itertools.combinations(folders, 2):
        s1, s2 = sds[f1], sds[f2]
        m1, m2 = modules(s1), modules(s2)
        common = sorted(set(m1) & set(m2))
        ident = len(common) == len(m1) == len(m2) and all(
            torch.equal(s1[k], s2[k]) for m in common for k in m1[m]
        )
        dot = n1 = n2 = 0.0
        for m in common:
            x, y = gram(s1, m1, m), gram(s2, m2, m)
            dot += inner(x, y); n1 += inner(x, x); n2 += inner(y, y)
        cos = dot / ((n1 ** 0.5) * (n2 ** 0.5) + 1e-30)
        print(f"{f1} vs {f2}: identical={ident} | cosine(dW) = {cos:.4f} | norm ratio = {(n1 ** 0.5) / ((n2 ** 0.5) + 1e-30):.3f}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1:])
