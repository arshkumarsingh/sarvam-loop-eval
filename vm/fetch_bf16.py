"""Fetch an FP32 checkpoint and store it as BF16, one shard at a time.

Sarvam-30B is published in FP32 (128.7 GB), which does not fit the VM disk next to Sarvam-105B.
Each shard is downloaded, converted and written back before the next, so the disk never holds
more than one FP32 shard beyond what is already there.

Tensors that vLLM keeps in FP32 stay FP32: the MoE router (`*.mlp.gate.weight` and
`*.mlp.gate.expert_bias`, with `router_dtype: fp32`). Everything else becomes BF16, which is what
vLLM does when it loads the FP32 checkpoint with dtype bfloat16, so the model built from these
files is identical.

Idempotent: converted shards are listed in <out>/.bf16_done.json and skipped on a rerun.

    python vm/fetch_bf16.py sarvamai/sarvam-30b /home/user/models/sarvam-30b
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

KEEP_F32 = (".mlp.gate.weight", ".mlp.gate.expert_bias")


def convert_tensors(tensors: dict) -> dict:
    import torch

    return {k: (v.to(torch.bfloat16) if v.dtype == torch.float32 and not k.endswith(KEEP_F32) else v).contiguous()
            for k, v in tensors.items()}


def convert_shard(src: Path, dst: Path) -> None:
    from safetensors.torch import load_file, save_file

    tmp = dst.with_name(dst.name + ".tmp")
    save_file(convert_tensors(load_file(str(src))), str(tmp), metadata={"format": "pt"})
    os.replace(tmp, dst)


def set_bf16_config(out: Path) -> None:
    cfg = out / "config.json"
    c = json.loads(cfg.read_text())
    c["dtype"] = c["torch_dtype"] = "bfloat16"  # so vLLM's dtype "auto" picks BF16
    cfg.write_text(json.dumps(c, indent=2))


def main(repo: str, out_dir: str) -> int:
    from huggingface_hub import hf_hub_download, list_repo_files

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    done_file = out / ".bf16_done.json"
    done = set(json.loads(done_file.read_text())) if done_file.exists() else set()
    files = list_repo_files(repo)
    for f in files:  # config, tokenizer, index, code: small
        if not f.endswith(".safetensors") and not f.startswith("tests/"):
            hf_hub_download(repo, f, local_dir=out)
    shards = sorted(f for f in files if f.endswith(".safetensors"))
    for i, shard in enumerate(shards, 1):
        if shard in done:
            continue
        t0 = time.time()
        path = Path(hf_hub_download(repo, shard, local_dir=out))
        convert_shard(path, out / shard)
        done.add(shard)
        done_file.write_text(json.dumps(sorted(done)))
        print(f"[bf16] {i}/{len(shards)} {shard} in {time.time() - t0:.0f} s", flush=True)
    set_bf16_config(out)
    size = sum((out / s).stat().st_size for s in shards)
    print(f"[bf16] done: {len(shards)} shards, {size / 1e9:.1f} GB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:3]))
