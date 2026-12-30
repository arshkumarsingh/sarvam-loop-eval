#!/usr/bin/env python
"""Expert-diversity probe for block looping: which experts each pass of the block picks.

Block mode never pins routing, so on its second pass a token can go to different experts
than on its first. This measures how often that happens on the real model, with the
statistic of "Scaling Laws for Looped Mixture of Experts" (arXiv 2609.40316): the number
of distinct experts a token reaches across the passes (top-8 of 128, so 8 means every
pass chose the same experts and 16 means two passes shared none).

The router's logits are recorded at layers 13-20 and 23-28 on every call. Sarvam's NVFP4 MoE runs
FlashInfer's monolithic TRT-LLM kernel, which picks the experts inside the kernel, so the
chosen ids never reach Python. They are recomputed from the logits with vLLM's own router
object for the layer when it has one (the code path non-fused kernels use), or with
Sarvam's rule otherwise: top-k of score(logits) + correction bias. Exact ties aside, that
is what the kernel picks.

Two blocks: L14-17 (the main block loop, 2 and 3 passes) and L24-27 (the concept band
found by Sarvam Lens's logit lens on this model, 2 passes).

Controls, because this engine is not deterministic:
    layer 13      runs before both blocks, so its inputs are the plain model's in every run:
                  any change there is engine noise. Layer 23 does the same for the L24-27 block.
    baseline x2   the same plain model run twice gives the noise floor at every layer.

Usage (on the VM, after the eval, with the GPU free):
    python vm/expert_probe.py --model ~/models/sarvam-105b-1711 --out results
"""

from __future__ import annotations

import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # model lives in this process
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable  # noqa: E402

import torch  # noqa: E402

# Around each block: one layer before it, the block, and the layers after it.
PROBE_LAYERS = [*range(13, 21), *range(23, 29)]


# --------------------------------------------------------------- expert selection

def routing_rule(mlp: Any) -> dict:
    """Sarvam's routing settings, read from the live MoE module."""
    gate = mlp.gate
    bias = getattr(gate, "e_score_correction_bias", None)
    return {
        "top_k": int(mlp.top_k),
        "scoring": getattr(mlp, "score_function", None) or "sigmoid",
        "bias": None if bias is None else bias.detach(),
        "grouped": bool(getattr(mlp, "use_grouped_topk", False)),
    }


def select_by_rule(logits: torch.Tensor, rule: dict) -> torch.Tensor:
    """top_k of score(logits) + bias: vLLM's selection for an ungrouped biased router."""
    if rule["grouped"]:
        raise ValueError("grouped top-k routing: use the model's own router object")
    z = logits.float()
    scores = z.sigmoid() if rule["scoring"] == "sigmoid" else z.softmax(-1)
    if rule["bias"] is not None:
        scores = scores + rule["bias"].float().to(scores.device)
    return scores.topk(rule["top_k"], dim=-1).indices


def find_router(mlp: Any, depth: int = 3) -> Any | None:
    """vLLM's router object for this MoE layer (has select_experts), if it keeps one."""
    seen: set[int] = set()
    frontier = [getattr(mlp, "experts", None)]
    for _ in range(depth):
        nxt = []
        for obj in frontier:
            if obj is None or id(obj) in seen:
                continue
            seen.add(id(obj))
            router = getattr(obj, "router", None)
            if router is not None and callable(getattr(router, "select_experts", None)):
                return router
            for name in ("runner", "_runner", "moe_runner", "layer"):
                nxt.append(getattr(obj, name, None))
        frontier = nxt
    return None


def make_selector(mlp: Any) -> tuple[Callable[[torch.Tensor], torch.Tensor], str]:
    """A function logits -> chosen expert ids, and which method it uses."""
    rule = routing_rule(mlp)
    router = find_router(mlp)
    if router is not None:
        def via_router(logits: torch.Tensor) -> torch.Tensor:
            _, ids = router.select_experts(hidden_states=logits, router_logits=logits)
            return ids
        try:
            n_experts = int(getattr(mlp, "num_experts", 128))
            device = rule["bias"].device if rule["bias"] is not None else "cpu"
            probe = torch.randn(4, n_experts, device=device)
            got = via_router(probe)
            if not rule["grouped"]:
                ref = select_by_rule(probe, rule)
                agree = masks(got.long(), probe.shape[1]).eq(masks(ref, probe.shape[1])).all().item()
                return via_router, f"vllm router ({type(router).__name__}; matches rule: {agree})"
            return via_router, f"vllm router ({type(router).__name__})"
        except Exception as exc:  # noqa: BLE001
            if rule["grouped"]:
                raise
            return (lambda lg: select_by_rule(lg, rule)), f"rule (router failed: {type(exc).__name__})"
    return (lambda lg: select_by_rule(lg, rule)), "rule (no router object)"


# ------------------------------------------------------------------ recording

class GateRecorder:
    """Wraps the router (gate) of the given layers and keeps, for every call, the ids of
    the experts that call's logits select. Calls are kept in order, per layer."""

    def __init__(self, layers: dict[int, Any], selectors: dict[int, Callable]) -> None:
        self.calls: dict[int, list[torch.Tensor]] = {i: [] for i in layers}
        self._restore = []
        for i, layer in layers.items():
            gate = layer.mlp.gate
            orig = gate.forward
            self._restore.append((gate, orig))

            def forward(*args, _orig=orig, _i=i, **kwargs):
                out = _orig(*args, **kwargs)
                logits = out[0] if isinstance(out, tuple) else out
                self.calls[_i].append(selectors[_i](logits.detach()).to("cpu", torch.int16))
                return out

            gate.forward = forward  # instance attribute shadows the class method

    def reset(self) -> None:
        for v in self.calls.values():
            v.clear()

    def take(self) -> dict[int, list[torch.Tensor]]:
        out = {i: list(v) for i, v in self.calls.items()}
        self.reset()
        return out

    def close(self) -> None:
        for gate, orig in self._restore:
            gate.forward = orig


def split_passes(calls: list[torch.Tensor], n_forwards: int, k: int) -> list[torch.Tensor]:
    """Per-pass ids over all tokens. In block mode a window layer is called k times per
    forward (pass 1 from vLLM's layer loop, then once per extra pass), in pass order."""
    if len(calls) != n_forwards * k:
        raise ValueError(f"expected {n_forwards} forwards x {k} passes = {n_forwards * k} router calls, got {len(calls)}")
    for f in range(n_forwards):
        sizes = {calls[f * k + p].shape[0] for p in range(k)}
        if len(sizes) != 1:
            raise ValueError(f"forward {f}: its passes routed different numbers of tokens {sorted(sizes)}")
    return [torch.cat([calls[f * k + p] for f in range(n_forwards)]) for p in range(k)]


# -------------------------------------------------------------------- metrics

def masks(ids: torch.Tensor, n_experts: int) -> torch.Tensor:
    m = torch.zeros(ids.shape[0], n_experts, dtype=torch.bool, device=ids.device)
    m.scatter_(1, ids.long(), True)
    return m


def changed_fraction(a: torch.Tensor, b: torch.Tensor, n_experts: int) -> float:
    """Mean over tokens of the share of b's experts that a did not choose."""
    ma, mb = masks(a, n_experts), masks(b, n_experts)
    k = a.shape[1]
    return float(1 - (ma & mb).sum(1).float().mean().item() / k)


def pass_diversity(passes: list[torch.Tensor], n_experts: int) -> dict:
    """The looped-MoE paper's statistic: distinct experts per token across the passes."""
    k = passes[0].shape[1]
    ms = [masks(p, n_experts) for p in passes]
    union = torch.zeros_like(ms[0])
    for m in ms:
        union |= m
    distinct = union.sum(1).float()
    return {
        "passes": len(passes),
        "distinct_experts_mean": float(distinct.mean()),
        "distinct_experts_min_max": [int(distinct.min()), int(distinct.max())],
        "distinct_possible": [k, k * len(passes)],
        "changed_vs_pass1": [changed_fraction(passes[0], p, n_experts) for p in passes[1:]],
        "same_set_as_pass1": [float((m == ms[0]).all(1).float().mean()) for m in ms[1:]],
        "tokens": int(passes[0].shape[0]),
    }


def analyse(runs: dict, block_cfgs: dict, n_experts: int) -> dict:
    """runs: name -> per-layer router-call ids. Baseline runs call every layer once per forward."""
    base, rep = runs["baseline"], runs["baseline_repeat"]
    # Forwards per run, counted at a layer no config loops (called once per forward).
    outside = next(i for i in sorted(base) if not any(c.covers(i) for c in block_cfgs.values()))
    forwards = {name: len(calls[outside]) for name, calls in runs.items()}
    report: dict = {"forwards": forwards, "layers": {}}
    for i in sorted(base):
        b, r = torch.cat(base[i]), torch.cat(rep[i])
        entry: dict = {"noise_changed": changed_fraction(b, r, n_experts) if b.shape == r.shape else None}
        for name, cfg in block_cfgs.items():
            calls = runs[name][i]
            k = cfg.k if cfg.covers(i) else 1
            passes = split_passes(calls, forwards[name], k)
            e: dict = {"pass1_vs_baseline_changed": changed_fraction(b, passes[0], n_experts)
                       if passes[0].shape == b.shape else None}
            if k > 1:
                e |= pass_diversity(passes, n_experts)
            entry[name] = e
        report["layers"][i] = entry
    return report


# --------------------------------------------- per-pass hidden-state diagnostics

def effective_rank(x: torch.Tensor) -> float:
    """exp(entropy of the normalised singular values) of the mean-centred token matrix
    (rows are tokens): how many directions the token representations spread over."""
    x = x.detach().float()
    x = x - x.mean(0, keepdim=True)
    s = torch.linalg.svdvals(x)
    p = s / s.sum().clamp_min(1e-12)
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


class PassRecorder:
    """Plugin pass observer: per forward, the stream entering the block (pass 0) and after
    each pass. Records LoopCoder-v2's per-loop diagnostics (arXiv 2606.18023): effective
    rank, relative step size |x_p - x_{p-1}| / |x_{p-1}|, and the cosine between successive
    updates (near 1: steady refinement; below 0: oscillation)."""

    def __init__(self, max_tokens: int = 1024) -> None:
        self.max_tokens = max_tokens
        self.rows: dict[str, list[dict]] = {}
        self._prev: list[torch.Tensor] = []
        self._cur: dict | None = None
        self._idx: torch.Tensor | None = None

    def __call__(self, p: int, stream: torch.Tensor, cfg) -> None:
        stream = stream.detach()
        if p == 0:
            n = stream.shape[0]
            self._idx = torch.linspace(0, n - 1, min(n, self.max_tokens), device=stream.device).round().long()
            x = stream[self._idx]
            self._prev = [x]
            self._cur = {"tokens": int(n), "erank": [effective_rank(x)], "step": [None], "cos": [None]}
            self.rows.setdefault(cfg.tag, []).append(self._cur)
            return
        if self._cur is None or self._idx is None:
            return
        x = stream[self._idx]
        prev = self._prev[-1]
        d = x - prev
        self._cur["step"].append(float((d.norm(dim=-1) / prev.norm(dim=-1).clamp_min(1e-6)).mean()))
        cos = None
        if len(self._prev) >= 2:
            cos = float(torch.nn.functional.cosine_similarity(d, prev - self._prev[-2], dim=-1).mean())
        self._cur["cos"].append(cos)
        self._cur["erank"].append(effective_rank(x))
        self._prev.append(x)

    def reset(self) -> None:
        self.rows.clear()
        self._prev, self._cur, self._idx = [], None, None

    def summary(self) -> dict[str, list[dict]]:
        """Per config, per pass index (0 = block input): token-weighted means over forwards."""
        out = {}
        for tag, fwds in self.rows.items():
            n_pass = max(len(f["erank"]) for f in fwds)
            rows = []
            for i in range(n_pass):
                entry = {"pass": i}
                for key in ("erank", "step", "cos"):
                    vals = [(f[key][i], f["tokens"]) for f in fwds if len(f[key]) > i and f[key][i] is not None]
                    w = sum(t for _, t in vals)
                    entry[key] = sum(v * t for v, t in vals) / w if w else None
                rows.append(entry)
            out[tag] = rows
        return out


# ----------------------------------------------------------------------- main

def run_config(runner: Callable[[], None], cfg, recorder: GateRecorder, core) -> tuple[dict[int, list[torch.Tensor]], dict]:
    core.set_active(cfg)
    core.reset_stats()
    recorder.reset()
    try:
        runner()
    finally:
        core.set_active(core.BASELINE)
    return recorder.take(), core.reset_stats()


def print_set(name: str, rep: dict, block_cfgs: dict, k: int, n_experts: int) -> None:
    print(f"\n[probe:{name}] routing, top-{k} of {n_experts} experts. Per layer: engine noise (baseline vs "
          f"repeat), then per config the passes inside its block (experts changed pass 1 -> 2, tokens with "
          f"the same set, distinct experts per token) or, outside it, how far routing moved from the baseline.")
    for i, e in rep["layers"].items():
        cells = [f"L{i:<2d} noise {100 * e['noise_changed']:5.2f}%" if e["noise_changed"] is not None else f"L{i:<2d} noise n/a"]
        for cname in block_cfgs:
            v = e[cname]
            if "distinct_experts_mean" in v:
                cells.append(f"{cname}: in block, {100 * v['changed_vs_pass1'][0]:4.1f}% changed, "
                             f"{100 * v['same_set_as_pass1'][0]:4.1f}% same, {v['distinct_experts_mean']:.2f} distinct "
                             f"of {v['distinct_possible'][0]}-{v['distinct_possible'][1]}")
            elif v["pass1_vs_baseline_changed"] is not None:
                cells.append(f"{cname}: vs baseline {100 * v['pass1_vs_baseline_changed']:5.2f}%")
        print("  " + " | ".join(cells))
    print(f"[probe:{name}] block output per pass (LoopCoder-v2 diagnostics): effective rank, relative step, "
          f"cos between successive updates")
    for tag, rows in rep["passes"].items():
        cells = []
        for r in rows:
            c = f"p{r['pass']}: erank {r['erank']:.1f}"
            if r["step"] is not None:
                c += f", step {r['step']:.3f}"
            if r["cos"] is not None:
                c += f", cos {r['cos']:+.2f}"
            cells.append(c)
        print(f"  {tag}: " + " | ".join(cells))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--seqs", type=int, default=32)
    ap.add_argument("--bbh-limit", type=int, default=6, help="questions per exploration BBH task (reasoning set)")
    args = ap.parse_args()

    import random
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_eval  # noqa: E402  (engine settings and smoke texts, shared with the eval)
    import sarvam_loop
    from sarvam_loop import core
    from vllm import SamplingParams

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    llm, _ = run_eval.build_llm(args)
    adapter = run_eval.make_adapter(llm, args.max_len, fast_path=False)
    rng = random.Random(0)
    prompts = []
    for _ in range(args.seqs):
        texts = run_eval.SMOKE_TEXTS[:]
        rng.shuffle(texts)
        prompts.append({"prompt_token_ids": [adapter.prefix_id] + adapter.encode("\n\n".join(texts))})

    import lm_eval
    from lm_eval.tasks import TaskManager

    tm = TaskManager()
    bbh = run_eval.lm_tasks("bbh_reasoning")  # exploration tasks only: the held-out ones stay unseen

    def run_text() -> None:
        llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)

    def run_reasoning() -> None:
        lm_eval.simple_evaluate(model=adapter, tasks=bbh, limit=args.bbh_limit, log_samples=False,
                                bootstrap_iters=0, task_manager=tm)

    layers = {i: m for i, m in sarvam_loop.patched_layers().items() if i in PROBE_LAYERS}
    missing = [i for i in PROBE_LAYERS if i not in layers]
    if missing:
        raise SystemExit(f"probe layers not found in the loaded model: {missing}")
    selectors, methods = {}, {}
    for i, layer in layers.items():
        selectors[i], methods[i] = make_selector(layer.mlp)
    n_experts = int(getattr(layers[min(layers)].mlp, "num_experts", 128))
    top_k = routing_rule(layers[min(layers)].mlp)["top_k"]
    print(f"[probe] expert ids from: {sorted(set(methods.values()))}", flush=True)

    recorder = GateRecorder(layers, selectors)
    passrec = PassRecorder()
    sarvam_loop.add_pass_observer(passrec)
    block = run_eval.BLOCK
    block_cfgs = {"block_k2": block, "block_k3": block.with_(k=3),
                  "concept_k2": block.with_(start=24, end=27)}
    report: dict = {"selection_method": methods, "n_experts": n_experts, "top_k": top_k,
                    "configs": {n: c.tag for n, c in block_cfgs.items()}, "sets": {}}
    try:
        run_config(lambda: llm.generate(prompts[:4], SamplingParams(max_tokens=1), use_tqdm=False),
                   core.BASELINE, recorder, core)  # warm-up
        for set_name, runner in (("text", run_text), ("reasoning", run_reasoning)):
            runs, stats = {}, {}
            passrec.reset()
            for name, cfg in [("baseline", core.BASELINE), ("baseline_repeat", core.BASELINE), *block_cfgs.items()]:
                runs[name], stats[name] = run_config(runner, cfg, recorder, core)
            rep = analyse(runs, block_cfgs, n_experts)
            rep |= {"loop_stats": stats, "passes": passrec.summary()}
            report["sets"][set_name] = rep
            (out / "expert_probe.json").write_text(json.dumps(report, indent=2))  # after each set
            print_set(set_name, rep, block_cfgs, top_k, n_experts)
    finally:
        recorder.close()
        sarvam_loop.remove_pass_observer(passrec)
    for set_name, rep in report["sets"].items():
        for name, cfg in block_cfgs.items():
            ch = [e[name]["changed_vs_pass1"][0] for e in rep["layers"].values() if "changed_vs_pass1" in e[name]]
            if ch:
                print(f"[probe:{set_name}] {cfg.tag}: on pass 2, {100 * statistics.mean(ch):.1f}% of a token's "
                      f"experts differ from pass 1", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
