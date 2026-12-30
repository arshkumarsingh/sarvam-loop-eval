"""Training-free looped transformer steps (Chen et al., arXiv 2605.23872).

Pure PyTorch with no vLLM import, so the math can be unit-tested on CPU.

Two modes:
    layer: each layer of the window loops on itself (14,14,15,15,...): the paper's
           layer-mode recipe for MoE backbones. The formulas below are for this mode.
    block: the whole window runs, then its output goes back into its first layer
           (14,15,16,17,14,15,16,17,...). The router runs on every pass, so each pass
           can pick different experts. Uses the same strategies, with B (the block) in
           place of L: naive = B^K, rk = the same damped blend of K block passes. Plus:
           anchor: every pass starts from the block's own input x0 plus a gated message
                   from the previous pass, like Inkling 2 Mini's cross-pass messages but
                   with a fixed gate g instead of a learned one:
                       y1 = B(x0);  y_p = B(x0 + g * (y_{p-1} - x0));  out = y_K
                   g=0 is the plain model exactly; g=1 is naive B^K.

For one layer L of the loop window, with x0 the full residual stream entering it:

    rk    (paper Algorithm 3, layer mode):
          anchor = L(x0)
          x      = x0 + (anchor - x0) / K          # damped Euler stage 1 (reuses anchor)
          repeat K-1 times:  x = x + (L(x) - x) / K
          out    = beta * anchor + (1 - beta) * x  # = beta*g(x0) + (1-beta)*F^K(x0), eq. 16
    naive (negative control): out = L^K(x0)

K=1 (or beta=1 for rk) returns L(x0) exactly, i.e. the unmodified model.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Mapping

import torch

MODES = ("layer", "block")
STRATEGIES = ("rk", "naive", "anchor")
# first:    canonical KV written from the layer's own input x0 (paper default "cache=first")
# last:     canonical KV written from the layer's looped output
# lastiter: keep whatever the last loop iteration wrote (cheapest; not a paper setting)
# perpass:  block mode only. Every extra pass runs on copies of the window's layers that share
#           the originals' weights but keep their own KV cache, so each pass attends to its
#           own pass's keys and generation is exact (the looped model, not an approximation).
CACHE_MODES = ("first", "last", "lastiter", "perpass")

ENV_PREFIX = "SARVAM_LOOP"


@dataclass(frozen=True)
class LoopConfig:
    enabled: bool = False
    mode: str = "layer"
    start: int = 14  # first looped layer (inclusive)
    end: int = 17  # last looped layer (inclusive)
    k: int = 2
    beta: float = 0.5
    gate: float = 0.5  # anchor strategy only: share of the previous pass's change passed on
    strategy: str = "rk"
    cache: str = "first"
    pin_routing: bool = True
    rep: int = 0  # replicate number: changes only the tag, so the same arm can be scored again

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.mode == "block" and self.pin_routing:
            raise ValueError("block mode recomputes routing on every pass, so each pass can pick "
                             "different experts: set pin_routing=False")
        if self.mode == "block" and self.cache not in ("lastiter", "perpass"):
            raise ValueError("block mode keeps the KV its last pass wrote (cache='lastiter') or "
                             "one KV cache per pass (cache='perpass')")
        if self.cache == "perpass" and (self.mode != "block" or self.strategy == "rk"):
            raise ValueError("cache='perpass' needs block mode with the naive or anchor strategy")
        if self.strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, got {self.strategy!r}")
        if self.strategy == "anchor" and self.mode != "block":
            raise ValueError("the anchor strategy is block mode only")
        if not 0.0 <= self.gate <= 1.0:
            raise ValueError(f"gate must be in [0, 1], got {self.gate}")
        if self.cache not in CACHE_MODES:
            raise ValueError(f"cache must be one of {CACHE_MODES}, got {self.cache!r}")
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}")
        if not 0.0 <= self.beta <= 1.0:
            raise ValueError(f"beta must be in [0, 1], got {self.beta}")
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"bad window [{self.start}, {self.end}]")
        if self.rep < 0:
            raise ValueError(f"rep must be >= 0, got {self.rep}")

    def covers(self, layer_idx: int) -> bool:
        return self.enabled and self.start <= layer_idx <= self.end

    @property
    def tag(self) -> str:
        return self._base_tag + (f"_r{self.rep}" if self.rep else "")

    @property
    def _base_tag(self) -> str:
        if not self.enabled:
            return "baseline"
        if self.mode == "block":  # routing is always free and the cache always last-pass
            parts = ["block", self.strategy, f"k{self.k}"]
            if self.strategy == "rk":
                parts.append(f"b{self.beta:g}")
            elif self.strategy == "anchor":
                parts.append(f"g{self.gate:g}")
            parts.append(f"L{self.start}-{self.end}")
            if self.cache == "perpass":
                parts.append("pp")
            return "_".join(parts)
        parts = [self.strategy, f"k{self.k}"]
        if self.strategy == "rk":
            parts.append(f"b{self.beta:g}")
        parts += [f"L{self.start}-{self.end}", self.cache, "pin" if self.pin_routing else "nopin"]
        return "_".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"tag": self.tag}

    def with_(self, **changes: Any) -> "LoopConfig":
        return replace(self, **changes)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "LoopConfig":
        """SARVAM_LOOP=1 SARVAM_LOOP_MODE=layer SARVAM_LOOP_LAYERS=14-17 SARVAM_LOOP_K=2
        SARVAM_LOOP_BETA=0.5 SARVAM_LOOP_STRATEGY=rk SARVAM_LOOP_CACHE=first SARVAM_LOOP_PIN=1"""
        env = os.environ if env is None else env

        def flag(name: str, default: bool) -> bool:
            raw = env.get(f"{ENV_PREFIX}{name}")
            if raw is None or raw == "":
                return default
            return raw.strip().lower() in ("1", "true", "yes", "on")

        d = cls()
        start, end = d.start, d.end
        layers = env.get(f"{ENV_PREFIX}_LAYERS")
        if layers:
            lo, _, hi = layers.partition("-")
            start, end = int(lo), int(hi or lo)
        return cls(
            enabled=flag("", d.enabled),
            mode=env.get(f"{ENV_PREFIX}_MODE", d.mode),
            start=start,
            end=end,
            k=int(env.get(f"{ENV_PREFIX}_K", d.k)),
            beta=float(env.get(f"{ENV_PREFIX}_BETA", d.beta)),
            gate=float(env.get(f"{ENV_PREFIX}_GATE", d.gate)),
            strategy=env.get(f"{ENV_PREFIX}_STRATEGY", d.strategy),
            cache=env.get(f"{ENV_PREFIX}_CACHE", d.cache),
            pin_routing=flag("_PIN", d.pin_routing),
        )


BASELINE = LoopConfig(enabled=False)

# The active config is read on every forward pass, so an in-process driver can switch
# configs between evaluations without reloading the model. This only works when the
# forward runs as Python (eager, no torch.compile / CUDA graphs).
_ACTIVE: LoopConfig = LoopConfig.from_env()

STATS: dict[str, int] = {
    "looped_calls": 0,
    "layer_evals": 0,
    "stash_calls": 0,
    "pin_records": 0,
    "pin_replays": 0,
}


def get_active() -> LoopConfig:
    return _ACTIVE


def set_active(cfg: LoopConfig) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def reset_stats() -> dict[str, int]:
    snap = dict(STATS)
    for key in STATS:
        STATS[key] = 0
    return snap


def _clone(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(_clone(o) for o in obj)
    if isinstance(obj, list):
        return [_clone(o) for o in obj]
    return obj


class RouterPin:
    """Pins an MoE router across the K iterations of one layer.

    While armed, the first call computes and records the router output and every later
    call replays a copy of it, so all iterations use the expert mixture chosen for x0
    (the paper's "gating decision computed once" for layer-mode on MoE backbones).
    Copies are returned because downstream top-k code may modify logits in place.
    """

    def __init__(self, gate: torch.nn.Module) -> None:
        self._orig_forward = gate.forward
        self._mode = "off"
        self._saved: Any = None
        self.replays = 0
        self.records = 0
        gate.forward = self._forward  # instance attribute shadows the class method

    def _forward(self, *args: Any, **kwargs: Any) -> Any:
        if self._mode == "replay":
            self.replays += 1
            STATS["pin_replays"] += 1
            return _clone(self._saved)
        out = self._orig_forward(*args, **kwargs)
        if self._mode == "record":
            self.records += 1
            STATS["pin_records"] += 1
            self._saved = _clone(out)
            self._mode = "replay"
        return out

    def arm(self) -> None:
        self._mode = "record"
        self._saved = None

    def release(self) -> None:
        self._mode = "off"
        self._saved = None


def looped_delta(
    x0: torch.Tensor,
    anchor: torch.Tensor,
    apply_layer: Callable[[torch.Tensor], torch.Tensor],
    stash_kv: Callable[[torch.Tensor], None] | None,
    cfg: LoopConfig,
    evals_per_apply: int = 1,
) -> torch.Tensor | None:
    """The loop's change to one layer's (or one block's) output, relative to the plain output.

    `anchor` is L(x0), computed by the caller (the vLLM patch computes it through the
    block's own fused path, so it is bit-identical to the unpatched layer). Returns
    delta, in at least fp32, such that the looped output is anchor + delta:
        rk:    delta = (1 - beta) * (F^K(x0) - anchor)   (= beta*g(x0) + (1-beta)*F^K(x0) - anchor)
        naive: delta = L^K(x0) - anchor
    Returns None when the config is the plain layer (K == 1), so callers can hand back
    the layer's own outputs untouched. With beta == 1 the iterations still run but
    delta is exactly zero.

    apply_layer(x) must return L(x) and must not modify x; each call writes this layer's
    KV entries for the current tokens. stash_kv(x) rewrites only this layer's KV from x.
    In block mode apply_layer runs the whole block and evals_per_apply is its layer count.
    """
    K = cfg.k
    STATS["looped_calls"] += 1
    STATS["layer_evals"] += evals_per_apply  # the anchor
    if K == 1:
        return None
    # Accumulate in at least fp32 (bf16 activations on GPU).
    acc = torch.promote_types(x0.dtype, torch.float32)
    a = anchor.to(acc)
    if cfg.strategy == "naive":
        x = anchor
        for _ in range(K - 1):
            x = apply_layer(x)
        delta = x.to(acc) - a
    else:
        x = x0.to(acc)
        x = x + (a - x) / K  # stage 1 reuses the anchor
        for _ in range(K - 1):
            y = apply_layer(x.to(x0.dtype)).to(acc)
            x = x + (y - x) / K
        delta = (1.0 - cfg.beta) * (x - a)
    STATS["layer_evals"] += (K - 1) * evals_per_apply

    # The iterations overwrote this layer's KV slots, so the last write came from an
    # intermediate iterate. Rewrite the canonical entry.
    if cfg.cache == "first":
        stash_kv(x0)
        STATS["stash_calls"] += 1
    elif cfg.cache == "last":
        stash_kv((a + delta).to(x0.dtype))
        STATS["stash_calls"] += 1
    return delta


def looped_layer(
    x0: torch.Tensor,
    apply_layer: Callable[[torch.Tensor], torch.Tensor],
    stash_kv: Callable[[torch.Tensor], None],
    cfg: LoopConfig,
    pin: RouterPin | None = None,
) -> torch.Tensor:
    """Apply one layer of the loop window and return the new full residual stream.

    Reference form of looped_delta that computes the anchor with apply_layer itself.
    """
    if pin is not None:
        pin.arm()
    try:
        anchor = apply_layer(x0)
        delta = looped_delta(x0, anchor, apply_layer, stash_kv, cfg)
    finally:
        if pin is not None:
            pin.release()
    if delta is None:
        return anchor
    return (anchor.to(delta.dtype) + delta).to(x0.dtype)
