"""vLLM plugin: training-free looping for Sarvam MLA (SarvamMLAForCausalLM).

Layer mode loops each layer of the window on itself; block mode runs the whole window
and feeds its output back into the window's first layer (see sarvam_loop.core).

Registered as a `vllm.general_plugins` entry point, so vLLM calls `register()` in every
process it starts. The patch is a no-op until a LoopConfig with enabled=True is active
(see sarvam_loop.core.set_active / the SARVAM_LOOP* environment variables).

Written against vllm==0.33.0, vllm/model_executor/models/sarvam.py:
    SarvamMLABlock.forward(hidden_states, positions, residual) -> (hidden_states, residual)
    SarvamMLAMoE.forward calls `router_logits, _ = self.gate(hidden_states)`
"""

from __future__ import annotations

import contextlib
import functools
import gc
import logging
import os
import re
import types
import weakref

import torch

from . import core
from .core import BASELINE, LoopConfig, RouterPin, get_active, set_active  # noqa: F401

log = logging.getLogger("sarvam_loop")
_warned_compile = False

# Block mode, per forward pass: the window's layers in the order vLLM called them, and
# the stream entering the window (kept only for the rk blend).
_block_run: dict = {"layers": [], "x0": None, "inp": None}

# Block mode: callables fn(pass_index, stream, cfg) told the residual stream at the window's
# input (pass 0) and after each pass through the window (1..K). For probes; no cost when empty.
_pass_observers: list = []


def add_pass_observer(fn) -> None:
    _pass_observers.append(fn)


def remove_pass_observer(fn) -> None:
    if fn in _pass_observers:
        _pass_observers.remove(fn)


def _observe(pass_index: int, h: torch.Tensor, r: torch.Tensor | None, cfg: LoopConfig) -> None:
    if _pass_observers:
        acc = torch.promote_types(h.dtype, torch.float32)
        stream = h.to(acc) if r is None else h.to(acc) + r.to(acc)
        for fn in list(_pass_observers):
            fn(pass_index, stream, cfg)


# Every patched decoder layer by index, for probes that inspect the loaded model.
_layers: dict[int, "weakref.ref[torch.nn.Module]"] = {}


def patched_layers() -> dict[int, torch.nn.Module]:
    """The live patched SarvamMLABlock modules, keyed by layer index."""
    return {i: m for i, r in sorted(_layers.items()) if (m := r()) is not None}


# ----------------------------------------------------------- per-pass KV (cache="perpass")
# Block mode reuses the window's own layers on every pass, so each pass overwrites the
# window's KV entries. Scoring never reads them back, but decoding does: later tokens would
# attend to the last pass's keys on every pass. With cache="perpass" pass p >= 2 runs on
# copies of the window's layers instead. A copy shares its original's MoE module (no expert
# weight is duplicated) and holds identical copies of its attention and norm weights, but has
# its own attention module, hence its own KV cache: decoding is then exactly the looped model.
COPIES_ENV = "SARVAM_LOOP_COPIES"  # e.g. "12-17" (one copy per layer: K=2) or "12-17x2" (K=3)
_copies: dict[int, list] = {}  # original layer index -> [copy for pass 2, pass 3, ...]


def copy_plan(env=None) -> tuple[list[int], int]:
    """(layer indices to copy, copies per layer) from SARVAM_LOOP_COPIES; ([], 0) if unset."""
    raw = (os.environ if env is None else env).get(COPIES_ENV, "").strip()
    if not raw:
        return [], 0
    span, _, n = raw.partition("x")
    lo, _, hi = span.partition("-")
    lo, hi, n = int(lo), int(hi or lo), int(n or 1)
    if lo < 0 or hi < lo or n < 1:
        raise ValueError(f"bad {COPIES_ENV}={raw!r}: expected START-END or START-ENDxN")
    return list(range(lo, hi + 1)), n


def add_layer_copy(original: torch.nn.Module, copy: torch.nn.Module) -> None:
    """Register `copy` as the next pass's stand-in for `original`, sharing its MoE/MLP."""
    copy.mlp = original.mlp
    copy._loop_copy_of = original._loop_idx
    _copies.setdefault(original._loop_idx, []).append(weakref.ref(copy))


def layer_for_pass(layer: torch.nn.Module, p: int) -> torch.nn.Module:
    """The module that runs `layer` on pass p (>= 2) under cache='perpass'."""
    refs = _copies.get(layer._loop_idx, [])
    copy = refs[p - 2]() if len(refs) >= p - 1 else None
    if copy is None:
        raise RuntimeError(f"sarvam_loop: cache='perpass' needs a copy of layer {layer._loop_idx} "
                           f"for pass {p}; set {COPIES_ENV} before the model is built")
    return copy


def copy_weight_names(weights, sources: dict[int, list[int]]):
    """Yield every checkpoint tensor, plus each copied layer's non-MLP tensors again under its
    copy's name (layers.S.X -> loop_copies.P.X), so each copy loads its original's weights."""
    pat = re.compile(r"^(.*?)\blayers\.(\d+)\.(.+)$")
    for name, tensor in weights:
        yield name, tensor
        m = pat.match(name)
        if m and int(m.group(2)) in sources and not m.group(3).startswith("mlp."):
            for pos in sources[int(m.group(2))]:
                yield f"{m.group(1)}loop_copies.{pos}.{m.group(3)}", tensor


class _NoMLP(torch.nn.Module):
    """Stand-in built instead of a copy's MoE: the copy uses its original's MoE."""

    def __init__(self, *args, **kwargs):
        super().__init__()


def _build_copies(model: torch.nn.Module, mod: types.ModuleType, vllm_config, prefix: str,
                  spec: dict | None = None) -> None:
    spec = spec or FAMILIES["sarvam_mla"]
    layers_to_copy, per_layer = copy_plan()
    if not layers_to_copy:
        return
    n = len(model.layers)
    copies, sources = [], {}
    # Build each copy without its own MoE/MLP, so no expert weights are allocated twice.
    with _swap(mod, {name: _NoMLP for name in spec["mlps"]}):
        for _ in range(per_layer):
            for s in layers_to_copy:
                idx = n + len(copies)
                copy = spec["make_block"](mod, vllm_config, f"{prefix}.layers.{idx}")
                add_layer_copy(model.layers[s], copy)
                sources.setdefault(s, []).append(len(copies))
                copies.append(copy)
    model.loop_copies = torch.nn.ModuleList(copies)
    model._loop_copy_sources = sources
    gc.collect()
    log.info("sarvam_loop: %d per-pass layer copies of layers %s (own KV cache, shared experts)",
             len(copies), layers_to_copy)


@contextlib.contextmanager
def _swap(mod: types.ModuleType, attrs: dict):
    saved = {k: getattr(mod, k) for k in attrs if hasattr(mod, k)}
    for k, v in attrs.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k in attrs:
            if k in saved:
                setattr(mod, k, saved[k])
            else:
                delattr(mod, k)


# The decoder-layer families the loop can patch. Sarvam-105B is SarvamMLA (vllm/.../sarvam.py);
# Sarvam-30B is SarvamMoEForCausalLM, which subclasses vLLM's Bailing-MoE model (bailing_moe.py).
# Both blocks share the forward contract (hidden, positions, residual) -> (hidden, residual) and
# the fused add+RMSNorm, so block mode works the same on either.
FAMILIES = {
    "sarvam_mla": dict(block="SarvamMLABlock", moe="SarvamMLAMoE", model="SarvamMLAModel",
                       lm="SarvamMLAForCausalLM", mlps=("SarvamMLAMoE", "SarvamMLAMLP"),
                       make_block=lambda mod, vc, prefix: mod.SarvamMLABlock(vllm_config=vc, prefix=prefix)),
    "bailing_moe": dict(block="BailingMoeBlock", moe="BailingMoE", model="BailingMoeModel",
                        lm="BailingMoeForCausalLM", mlps=("BailingMoE", "BailingMLP"),
                        make_block=lambda mod, vc, prefix: mod.BailingMoeBlock(
                            config=vc.model_config.hf_config, cache_config=vc.cache_config,
                            quant_config=vc.quant_config, prefix=prefix)),
}


def register() -> None:
    if os.environ.get("SARVAM_LOOP_PATCH", "1") == "0":
        return
    import importlib
    for module, family in (("vllm.model_executor.models.sarvam", "sarvam_mla"),
                           ("vllm.model_executor.models.bailing_moe", "bailing_moe")):
        try:
            mod = importlib.import_module(module)
        except Exception as exc:  # pragma: no cover - depends on the vLLM build
            log.warning("sarvam_loop: could not import %s: %s", module, exc)
            continue
        patch_family(mod, family)


def patch_sarvam(mod: types.ModuleType) -> None:
    """Patch mod.SarvamMLABlock in place (Sarvam-105B). Safe to call more than once."""
    patch_family(mod, "sarvam_mla")


def patch_family(mod: types.ModuleType, family: str) -> None:
    """Patch a family's decoder block (and its model, for per-pass copies) in place."""
    spec = FAMILIES[family]
    block_cls = getattr(mod, spec["block"])
    if getattr(block_cls, "_sarvam_loop_patched", False):
        return
    moe_cls = getattr(mod, spec["moe"], None)
    orig_init = block_cls.__init__
    orig_forward = block_cls.forward

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        prefix = kwargs.get("prefix", args[1] if len(args) > 1 else "")
        self._loop_idx = int(str(prefix).rsplit(".", 1)[-1])
        self._loop_pin = None
        _layers[self._loop_idx] = weakref.ref(self)

    @functools.wraps(orig_forward)
    def forward(self, hidden_states, positions, residual):
        cfg = get_active()
        if not cfg.covers(self._loop_idx):
            return orig_forward(self, hidden_states, positions, residual)
        _warn_if_compiling()
        if cfg.mode == "block":
            return _block_forward(self, orig_forward, hidden_states, positions, residual, cfg)
        if family != "sarvam_mla":  # layer mode's KV stash calls Sarvam MLA's self_attn
            raise NotImplementedError(f"sarvam_loop: layer mode supports Sarvam MLA only, not {family}")

        # Full residual stream entering this layer. vLLM carries it split as
        # (hidden_states, residual) and folds them with a fused add+RMSNorm.
        x0 = hidden_states if residual is None else hidden_states + residual

        def apply_layer(x: torch.Tensor) -> torch.Tensor:
            # residual=None takes the block's first-layer path. The block's fused norm
            # writes into its inputs, so it always gets a private copy of x.
            h, r = orig_forward(self, x.clone(), positions, None)
            return h + r

        def stash_kv(x: torch.Tensor) -> None:
            # Only attention writes the KV cache, so the MoE is skipped here.
            self.self_attn(positions=positions, hidden_states=self.input_layernorm(x.clone()))

        pin = None
        if cfg.pin_routing and moe_cls is not None and isinstance(self.mlp, moe_cls):
            if self._loop_pin is None:
                self._loop_pin = RouterPin(self.mlp.gate)
            pin = self._loop_pin

        if pin is not None:
            pin.arm()  # the anchor's routing is recorded and replayed in the iterations
        try:
            # The anchor runs the block exactly as the unpatched model would: its real
            # (hidden, residual) inputs, through its own fused add+RMSNorm, on private
            # copies because that norm writes into its inputs. So it is bit-identical to
            # the plain layer. (An earlier version rebuilt hidden + residual in bf16 and
            # used the unfused norm; that rounding difference alone moved Sarvam's NVFP4
            # log-probs by ~0.35 nats per token.)
            h_a, r_a = orig_forward(self, hidden_states.clone(), positions,
                                    None if residual is None else residual.clone())
            delta = core.looped_delta(x0, h_a + r_a, apply_layer, stash_kv, cfg)
        finally:
            if pin is not None:
                pin.release()
        if delta is None:
            return h_a, r_a
        # Keep the block's (hidden, residual) split and fold the loop's change into hidden:
        # the next layer's fused add then sees anchor + delta, and exactly the plain
        # layer's outputs when delta is zero.
        return (h_a.to(delta.dtype) + delta).to(h_a.dtype), r_a

    block_cls.__init__ = __init__
    block_cls.forward = forward
    block_cls._sarvam_loop_patched = True
    _patch_model_for_copies(mod, spec)
    log.info("sarvam_loop: patched %s.SarvamMLABlock (active: %s)", mod.__name__, get_active().tag)


def _patch_model_for_copies(mod: types.ModuleType, spec: dict | None = None) -> None:
    """Build per-pass layer copies with the model, and load their weights with it."""
    spec = spec or FAMILIES["sarvam_mla"]
    model_cls = getattr(mod, spec["model"], None)
    lm_cls = getattr(mod, spec["lm"], None)
    if model_cls is None or getattr(model_cls, "_sarvam_loop_patched", False):
        return
    orig_init = model_cls.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        _build_copies(self, mod, kwargs.get("vllm_config"), kwargs.get("prefix", ""), spec)

    model_cls.__init__ = __init__
    model_cls._sarvam_loop_patched = True
    if lm_cls is not None:
        orig_load = lm_cls.load_weights

        @functools.wraps(orig_load)
        def load_weights(self, weights):
            sources = getattr(getattr(self, "model", None), "_loop_copy_sources", None)
            return orig_load(self, copy_weight_names(weights, sources) if sources else weights)

        lm_cls.load_weights = load_weights


def _block_forward(self, orig_forward, hidden_states, positions, residual, cfg: LoopConfig):
    """One layer of the window in block mode.

    Pass 1 is the plain model: each layer runs exactly as vLLM calls it, so K=1 is the
    unpatched model bit for bit. When the window's last layer has run, the extra passes
    run the whole window again:
        naive: its (hidden, residual) output goes straight into the window's first layer,
               through the same fused add+RMSNorm as a normal next layer: the same as a
               model with these layers repeated in its stack.
        rk:    the damped blend of core.looped_delta, with the whole block as the step.
        anchor: each extra pass restarts from the window's input, plus the gated change of
               the previous pass: B(x0 + g*(y_prev - x0)). The input keeps its original
               (hidden, residual) split, with the message added to hidden, so g=0 feeds the
               first layer exactly what pass 1 got and reproduces the plain model.
    No router is pinned, so every pass routes its own tokens to its own experts. Each
    pass rewrites the window's KV entries; scoring prefills in one forward and never
    reads them back, so no cache pass is needed.
    """
    run, idx = _block_run, self._loop_idx
    if idx == cfg.start:
        run["layers"] = []
        run["x0"] = run["inp"] = None
        if cfg.strategy == "rk" and cfg.k > 1:
            run["x0"] = hidden_states.clone() if residual is None else hidden_states + residual
        if cfg.strategy == "anchor" and cfg.k > 1:
            # Pass 1's fused norm writes into these, so keep private copies.
            run["inp"] = (hidden_states.clone(), None if residual is None else residual.clone())
        _observe(0, hidden_states, residual, cfg)  # before pass 1's fused norm writes into them
    elif not run["layers"] or run["layers"][-1]._loop_idx != idx - 1:
        raise RuntimeError(f"sarvam_loop block mode: layer {idx} ran without layers "
                           f"{cfg.start}..{idx - 1} just before it in this forward pass")
    run["layers"].append(self)

    h, r = orig_forward(self, hidden_states, positions, residual)  # pass 1, untouched
    if idx != cfg.end:
        return h, r

    layers, x0, inp = run["layers"], run["x0"], run["inp"]
    run["layers"], run["x0"], run["inp"] = [], None, None
    n = len(layers)
    _observe(1, h, r, cfg)
    if cfg.k == 1:
        core.STATS["looped_calls"] += 1
        core.STATS["layer_evals"] += n
        return h, r
    if cfg.strategy == "anchor":
        core.STATS["looped_calls"] += 1
        core.STATS["layer_evals"] += n * cfg.k
        h_in, r_in = inp
        acc = torch.promote_types(h_in.dtype, torch.float32)
        x0_acc = h_in.to(acc) if r_in is None else h_in.to(acc) + r_in.to(acc)
        for p in range(2, cfg.k + 1):
            message = h.to(acc) + r.to(acc) - x0_acc  # the previous pass's change to the stream
            hh = (h_in.to(acc) + cfg.gate * message).to(h_in.dtype)
            rr = None if r_in is None else r_in.clone()
            for layer in layers:
                hh, rr = orig_forward(_pass_layer(layer, p, cfg), hh, positions, rr)
            h, r = hh, rr
            _observe(p, h, r, cfg)
        return h, r
    if cfg.strategy == "naive":
        core.STATS["looped_calls"] += 1
        core.STATS["layer_evals"] += n * cfg.k
        for p in range(2, cfg.k + 1):
            for layer in layers:
                h, r = orig_forward(_pass_layer(layer, p, cfg), h, positions, r)
            _observe(p, h, r, cfg)
        return h, r

    passes = [1]

    def apply_block(x: torch.Tensor) -> torch.Tensor:
        hh, rr = orig_forward(layers[0], x.clone(), positions, None)
        for layer in layers[1:]:
            hh, rr = orig_forward(layer, hh, positions, rr)
        passes[0] += 1
        _observe(passes[0], hh, rr, cfg)
        return hh + rr

    delta = core.looped_delta(x0, h + r, apply_block, None, cfg, evals_per_apply=n)
    return (h.to(delta.dtype) + delta).to(h.dtype), r


def _pass_layer(layer: torch.nn.Module, p: int, cfg: LoopConfig) -> torch.nn.Module:
    return layer_for_pass(layer, p) if cfg.cache == "perpass" else layer


def router_pin_stats(model: torch.nn.Module) -> dict[str, int]:
    """Sum RouterPin counters over a loaded model (for sanity checks)."""
    replays = records = 0
    for module in model.modules():
        pin = getattr(module, "_loop_pin", None)
        if isinstance(pin, RouterPin):
            replays += pin.replays
            records += pin.records
    return {"pin_records": records, "pin_replays": replays}


def _warn_if_compiling() -> None:
    global _warned_compile
    if not _warned_compile and torch.compiler.is_compiling():
        _warned_compile = True
        log.warning(
            "sarvam_loop: forward is being traced by torch.compile. The loop config is "
            "then frozen into the graph and set_active() will have no effect. "
            "Run with enforce_eager=True and compilation disabled."
        )
