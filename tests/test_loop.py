"""CPU tests for the loop math and the vLLM patch plumbing.

The fake module below mirrors the parts of vLLM's sarvam.py the patch relies on:
the (hidden_states, positions, residual) block contract, fused add+RMSNorm that
writes into its inputs, attention that writes a KV cache and then reads it, and an
MoE whose router is called as `logits, _ = self.gate(x)`.

Run:  python tests/test_loop.py      (or pytest tests/)
"""

from __future__ import annotations

import os
import sys
import types

import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sarvam-loop-plugin"))

import sarvam_loop  # noqa: E402
from sarvam_loop import core  # noqa: E402
from sarvam_loop.core import LoopConfig, RouterPin, looped_layer  # noqa: E402

torch.manual_seed(0)
H, T, E, N_LAYERS = 16, 7, 4, 6
DT = torch.float64  # exact comparisons in the math tests


# ---------------------------------------------------------------- pure math tests

class ToyLayer:
    """L(x) = x + tanh(x W) with a toy KV write, for testing looped_layer directly."""

    def __init__(self) -> None:
        self.w = torch.randn(H, H, dtype=DT) * 0.3
        self.wk = torch.randn(H, H, dtype=DT)
        self.kv = None
        self.calls = 0

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        self.kv = x @ self.wk
        return x + torch.tanh(x @ self.w)

    def stash(self, x: torch.Tensor) -> None:
        self.kv = x @ self.wk


def _cfg(**kw) -> LoopConfig:
    return LoopConfig(enabled=True, start=0, end=0, **kw)


def test_k1_is_identity():
    layer, x0 = ToyLayer(), torch.randn(T, H, dtype=DT)
    ref = layer(x0)
    layer.calls = 0
    out = looped_layer(x0, layer, layer.stash, _cfg(k=1, beta=0.3))
    assert torch.equal(out, ref) and layer.calls == 1


def test_beta1_is_identity():
    layer, x0 = ToyLayer(), torch.randn(T, H, dtype=DT)
    out = looped_layer(x0, layer, layer.stash, _cfg(k=3, beta=1.0))
    assert torch.allclose(out, layer(x0))


def test_rk_matches_eq16_closed_form():
    # x1 = beta * g(x0) + (1 - beta) * F^K(x0), with F(x) = x + (g(x) - x) / K
    for K in (2, 3, 5):
        for beta in (0.0, 0.5, 0.8):
            layer, x0 = ToyLayer(), torch.randn(T, H, dtype=DT)
            x = x0
            for _ in range(K):
                x = x + (layer(x) - x) / K
            ref = beta * layer(x0) + (1 - beta) * x
            layer.calls = 0
            out = looped_layer(x0, layer, layer.stash, _cfg(k=K, beta=beta, cache="lastiter"))
            assert torch.allclose(out, ref, atol=1e-12), (K, beta)
            assert layer.calls == K, "anchor must be reused as stage 1: K evaluations total"


def test_naive_is_power():
    layer, x0 = ToyLayer(), torch.randn(T, H, dtype=DT)
    ref = layer(layer(layer(x0)))
    out = looped_layer(x0, layer, layer.stash, _cfg(k=3, strategy="naive", cache="lastiter"))
    assert torch.allclose(out, ref)


def test_cache_modes():
    x0 = torch.randn(T, H, dtype=DT)
    for mode in ("first", "last", "lastiter"):
        layer = ToyLayer()
        out = looped_layer(x0, layer, layer.stash, _cfg(k=3, cache=mode))
        if mode == "first":
            assert torch.allclose(layer.kv, x0 @ layer.wk)
        elif mode == "last":
            assert torch.allclose(layer.kv, out @ layer.wk)
        else:
            assert not torch.allclose(layer.kv, x0 @ layer.wk)


def test_config_env_and_tag():
    cfg = LoopConfig.from_env(
        {"SARVAM_LOOP": "1", "SARVAM_LOOP_LAYERS": "12-15", "SARVAM_LOOP_K": "3",
         "SARVAM_LOOP_BETA": "0.25", "SARVAM_LOOP_PIN": "0"}
    )
    assert cfg.enabled and (cfg.start, cfg.end, cfg.k, cfg.beta) == (12, 15, 3, 0.25)
    assert not cfg.pin_routing and cfg.covers(12) and cfg.covers(15) and not cfg.covers(16)
    assert cfg.tag == "rk_k3_b0.25_L12-15_first_nopin"
    assert LoopConfig.from_env({}).tag == "baseline"
    for bad in ({"strategy": "rk4"}, {"cache": "none"}, {"k": 0}, {"beta": 1.5}, {"start": 5, "end": 4}):
        try:
            LoopConfig(enabled=True, **bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad config {bad}")


# ------------------------------------------------- fake vLLM sarvam module (plumbing)

class FakeRMSNorm(nn.Module):
    """Same contract and precision as vLLM's RMSNorm kernels: the fused path writes x
    and residual in place, adds in fp32 and normalises the fp32 sum; the plain path
    normalises its (already rounded) input. In bf16 the two differ."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(1 + 0.1 * torch.randn(H, dtype=DT))

    def _norm32(self, z):
        acc = z.dtype
        return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight.to(acc)

    def forward(self, x, residual=None):
        acc = torch.promote_types(x.dtype, torch.float32)
        if residual is None:
            return self._norm32(x.to(acc)).to(x.dtype)
        z = x.to(acc) + residual.to(acc)
        residual.copy_(z.to(residual.dtype))
        x.copy_(self._norm32(z).to(x.dtype))
        return x, residual


class FakeAttention(nn.Module):
    """Writes K/V for the current tokens into a cache, then attends over the cache."""

    def __init__(self) -> None:
        super().__init__()
        self.wk = nn.Parameter(torch.randn(H, H, dtype=DT) * 0.3)
        self.wo = nn.Parameter(torch.randn(H, H, dtype=DT) * 0.3)
        self.register_buffer("cache", torch.zeros(64, H, dtype=DT))

    def forward(self, positions, hidden_states):
        self.cache[positions] = hidden_states @ self.wk  # in-place slot overwrite
        kv = self.cache[: int(positions.max()) + 1]
        # Causal by position, so a one-token decode step attends to every earlier token.
        scores = (torch.arange(kv.shape[0])[None, :] <= positions[:, None]).to(kv.dtype)
        ctx = (scores @ kv) / scores.sum(-1, keepdim=True)
        return torch.tanh(ctx @ self.wo)


class FakeGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.randn(H, E, dtype=DT))
        self.real_calls = 0

    def forward(self, x):
        self.real_calls += 1
        return x @ self.w, None  # GateLinear returns (logits, bias)


class SarvamMLAMoE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate = FakeGate()
        self.experts = nn.ModuleList(nn.Linear(H, H, dtype=DT) for _ in range(E))

    def forward(self, x):
        logits, _ = self.gate(x)
        idx = logits.argmax(-1)
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            mask = (idx == e).unsqueeze(-1).to(x.dtype)
            out = out + mask * torch.tanh(expert(x)) * 0.5
        return out


class SarvamMLABlock(nn.Module):
    """Copy of vLLM 0.33 SarvamMLABlock.forward, with fake sublayers."""

    def __init__(self, vllm_config=None, prefix: str = "") -> None:
        super().__init__()
        self.input_layernorm = FakeRMSNorm()
        self.self_attn = FakeAttention()
        self.post_attention_layernorm = FakeRMSNorm()
        self.mlp = SarvamMLAMoE()

    def forward(self, hidden_states, positions, residual):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


def _fake_module() -> types.ModuleType:
    mod = types.ModuleType("fake_sarvam")
    # Fresh subclasses so each test patches its own copy.
    mod.SarvamMLAMoE = SarvamMLAMoE
    mod.SarvamMLABlock = type("SarvamMLABlock", (SarvamMLABlock,), {})
    return mod


def _build(mod, seed=1):
    torch.manual_seed(seed)
    return nn.ModuleList(mod.SarvamMLABlock(None, prefix=f"model.layers.{i}") for i in range(N_LAYERS))


def _run(layers, x, positions):
    for layer in layers:
        layer.self_attn.cache.zero_()
    h, r = x.clone(), None
    for layer in layers:
        h, r = layer(h, positions, r)
    return h if r is None else h + r


def _setup(cfg, dtype=DT):
    plain = _fake_module()
    patched = _fake_module()
    sarvam_loop.patch_sarvam(patched)
    sarvam_loop.patch_sarvam(patched)  # idempotent
    ref_layers, loop_layers = _build(plain), _build(patched)
    loop_layers.load_state_dict(ref_layers.state_dict())
    ref_layers.to(dtype)
    loop_layers.to(dtype)
    core.set_active(cfg)
    x = torch.randn(T, H, dtype=DT).to(dtype)
    positions = torch.arange(T)
    return ref_layers, loop_layers, x, positions


def test_patch_disabled_is_bit_identical():
    ref, loop, x, pos = _setup(LoopConfig(enabled=False))
    assert torch.equal(_run(ref, x, pos), _run(loop, x, pos))


def test_fused_and_unfused_norm_differ_in_bf16():
    # Root cause of the first GPU smoke failure: rebuilding hidden + residual in bf16 and
    # normalising it is not what vLLM's fused add+RMSNorm computes.
    norm = FakeRMSNorm().to(torch.bfloat16)
    h = torch.randn(T, H, dtype=torch.bfloat16)
    r = torch.randn(T, H, dtype=torch.bfloat16) * 8
    unfused = norm(h + r)
    fused, _ = norm(h.clone(), r.clone())
    assert not torch.equal(unfused, fused)


def test_patch_k1_is_bit_identical():
    for dtype in (DT, torch.bfloat16):
        ref, loop, x, pos = _setup(LoopConfig(enabled=True, start=2, end=3, k=1), dtype)
        assert torch.equal(_run(ref, x, pos), _run(loop, x, pos)), dtype


def test_patch_beta1_is_bit_identical_but_still_loops():
    # beta=1 runs every iteration, the router pin and the KV stash, then keeps the anchor,
    # so it must reproduce the plain model exactly: the GPU smoke test relies on this.
    for dtype in (DT, torch.bfloat16):
        for k in (2, 3):
            ref, loop, x, pos = _setup(LoopConfig(enabled=True, start=2, end=3, k=k, beta=1.0), dtype)
            core.reset_stats()
            out = _run(loop, x, pos)
            stats = core.reset_stats()
            assert torch.equal(_run(ref, x, pos), out), (dtype, k)
            assert stats["layer_evals"] == 2 * k and stats["stash_calls"] == 2, stats
            assert stats["pin_replays"] == 2 * (k - 1), stats


def test_patch_k2_bf16_changes_output():
    ref, loop, x, pos = _setup(LoopConfig(enabled=True, start=2, end=3, k=2), torch.bfloat16)
    assert not torch.equal(_run(ref, x, pos), _run(loop, x, pos))


def test_looped_delta_contract():
    layer, x0 = ToyLayer(), torch.randn(T, H, dtype=DT)
    anchor = layer(x0)
    assert looped_delta_or_none(x0, anchor, layer, _cfg(k=1)) is None
    d = looped_delta_or_none(x0, anchor, layer, _cfg(k=3, beta=1.0))
    assert torch.equal(d, torch.zeros_like(d))
    for strategy in ("rk", "naive"):
        cfg = _cfg(k=3, beta=0.5, strategy=strategy, cache="lastiter")
        d = looped_delta_or_none(x0, layer(x0), layer, cfg)
        assert torch.allclose(layer(x0) + d, looped_layer(x0, layer, layer.stash, cfg), atol=1e-12)


def looped_delta_or_none(x0, anchor, layer, cfg):
    return core.looped_delta(x0, anchor, layer, layer.stash, cfg)


def test_patch_k2_changes_output_and_restores_first_kv():
    ref, loop, x, pos = _setup(LoopConfig(enabled=True, start=2, end=3, k=2, cache="first"))
    y_ref, y_loop = _run(ref, x, pos), _run(loop, x, pos)
    assert not torch.allclose(y_ref, y_loop), "loop had no effect"
    # Layer 2 is the first looped layer: its input equals the baseline's, so with
    # cache=first its canonical KV must equal the baseline KV exactly.
    assert torch.allclose(ref[2].self_attn.cache, loop[2].self_attn.cache, atol=1e-12)
    # Layers before the window are untouched.
    assert torch.equal(ref[1].self_attn.cache, loop[1].self_attn.cache)


def test_patch_lastiter_leaves_iterate_kv():
    ref, loop, x, pos = _setup(LoopConfig(enabled=True, start=2, end=3, k=2, cache="lastiter"))
    _run(ref, x, pos), _run(loop, x, pos)
    assert not torch.allclose(ref[2].self_attn.cache, loop[2].self_attn.cache)


def test_patch_matches_manual_layer_mode():
    cfg = LoopConfig(enabled=True, start=2, end=3, k=3, beta=0.5, pin_routing=False)
    ref, loop, x, pos = _setup(cfg)

    def L(layer, xin):  # one unpatched application from the full stream
        h, r = SarvamMLABlock.forward(layer, xin.clone(), pos, None)
        return h + r

    for layer in ref:
        layer.self_attn.cache.zero_()
    h, r = x.clone(), None
    for i, layer in enumerate(ref):
        if i in (2, 3):
            x0 = h if r is None else h + r
            out = looped_layer(x0, lambda v, l=layer: L(l, v), lambda v: None, cfg)
            h, r = out, torch.zeros_like(out)
        else:
            h, r = layer(h, pos, r)
    manual = h + r
    assert torch.allclose(_run(loop, x, pos), manual, atol=1e-12)


def test_patch_does_not_mutate_inputs():
    ref, loop, x, pos = _setup(LoopConfig(enabled=True, start=2, end=2, k=2))
    hs, res = torch.randn(T, H, dtype=DT), torch.randn(T, H, dtype=DT)
    hs0, res0 = hs.clone(), res.clone()
    loop[2](hs, pos, res)
    assert torch.equal(hs, hs0) and torch.equal(res, res0)


def test_router_pin_calls_gate_once_per_layer():
    for pin, expected in ((True, 1), (False, 3)):
        _, loop, x, pos = _setup(LoopConfig(enabled=True, start=2, end=3, k=3, pin_routing=pin))
        for layer in loop:
            layer.mlp.gate.real_calls = 0
        _run(loop, x, pos)
        assert loop[2].mlp.gate.real_calls == expected, (pin, loop[2].mlp.gate.real_calls)
        assert loop[1].mlp.gate.real_calls == 1
        stats = sarvam_loop.router_pin_stats(loop)
        assert (stats["pin_replays"] == 2 * 2) if pin else (stats["pin_replays"] == 0)


def test_router_pin_replays_anchor_logits():
    gate = FakeGate()
    pin = RouterPin(gate)
    a, b = torch.randn(T, H, dtype=DT), torch.randn(T, H, dtype=DT)
    pin.arm()
    first, _ = gate(a)
    replay, _ = gate(b)
    assert torch.equal(first, replay) and replay is not first
    pin.release()
    fresh, _ = gate(b)
    assert torch.allclose(fresh, b @ gate.w)


# ------------------------------------------------------------------ block mode

def _block(**kw) -> LoopConfig:
    base = dict(enabled=True, mode="block", start=2, end=3, k=2, strategy="naive",
                cache="lastiter", pin_routing=False)
    return LoopConfig(**(base | kw))


def _run_manual_block(layers, x, positions, start, end, k):
    """The plain model with layers start..end run k times in a row: the block's
    (hidden, residual) output goes straight back into its first layer."""
    for layer in layers:
        layer.self_attn.cache.zero_()
    h, r = x.clone(), None
    for i, layer in enumerate(layers):
        if i < start or i > end:
            h, r = layer(h, positions, r)
        elif i == end:
            h, r = layer(h, positions, r)
            for _ in range(k - 1):
                for j in range(start, end + 1):
                    h, r = layers[j](h, positions, r)
        else:
            h, r = layer(h, positions, r)
    return h if r is None else h + r


def test_block_naive_is_the_block_run_k_times():
    for dtype in (DT, torch.bfloat16):
        for k in (2, 3):
            ref, loop, x, pos = _setup(_block(k=k), dtype)
            core.reset_stats()
            out = _run(loop, x, pos)
            stats = core.reset_stats()
            assert torch.equal(out, _run_manual_block(ref, x, pos, 2, 3, k)), (dtype, k)
            assert not torch.equal(out, _run(ref, x, pos))
            assert stats["looped_calls"] == 1 and stats["layer_evals"] == 2 * k, stats


def test_block_k1_and_beta1_are_bit_identical():
    for dtype in (DT, torch.bfloat16):
        for cfg in (_block(k=1), _block(strategy="rk", k=2, beta=1.0), _block(strategy="rk", k=3, beta=1.0)):
            ref, loop, x, pos = _setup(cfg, dtype)
            core.reset_stats()
            out = _run(loop, x, pos)
            stats = core.reset_stats()
            assert torch.equal(out, _run(ref, x, pos)), (dtype, cfg.tag)
            assert stats["layer_evals"] == 2 * cfg.k and stats["pin_records"] == 0, (cfg.tag, stats)


def test_block_rk_matches_closed_form():
    # Same eq. 16 blend as layer mode, with the whole block B as the step:
    # out = beta*B(x0) + (1-beta)*F^K(x0), F(x) = x + (B(x) - x)/K.
    for k, beta in ((2, 0.5), (3, 0.25)):
        ref, loop, x, pos = _setup(_block(strategy="rk", k=k, beta=beta))

        def B(xin):
            h, r = SarvamMLABlock.forward(ref[2], xin.clone(), pos, None)
            h, r = SarvamMLABlock.forward(ref[3], h, pos, r)
            return h + r

        for layer in ref:
            layer.self_attn.cache.zero_()
        h, r = x.clone(), None
        for layer in ref[:2]:
            h, r = layer(h, pos, r)
        x0 = h + r
        z = x0
        for _ in range(k):
            z = z + (B(z) - z) / k
        y = beta * B(x0) + (1 - beta) * z
        h, r = y, torch.zeros_like(y)
        for layer in ref[4:]:
            h, r = layer(h, pos, r)
        assert torch.allclose(_run(loop, x, pos), h + r, atol=1e-12), (k, beta)


def test_block_routes_every_pass_afresh():
    # Each pass calls the router on its own input, so a token can go to a different
    # expert on the second pass than on the first.
    _, loop, x, pos = _setup(_block(k=2))
    picks = {2: [], 3: []}
    for i in picks:
        gate = loop[i].mlp.gate
        gate.forward = (lambda g, i: lambda xin: (picks[i].append((xin @ g.w).argmax(-1)), (xin @ g.w, None))[1])(gate, i)
    _run(loop, x, pos)
    assert all(len(v) == 2 for v in picks.values()), "router must run once per pass"
    assert any(not torch.equal(v[0], v[1]) for v in picks.values()), "no token changed expert between passes"
    assert all(layer._loop_pin is None for layer in loop), "block mode must not install a router pin"


def test_block_config_rules_and_tag():
    cfg = _block(start=14, end=17)
    assert cfg.tag == "block_naive_k2_L14-17"
    assert _block(strategy="rk", k=2, beta=0.5, start=14, end=17).tag == "block_rk_k2_b0.5_L14-17"
    env = LoopConfig.from_env({"SARVAM_LOOP": "1", "SARVAM_LOOP_MODE": "block", "SARVAM_LOOP_STRATEGY": "naive",
                               "SARVAM_LOOP_CACHE": "lastiter", "SARVAM_LOOP_PIN": "0"})
    assert env.mode == "block" and env.tag == "block_naive_k2_L14-17"
    for bad in ({"pin_routing": True}, {"cache": "first"}, {"mode": "blocks"}):
        try:
            _block(**bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad block config {bad}")


def test_block_out_of_order_layer_raises():
    _, loop, x, pos = _setup(_block())
    try:
        loop[3](x.clone(), pos, None)  # the window's second layer without its first
    except RuntimeError:
        return
    raise AssertionError("block mode ran a window layer out of order")


def _anchor(**kw) -> LoopConfig:
    return _block(strategy="anchor", **kw)


def test_anchor_gate0_is_bit_identical_but_runs_every_pass():
    # g=0 hands the block's first layer exactly pass 1's (hidden, residual), so every
    # pass recomputes the plain block: the GPU smoke test relies on this.
    for dtype in (DT, torch.bfloat16):
        for k in (2, 3):
            ref, loop, x, pos = _setup(_anchor(k=k, gate=0.0), dtype)
            core.reset_stats()
            out = _run(loop, x, pos)
            stats = core.reset_stats()
            assert torch.equal(out, _run(ref, x, pos)), (dtype, k)
            assert stats["layer_evals"] == 2 * k and stats["looped_calls"] == 1, stats


def test_anchor_gate1_is_the_naive_block_loop():
    for k in (2, 3):
        ref, loop, x, pos = _setup(_anchor(k=k, gate=1.0))
        assert torch.allclose(_run(loop, x, pos), _run_manual_block(ref, x, pos, 2, 3, k), atol=1e-10), k


def test_anchor_matches_manual_formula():
    # y1 = B(x0); y_p = B(x0 + g*(y_{p-1} - x0)); out = y_K
    for k, g in ((2, 0.5), (3, 0.25)):
        ref, loop, x, pos = _setup(_anchor(k=k, gate=g))

        def B(xin):
            h, r = SarvamMLABlock.forward(ref[2], xin.clone(), pos, None)
            h, r = SarvamMLABlock.forward(ref[3], h, pos, r)
            return h + r

        for layer in ref:
            layer.self_attn.cache.zero_()
        h, r = x.clone(), None
        for layer in ref[:2]:
            h, r = layer(h, pos, r)
        x0 = h + r
        y = B(x0)
        for _ in range(k - 1):
            y = B(x0 + g * (y - x0))
        h, r = y, torch.zeros_like(y)
        for layer in ref[4:]:
            h, r = layer(h, pos, r)
        out = _run(loop, x, pos)
        assert torch.allclose(out, h + r, atol=1e-12), (k, g)
        assert not torch.allclose(out, _run(ref, x, pos)), "gated loop had no effect"


def test_replicate_changes_only_the_tag():
    cfg = _anchor(k=3, gate=0.25, start=14, end=17)
    r2 = cfg.with_(rep=2)
    assert r2.tag == cfg.tag + "_r2" and r2.with_(rep=0) == cfg
    assert core.BASELINE.with_(rep=1).tag == "baseline_r1" and not core.BASELINE.with_(rep=1).enabled
    ref, loop, x, pos = _setup(cfg)
    a = _run(loop, x, pos)
    core.set_active(r2)
    assert torch.equal(a, _run(loop, x, pos))


def test_pass_observer_sees_every_block_pass():
    seen = []

    def obs(p, stream, cfg):
        seen.append((p, stream.clone()))

    for cfg in (_block(k=3), _anchor(k=3, gate=0.25), _block(strategy="rk", k=2, beta=0.5)):
        ref, loop, x, pos = _setup(cfg)
        seen.clear()
        sarvam_loop.add_pass_observer(obs)
        try:
            _run(loop, x, pos)
        finally:
            sarvam_loop.remove_pass_observer(obs)
        assert [p for p, _ in seen] == list(range(cfg.k + 1)), (cfg.tag, [p for p, _ in seen])
        # Pass 0 is the stream entering layer 2 and pass 1 the plain block's output.
        for layer in ref:
            layer.self_attn.cache.zero_()
        h, r = x.clone(), None
        for layer in ref[:2]:
            h, r = layer(h, pos, r)
        assert torch.allclose(seen[0][1], h + r, atol=1e-12)
        for layer in ref[2:4]:
            h, r = layer(h, pos, r)
        assert torch.allclose(seen[1][1], h + r, atol=1e-12)
    # Naive K=3: passes 2 and 3 are the block run again on the previous pass's output.
    ref, loop, x, pos = _setup(_block(k=3))
    seen.clear()
    sarvam_loop.add_pass_observer(obs)
    try:
        _run(loop, x, pos)
    finally:
        sarvam_loop.remove_pass_observer(obs)
    assert not sarvam_loop._pass_observers
    manual = _run_manual_block(ref, x, pos, 2, 3, 3)  # whole model, for its own sake
    assert torch.isfinite(manual).all() and not torch.allclose(seen[2][1], seen[3][1])


def _with_copies(cfg, n_copies=1):
    """Patched layers plus per-pass copies of the window's layers (as vLLM would build them)."""
    sarvam_loop._copies.clear()
    ref, loop, x, pos = _setup(cfg)
    block_cls = type(loop[0])
    copies = []
    for _ in range(n_copies):
        for s in range(cfg.start, cfg.end + 1):
            c = block_cls(None, prefix=f"model.layers.{N_LAYERS + len(copies)}")
            c.load_state_dict(loop[s].state_dict())
            sarvam_loop.add_layer_copy(loop[s], c)
            copies.append(c)
    return ref, loop, copies, x, pos


def _decode_vs_recompute(layers, copies, x, pos):
    """Last token's output two ways: prefill T-1 tokens then decode the last one from the
    cache, or prefill all T tokens from empty caches (the exact looped model)."""
    full = _run_all(layers, copies, x, pos)[-1]
    _run_all(layers, copies, x[:-1], pos[:-1])
    h, r = x[-1:].clone(), None
    for layer in layers:
        h, r = layer(h, pos[-1:], r)
    return (h + r)[0], full


def _run_all(layers, copies, x, pos):
    for m in [*layers, *copies]:
        m.self_attn.cache.zero_()
    h, r = x.clone(), None
    for layer in layers:
        h, r = layer(h, pos, r)
    return h + r


def test_perpass_decode_is_exact_and_lastiter_is_not():
    # The reason for cache="perpass": with one shared cache, a decode step's pass 1 attends to
    # keys the earlier tokens' last pass wrote, so cached decoding drifts from the looped model.
    for strategy, extra in (("naive", {}), ("anchor", {"gate": 0.5})):
        base = dict(enabled=True, mode="block", start=2, end=3, k=2, strategy=strategy,
                    pin_routing=False, **extra)
        ref, loop, copies, x, pos = _with_copies(LoopConfig(**base, cache="perpass"))
        core.set_active(LoopConfig(**base, cache="perpass"))
        dec, full = _decode_vs_recompute(loop, copies, x, pos)
        assert torch.allclose(dec, full, atol=1e-10), (strategy, (dec - full).abs().max())
        pp_prefill = _run_all(loop, copies, x, pos)
        core.set_active(LoopConfig(**base, cache="lastiter"))
        dec_li, full_li = _decode_vs_recompute(loop, copies, x, pos)
        assert torch.allclose(full_li, full, atol=1e-10)  # prefill (scoring) is the same either way
        assert torch.allclose(_run_all(loop, copies, x, pos), pp_prefill, atol=1e-10)
        assert (dec_li - full).abs().max() > 1e-3, strategy  # shared cache: decode drifts
    core.set_active(LoopConfig(enabled=False))
    sarvam_loop._copies.clear()


def test_perpass_k3_uses_one_copy_per_extra_pass():
    cfg = LoopConfig(enabled=True, mode="block", start=1, end=2, k=3, strategy="naive",
                     pin_routing=False, cache="perpass")
    ref, loop, copies, x, pos = _with_copies(cfg, n_copies=2)
    core.set_active(cfg)
    dec, full = _decode_vs_recompute(loop, copies, x, pos)
    assert torch.allclose(dec, full, atol=1e-10)
    # Equals the plain stack with the window written out three times (copies share weights).
    stack = [*ref[:3], *ref[1:3], *ref[1:3], *ref[3:]]
    h, r = x.clone(), None
    for m in stack:  # each position in the stack starts from an empty cache
        m.self_attn.cache = torch.zeros(64, H, dtype=DT)
        h, r = m(h, pos, r)
    out = h + r
    for m in ref:
        m.self_attn.cache = torch.zeros(64, H, dtype=DT)
    assert torch.allclose(_run_all(loop, copies, x, pos), out, atol=1e-10)
    core.set_active(LoopConfig(enabled=False))
    sarvam_loop._copies.clear()


def test_perpass_without_copies_raises():
    sarvam_loop._copies.clear()
    cfg = LoopConfig(enabled=True, mode="block", start=2, end=3, k=2, strategy="naive",
                     pin_routing=False, cache="perpass")
    ref, loop, x, pos = _setup(cfg)
    try:
        _run(loop, x, pos)
        raise AssertionError("expected a missing-copy error")
    except RuntimeError as exc:
        assert "SARVAM_LOOP_COPIES" in str(exc)
    core.set_active(LoopConfig(enabled=False))


def test_perpass_config_plan_and_weight_names():
    pp = LoopConfig(enabled=True, mode="block", start=12, end=15, k=2, strategy="naive",
                    pin_routing=False, cache="perpass")
    assert pp.tag == "block_naive_k2_L12-15_pp"
    for bad in (dict(strategy="rk"), dict(mode="layer", pin_routing=True)):
        try:
            pp.with_(**bad)
            raise AssertionError(f"expected rejection: {bad}")
        except ValueError:
            pass
    assert sarvam_loop.copy_plan({}) == ([], 0)
    assert sarvam_loop.copy_plan({"SARVAM_LOOP_COPIES": "12-17"}) == ([12, 13, 14, 15, 16, 17], 1)
    assert sarvam_loop.copy_plan({"SARVAM_LOOP_COPIES": "14-17x2"}) == ([14, 15, 16, 17], 2)
    w = [("model.layers.14.self_attn.kv_b_proj.weight", 1), ("model.layers.14.mlp.experts.3.down_proj.weight", 2),
         ("model.layers.14.input_layernorm.weight", 3), ("model.layers.9.self_attn.o_proj.weight", 4)]
    out = list(sarvam_loop.copy_weight_names(w, {14: [0, 6]}))
    names = [n for n, _ in out]
    assert names[:2] == ["model.layers.14.self_attn.kv_b_proj.weight", "model.loop_copies.0.self_attn.kv_b_proj.weight"]
    assert "model.loop_copies.6.input_layernorm.weight" in names
    assert not any("loop_copies" in n and ".mlp." in n for n in names)  # experts are shared, not copied
    assert sum("layers.9" in n or "copies" in n and "o_proj" in n for n in names) == 1


class BailingMoE(SarvamMLAMoE):
    """Fake of vLLM's BailingMoE (Sarvam-30B): same gate contract as Sarvam's MoE."""

    def __init__(self, *args, **kwargs):
        super().__init__()


class BailingMLP(BailingMoE):
    pass


class BailingMoeBlock(nn.Module):
    """Copy of vLLM 0.33 BailingMoeBlock.forward (attention is called `attention`)."""

    def __init__(self, config=None, cache_config=None, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        self.input_layernorm = FakeRMSNorm()
        self.attention = FakeAttention()
        self.post_attention_layernorm = FakeRMSNorm()
        self.mlp = BailingMoE(16, config, quant_config, True, prefix=f"{prefix}.mlp")

    def forward(self, hidden_states, position_ids, residual):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.attention(positions=position_ids, hidden_states=hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


def _fake_bailing():
    mod = types.ModuleType("fake_bailing")
    mod.BailingMoE, mod.BailingMLP = BailingMoE, BailingMLP
    mod.BailingMoeBlock = type("BailingMoeBlock", (BailingMoeBlock,), {})
    return mod


def _run_bailing(layers, copies, x, pos):
    for m in [*layers, *copies]:
        m.attention.cache.zero_()
    h, r = x.clone(), None
    for layer in layers:
        h, r = layer(h, pos, r)
    return h + r


def test_bailing_block_mode_loops_the_window_and_refuses_layer_mode():
    plain, patched = _fake_bailing(), _fake_bailing()
    sarvam_loop.patch_family(patched, "bailing_moe")
    torch.manual_seed(3)
    ref = nn.ModuleList(plain.BailingMoeBlock(prefix=f"model.layers.{i}") for i in range(N_LAYERS)).to(DT)
    loop = nn.ModuleList(patched.BailingMoeBlock(prefix=f"model.layers.{i}") for i in range(N_LAYERS)).to(DT)
    loop.load_state_dict(ref.state_dict())
    x, pos = torch.randn(T, H, dtype=DT), torch.arange(T)
    core.set_active(LoopConfig(enabled=False))
    assert torch.equal(_run_bailing(ref, [], x, pos), _run_bailing(loop, [], x, pos))
    core.set_active(LoopConfig(enabled=True, mode="block", start=2, end=3, k=2, strategy="naive",
                               cache="lastiter", pin_routing=False))
    stack = [*ref[:4], *ref[2:4], *ref[4:]]
    for m in ref:
        m.attention.cache.zero_()
    h, r = x.clone(), None
    for m in stack:
        h, r = m(h, pos, r)
    assert torch.allclose(_run_bailing(loop, [], x, pos), h + r, atol=1e-10)
    core.set_active(LoopConfig(enabled=True, mode="layer", start=2, end=3, k=2))
    try:
        _run_bailing(loop, [], x, pos)
        raise AssertionError("layer mode should be refused on Bailing")
    except NotImplementedError:
        pass
    core.set_active(LoopConfig(enabled=False))


def test_bailing_perpass_copies_share_experts_and_decode_exactly():
    sarvam_loop._copies.clear()
    patched = _fake_bailing()
    sarvam_loop.patch_family(patched, "bailing_moe")
    torch.manual_seed(4)
    loop = nn.ModuleList(patched.BailingMoeBlock(prefix=f"model.layers.{i}") for i in range(N_LAYERS)).to(DT)
    model = types.SimpleNamespace(layers=loop)
    vc = types.SimpleNamespace(model_config=types.SimpleNamespace(hf_config=None), cache_config=None, quant_config=None)
    old = os.environ.get(sarvam_loop.COPIES_ENV)
    os.environ[sarvam_loop.COPIES_ENV] = "2-3"
    try:
        sarvam_loop._build_copies(model, patched, vc, "model", sarvam_loop.FAMILIES["bailing_moe"])
    finally:
        if old is None:
            del os.environ[sarvam_loop.COPIES_ENV]
        else:
            os.environ[sarvam_loop.COPIES_ENV] = old
    copies = list(model.loop_copies)
    assert len(copies) == 2 and model._loop_copy_sources == {2: [0], 3: [1]}
    assert patched.BailingMoE is BailingMoE  # the MoE stub swap was undone
    for c, s in zip(copies, (2, 3)):
        assert c.mlp is loop[s].mlp and c.attention is not loop[s].attention and c._loop_idx == N_LAYERS + s - 2
        c.to(DT)
        c.load_state_dict(loop[s].state_dict())  # in vLLM, copy_weight_names loads these
    x, pos = torch.randn(T, H, dtype=DT), torch.arange(T)
    core.set_active(LoopConfig(enabled=True, mode="block", start=2, end=3, k=2, strategy="anchor", gate=0.5,
                               cache="perpass", pin_routing=False))
    full = _run_bailing(loop, copies, x, pos)[-1]
    _run_bailing(loop, copies, x[:-1], pos[:-1])
    h, r = x[-1:].clone(), None
    for layer in loop:
        h, r = layer(h, pos[-1:], r)
    assert torch.allclose((h + r)[0], full, atol=1e-10)
    core.set_active(LoopConfig(enabled=False))
    sarvam_loop._copies.clear()


def test_anchor_config_rules_and_tag():
    assert _anchor(k=3, gate=0.25, start=14, end=17).tag == "block_anchor_k3_g0.25_L14-17"
    assert _anchor(k=2, gate=0.5, start=14, end=17).tag == "block_anchor_k2_g0.5_L14-17"
    env = LoopConfig.from_env({"SARVAM_LOOP": "1", "SARVAM_LOOP_MODE": "block", "SARVAM_LOOP_STRATEGY": "anchor",
                               "SARVAM_LOOP_GATE": "0.25", "SARVAM_LOOP_K": "3", "SARVAM_LOOP_CACHE": "lastiter",
                               "SARVAM_LOOP_PIN": "0"})
    assert env.tag == "block_anchor_k3_g0.25_L14-17"
    for bad in (dict(enabled=True, strategy="anchor"), dict(enabled=True, mode="block", strategy="anchor",
                                                             gate=1.5, cache="lastiter", pin_routing=False)):
        try:
            LoopConfig(**bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad anchor config {bad}")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
