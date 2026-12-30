"""CPU tests for vm/expert_probe.py: expert selection, pass splitting, the diversity
statistic, and the recorder on the fake block-looped model from test_loop.

Run:  python tests/test_probe.py
"""

from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "vm"))
sys.path.insert(0, HERE)

import expert_probe as ep  # noqa: E402
import test_loop as tl  # noqa: E402  (fake vLLM sarvam module, patched by the plugin)
import sarvam_loop  # noqa: E402
from sarvam_loop import core  # noqa: E402


def test_select_by_rule_is_topk_of_sigmoid_plus_bias():
    logits = torch.tensor([[0.0, 3.0, 1.0, -2.0], [2.0, 0.0, 0.0, 1.0]])
    bias = torch.tensor([0.0, -1.0, 0.0, 2.0])  # the bias changes the choice, not the weights
    rule = {"top_k": 2, "scoring": "sigmoid", "bias": bias, "grouped": False}
    ids = ep.select_by_rule(logits, rule)
    expected = (logits.sigmoid() + bias).topk(2, dim=-1).indices
    assert torch.equal(ep.masks(ids, 4), ep.masks(expected, 4))
    assert set(ids[0].tolist()) == {3, 2}  # expert 1 has the top logit but a -1 bias


def test_pass_diversity_counts_distinct_experts():
    p1 = torch.tensor([[0, 1], [0, 1], [2, 3]])
    p2 = torch.tensor([[1, 0], [0, 5], [6, 7]])  # same set / one changed / both changed
    d = ep.pass_diversity([p1, p2], n_experts=8)
    assert d["distinct_experts_mean"] == (2 + 3 + 4) / 3
    assert d["distinct_experts_min_max"] == [2, 4] and d["distinct_possible"] == [2, 4]
    assert abs(d["changed_vs_pass1"][0] - (0 + 0.5 + 1) / 3) < 1e-9
    assert abs(d["same_set_as_pass1"][0] - 1 / 3) < 1e-6  # float32


def test_split_passes_orders_calls_by_pass():
    f1p1, f1p2, f2p1, f2p2 = (torch.full((n, 1), v) for n, v in ((2, 1), (2, 2), (3, 3), (3, 4)))
    p1, p2 = ep.split_passes([f1p1, f1p2, f2p1, f2p2], n_forwards=2, k=2)
    assert p1.flatten().tolist() == [1, 1, 3, 3, 3] and p2.flatten().tolist() == [2, 2, 4, 4, 4]
    for bad in ([f1p1, f1p2, f2p1], [f1p1, f2p2, f2p1, f1p2]):
        try:
            ep.split_passes(bad, n_forwards=2, k=2)
        except ValueError:
            continue
        raise AssertionError("accepted an inconsistent call list")


def test_probe_on_fake_block_model():
    block = tl._block(k=2)
    ref, loop, x, pos = tl._setup(block)
    registry = sarvam_loop.patched_layers()
    assert sorted(registry) == list(range(tl.N_LAYERS)) and all(registry[i] is loop[i] for i in registry)
    layers = dict(registry)
    recorder = ep.GateRecorder(layers, {i: (lambda lg: lg.argmax(-1, keepdim=True)) for i in layers})
    runs = {}
    later = block.with_(start=4, end=5)  # a second block, like the probe's concept band
    for name, cfg in (("baseline", core.BASELINE), ("baseline_repeat", core.BASELINE),
                      ("block_k2", block), ("block_k3", block.with_(k=3)), ("later_k2", later)):
        core.set_active(cfg)
        tl._run(loop, x, pos)
        runs[name] = recorder.take()
    recorder.close()
    core.set_active(core.BASELINE)
    assert len(runs["block_k2"][2]) == 2 and len(runs["block_k3"][3]) == 3 and len(runs["block_k2"][4]) == 1

    report = ep.analyse(runs, {"block_k2": block, "block_k3": block.with_(k=3), "later_k2": later}, n_experts=tl.E)
    L = report["layers"]
    assert all(e["noise_changed"] == 0 for e in L.values())  # the fake engine is deterministic
    # Pass 1 of the block is the plain model, so it routes exactly like the baseline.
    for i in (0, 1, 2):
        assert L[i]["block_k2"]["pass1_vs_baseline_changed"] == 0, i
    # The second pass sees a different input, and some tokens switch expert.
    assert any(L[i]["block_k2"]["changed_vs_pass1"][0] > 0 for i in (2, 3))
    for i in (2, 3):
        k2, k3 = L[i]["block_k2"], L[i]["block_k3"]
        assert k2["distinct_possible"] == [1, 2] and 1 <= k2["distinct_experts_mean"] <= 2
        assert k3["distinct_possible"] == [1, 3] and k3["distinct_experts_mean"] >= k2["distinct_experts_mean"] - 1e-9
    assert "distinct_experts_mean" not in L[4]["block_k2"]  # after the block: one pass
    # The second block: layers before it route exactly like the baseline, its own layers loop.
    assert all(L[i]["later_k2"]["pass1_vs_baseline_changed"] == 0 for i in (0, 1, 2, 3, 4))
    assert all("distinct_experts_mean" in L[i]["later_k2"] for i in (4, 5))
    assert "distinct_experts_mean" not in L[3]["later_k2"]


def test_effective_rank_tracks_true_rank():
    g = torch.Generator().manual_seed(0)
    low = torch.randn(400, 3, generator=g) @ torch.randn(3, 64, generator=g)
    full = torch.randn(400, 64, generator=g)
    e_low, e_full = ep.effective_rank(low), ep.effective_rank(full)
    assert 1.0 <= e_low <= 3.05 and e_full > 40, (e_low, e_full)
    # A common offset added to every token does not count as a direction (mean-centred).
    assert abs(ep.effective_rank(low + 50.0) - e_low) < 1e-3


def test_pass_recorder_on_fake_block_model():
    cfg = tl._block(k=3)
    _, loop, x, pos = tl._setup(cfg)
    rec = ep.PassRecorder(max_tokens=5)
    sarvam_loop.add_pass_observer(rec)
    try:
        tl._run(loop, x, pos)
        tl._run(loop, x, pos)  # two forwards are averaged
    finally:
        sarvam_loop.remove_pass_observer(rec)
        core.set_active(core.BASELINE)
    rows = rec.summary()[cfg.tag]
    assert [r["pass"] for r in rows] == [0, 1, 2, 3]
    assert rows[0]["step"] is None and rows[1]["cos"] is None and rows[2]["cos"] is not None
    assert all(r["erank"] > 0 for r in rows) and all(r["step"] > 0 for r in rows[1:])
    assert all(-1.0 <= r["cos"] <= 1.0 for r in rows[2:])
    assert len(rec.rows[cfg.tag]) == 2


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted((n, f) for n, f in globals().items() if n.startswith("test_")):
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    sys.exit(1 if failed else 0)
