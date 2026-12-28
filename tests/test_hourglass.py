"""Run with ComfyUI and the parent folder of this repository on PYTHONPATH. Uses a tiny random H3 model on the CPU."""

import base64
import importlib
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from comfy.cli_args import args

args.cpu = True  # before the other comfy imports, so no GPU is needed

import comfy.ops
from comfy.ldm.minimax.model import MiniMaxH3Model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
T, H, W = 5, 8, 16


def _module(name):
    return importlib.import_module(f"{ROOT.name}.{name}")


hg = _module("hourglass")


def _make_tiny_h3_model(device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32, layers=2) -> MiniMaxH3Model:
    torch.manual_seed(42)
    m = MiniMaxH3Model(
        hidden_size=192,
        num_layers=layers,
        token_refiner_num_layers=1,
        num_attention_heads=2,
        attention_head_dim=96,  # >= rot_dim (96) required by inv_freq_len=16
        ffn_hidden_size=256,
        latents_dim=24,
        audio_latents_dim=32,
        patch_size=(1, 2, 2),
        text_dim=64,
        rope_inv_freq_len=16,
        adaln_curve_grid=16,
        dtype=dtype,
        device=device,
        operations=comfy.ops.disable_weight_init,
    )
    # Initialize weights deterministically so no uninitialized memory enters forward.
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name:
                p.fill_(1.0)
            elif "bias" in name:
                p.zero_()
            else:
                nn.init.normal_(p, std=0.02)
        m.adaln_t_table.copy_(torch.randn_like(m.adaln_t_table) * 0.02)
        m.rope.inv_freq.copy_(1.0 / (10000.0 ** (torch.arange(16, dtype=torch.float32, device=device) / 16.0)))
    m.requires_grad_(False)
    m.eval()
    return m


def _run(dm, first=None, last=0, x0=None, **kw):
    torch.manual_seed(3)
    x = [torch.randn(1, 24, T, H, W), torch.randn(1, 32, 2, 6)]
    opts, lens = {}, []
    if first is not None:
        glass = hg.Hourglass(dm, first, last, **kw)
        opts = {"patches_replace": {"dit": {("double_block", i): glass.block(i) for i in range(glass.begin, glass.stop + 1)}}}
        if x0 is not None:
            glass.detail.remember(x0, torch.zeros_like(x0), 0.9)
    hooks = [b.register_forward_hook(lambda m, a, out: lens.append(out.shape[0])) for b in dm.blocks]
    opts["sigmas"] = torch.tensor([0.8])
    with torch.no_grad():
        out = dm(x, torch.tensor([800.0]), torch.randn(1, 5, 64, generator=torch.manual_seed(1)), transformer_options=opts, minimax_payload={})
    for h in hooks: h.remove()
    return out, lens


def test_middle_blocks_use_a_quarter_of_the_video_tokens():
    dm = _make_tiny_h3_model(); n = len(dm.blocks)
    native, full = _run(dm)
    out, lens = _run(dm, 0, 0)
    video = T * (H // 2) * (W // 2)
    assert full == [full[0]] * n and lens[:-1] == [full[0] - video * 3 // 4] * (n - 1)
    assert out[0].shape == native[0].shape and torch.isfinite(out[0]).all() and not torch.equal(out[0], native[0])


def test_inactive_outside_its_sigma_range():
    dm = _make_tiny_h3_model()
    native, _ = _run(dm)
    out, lens = _run(dm, 0, 0, start_sigma=0.5)
    assert torch.equal(out[0], native[0]) and len(set(lens)) == 1


def test_split_returns_the_detail_and_the_change():
    dm = _make_tiny_h3_model()
    glass = hg.Hourglass(dm, 0, 0)
    from types import SimpleNamespace as NS
    fine = torch.randn(4, 8); cells = torch.tensor([[2, 0, 3, 1]])
    before = fine.mean(0, keepdim=True)
    state = NS(fine=fine.clone(), before=before, index=[cells], va=1)
    out = glass.split(state, torch.cat([torch.zeros(1, 8), before + 2.0]))
    assert torch.allclose(out[1:], fine + 2.0)


def test_full_detail_equals_native_and_partial_keeps_the_busy_cell():
    dm = _make_tiny_h3_model(); video = T * (H // 2) * (W // 2)
    native, full = _run(dm)
    x0 = torch.zeros(1, 24, T, H, W); x0[..., :4, :4] = torch.randn(1, 24, T, 4, 4)
    out, lens = _run(dm, 0, 0, x0=x0, detail_percent=100.0)
    assert torch.allclose(out[0], native[0], atol=2e-4) and lens == full
    _, lens = _run(dm, 0, 0, x0=x0, detail_percent=25.0)
    cells = video // 4; kept = lens[0] - (full[0] - video) - cells
    assert 0 < kept <= 3 * (round(cells * .25) + 1)


def test_face_probe_scores_each_cell_the_same_in_any_plan_and_resets_on_a_new_run():
    tokens = _module("tokens")
    rows, cols, dim = 4, 6, 8
    cells = T * (rows // 2) * (cols // 2)
    coarse = tokens.merged_groups(T, rows * 2, cols * 2)
    value = torch.randn(cells, dim)
    fine = torch.empty(T * rows * cols, dim)
    for part in range(4):
        fine[coarse.index[0][:, part]] = value
    probe = hg.FaceProbe(25, torch.randn(dim))
    chosen = torch.zeros(cells, dtype=torch.bool); chosen[[1, 4, 7]] = True
    scores = []
    for mask in (chosen, ~chosen, chosen & False):
        index = tokens.split_cells(coarse, mask).index
        hidden = torch.cat([fine[i].mean(1) for i in index])
        probe.read(hidden, index, rows, cols, 0.9)
        scores.append(probe.score)
    want = value @ probe.direction / value.square().mean(-1).sqrt()
    for score in scores:
        assert torch.allclose(score, want, atol=1e-5)
    assert set(probe.cells(cells, 0.8).nonzero()[:, 0].tolist()) == set(want.topk(round(cells / 4)).indices.tolist())
    assert probe.cells(cells, 1.0) is None


def test_detail_memory_reproduces_the_native_step_and_counts_steps():
    dm = _make_tiny_h3_model()
    glass = hg.Hourglass(dm, 0, 0, memory=hg.DetailMemory(3))
    patches = {("double_block", i): glass.block(i) for i in range(glass.begin, glass.stop + 1)}

    def run(sigma):
        torch.manual_seed(3)
        x = [torch.randn(1, 24, T, H, W), torch.randn(1, 32, 2, 6)]
        lens = []
        hooks = [b.register_forward_hook(lambda m, a, out: lens.append(out.shape[0])) for b in dm.blocks]
        with torch.no_grad():
            out = dm(x, torch.tensor([800.0]), torch.randn(1, 5, 64, generator=torch.manual_seed(1)),
                     transformer_options={"patches_replace": {"dit": patches}, "sigmas": torch.tensor([sigma])}, minimax_payload={})
        for h in hooks: h.remove()
        return out[0], lens[0]
    native, full = _run(dm)
    first, n = run(0.9)
    assert n == full[0] and torch.allclose(first, native[0], atol=1e-5)
    assert [run(s)[1] == full[0] for s in (0.8, 0.7, 0.6, 0.5)] == [False, False, True, False]
    assert run(0.9)[1] == full[0]  # a new run starts native
    merged = run(0.8)[0]
    plain = _run(dm, 0, 0)[0][0]
    assert (merged - native[0]).abs().mean() < (plain - native[0]).abs().mean()


def test_stored_detail_has_zero_mean_in_every_cell():
    memory = hg.DetailMemory(2); memory.is_native((), 0.9, 8)
    cells = torch.tensor([[0, 1, 4, 5], [2, 3, 6, 7]])
    memory.store((), torch.randn(8, 5), cells)
    assert memory.fine(())[cells].mean(1).abs().max() < 1e-6


def test_a_sized_key_equals_that_many_copies():
    sized_attention = _module("sized_attention").sized_attention
    q, k, v = torch.randn(1, 2, 5, 16), torch.randn(1, 2, 6, 16), torch.randn(1, 2, 6, 16)
    size = torch.tensor([1, 1, 4, 4, 1, 4])
    out = sized_attention(q, k, v, size.float().log())
    copies = torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(size, 2), v.repeat_interleave(size, 2))
    assert torch.allclose(out, copies, atol=1e-5)


@pytest.mark.parametrize("bias,light", [(1.0, 0), (0.0, 1), (1.0, 1)])
def test_size_bias_and_light_blocks_run_and_change_the_result(bias, light):
    dm = _make_tiny_h3_model()
    glass = hg.Hourglass(dm, 0, 1, size_bias=bias, light=light)
    patches = {("double_block", i): glass.block(i) for i in range(glass.begin, glass.stop + 1)}
    patches |= {("double_block", i): glass.light_block(i) for i in range(glass.stop + 1, glass.stop + 1 + light)}

    def run(patches):
        torch.manual_seed(3)
        x = [torch.randn(1, 24, T, H, W), torch.randn(1, 32, 2, 6)]
        with torch.no_grad():
            return dm(x, torch.tensor([800.0]), torch.randn(1, 5, 64, generator=torch.manual_seed(1)),
                      transformer_options={"patches_replace": {"dit": patches}, "sigmas": torch.tensor([0.8])}, minimax_payload={})[0]
    plain = hg.Hourglass(dm, 0, 1)
    out, base = run(patches), run({("double_block", i): plain.block(i) for i in range(plain.begin, plain.stop + 1)})
    assert out.shape == base.shape and out.isfinite().all() and not torch.equal(out, base)
    assert glass.cells is None and glass.state is None


def test_a_size_that_is_not_a_multiple_of_64_gives_a_clear_error():
    with pytest.raises(ValueError, match="multiples of 64"):
        _module("tokens").merged_groups(2, 34, 60)


def test_every_input_has_a_tooltip_and_the_node_refuses_other_models():
    node = _module("nodes").MiniMaxH3TokenHourglass
    schema = node.INPUT_TYPES()
    assert schema["hidden"]["unique_id"] == "UNIQUE_ID"
    assert schema["optional"]["live_metrics"][1]["default"] is False
    for group in (schema["required"], schema["optional"]):
        for name, spec in group.items():
            assert len(spec[1]["tooltip"]) > 20, name

    class Other:
        def get_model_object(self, name):
            return nn.Linear(1, 1)

    with pytest.raises(ValueError, match="MiniMax-H3"):
        node().patch(Other(), 4, 16, 1.0, 0.0, False)


@pytest.mark.parametrize("hierarchical", [False, True])
def test_adaptive_h3_budget(hierarchical):
    dm = _make_tiny_h3_model()
    _, base = _run(dm, 0)
    out, lens = _run(dm, 0, adaptive_percent=20, hierarchical=hierarchical,
                     detail_percent=10, x0=torch.randn(1, 24, T, H, W))
    assert lens[0] == base[0] + 3 * round(T * H * W / 16 * .2)
    assert torch.isfinite(out[0]).all()


def test_adaptive_selection_and_pairing():
    tok = _module("tokens")
    groups = tok.merged_groups(1, 4, 40)
    cells = groups.index[0]
    fine = torch.ones(40, 2)
    fine[cells[5]] = torch.tensor([[1., 0], [-1., 0], [1., 0], [-1., 0]])
    assert set(tok.adaptive_groups(groups, fine, 10).index[0].flatten().tolist()) == set(cells[5].tolist())
    faces = torch.arange(10) == 1
    native, pairs, coarse = tok.adaptive_groups(groups, fine, 20, faces, hierarchical=True).index
    assert torch.equal(native.flatten(), cells[1])
    assert torch.equal(pairs[:2], cells[5][[0, 2, 1, 3]].reshape(2, 2))
    assert len(native) + len(pairs) + len(coarse) == 16
    assert torch.equal(torch.cat([x.flatten() for x in (native, pairs, coarse)]).sort().values, torch.arange(40))


def test_transition_preserves_prefix_and_samples_video_keys():
    q, k, v = torch.randn(3, 1, 2, 19, 8)
    keys = torch.tensor([0, 1, 2, 3, 7, 11, 15])

    def att(q, k, v, heads, **kw):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)

    out = hg.preserve_prefix(3, keys)(att, q, k, v, 2, skip_reshape=True)
    torch.testing.assert_close(out[:, :3], att(q, k, v, 2)[:, :3])
    torch.testing.assert_close(out[:, 3:], att(q[:, :, 3:], k[:, :, keys], v[:, :, keys], 2))


def test_transition_h3_and_temporal_controls():
    dm = _make_tiny_h3_model()
    native, full = _run(dm)
    out, lens = _run(dm, 0, preserve_audio=1, adaptive_percent=20, hierarchical=True,
                     temporal_protection=.2, temporal_consistency=.3, x0=torch.randn(1, 24, T, H, W))
    assert lens == [full[0], full[1] - 96] and all(y.isfinite().all() for y in out)
    assert not torch.equal(out[0], native[0])
    single, _ = _run(dm, 0, last=1, preserve_audio=1)
    assert not torch.equal(single[0], native[0])
    bypass, _ = _run(dm, 0, preserve_audio=1, end_sigma=.9)
    torch.testing.assert_close(bypass[1], native[1])


def test_motion_budget():
    tok = _module("tokens")
    g = tok.merged_groups(3, 4, 8)
    x0 = torch.zeros(1, 24, 3, 4, 8)
    x0[:, :, 1:, :, 4:] = 1
    plan = tok.adaptive_groups(g, torch.ones(24, 4), 33, steps=3, x0=x0, protection=.3)
    assert torch.equal(plan.index[0].flatten(), g.index[0][[1, 3]].flatten())


def test_dynamic_response_and_limit():
    plan = hg.DynamicPlan(40, 5, 20, 5, 4, 10, 40, .5, 2, .8)
    x = torch.randn(plan.rows, 8)
    plan.previous = plan.sample(x)
    assert plan.check(x + 1, 3) and plan.percent == 10
    assert plan.check(-x, 7) and plan.percent == 40
    assert not plan.check(-x, 11) and plan.percent == 40
    assert plan.changes == 2


def test_dynamic_full_budget_keeps_monitor_order():
    tok = _module("tokens")
    g = tok.merged_groups(T, H, W)
    mask = torch.arange(40) % 7 == 4
    for budget in (20, 40, 100):
        p = tok.adaptive_groups(g, torch.randn(160, 8), budget, torch.ones(40, dtype=torch.bool),
                                hierarchical=True, monitor=mask)
        assert torch.equal(p.index[0][:4*mask.sum()].flatten(), g.index[0][mask].flatten())
        assert sum(len(part) for part in p.index) == 40 + 3 * round(.4 * budget)


def test_dynamic_h3_transition_and_remerge(monkeypatch):
    dm = _make_tiny_h3_model(layers=9)
    budgets = iter([40., 10., 100.])

    def change(plan, h, block):
        plan.percent = next(budgets)
        return True

    monkeypatch.setattr(hg.DynamicPlan, "check", change)
    _, full = _run(dm)
    out, lens = _run(dm, 0, dynamic=True, check_interval=2, hierarchical=True, preserve_audio=1,
                     faces=hg.FaceProbe(10, torch.randn(192)), temporal_protection=.2,
                     temporal_consistency=.3, x0=torch.randn(1, 24, T, H, W), size_bias=1.)
    assert lens == [full[0] - n for n in (0, 96, 96, 72, 72, 108, 108, 0, 0)]
    assert all(y.isfinite().all() for y in out)


def test_dynamic_h3_sigma_and_budget():
    dm = _make_tiny_h3_model(layers=8)
    native, _ = _run(dm)
    bypass, _ = _run(dm, 0, dynamic=True, end_sigma=.9)
    torch.testing.assert_close(native[0], bypass[0])
    out, lens = _run(dm, 0, dynamic=True, check_interval=2, max_transitions=1)
    assert len(set(lens)) <= 2 and all(y.isfinite().all() for y in out)
    with pytest.raises(ValueError, match="monitor_percent"):
        hg.Hourglass(dm, 0, 1, dynamic=True, monitor_percent=15, min_preserve=10)


def test_early_exit_matches_static_without_trigger():
    dm = _make_tiny_h3_model(layers=10)
    kw = dict(adaptive_percent=20, hierarchical=True, preserve_audio=2, check_interval=2)
    base, lens = _run(dm, 1, 1, **kw)
    out, sizes = _run(dm, 1, 1, **kw, dynamic=True, early_exit=True, exit_threshold=10.)
    assert sizes == lens
    for a, b in zip(base, out):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_early_exit_matches_short_static_and_keeps_face_probe(monkeypatch):
    dm = _make_tiny_h3_model(layers=12)
    monkeypatch.setattr(hg, "PROBE_BLOCK", 9)
    probe = hg.FaceProbe(10, torch.randn(192))
    kw = dict(adaptive_percent=20, hierarchical=True, preserve_audio=2, check_interval=2)
    # Blocks 0 and 1 are native, 2 and 3 transition, 4 and 5 compressed, 6 onwards native.
    expected, lens = _run(dm, 2, 6, **kw)
    out, sizes = _run(dm, 2, 1, **kw, faces=probe, early_exit=True, exit_threshold=0.)
    assert sizes == lens and sizes[5] < sizes[6] and len(set(sizes[6:])) == 1
    assert probe.score is not None and probe.score.numel() == 40
    for a, b in zip(expected, out):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_early_exit_threshold_inclusive(monkeypatch):
    plan = hg.EarlyExitPlan(torch.arange(16)[:, None], 40, 32, 5, 4, .25, .8, torch.randn(16, 8))
    scores = iter((.24, .25))
    monkeypatch.setattr(plan, "drift", lambda h: next(scores))
    assert not plan.check(None, 9)
    assert plan.check(None, 13)


def test_endpoint_budgets():
    g = hg.Hourglass(_make_tiny_h3_model(), 0, 0, adaptive_percent=15, opening_budget=35, finishing_budget=28)
    schedule = torch.tensor([1., .98, .9, .8, 0.])
    assert [g.budget(dict(sample_sigmas=schedule, sigmas=s[None])) for s in schedule[:-1]] == [35, 15, 15, 28]
    assert g.budget({}) == 15


@pytest.mark.parametrize("gain", [.95, 1.05])
def test_detail_gain_preserves_group_means(gain):
    from types import SimpleNamespace
    g = hg.Hourglass(_make_tiny_h3_model(), 0, 0, detail_gain=gain)
    cells = [torch.tensor([[0]]), torch.tensor([[2, 1]]), torch.tensor([[6, 3, 5, 4]])]
    x = torch.randn(7, 8)
    before = torch.randn(3, 8)
    state = SimpleNamespace(va=0, fine=x.clone(), before=before, index=cells)
    out = g.split(state, before + 2.)
    for group in cells:
        mean = x[group].mean(1, keepdim=True)
        torch.testing.assert_close(out[group], mean + 2. + gain * (x[group] - mean))


def test_quality_preset_and_example_agree():
    import json
    schema = _module("nodes").MiniMaxH3TokenHourglass.INPUT_TYPES()
    defaults = {k: spec[1]["default"] for group in ("required", "optional") for k, spec in schema[group].items() if k != "model"}
    expected = dict(first_blocks=6, last_blocks=14, face_percent=9, adaptive_percent=16,
                    hierarchical=True, temporal_protection=.2, temporal_consistency=.3,
                    preserve_audio=0, dynamic=False, early_exit=False, detail_gain=1)
    assert expected.items() <= defaults.items()
    workflow = json.loads((ROOT / "example_workflows/h3_hourglass_2k_turbo.json").read_text())
    node = next(n for n in workflow["nodes"] if n["type"] == "MiniMaxH3TokenHourglass")
    assert node["widgets_values_named"] == dict(zip(defaults, node["widgets_values"], strict=False))
    assert node["widgets_values"] == list((defaults | {"live_metrics": True}).values())


def test_live_panel_does_not_change_the_result_and_reports_the_real_tokens():
    dm = _make_tiny_h3_model(layers=8); video = T * (H // 2) * (W // 2)
    x = [torch.randn(1, 24, T, H, W, generator=torch.manual_seed(3)), torch.randn(1, 32, 2, 6, generator=torch.manual_seed(4))]
    text = torch.randn(1, 5, 64, generator=torch.manual_seed(1))

    def run(notify, start=1.0):
        glass = hg.Hourglass(dm, 2, 2, start, faces=hg.FaceProbe(9.0, torch.ones(192)), adaptive_percent=30.0, hierarchical=True,
                             temporal_protection=0.2)
        glass.notify = notify
        out = []
        for sigma in (0.8, 0.5):
            opts = {"patches_replace": {"dit": {("double_block", i): glass.block(i) for i in range(glass.begin, glass.stop + 1)}},
                    "sigmas": torch.tensor([sigma]), "sample_sigmas": torch.tensor([0.8, 0.5, 0.0])}
            call = lambda x, t, c, o, **kw: dm(x, t, c, transformer_options=o, **kw)
            with torch.no_grad():
                out.append(glass.wrapper(call, x, torch.tensor([sigma * 1000]), text, opts, minimax_payload={})[0])
        return out

    events = []
    plain, shown = run(None), run(lambda **data: events.append(data))
    assert all(torch.equal(a, b) for a, b in zip(plain, shown))
    json.dumps(events)
    starts, merges, ends = ([e for e in events if e["stage"] == s] for s in ("Starting", "Merge", "Complete"))
    assert [(e["step"], e["steps"], e["merging"]) for e in starts] == [(1, 2, True), (2, 2, True)]
    assert all(e["picture"]["image"].startswith("data:image/jpeg") and e["tokens"] == video and e["seconds"] >= 0 for e in ends)
    for e in merges:
        cells, share = e["map"], e["map"]["share"]
        assert len(base64.b64decode(cells["cells"])) == cells["frames"] * cells["rows"] * cells["cols"]
        assert e["fine"] == video and e["kept"] == round(video / 4 * (share[0] + 2 * share[1] + 4 * (share[2] + share[3])))
    assert merges[1]["map"]["share"][3] > 0  # the face probe starts at the second step
    events.clear(); run(lambda **data: events.append(data), start=0.6)
    assert [e["merging"] for e in events if e["stage"] == "Starting"] == [False, True]
