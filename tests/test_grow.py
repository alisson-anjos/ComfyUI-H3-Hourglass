"""Grow with a stand-in model on the CPU: schedule split, shapes and a live panel that does not change the result."""

import importlib
import json
import sys
import types
from pathlib import Path

import pytest
import torch

from comfy.cli_args import args

args.cpu = True

from comfy.k_diffusion import sampling

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
grow = importlib.import_module(f"{ROOT.name}.grow")
VIDEO, AUDIO = torch.Size([1, 24, 5, 4, 8]), torch.Size([1, 32, 2, 6])
SIGMAS = (1.0, 0.95, 0.9, 0.8, 0.6, 0.4, 0.2, 0.0)


class Upscaler:
    def upscale(self, z, factor):
        return z.repeat_interleave(factor, 3).repeat_interleave(factor, 4)


class Layout:
    def __init__(self, *args, **kwargs):
        self.signature = ("text", *VIDEO[2:], "audio")


def _run(monkeypatch, method, monitor=None):
    """Returns the large video, the packed output and the panel messages. ``method`` None is the Preset mode."""
    events = []
    monkeypatch.setattr(grow, "PackedLayout", Layout)
    monkeypatch.setattr(grow, "notify", lambda node, **data: events.append(data))
    schedule = grow.SCHEDULES["Hybrid 6"] if method is None else SIGMAS
    plan = grow.Plan(tuple(schedule), True, 2, Upscaler(), 0.3, monitor)
    x = torch.randn(1, 1, VIDEO.numel() + AUDIO.numel(), generator=torch.manual_seed(0))
    torch.manual_seed(5)

    def net(x, t, **c):
        return x * 0.3 + torch.tanh(x) * 0.1

    def call(run, x, sigma):
        c = dict(latent_shapes=[VIDEO, AUDIO], transformer_options={}, minimax_payload=dict(layout=Layout()))
        return run(net, dict(input=x, timestep=sigma, c=c))

    if method is None:
        run = grow.Run(plan, 1, None, None)
        out = sampling.sample_euler(lambda x, s, **k: call(run, x, s), x, torch.tensor(schedule), disable=True)
        return run.large, out, events
    solver = types.SimpleNamespace(sampler_function=getattr(sampling, method), extra_options={})
    run = grow.Staged(plan, 1, None, None, solver, 3, 6)

    class Model:
        flow = types.SimpleNamespace(noise_scaling=lambda s, noise, x: s * noise + (1 - s) * x)
        inner_model = types.SimpleNamespace(
            model_patcher=types.SimpleNamespace(get_model_object=lambda name: Model.flow),
            inner_model=types.SimpleNamespace(model_sampling=object()))

        def __call__(self, x, sigma, **kwargs):
            return call(run, x, sigma)

    out = run.solve(Model(), x, torch.tensor(schedule), {"seed": 1}, lambda event: None, True)
    return run.large, out, events


@pytest.mark.parametrize("method", [None, "sample_euler", "sample_dpmpp_2m", "sample_lcm"])
def test_grows_once_and_the_panel_does_not_change_the_result(monkeypatch, method):
    large, out, silent = _run(monkeypatch, method)
    same, same_out, events = _run(monkeypatch, method, monitor="1")
    assert large.shape == (*VIDEO[:3], VIDEO[3] * 2, VIDEO[4] * 2) and torch.isfinite(large).all()
    assert torch.equal(large, same) and torch.equal(out, same_out) and not silent
    json.dumps(events)
    steps = 6 if method is None else 7
    done = [e for e in events if e["stage"] == "Done"]
    assert [e["step"] for e in done] == list(range(1, steps + 1)) and all("picture" in e for e in done)
    assert sum(e["stage"] == "Upscale" for e in events) == 1
    small = 2 if method is None else 3
    assert [e["width"] for e in done] == [128] * small + [256] * (steps - small)


@pytest.mark.parametrize("mode, steps, expected", [("Percentage", 6, (2, 5)), ("Percentage", 8, (3, 6)), ("Percentage", 20, (8, 16)),
                                                   ("Manual", 8, (4, 7))])
def test_where_it_grows(mode, steps, expected):
    schedule = [1 - i / steps for i in range(steps + 1)]
    assert grow.boundaries(schedule, mode, 40.0, 20.0, 4, 1, True) == expected
    assert grow.boundaries(schedule, mode, 40.0, 20.0, 4, 1, False)[1] == steps


def test_bad_schedules_give_a_clear_error():
    for schedule in ([1.0, 0.0], [1.0, 0.5, 0.1], [1.0, 0.5, 0.7, 0.0]):
        with pytest.raises(ValueError, match="two descending"):
            grow.boundaries(schedule, "Percentage", 40.0, 20.0, 2, 1, True)
    with pytest.raises(ValueError, match="needs SIGMAS"):
        grow.MiniMaxH3Grow().generate("Percentage", None, None, None, "Hybrid 5", 2, "TAEH3", "bf16", True, True, 0.9643, 0.0, 1)


def test_resize_keeps_every_latent_frame_of_a_long_clip():
    class Tiny:  # 17 frames <-> 5 latent frames, like TAEH3
        def decode(self, z):
            return torch.rand(1, z.shape[2] // 5 * 17 + (5 if z.shape[2] % 5 == 2 else 0), z.shape[3] * 2, z.shape[4] * 2, 3)

        def encode(self, pixels):
            n = len(pixels)
            return torch.zeros(1, 24, n // 17 * 5 + (2 if n % 17 == 5 else 0), pixels.shape[1] // 2, pixels.shape[2] // 2)

    for frames in (12, 37, 72):
        assert grow.resize_clean(Tiny(), torch.zeros(1, 24, frames, 4, 8), 2).shape == (1, 24, frames, 8, 16)


def test_every_input_has_a_tooltip():
    schema = grow.MiniMaxH3Grow.INPUT_TYPES()
    assert all(spec[1]["tooltip"] for part in ("required", "optional") for spec in schema[part].values())
    assert schema["required"]["upscaler"][0][0] == "TAEH3"


@pytest.mark.parametrize("name", ["h3_hourglass_2k_turbo", "h3_grow_hourglass_2k_turbo"])
def test_example_workflows_match_the_nodes(name):
    nodes = importlib.import_module(f"{ROOT.name}.nodes")
    graph = json.loads((ROOT / "example_workflows" / f"{name}.json").read_text())
    links = {link[0]: link for link in graph["links"]}
    by_id = {node["id"]: node for node in graph["nodes"]}
    for node in graph["nodes"]:
        for slot, port in enumerate(node.get("inputs") or []):
            if port.get("link") is not None:
                _, source, out, target, into, _ = links[port["link"]]
                assert (target, into) == (node["id"], slot) and port["link"] in by_id[source]["outputs"][out]["links"]
        kind = nodes.NODE_CLASS_MAPPINGS.get(node["type"])
        if kind is not None:
            schema = kind.INPUT_TYPES()
            count = 0
            for spec in {**schema["required"], **schema["optional"]}.values():
                if isinstance(spec[0], list) or spec[0] in ("INT", "FLOAT", "BOOLEAN"):
                    count += 1 + bool(spec[1].get("control_after_generate"))
            assert len(node["widgets_values"]) == count


@pytest.mark.parametrize("names", [
    "latent model_name mode align device precision",
    "latent model_name mode align enable_chunking device precision",
    "latent model_name mode align enable_temporal_chunking force_unload device precision",
])
def test_works_with_each_version_of_the_upscaler_pack(monkeypatch, names):
    got = {}
    scope = {"got": got}
    exec(f"def execute({', '.join(names.split())}):\n    got.update(locals())\n    return ({{'samples': latent['samples']}},)", scope)
    pack = type("Pack", (), {"execute": staticmethod(scope["execute"])})
    comfy_nodes = types.SimpleNamespace(NODE_CLASS_MAPPINGS={"MinimaxH3LatentUpscaler3D": pack})
    monkeypatch.setitem(sys.modules, "nodes", comfy_nodes)
    monkeypatch.setattr(grow.weights, "resolve", lambda name: "/elsewhere/" + name)
    z = torch.zeros(1, 24, 2, 4, 4)
    assert grow.H3Resize("m", "bf16", True).upscale(z, 2.0) is z
    assert set(got) == set(names.split())
    assert got["precision"] == "bf16" and got["device"] == "cuda" and got["mode"]["scale"] == 2.0
    assert got.get("force_unload", True) is True
    assert got["model_name"] == ("m" if "force_unload" in names else "/elsewhere/m")


def test_an_unknown_upscaler_option_gives_a_clear_error():
    pack = type("Pack", (), {"execute": staticmethod(lambda latent, surprise: None)})
    with pytest.raises(RuntimeError, match="surprise"):
        grow.upscaler_arguments(pack, {"latent": 1})


def test_an_old_taeh3_file_is_replaced_by_a_copy(monkeypatch):
    import comfy.sd
    import comfy.utils

    weights, asked = grow.weights, []
    files = {weights.TAE: {"1.weight": 0}, weights.TAE_COPY: {"decoder.22.bias": 0}}
    monkeypatch.setattr(weights, "resolve", lambda name: asked.append(name) or name)
    monkeypatch.setattr(comfy.utils, "load_torch_file", files.__getitem__)
    monkeypatch.setattr(comfy.sd, "VAE", lambda sd: types.SimpleNamespace(first_stage_model=sd))
    assert "decoder.22.bias" in weights.load_tae().first_stage_model
    assert asked == [weights.TAE, weights.TAE_COPY]
    monkeypatch.setattr(comfy.sd, "VAE", lambda sd: types.SimpleNamespace(first_stage_model=None))
    with pytest.raises(RuntimeError, match="Update ComfyUI"):
        weights.load_tae()
