"""Grow: one sampling run that starts on a small latent and finishes on a larger one.

The first steps draw composition and motion with few tokens. The clean estimate is then enlarged, gets new noise and
the remaining steps run at the final size. The audio keeps its own trajectory through the whole run.
"""

import inspect
import logging
import math
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

import comfy.samplers
import comfy.utils
import folder_paths
from comfy.ldm.minimax.model import PackedLayout
from comfy.nested_tensor import NestedTensor
from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise, SamplerCustomAdvanced

from . import weights
from .monitor import notify, sprite

log = logging.getLogger(__name__)
SCHEDULES = {
    "Hybrid 6": (1.0, 0.95, 0.9643, 0.923077, 0.857143, 0.705882, 0.0),
    "Balanced 4": (1.0, 0.95, 0.9643, 0.75, 0.0),
    "Hybrid 5": (1.0, 0.95, 0.9643, 0.857143, 0.705882, 0.0),
}


@dataclass(frozen=True)
class Plan:
    schedule: tuple
    final_native: bool
    scale: int
    upscaler: object
    coupling: float = 0.0
    monitor: object = None


def resize_clean(tae, z, factor):
    """Enlarge the decoded frames in independent 68-frame windows with a five-frame right margin."""
    decoded = tae.decode(z.detach().float().cpu().clone())
    pixels = decoded.reshape(-1, *decoded.shape[-3:]).float().cpu().clamp(0, 1)
    chunks = []
    for i in range(0, len(pixels), 68):
        last = i + 68 + 5 >= len(pixels)
        frames = pixels[i:] if last else pixels[i : i + 68 + 5]
        big = torch.cat(
            [F.interpolate(f[None].movedim(-1, 1), scale_factor=factor, mode="bicubic").movedim(1, -1) for f in frames]
        )
        enc = tae.encode(big.clamp_(0, 1)).float().cpu()
        chunks.append(enc if last else enc[:, :, :20].clone())
        del big, enc
        if last:
            break
    result = torch.cat(chunks, 2)
    if result.shape != (*z.shape[:3], z.shape[3] * factor, z.shape[4] * factor):
        raise ValueError(f"TAEH3 frame alignment failed: {z.shape} -> {result.shape}")
    return result


def native_options(opts):
    """Keep other plugins' replacements intact. Do not mutate the caller's patch table."""
    patches = opts.get("patches_replace", {})
    dit = {
        k: v
        for k, v in patches.get("dit", {}).items()
        if not getattr(v, "__module__", "").endswith(".hourglass")
    }
    return dict(opts, patches_replace=dict(patches, dit=dit))


@dataclass(frozen=True)
class H3Resize:
    model_name: str
    precision: str
    chunking: bool

    def prepare(self):
        import nodes

        node = nodes.NODE_CLASS_MAPPINGS.get("MinimaxH3LatentUpscaler3D")
        if node is None:
            raise RuntimeError(
                "The H3 3D upscaler needs the Comfyui_Minimax_h3_latent_Upscaler node pack. Install it or select TAEH3."
            )
        return node, weights.resolve(self.model_name)

    def upscale(self, z, factor):
        node, path = self.prepare()
        # New versions of the pack search every model folder but refuse a path. Old ones only look in the first folder.
        by_name = "force_unload" in inspect.signature(node.execute).parameters
        values = {
            "latent": {"samples": z},
            "model_name": self.model_name if by_name else path,
            "mode": {"mode": "scale by multiplier", "scale": factor},
            "align": 16,
            "enable_chunking": self.chunking,
            "enable_temporal_chunking": self.chunking,
            "force_unload": True,  # the large steps need the memory
            "device": "cuda",
            "precision": self.precision,
        }
        return node.execute(**upscaler_arguments(node, values))[0]["samples"]


def upscaler_arguments(node, values):
    """The upscaler pack renames and adds options between versions: match them by name."""
    known = inspect.signature(node.execute).parameters
    if any(p.kind is p.VAR_KEYWORD for p in known.values()):
        return values
    defaults = {i.id: i.default for i in node.define_schema().inputs if getattr(i, "default", None) is not None} if hasattr(node, "define_schema") else {}
    found = {k: values.get(k, defaults.get(k)) for k in known if k in values or k in defaults}
    missing = [k for k, p in known.items() if k not in found and p.default is p.empty]
    if missing:
        raise RuntimeError(f"This version of Comfyui_Minimax_h3_latent_Upscaler needs options Grow does not know: {', '.join(missing)}. Select TAEH3 or report it.")
    return found


def grow_guides(payload, plan, tae):
    """H3 keyframes share the target grid. References keep their own grid."""
    frames = payload.get("keyframes") or []
    if not any(k.get("latent") is not None for k in frames):
        return payload
    updated = []
    videos = list(payload["cond_video_latents"])
    count = 0
    for frame in frames:
        z = frame.get("latent")
        if z is None:
            updated.append(frame)
            continue
        small = z.detach().float().cpu()
        if small.shape[2] == 1:
            # H3 video autoencoders expect at least one five-frame clip.
            small = small.repeat(1, 1, 2, 1, 1)
        f = plan.scale
        big = (
            resize_clean(tae, small, f)
            if plan.upscaler is None
            else plan.upscaler.upscale(small, f)
        )
        big = big[:, :, : z.shape[2]].contiguous()
        if big.shape != (*z.shape[:3], z.shape[3] * f, z.shape[4] * f):
            raise ValueError(f"Unexpected Add Guide shape {big.shape}")
        videos[count] = big.to(z)
        updated.append(dict(frame, latent=videos[count]))
        count += 1
    log.info("[Grow] resized %d Add Guide anchor(s)", count)
    return dict(payload, keyframes=updated, cond_video_latents=videos)


class Run:
    """One local Euler trajectory. Comfy owns the audio state throughout."""

    def __init__(self, plan, seed, tae, previous):
        self.plan, self.seed, self.tae, self.previous = plan, seed, tae, previous
        self.i = 0
        self.small = self.large = self.layout = None

    def __call__(self, fn, args):
        start = time.perf_counter()
        i, schedule = self.i, self.plan.schedule
        sigma = float(args["timestep"].flatten()[0])
        if i >= len(schedule) - 1 or abs(sigma - schedule[i]) > 1e-4:
            raise RuntimeError(
                f"Expected one Euler evaluation per sigma. Received step {i}, sigma {sigma}."
            )
        c = dict(args["c"])
        x = args["input"]
        shape = c["latent_shapes"][0]
        nv = math.prod(shape)
        if x.shape[0] != 1 or len(c["latent_shapes"]) != 2:
            raise ValueError("Grow requires one H3 video plus audio.")
        if i == 0 and self.plan.coupling:
            self.initial = x[..., :nv].reshape(shape).float().cpu().clone()
        opts = c["transformer_options"]
        if i < 2 or (self.plan.final_native and i == len(schedule) - 2):
            c["transformer_options"] = native_options(opts)
        panel = Panel(self.plan, 2, len(schedule) - 1 - self.plan.final_native, shape)
        if i == 0:
            panel.plan_ready()
        panel.active(i, growing=i == 2)
        if i >= 2:
            payload = c["minimax_payload"]
            if self.large is None:
                factor = self.plan.scale
                if self.plan.upscaler is None:
                    z = resize_clean(self.tae, self.small, factor)
                else:
                    z = (
                        self.plan.upscaler.upscale(self.small, factor)
                        .detach()
                        .float()
                        .cpu()
                    )
                    if (
                        z.shape != (*shape[:3], shape[3] * factor, shape[4] * factor)
                        or not torch.isfinite(z).all()
                    ):
                        raise ValueError(
                            f"Invalid Grow upscaler output {z.shape} for {shape} x{factor}"
                        )
                gen = torch.Generator(device="cpu").manual_seed(self.seed + 1000 + i)
                noise = torch.randn(z.shape, generator=gen)
                if self.plan.coupling:
                    noise = couple_noise(
                        noise, self.initial, factor, self.plan.coupling
                    )
                self.large = (sigma * noise + (1 - sigma) * z).to(x)
                self.guides = payload = grow_guides(payload, self.plan, self.tae)
                s = payload["layout"].signature
                self.layout = PackedLayout(
                    s[0],
                    *z.shape[2:],
                    s[4],
                    keyframes=payload.get("keyframes"),
                    refs=payload.get("refs"),
                )
                panel.active(i, resize=round(time.perf_counter() - start, 2))
                start = time.perf_counter()
                log.info(
                    "[Grow] resize %.2fs %s -> %s",
                    time.perf_counter() - start,
                    shape,
                    z.shape,
                )
            c["latent_shapes"] = [self.large.shape, *c["latent_shapes"][1:]]
            c["minimax_payload"] = dict(self.guides, layout=self.layout)
            x = torch.cat((self.large.reshape(1, 1, -1), x[..., nv:]), -1)
        result = (
            self.previous(fn, dict(args, input=x, c=c))
            if self.previous
            else fn(x, args["timestep"], **c)
        )
        if i < 2:
            self.small = result[..., :nv].reshape(shape).float().cpu().clone()
            panel.done(i, self.small, start)
        else:
            nb = self.large.numel()
            clean = result[..., :nb].reshape(self.large.shape).float()
            panel.done(i, clean, start)
            self.large = clean + schedule[i + 1] * (self.large - clean) / sigma
            result = torch.cat(
                (self.small.to(result).reshape(1, 1, -1), result[..., nb:]), -1
            )
        self.i += 1
        log.info(
            "[Grow] step %d sigma %.5f %s", i, sigma, "small" if i < 2 else "large"
        )
        return result


def boundaries(
    schedule,
    mode,
    grow_percent,
    native_end_percent,
    grow_step,
    native_steps,
    final_native,
):
    n = len(schedule) - 1
    if (
        n < 2
        or schedule[-1] != 0
        or schedule[0] > 1.00001
        or not all(a > b for a, b in zip(schedule, schedule[1:]))
    ):
        raise ValueError(
            "H3 Grow needs at least two descending flow steps ending at zero."
        )
    if mode == "Manual":
        start = grow_step
        end = native_steps if final_native else 0
        if not 1 <= start < n or not 0 <= end <= n - start:
            raise ValueError(
                f"For {n} steps, leave at least one large step and fit the native tail inside it."
            )
    else:
        end = min(n - 1, int(n * native_end_percent / 100 + 0.5)) if final_native else 0
        latest = min(n - 1, n - end)
        if mode == "Percentage":
            start = max(1, min(latest, int(n * grow_percent / 100 + 0.5)))
        elif mode == "Auto":
            # Use a fraction of the observed sigma drop, excluding the terminal jump to zero.
            target = schedule[0] + (schedule[-2] - schedule[0]) * grow_percent / 100
            start = min(range(1, latest + 1), key=lambda k: abs(schedule[k] - target))
        else:
            raise ValueError(f"Unknown Grow mode {mode}")
    return start, n - end


class Staged:
    """Keep the original small Comfy latent for previews. Change the solver state at the boundary."""

    def __init__(self, plan, seed, tae, previous, sampler, start, native):
        self.plan, self.seed, self.tae, self.previous = plan, seed, tae, previous
        self.sampler, self.start, self.native = sampler, start, native
        self.i = 0
        self.large = self.layout = None
        self.panel, self.began = None, 0.0

    def __call__(self, fn, args):
        c = dict(args["c"])
        shapes = c["latent_shapes"]
        if args["input"].shape[0] != 1 or len(shapes) != 2:
            raise ValueError("Grow requires one H3 video plus audio.")
        if self.layout is None or self.i >= self.native:
            c["transformer_options"] = native_options(c["transformer_options"])
        if self.layout is None:
            self.shape, self.payload = shapes[0], c["minimax_payload"]
            if self.panel is None:
                self.panel = Panel(self.plan, self.start, self.native, self.shape)
                self.panel.plan_ready()
        else:
            c["latent_shapes"] = [self.large.shape, *shapes[1:]]
            c["minimax_payload"] = dict(self.payload, layout=self.layout)
        self.panel.active(self.i)
        self.began = time.perf_counter()
        if self.previous:
            return self.previous(fn, dict(args, c=c))
        return fn(args["input"], args["timestep"], **c)

    def solve(self, model, x, sigmas, extra_args, callback, disable):
        p = self.plan
        n = len(sigmas) - 1
        method = self.sampler.sampler_function
        log.info(
            "[Grow] %s steps=%d draft=%d middle=%d native=%d",
            method.__name__,
            n,
            self.start,
            self.native - self.start,
            n - self.native,
        )
        initial = x.clone() if p.coupling else None

        def update(event):
            big = self.layout is not None
            self.i = event["i"] + (self.start if big else 0)
            shape = self.large.shape if big else self.shape
            clean = event["denoised"][..., : math.prod(shape)].reshape(shape)
            self.panel.done(self.i, clean, self.began)
            if not big:
                self.clean = event["denoised"]
            else:
                # The outer sampler's callback unpacks the original small AV layout.
                event = dict(event, i=self.i, denoised=self.clean, x=self.small)
            callback(event)
            self.i += 1

        model.sigmas = sigmas[: self.start + 1]
        self.small = method(
            model,
            x,
            model.sigmas,
            extra_args=extra_args,
            callback=update,
            disable=disable,
            **self.sampler.extra_options,
        )
        if self.i != self.start:
            raise RuntimeError("Sampler did not report one callback per step.")
        t = time.perf_counter()
        nv = math.prod(self.shape)
        coarse = self.clean[..., :nv].reshape(self.shape).float().cpu()
        f = p.scale
        self.panel.active(self.i, growing=True)
        z = (
            resize_clean(self.tae, coarse, f)
            if p.upscaler is None
            else p.upscaler.upscale(coarse, f).detach().float().cpu()
        )
        if (
            z.shape != (*self.shape[:3], self.shape[3] * f, self.shape[4] * f)
            or not torch.isfinite(z).all()
        ):
            raise ValueError(f"Invalid Grow output {z.shape} for {self.shape} x{f}")
        gen = torch.Generator(device="cpu").manual_seed(
            (self.seed + 1000 + self.start) % (1 << 64)
        )
        noise = torch.randn(z.shape, generator=gen)
        if p.coupling:
            noise = couple_noise(
                noise,
                initial[..., :nv].reshape(self.shape).float().cpu(),
                f,
                p.coupling,
            )
        sigma = p.schedule[self.start]
        self.large = (sigma * noise + (1 - sigma) * z).to(x)
        self.payload = grow_guides(self.payload, p, self.tae)
        s = self.payload["layout"].signature
        self.layout = PackedLayout(
            s[0],
            *z.shape[2:],
            s[4],
            keyframes=self.payload.get("keyframes"),
            refs=self.payload.get("refs"),
        )
        packed = torch.cat((self.large.reshape(1, 1, -1), self.small[..., nv:]), -1)
        self.panel.active(self.i, resize=round(time.perf_counter() - t, 2))
        model.sigmas = sigmas[self.start :]
        options = dict(extra_args)
        if method.__name__ == "sample_lcm":
            options["seed"] = (self.seed + 1000 + self.start + 1) % (1 << 64)
        result = method(
            model,
            packed,
            model.sigmas,
            extra_args=options,
            callback=update,
            disable=disable,
            **self.sampler.extra_options,
        )
        nb = self.large.numel()
        self.large = result[..., :nb].reshape_as(self.large)
        return torch.cat((self.clean[..., :nv], result[..., nb:]), -1)


def couple_noise(noise, initial, factor, rho):
    """Correlate only the unit-normalized spatial average with the original noise."""
    cells = noise.reshape(*initial.shape[:-1], factor, initial.shape[-1], factor)
    dc = cells.sum((-3, -1), keepdim=True) / factor
    shift = (
        rho * initial.unsqueeze(-2).unsqueeze(-1) + (math.sqrt(1 - rho * rho) - 1) * dc
    )
    return (cells + shift / factor).reshape_as(noise)


class Panel:
    """Live panel messages of one run. Does nothing when live_metrics is off."""

    def __init__(self, plan, start, native, shape):
        self.plan, self.start, self.native, self.shape = plan, start, native, shape

    def send(self, stage, i, **data):
        factor = self.plan.scale if i >= self.start else 1
        schedule = self.plan.schedule
        notify(
            self.plan.monitor,
            stage=stage,
            step=i + 1,
            steps=len(schedule) - 1,
            sigma=round(schedule[i], 4),
            width=self.shape[-1] * 16 * factor,
            height=self.shape[-2] * 16 * factor,
            **data,
        )

    def plan_ready(self):
        if self.plan.monitor is not None:
            schedule = [round(s, 4) for s in self.plan.schedule]
            self.send(
                "Plan",
                0,
                schedule=schedule,
                grow=self.start,
                native=self.native,
                scale=self.plan.scale,
            )

    def active(self, i, growing=False, **data):
        if self.plan.monitor is not None:
            stage = "Draft" if i < self.start else "Refine"
            if i >= self.native:
                stage = "Final native"
            self.send("Upscale" if growing else stage, i, **data)

    def done(self, i, clean, began):
        if self.plan.monitor is None:
            return
        data = {}
        try:
            data["picture"] = sprite(clean)
        except Exception as exc:
            # The panel is optional. A problem here must not interrupt a sampling job.
            log.debug("[Grow] preview skipped: %s", exc)
        # The preview waits for the GPU, so this is the real time of the step.
        self.send("Done", i, seconds=round(time.perf_counter() - began, 2), **data)


def upscaler_names():
    found = folder_paths.get_filename_list("latent_upscale_models") if "latent_upscale_models" in folder_paths.folder_names_and_paths else []
    names = [n for n in found if "h3" in n.lower() and "3d" in n.lower() and n.endswith(".safetensors")]
    return ["TAEH3", *names, *([] if weights.H3 in names else [weights.H3])]


class MiniMaxH3Grow:
    """Samples a small MiniMax-H3 video, enlarges it once during the run and finishes at the final size."""

    DESCRIPTION = (
        "Starts the sampling on a small video, enlarges it once and finishes at the final size, all in one run. "
        "The first steps decide composition and motion with few tokens, so they are fast.\n\n"
        "It replaces the guider and the sampler node. Connect SIGMAS, and put Token Hourglass right before it to make the "
        "large steps faster too.\n\n"
        "The size you set in the latent is the START size: 1024 x 576 with scale 2 gives 2048 x 1152."
    )
    OUTPUT_TOOLTIPS = ("Large video and audio latent. Connect it to LTXVSeparateAVLatent before decoding.",)
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "generate"
    CATEGORY = "sampling/custom_sampling/minimax"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (["Percentage", "Auto", "Manual", "Preset"], {"tooltip":
                    "When to grow. Percentage: after grow_percent of the steps. Auto: at the step closest to grow_percent of the "
                    "sigma drop. Manual: after grow_step steps. These three need sigmas. Preset uses a built-in Euler schedule and "
                    "ignores the connected sigmas and sampler."}),
                "model": ("MODEL", {"tooltip":
                    "MiniMax-H3 model, after the LoRAs and Token Hourglass. Without Hourglass every block is native."}),
                "conditioning": ("CONDITIONING", {"tooltip":
                    "Positive conditioning, optionally routed through MiniMax H3 Add Guide. Guides are enlarged with the video; "
                    "references keep their own size. CFG is always 1."}),
                "latent_image": ("LATENT", {"tooltip":
                    "The SMALL video + audio latent. If you use Add Guide, connect the same latent to both nodes. "
                    "Batch 1, no noise mask."}),
                "preset": (list(SCHEDULES), {"default": "Hybrid 5", "tooltip":
                    "Preset mode only. The number is the count of Euler steps. The video grows after two of them."}),
                "scale": ("INT", {"default": 2, "min": 2, "max": 3, "tooltip":
                    "Multiplies width and height once. 1024 x 576 at 2 becomes 2048 x 1152. With Hourglass, the final size must be "
                    "a multiple of 64. 3 is less tested and needs a very small start."}),
                "upscaler": (upscaler_names(), {"tooltip":
                    "How the clean estimate is enlarged. TAEH3 decodes, resizes and encodes again, and needs no other node pack. "
                    "The H3 3D model works on the latent and needs Comfyui_Minimax_h3_latent_Upscaler. "
                    "Missing files download on first use (TAEH3 22 MB, H3 3D 690 MB)."}),
                "precision": (["bf16", "fp16", "fp32"], {"tooltip": "H3 3D upscaler only. fp32 uses more VRAM."}),
                "chunking": ("BOOLEAN", {"default": True, "tooltip":
                    "H3 3D upscaler only. Works in short pieces of time to use less VRAM."}),
                "final_native": ("BOOLEAN", {"default": True, "tooltip":
                    "Run the last steps without Hourglass, for finer detail. How many: native_end_percent, native_steps, or one in "
                    "Preset mode."}),
                "grow_sigma": ("FLOAT", {"default": 0.9643, "min": 0.76, "max": 0.999, "step": 0.0001, "tooltip":
                    "Preset mode only. Noise level right after growing. Higher changes more, lower keeps more of the draft. "
                    "Must be above 0.9231 for Hybrid 6, 0.8571 for Hybrid 5 and 0.75 for Balanced 4."}),
                "noise_coupling": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip":
                    "Experimental. How much the noise added after growing follows the starting noise. 0 = all new."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip":
                    "Seed of the starting noise and of the noise added when growing."}),
            },
            "optional": {
                "sigmas": ("SIGMAS", {"tooltip":
                    "Needed except in Preset mode. At least two descending steps that end at 0, from ManualSigmas or BasicScheduler."}),
                "sampler": ("SAMPLER", {"tooltip":
                    "euler (default), dpmpp_2m or lcm, from KSamplerSelect. Ignored in Preset mode."}),
                "grow_percent": ("FLOAT", {"default": 40.0, "min": 0.0, "max": 100.0, "tooltip":
                    "Percentage: share of the steps at the small size. Auto: share of the sigma drop. Lower = more steps at full "
                    "size, slower."}),
                "native_end_percent": ("FLOAT", {"default": 20.0, "min": 0.0, "max": 100.0, "tooltip":
                    "Percentage and Auto, with final_native on. Share of all steps that skip Hourglass at the end."}),
                "grow_step": ("INT", {"default": 2, "min": 1, "max": 10000, "tooltip":
                    "Manual mode. Number of small steps before growing."}),
                "native_steps": ("INT", {"default": 1, "min": 0, "max": 10000, "tooltip":
                    "Manual mode, with final_native on. Number of last steps that skip Hourglass."}),
                "live_metrics": ("BOOLEAN", {"default": False, "tooltip":
                    "Show the live panel: an approximate preview that grows with the run, noise and time per step. "
                    "It does not change the result."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def generate(self, mode, model, conditioning, latent_image, preset, scale, upscaler, precision, chunking, final_native,
                 grow_sigma, noise_coupling, seed, sigmas=None, sampler=None, grow_percent=40.0, native_end_percent=20.0,
                 grow_step=2, native_steps=1, live_metrics=False, unique_id=None):
        external = None
        if mode == "Preset":
            schedule = list(SCHEDULES[preset])
            if grow_sigma <= schedule[3]:
                raise ValueError(f"{preset} requires grow_sigma > {schedule[3]} for the first large step.")
            schedule[2] = grow_sigma
        else:
            if sigmas is None or sigmas.ndim != 1:
                raise ValueError(f"Grow in {mode} mode needs SIGMAS. Connect ManualSigmas or BasicScheduler, or select Preset.")
            schedule = sigmas.detach().float().cpu().tolist()
            start, native = boundaries(schedule, mode, grow_percent, native_end_percent, grow_step, native_steps, final_native)
            sampler = sampler if sampler is not None else comfy.samplers.sampler_object("euler")
            method = getattr(getattr(sampler, "sampler_function", None), "__name__", "")
            if method not in ("sample_euler", "sample_dpmpp_2m", "sample_lcm"):
                raise ValueError("Grow accepts euler, dpmpp_2m or lcm from KSamplerSelect.")
            external = sampler, start, native
        resize = None if upscaler == "TAEH3" else H3Resize(upscaler, precision, chunking)
        plan = Plan(tuple(schedule), final_native, scale, resize, noise_coupling, unique_id if live_metrics else None)
        return self.sample(model, conditioning, latent_image, plan, seed, external)

    def sample(self, model, conditioning, latent_image, plan, seed, external=None):
        if latent_image.get("noise_mask") is not None:
            raise ValueError("Denoise masks are unsupported.")
        if type(model.get_model_object("diffusion_model")).__name__ != "MiniMaxH3Model":
            raise ValueError("MiniMax-H3 audiovisual model required.")
        tae = None
        if plan.upscaler is None:
            tae = weights.load_tae()
        elif isinstance(plan.upscaler, H3Resize):
            plan.upscaler.prepare()
        m = model.clone()
        previous = m.model_options.get("model_function_wrapper")
        if external is None:
            run = Run(plan, seed, tae, previous)
            solver = comfy.samplers.sampler_object("euler")
        else:
            run = Staged(plan, seed, tae, previous, *external)
            solver = comfy.samplers.KSAMPLER(run.solve)
        m.set_model_unet_function_wrapper(run)
        guider = Guider_Basic(m)
        guider.set_conds(conditioning)
        samples = SamplerCustomAdvanced.execute(
            Noise_RandomNoise(seed),
            guider,
            solver,
            torch.tensor(plan.schedule),
            latent_image,
        )[0]["samples"]
        if run.i != len(plan.schedule) - 1 or run.large is None:
            raise RuntimeError("Grow did not complete the full schedule.")
        if plan.monitor is not None:
            notify(plan.monitor, stage="Sampled", step=run.i, steps=run.i,
                   width=run.large.shape[-1] * 16, height=run.large.shape[-2] * 16)
        audio = samples.unbind()[1]
        return ({"samples": NestedTensor([run.large.to(audio.device), audio])},)
