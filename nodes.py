"""ComfyUI nodes: Token Hourglass and the registration of the Grow Sampler."""

from __future__ import annotations

import comfy.patcher_extension

from .grow import MiniMaxH3Grow
from .hourglass import DetailMemory, FaceProbe, Hourglass
from .monitor import notify


class MiniMaxH3TokenHourglass:
    """Runs the middle blocks of MiniMax-H3 on merged 1x4x4 tokens and the outer ones on native tokens."""

    DESCRIPTION = (
        "Makes MiniMax-H3 Video faster at high resolution, without training. The first and last blocks work on native tokens "
        "(32 x 32 px); the middle blocks work on one, two or four tokens per 2 x 2 cell.\n\n"
        "Place it after the LoRAs and right before the guider. If you use Block Sparse Attention, put that node BEFORE this one. "
        "Width and height must be multiples of 64.\n\n"
        "Weak spots: small faces, fast motion and small text."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "MiniMax-H3 video model, after the turbo LoRA and any other LoRA."}),
                "first_blocks": ("INT", {"default": 6, "min": 0, "max": 49, "tooltip":
                    "How many of the 50 blocks stay on native tokens at the start. They read the fine detail before it is merged. "
                    "6 is the quality preset. If first_blocks + last_blocks reaches 50, Hourglass is bypassed."}),
                "last_blocks": ("INT", {"default": 14, "min": 0, "max": 49, "tooltip":
                    "How many blocks stay on native tokens at the end. They redraw the fine detail. "
                    "More = better faces and slower; fewer = faster and softer. 14 is the quality preset, 26 was better on faces, "
                    "and 40 or more leaves almost no speed gain. Keep first_blocks + last_blocks below 50."}),
                "start_sigma": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001, "tooltip":
                    "The node works at or below this noise level. Use start_sigma >= end_sigma. Grow draft and reserved native steps bypass merging. "
                    "Lower it to keep the first steps native, which holds the composition closer to normal H3 but takes longer."}),
                "end_sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001, "tooltip":
                    "The node works at or above this noise level. Use end_sigma <= start_sigma. A native tail in Grow still bypasses merging. "
                    "Raise it to run the last steps fully native, for more detail at a higher cost."}),
                "keep_norm": ("BOOLEAN", {"default": False, "tooltip":
                    "Rescales each merged token to the average length of the four tokens it replaces. Experimental; leave it off."}),
            },
            "optional": {
                "detail_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 1.0, "tooltip":
                    "Keeps this share of the picture on native tokens in the middle blocks too, chosen by how much detail the "
                    "previous step had there. Costs time. It did not work well on crowds: prefer face_percent. 0 = off."}),
                "face_percent": ("FLOAT", {"default": 9.0, "min": 0.0, "max": 100.0, "step": 1.0, "tooltip":
                    "Face protection. Keeps this share of the picture on native tokens where the model itself seems to be drawing a "
                    "small face. The quality preset prioritizes 9% within the 16% adaptive budget. "
                    "It starts at the second step, because it reads the previous one."}),
                "native_every": ("INT", {"default": 0, "min": 0, "max": 50, "tooltip":
                    "Runs every n-th step on native tokens and reuses its fine detail in the merged steps. 0 = off. "
                    "Only for 15 steps or more with a deterministic sampler such as euler. Do not use it with LCM or turbo."}),
                "size_bias": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip":
                    "How much a merged token weighs in the attention. 0 = like one token, 1 = like the four it replaces. "
                    "Experimental; it switches to PyTorch attention, which can be slower. Leave it at 0."}),
                "light_blocks": ("INT", {"default": 0, "min": 0, "max": 40, "tooltip":
                    "Makes this many of the last_blocks cheaper: they still update every native token, but look at only one token of "
                    "each merged cell. Experimental. 0 = off."}),
                "adaptive_percent": ("FLOAT", {"default": 16.0, "min": 0.0, "max": 100.0, "step": 1.0, "tooltip":
                    "Experimental fixed budget in percent of native cells. Faces first, then detail, then local cosine "
                    "dissimilarity. The quality preset uses 16 with face_percent 9. 0 keeps the original behavior."}),
                "hierarchical": ("BOOLEAN", {"default": True, "tooltip":
                    "With adaptive_percent enabled, spend up to half the budget on similar pairs inside 2x2 cells. "
                    "Set face_percent below the budget to leave room for pairs."}),
                "preserve_audio": ("INT", {"default": 0, "min": 0, "max": 50, "tooltip":
                    "Number of initial middle blocks where audio and text read full video keys. Video reads one key "
                    "per cell. Try 1 or 2. Reduces the number of blocks available for merging after first_blocks and before last_blocks. 0 = off."}),
                "temporal_protection": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip":
                    "With adaptive merging, prioritize cells changing across latent frames in the previous clean "
                    "estimate. Try 0.2. No effect on the first step."}),
                "temporal_consistency": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip":
                    "With adaptive merging, smooth cell scores across neighboring latent frames. Try 0.3."}),
                "dynamic": ("BOOLEAN", {"default": False, "tooltip":
                    "Reevaluate the adaptive budget inside the middle blocks. Uses adaptive_percent as the starting point or 20 if zero."}),
                "monitor_percent": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 100.0, "step": 0.1, "tooltip":
                    "Dynamic or early_exit only. Dynamic reserves this percentage within min_preserve. Early exit samples existing native cells."}),
                "check_interval": ("INT", {"default": 4, "min": 1, "max": 50, "tooltip":
                    "Number of merged blocks between drift checks. Requires dynamic or early_exit. Smaller values check more often."}),
                "min_preserve": ("FLOAT", {"default": 10.0, "min": 0.1, "max": 100.0, "step": 0.1, "tooltip":
                    "Dynamic only. Minimum native-cell budget. Must be at least monitor_percent and at most max_preserve. Ignored with early_exit."}),
                "max_preserve": ("FLOAT", {"default": 40.0, "min": 0.1, "max": 100.0, "step": 0.1, "tooltip":
                    "Dynamic only. Upper limit for the native-cell budget. Must be at least min_preserve. Ignored with early_exit."}),
                "sensitivity": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip":
                    "Dynamic only. Higher values allocate more tokens for the same drift within min_preserve and max_preserve. Ignored with early_exit."}),
                "max_transitions": ("INT", {"default": 3, "min": 0, "max": 49, "tooltip":
                    "Dynamic only. Limits extra regroupings per step. Zero keeps the starting budget. Ignored with early_exit."}),
                "early_exit": ("BOOLEAN", {"default": False, "tooltip":
                    "Use a single static merge and return to native blocks when drift reaches exit_threshold. "
                    "Overrides dynamic. Requires adaptive_percent above zero and both merged and native cells. Uses monitor_percent and check_interval."}),
                "exit_threshold": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip":
                    "Only for early_exit. Drift threshold evaluated every check_interval blocks. Lower values restore native blocks sooner."}),
                "opening_budget": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 1.0, "tooltip":
                    "Overrides adaptive_percent on the first scheduled step. Zero uses the normal budget. Skipped during the Grow draft."}),
                "finishing_budget": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 1.0, "tooltip":
                    "Overrides adaptive_percent on the last scheduled step. Zero uses the normal budget. Ignored if Grow reserves that step as native."}),
                "detail_gain": ("FLOAT", {"default": 1.0, "min": 0.8, "max": 1.2, "step": 0.01, "tooltip":
                    "Scale local token differences during reconstruction. 1 preserves the original differences. Higher values can amplify noise."}),
                "live_metrics": ("BOOLEAN", {"default": False, "tooltip": "Show the live panel: tokens in each block, which cells keep full detail over an approximate preview, and time per step. It does not change the result. Independent of Grow live_metrics."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("MODEL",)
    OUTPUT_TOOLTIPS = ("The faster model. Connect it to the guider.",)
    FUNCTION = "patch"
    CATEGORY = "model/patch/minimax"

    # Keep historical fallbacks for API graphs that omit optional inputs. New nodes send the UI defaults.
    def patch(self, model, first_blocks, last_blocks, start_sigma, end_sigma, keep_norm, detail_percent=0.0, face_percent=20.0,
              native_every=0, size_bias=0.0, light_blocks=0, adaptive_percent=0.0, hierarchical=False,
              preserve_audio=0, temporal_protection=0.0, temporal_consistency=0.0, dynamic=False,
              monitor_percent=5., check_interval=4, min_preserve=10., max_preserve=40., sensitivity=.5,
              max_transitions=3, early_exit=False, exit_threshold=.25,
              opening_budget=0., finishing_budget=0., detail_gain=1., live_metrics=False, unique_id=None):
        dm = model.get_model_object("diffusion_model")
        if type(dm).__name__ != "MiniMaxH3Model":
            raise ValueError(f"Token Hourglass only works with the MiniMax-H3 video model, not with {type(dm).__name__}.")
        if first_blocks + last_blocks >= len(dm.blocks):
            return (model,)  # every block is native: nothing to do
        model = model.clone()
        hourglass = Hourglass(
            dm, first_blocks, last_blocks, start_sigma, end_sigma, keep_norm, detail_percent,
            FaceProbe(face_percent) if face_percent > 0 else None,
            DetailMemory(native_every) if native_every > 0 else None,
            size_bias, min(light_blocks, last_blocks), adaptive_percent, hierarchical,
            preserve_audio, temporal_protection, temporal_consistency,
            dynamic, monitor_percent, check_interval, min_preserve, max_preserve, sensitivity, max_transitions,
            early_exit, exit_threshold, opening_budget, finishing_budget, detail_gain,
        )
        if live_metrics and unique_id is not None:
            hourglass.notify = lambda **data: notify(unique_id, **data)
        blocks = {i: hourglass.block(i) for i in range(hourglass.begin, hourglass.stop + 1)}
        blocks.update({i: hourglass.light_block(i) for i in range(hourglass.stop + 1, hourglass.stop + 1 + hourglass.light)})
        for i, block in blocks.items():
            model.set_model_patch_replace(block, "dit", "double_block", i)
        model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "minimax_h3_hourglass", hourglass.wrapper)
        return (model,)


NODE_CLASS_MAPPINGS = {"MiniMaxH3TokenHourglass": MiniMaxH3TokenHourglass, "MiniMaxH3GrowSampler": MiniMaxH3Grow}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3TokenHourglass": "MiniMax H3 Token Hourglass",
    "MiniMaxH3GrowSampler": "MiniMax H3 Grow Sampler",
}
