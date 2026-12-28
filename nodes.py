"""ComfyUI node of the Token Hourglass."""

from __future__ import annotations

import comfy.patcher_extension

from .hourglass import DetailMemory, FaceProbe, Hourglass


class MiniMaxH3TokenHourglass:
    """Runs the middle blocks of MiniMax-H3 on merged 1x4x4 tokens and the outer ones on native tokens."""

    DESCRIPTION = (
        "Makes MiniMax-H3 Video faster at high resolution, without training. The first and last blocks work on native tokens "
        "(32 x 32 px); the middle blocks work on one token per 2 x 2 cell (64 x 64 px).\n\n"
        "Place it after the LoRAs and right before the guider. If you use Block Sparse Attention, put that node BEFORE this one. "
        "Width and height must be multiples of 64.\n\n"
        "Weak spots: small faces, fast motion and small text."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "MiniMax-H3 video model, after the turbo LoRA and any other LoRA."}),
                "first_blocks": ("INT", {"default": 4, "min": 0, "max": 49, "tooltip":
                    "How many of the 50 blocks stay on native tokens at the start. They read the fine detail before it is merged. "
                    "4 is the tested value; with 1 the picture breaks."}),
                "last_blocks": ("INT", {"default": 16, "min": 0, "max": 49, "tooltip":
                    "How many blocks stay on native tokens at the end. They redraw the fine detail. "
                    "More = better faces and slower; fewer = faster and softer. 16 is the tested balance, 26 was better on faces, "
                    "and 40 or more leaves almost no speed gain."}),
                "start_sigma": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001, "tooltip":
                    "The node works at or below this noise level. 1.0 = from the first step. "
                    "Lower it to keep the first steps native, which holds the composition closer to normal H3 but takes longer."}),
                "end_sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001, "tooltip":
                    "The node works at or above this noise level. 0.0 = until the last step. "
                    "Raise it to run the last steps fully native, for more detail at a higher cost."}),
                "keep_norm": ("BOOLEAN", {"default": False, "tooltip":
                    "Rescales each merged token to the average length of the four tokens it replaces. Experimental; leave it off."}),
            },
            "optional": {
                "detail_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 1.0, "tooltip":
                    "Keeps this share of the picture on native tokens in the middle blocks too, chosen by how much detail the "
                    "previous step had there. Costs time. It did not work well on crowds: prefer face_percent. 0 = off."}),
                "face_percent": ("FLOAT", {"default": 20.0, "min": 0.0, "max": 100.0, "step": 1.0, "tooltip":
                    "Face protection. Keeps this share of the picture on native tokens where the model itself seems to be drawing a "
                    "small face. 20 is the tested value for scenes with people; use 0 when there are none, to go faster. "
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
                "adaptive_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 1.0, "tooltip":
                    "Experimental fixed budget in percent of native cells. Faces first, then detail, then local cosine "
                    "dissimilarity. Try 20 with face_percent 10. 0 keeps the original behavior."}),
                "hierarchical": ("BOOLEAN", {"default": False, "tooltip":
                    "With adaptive_percent enabled, spend up to half the budget on similar pairs inside 2x2 cells. "
                    "Set face_percent below the budget to leave room for pairs."}),
                "preserve_audio": ("INT", {"default": 0, "min": 0, "max": 50, "tooltip":
                    "Number of initial middle blocks where audio and text read full video keys. Video reads one key "
                    "per cell. Try 1 or 2. Costs time and memory. 0 = off."}),
                "temporal_protection": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip":
                    "With adaptive merging, prioritize cells changing across latent frames in the previous clean "
                    "estimate. Try 0.2. No effect on the first step."}),
                "temporal_consistency": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip":
                    "With adaptive merging, smooth cell scores across neighboring latent frames. Try 0.3."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    OUTPUT_TOOLTIPS = ("The faster model. Connect it to the guider.",)
    FUNCTION = "patch"
    CATEGORY = "model/patch/minimax"

    def patch(self, model, first_blocks, last_blocks, start_sigma, end_sigma, keep_norm, detail_percent=0.0, face_percent=20.0,
              native_every=0, size_bias=0.0, light_blocks=0, adaptive_percent=0.0, hierarchical=False,
              preserve_audio=0, temporal_protection=0.0, temporal_consistency=0.0):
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
        )
        blocks = {i: hourglass.block(i) for i in range(hourglass.begin, hourglass.stop + 1)}
        blocks.update({i: hourglass.light_block(i) for i in range(hourglass.stop + 1, hourglass.stop + 1 + hourglass.light)})
        for i, block in blocks.items():
            model.set_model_patch_replace(block, "dit", "double_block", i)
        model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "minimax_h3_hourglass", hourglass.wrapper)
        return (model,)


NODE_CLASS_MAPPINGS = {"MiniMaxH3TokenHourglass": MiniMaxH3TokenHourglass}
NODE_DISPLAY_NAME_MAPPINGS = {"MiniMaxH3TokenHourglass": "MiniMax H3 Token Hourglass"}
