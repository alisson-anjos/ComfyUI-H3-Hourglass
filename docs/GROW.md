# Grow: start small, finish large

**MiniMax H3 Grow Sampler** runs one normal sampling, but the first steps happen on a small video. It then enlarges the clean estimate once and finishes at the final size. It is not a second pass over a finished video: the total number of steps stays the same.

Grow and [Token Hourglass](HOW_IT_WORKS.md) save time in different places, so they work well together:

| | What it makes smaller | When |
|---|---|---|
| Grow | the whole video | in the first steps |
| Hourglass | the tokens of the middle blocks | in the large steps |

## What happens in one run

With the example workflow (6 steps, `grow_percent` 40, `native_end_percent` 20, 1024x576 to 2048x1152):

| Steps | Size | Hourglass | What the model decides |
|---|---|---|---|
| 1-2 | 1024x576 | off | composition and motion, with 4x fewer tokens |
| grow | to 2048x1152 | | the clean estimate is enlarged and gets new noise |
| 3-5 | 2048x1152 | on | real detail at the final size |
| 6 | 2048x1152 | off | the last details, with every token native |

1. **Small steps.** The sampler runs normally on the small latent.
2. **Enlarge.** The last clean estimate of the video is enlarged 2x. Enlarging the noisy latent itself would leave the wrong kind of noise.
3. **New noise.** The enlarged video is mixed with fresh noise, at the level the next step expects: `x = sigma * noise + (1 - sigma) * clean`.
4. **Large steps.** The sampler continues with the remaining sigmas. Its history starts again, because the size changed.

The audio is never enlarged or noised again. It continues from the first part.

## Timings

**Measured** on an RTX 5090. One cafe clip, 2048x1152, 124 frames, pika turbo LoRA. Each row is a single run, and sampling time includes the enlargement.

| Setup | Sampling | Speedup | Whole job | Speedup |
|---|---:|---:|---:|---:|
| Native H3, LCM, 6 steps | 148.2 s | 1.00x | 181.3 s | 1.00x |
| Hourglass, LCM, 6 steps | 82.2 s | 1.80x | 118.1 s | 1.54x |
| Grow alone | 123.6 s | 1.20x | 157.4 s | 1.15x |
| **Grow + Hourglass**, preset Hybrid 6 | **75.1 s** | **1.97x** | 111.2 s | 1.63x |
| **Grow + Hourglass**, preset Hybrid 5 (5 steps) | **61.9 s** | **2.39x** | 95.7 s | 1.90x |

The included example workflow (`Percentage` 40 / 20, LCM, 6 steps) took 82.3 s of sampling in a separate run that also loaded the model: 14.8 s for the two small steps, 6.8 s to grow, 37.8 s for the three merged steps and 22.9 s for the last native one.

Hybrid 5 has one step less than the native run, so part of its gain comes from that. The whole job includes the text encoder and the VAE decode, which do not get faster.

## Settings

**`mode` decides when the video grows:**

| Mode | Steps come from | When it grows |
|---|---|---|
| `Percentage` | connected `sigmas` | after `grow_percent` of the steps |
| `Auto` | connected `sigmas` | at the step closest to `grow_percent` of the sigma drop. It does not analyse the scene. |
| `Manual` | connected `sigmas` | after `grow_step` steps |
| `Preset` | built in, Euler | after two steps. Ignores `sigmas` and `sampler`. |

With `Percentage` at 40 / 20, the steps split like this:

| Total steps | Small | Large with Hourglass | Large and native |
|---:|---:|---:|---:|
| 6 | 2 | 3 | 1 |
| 8 | 3 | 3 | 2 |
| 20 | 8 | 8 | 4 |

- **Samplers:** `euler`, `dpmpp_2m` and `lcm`.
- **Sigmas** must go down and end at 0. The presets are the exception: their noise level goes up slightly right after growing.
- **`final_native`** runs the last steps without Hourglass. Without a Hourglass node it changes nothing.
- **CFG is always 1.** There is no negative prompt.

### Upscaler

| Option | How it works | Needs |
|---|---|---|
| `TAEH3` (default) | small decoder, bicubic resize, small encoder | nothing. Downloads 22 MB on first use. |
| H3 3D | a network that enlarges the latent directly | the [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) node pack. The weights (690 MB) download on first use. |

Both downloads come from a fixed version and are checked with SHA-256. Files you already have in `models/vae_approx` or `models/latent_upscale_models` are used first. If your `taeh3.safetensors` is an older version that ComfyUI cannot open, it is left alone and the right one is saved next to it as `taeh3_grow.safetensors`. The timings above used TAEH3.

## References and Add Guide

- **References** (`<Picture 1>`, `<Video 1>`) keep their own size and need no change. Connect the prompt node directly to the Grow Sampler.
- **Add Guide** (first frame, last frame, keyframes) works too. Put it between the prompt node and the Grow Sampler, and connect the **same small latent** to both:

```
Prompt node  positive -> Add Guide -> Grow Sampler conditioning
             latent   -> Add Guide
             latent   ------------->  Grow Sampler latent_image
```

The guides are enlarged once, together with the video. Prepare them for the start size.

Long guides and many references use more memory in the large steps.

## Limits

- **The draft decides the motion.** An action or a person that goes wrong in the small steps is not repaired later. Grow later with a higher `grow_percent` only if the start size is large enough for the scene.
- **Small text and tiny faces** have few pixels in the draft and can change when the video grows.
- The result is not the same video as a normal run with the same seed.
- One video with audio at a time. Noise masks are not supported.
- `scale` 3 is less tested than 2.
- ComfyUI's own preview keeps showing the small video during the large steps. The live panel of the node shows the large one.

## Live panel

Turn `live_metrics` on in either node. It does not change the result.

![Grow and Hourglass panels](../assets/live_panels.png)

**Grow:** the picture is an approximate preview made directly from the latent. The dashed frame is the final size. In the timeline, bars are tokens per step and the line is the noise that is left. Move the pointer over a finished step to see its picture again.

**Hourglass:** the width of the shape is the number of tokens in each block. The map below shows which 64x64 px cells keep their detail: yellow for faces, green for detail and motion, blue for cells merged in halves. Darkened cells are fully merged.

Before a run, both panels show what the current settings will do.

## Origin

The idea of starting a diffusion run at low resolution and growing inside it is described in [arXiv 2605.18736](https://arxiv.org/abs/2605.18736). This is an independent implementation for MiniMax-H3, and it grows in a different way: the paper works on frequencies of the latent, while this node enlarges the clean estimate through a decoder or an upscaler network. The frequency version left visible cracks in H3 latents in our tests.
