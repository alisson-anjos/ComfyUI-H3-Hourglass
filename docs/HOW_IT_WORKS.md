# How the Token Hourglass works

This document explains the Token Hourglass in detail (for the Grow Sampler, see [GROW.md](GROW.md)): what is slow in MiniMax-H3, what the node changes, why it works without training, and what fails. Statements marked **measured** come from our own tests on an RTX 5090.

"2K" is in quotes because it describes the frame size, 2048x1152, and not the definition: fine detail comes out softer than with native H3 at the same size.

## Contents

1. [Why "2K" video is slow](#1-why-2k-video-is-slow)
2. [The idea](#2-the-idea)
3. [One step, in detail](#3-one-step-in-detail)
4. [Why the outer blocks stay native](#4-why-the-outer-blocks-stay-native)
5. [Face protection](#5-face-protection)
6. [How many tokens are saved](#6-how-many-tokens-are-saved)
7. [What fails, and why](#7-what-fails-and-why)
8. [Experimental options](#8-experimental-options)
9. [Comparison with Token Merging (ToMe)](#9-comparison-with-token-merging-tome)
10. [Code map](#10-code-map)

## 1. Why "2K" video is slow

MiniMax-H3 does not work on pixels. A VAE first turns the video into a smaller *latent* video, 16 times smaller in width and height. The transformer then cuts each latent frame into patches of 2x2 latent pixels. Each patch becomes one **token**, so one token covers **32x32 pixels**.

Time is compressed too. A video of `17n + 5` frames has `5n + 2` latent frames:

| Video | Latent frames | Tokens per latent frame | Video tokens |
|---|---|---|---|
| 2048x1152, 39 frames | 12 | 64 x 36 = 2,304 | 27,648 |
| 2048x1152, 124 frames | 37 | 2,304 | 85,248 |
| 2048x1152, 243 frames | 72 | 2,304 | 165,888 |

All of these tokens go through 50 transformer blocks in every sampling step. A block has two parts:

- **Attention:** every token looks at every other token. Its cost grows with the *square* of the number of tokens.
- **MLP:** every token is processed alone. Its cost grows in a straight line.

So the most direct way to go faster is to have fewer tokens.

## 2. The idea

Using larger patches everywhere would be fast, but H3 was trained with 2x2 patches, and its input and output layers expect them. The fine detail would also be lost.

The Hourglass changes only the middle of the network:

| Blocks | Token size | Role |
|---|---|---|
| 0-3 | native, 32x32 px | read the noisy picture at full detail |
| 4-33 | merged, 64x64 px | most of the computation |
| 34-49 | native, 32x32 px | produce the final detail |

No weight of the model changes. The same blocks simply receive a shorter sequence.

In patch notation (latent frames x height x width) the native token is `1x2x2` and the merged one is `1x4x4`. Time is never merged: every latent frame keeps its own tokens.

## 3. One step, in detail

Sections 3–6 describe the original 4/16 benchmark. New nodes use the [6/14 quality preset](../README.md#recommended-settings). [Section 8](#8-experimental-options) explains how the optional controls change the merge and attention.

### 3.1 Merge, before block 4

Video tokens are grouped in cells of 2x2 neighbours in the same latent frame. Every cell becomes one token, the **mean** of its four:

```
merged_in = mean(fine[0], fine[1], fine[2], fine[3])
```

The node also keeps a copy of all native tokens (`fine`). Text, audio and reference tokens are not merged.

This is why width and height must be multiples of 64: every cell needs its four tokens.

### 3.2 Positions

H3 uses rotary position embeddings (RoPE): each token carries its own (time, height, width) position, and attention uses the differences between them. A merged token receives the **mean position** of the four tokens it replaces, which is the centre of the cell. Tokens of both sizes can then share one sequence, with every distance still correct.

### 3.3 The middle blocks

Blocks 4 to 33 run normally, on the shorter sequence.

### 3.4 Split, after block 33

Copying the merged token to its four positions would erase the differences between them, and the picture would become blocky and soft. Instead, the node measures only **what the middle blocks changed** and adds that to the saved native tokens:

```
change  = merged_out - merged_in
fine[i] = fine[i] + change          for the four tokens of the cell
```

The four tokens receive the same change but keep their own differences. This works because each transformer block *adds* its result to its input. The total effect of the 30 blocks is a sum, and a sum can be handed back in this way.

### 3.5 The last blocks

Blocks 34 to 49 receive the full number of tokens, with the fine detail of block 3 and the decisions of the middle. They have 16 blocks to bring both together.

## 4. Why the outer blocks stay native

**Measured**, with short 2048x1152 clips:

| Configuration | Result |
|---|---|
| 1 native block at the start | the picture breaks |
| 4 at the start, 16 at the end | works; the original default |
| 4 at the start, 26 at the end | better faces, about 1.4x faster than native instead of about 1.8x |

Our explanation, which we have not proven: the first blocks turn noisy patches into a stable description, and averaging before that destroys information. The last blocks turn the description back into exact detail, and need every token for it.

## 5. Face protection

### The problem

A merged token covers 64x64 pixels. A face of 60 pixels then has roughly one token for eyes, nose and mouth together. **Measured:** without protection, faces below about 80 px deform.

### Finding the faces

A separate face detector would need a clean picture, but during sampling there is only noise. The model, however, already represents what it is drawing. The node reads that:

1. At block 28, it takes the hidden state of each cell.
2. It multiplies it by one fixed direction, stored in `face_probe.safetensors` (22 KB), and divides by the size of the hidden state. The result is a score: how much this cell looks like a small face *to the model*.
3. In the **next** step, the `face_percent` cells with the highest score are not merged. Their four native tokens go through all 50 blocks.

This is a *linear probe*: a single vector and no neural network, so its cost is negligible.

### What to know about it

- The first step has no face scores, because there is no previous step to read.
- It selects a fixed **share** of the picture, not a number of faces. With 20% and no faces in the scene, it still protects the 20% that look most like one. Setting it to 0 frees the budget for other regions in adaptive mode. In the default mode it reduces the token count.
- With many faces, 20% may not be enough.
- Choosing cells by visual detail instead (`detail_percent`) failed on crowds: busy backgrounds took the places that faces needed.

## 6. How many tokens are saved

For 2048x1152 and 124 frames, in the middle blocks:

| | Video tokens | Share |
|---|---|---|
| Native | 85,248 | 100% |
| Hourglass, `face_percent` 0 (and the first step with adaptive merging off) | 21,312 | 25% |
| Hourglass, `face_percent` 20 | about 34,100 | 40% |

With 20% protection the count is `0.8 x 25% + 0.2 x 100% = 40%`, so the middle blocks work on 2.5x fewer video tokens.

The middle is 30 of the 50 blocks. Even if it cost nothing, the other 20 would still take 40% of the time, so with 4 / 16 the speedup of the blocks can never exceed 2.5x.

**Measured**, sampling time of 6 steps with the turbo LoRA and `face_percent` 20:

| Clip | Native | Hourglass | Speedup |
|---|---|---|---|
| Station, 124 frames | 151.1 s | 81.5 s | 1.85x |
| Skate, 39 frames | 26.6 s | 14.5 s | 1.83x |
| Mirror, 39 frames | 26.8 s | 15.8 s | 1.70x |

Each row is a single run.

### Adaptive run timings

Each row compares two 124-frame clips at 2048×1152 and 24 fps. The IDs list Hourglass first. Times were reported for individual runs. The timing boundaries, warm-up state and offloading were not recorded. Keep these results separate from the sampling-only measurements above.

| Clip IDs | H3 checkpoint | Face share | Audio blocks | Motion / smoothing | Native | Hourglass | Ratio |
|---|---|---:|---:|---|---:|---:|---:|
| 07 / 08 | Ref2VA | 10% | 0 | 0 / 0 | 229 s | 120 s | 1.91× |
| 11 / 12 | FL2VA | 10% | 2 | 0.2 / 0.3 | 636 s | 231 s | 2.75× |
| 13 / 15 | FL2VA | 10% | 2 | 0.2 / 0.3 | 363 s | 170 s | 2.14× |
| 17 / 16 | FL2VA | 20% | 2 | 0.2 / 0.3 | 196 s | 158 s | 1.24× |

The embedded graphs use seed 42, LCM, six manual sigma intervals and the Pika Ref2VA LoRA at strength 1. The sampler reads ManualSigmas even where a separate scheduler lists 20 steps. FL2VA identifies the checkpoint. These graphs use text prompts without first or last image inputs. All four Hourglass runs use 4 initial and 16 final native blocks, a 20% adaptive budget and hierarchical merging.

**Repeat the 2.75× result before drawing conclusions.** It exceeds the simple 2.5× equal-cost block estimate above. The timings alone cannot explain the difference. For a controlled comparison, warm up both paths, alternate the order, repeat each at least three times and report median sampling time and peak VRAM. Keep the prompt, seed, model, attention backend and schedule fixed within each pair.

These pairs change several controls together. They cannot establish an audio or motion improvement from any single control. Check for similar-looking faces in crowds, sliding feet, changed voices and loss of high-frequency detail. Compare the same action at normal speed and frame by frame.

## 7. What fails, and why

| Weak point | Likely reason |
|---|---|
| Softer fine detail | The middle blocks see one average instead of four tokens, and 16 blocks do not fully rebuild what was lost. |
| Faces around 30 px | They are about one *native* token wide, so even protected cells have little to work with. |
| People moving fast | Their position changes between latent frames, so the middle blocks must connect small details over a distance, with coarser tokens. |
| Small text | Letters are smaller than a merged token, and text is not protected by the face probe. |
| A different video from the same seed | The middle blocks see other tokens, so their decisions differ a little in every step, and the differences add up. |

These reasons are our interpretation. The weak points themselves are what we saw in the videos.

**A second pass over a finished video** also failed in our one test: a neon sign changed its text, and people in the background moved and lost their faces.

## 8. Experimental options

The options in this list are off by default. The adaptive controls further down are part of the current preset: adaptive merging at 16%, hierarchical merging, temporal protection 0.2 and temporal consistency 0.3.

- **`keep_norm`**: the mean of four different vectors is shorter than the vectors themselves. This option scales the merged token back to their average length.
- **`size_bias`**: in attention, one merged token counts as one, although it stands for four. This adds `size_bias x log(4)` to its attention score, so with 1 it counts exactly like four copies. It is the "proportional attention" of [ToMe](https://arxiv.org/abs/2210.09461). In our test on three clips it did not bring the result closer to native H3. It switches to PyTorch attention, which can be slower.
- **`light_blocks`**: in the first blocks after the split, every native token is updated, but it reads only one token of each merged cell. Which one changes from block to block.
- **`native_every`**: runs every n-th step fully native, and stores what the middle blocks added to each token beyond the mean of its cell. The merged steps reuse that detail. It needs neighbouring steps to be similar, so it suits 15 steps or more with a deterministic sampler. LCM adds new noise in every step, which breaks that assumption.

### Adaptive Token Merging

Set `adaptive_percent` above zero to rank cells across the whole clip. At the merge boundary, normalize the four hidden vectors in each 2×2 cell and compute their six pairwise cosine similarities. The spatial score is one minus their mean. A high score signals that pooling may discard detail. Only local comparisons are needed.

For N cells and a budget of p percent, K = round(N × p / 100). The merged sequence contains N + 3K video tokens. For 21,312 cells at 20%, this gives 34,098 tokens even on the first step. Selection uses a fixed count, so even a complex shot must fit that budget.

Cells flagged by both the face and detail maps rank first, followed by face only, detail only, then all remaining cells. The score breaks ties within each tier. With `face_percent` equal to the budget, face candidates can occupy every native slot once the probe has run. Try 10% faces with a 20% budget to leave room for other regions. Setting the budget to zero restores the original union of face and detail masks.

### Hierarchical merging (4/2/1)

With `hierarchical` enabled, a cell can keep four native tokens, form two pairs or collapse into one mean. For each intermediate cell, the algorithm evaluates horizontal, vertical and diagonal pairings and selects the largest sum of within-pair cosines. Each pair gets its own mean position and shared update.

For example, ten cells at 20% normally yield two native cells and eight fully merged cells, or 16 tokens. Trading one native slot for three paired cells gives one native, three paired and six fully merged cells, still 16 tokens. The algorithm trades at most half the native slots and reserves face slots first. Pairing can change between frames.

### Preserve Audio

`preserve_audio` counts transition blocks at the beginning of the compressed range. With 4 initial blocks, 16 final blocks and a value of 2, blocks 4–5 retain native hidden states and positions. The ordinary merge moves to block 6 and runs through block 33.

In each transition block, audio, text and reference queries read every key and value. Video queries read the entire prefix and one visual representative per 2×2 cell. The representative rotates between blocks. Projections and feed-forward layers still process all tokens, increasing compute and memory relative to the ordinary merge.

Audio remains coupled to the evolving video. Later merged blocks can still change its timing or timbre. To isolate the effect, compare 4 initial blocks plus 2 transition blocks against both 4 and 6 initial blocks with transitions off. Listen for consonants and check lip sync. The control does not generate a separate soundtrack.

### Temporal Protection and Temporal Consistency

Both controls require adaptive merging and keep its token count fixed.

- `temporal_protection` uses the previous denoising step’s clean latent estimate. It averages absolute changes across channels and each 4×4 latent patch, takes the larger change to either adjacent latent frame and normalizes by the clip maximum. A value of 0.2 blends 20% motion with 80% spatial score when motion is available. The first step has no previous estimate. Camera movement and lighting changes can also attract the budget.
- `temporal_consistency` blends the resulting score with its local temporal mean at the same spatial location. At 0.3 the mean contributes 30%. The window spans the current latent frame and its available immediate neighbors. This smooths priorities without tracking a moving person or locking the merge pattern.

To judge them, start with both controls off. Test motion alone, smoothing alone and then both on the same walking shot. Watch whether a planted foot stays fixed relative to the pavement.

## 9. Comparison with Token Merging (ToMe)

[Token Merging for Fast Stable Diffusion](https://arxiv.org/abs/2303.17604) showed in 2023 that a trained diffusion model can run on merged tokens without retraining. The Hourglass shares that principle, and differs in how it is done:

| | ToMe for Stable Diffusion | Token Hourglass |
|---|---|---|
| Which tokens merge | the most similar ones, found in each block | local 2×2 cells with optional cosine ranking and pairing |
| When it splits again | after each module of each block | once, after the merged range |
| How it splits | copies the merged result to every token | adds only the change; each token keeps its detail |
| Which parts run on fewer tokens | self-attention only (their best setting) | whole blocks, attention and MLP |
| What is protected | nothing specific | face candidates and optionally detailed or changing regions |
| Model | U-Net, images | transformer, video |

Merging once avoids comparing tokens in every block, and the MLP gets faster too. The price is that a merged cell stays merged throughout the selected range, even when its four tokens are very different.

## 10. Code map

| File | Contents |
|---|---|
| [`nodes.py`](../nodes.py) | the ComfyUI node, its inputs and tooltips |
| [`hourglass.py`](../hourglass.py) | merge, split, face probe and native-step memory |
| [`tokens.py`](../tokens.py) | how tokens are grouped, and which cells stay native |
| [`sized_attention.py`](../sized_attention.py) | attention for `preserve_audio`, `size_bias` and `light_blocks` |
| [`dynamic.py`](../dynamic.py) | budget changes and early exit inside a step |
| [`grow.py`](../grow.py), [`weights.py`](../weights.py) | the [Grow Sampler](GROW.md) and its downloads |
| [`monitor.py`](../monitor.py), [`web/`](../web) | data and drawing of the live panels |
| [`face_probe.safetensors`](../face_probe.safetensors) | the face direction for block 28 |
| [`tests/`](../tests) | tests on a tiny random H3 model and on a stand-in for Grow |

The node uses ComfyUI's block replacement (`patches_replace["dit"]`) and never edits the weights. Bypassing it restores the original model.
