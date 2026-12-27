"""Token hourglass: native 1x2x2 tokens in the first and last blocks, merged 2x2 cells (1x4x4) in the middle ones.

Needs no training. The middle blocks see the mean of every cell; what they add to a cell is given back to its four
native tokens, which keep their own detail from the first blocks (``fine + up(coarse_out - coarse_in)``).
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

import comfy.model_prefetch
import comfy.patcher_extension
from comfy.ldm.minimax.model import rope_rotation_table

from .sized_attention import override
from .tokens import DetailMap, detail_score, merged_groups, split_cells, top_cells


PROBE_BLOCK = 28
PROBE_FILE = Path(__file__).with_name("face_probe.safetensors")


class FaceProbe:
    """Linear read-out of the hidden state that tells which cells show a small face; used by the next step."""

    def __init__(self, percent: float, direction: torch.Tensor | None = None) -> None:
        self.percent = float(percent)
        self.direction = load_file(PROBE_FILE)["direction"] if direction is None else direction
        self.score: torch.Tensor | None = None
        self.sigma = 0.0

    def cells(self, count: int, sigma: float) -> torch.Tensor | None:
        if self.score is not None and (sigma > self.sigma + 1e-6 or self.score.numel() != count):
            self.score = None  # a new run
        return None if self.score is None else top_cells(self.score, self.percent)

    def read(self, hidden: torch.Tensor, index: list[torch.Tensor], rows: int, cols: int, sigma: float) -> None:
        """``hidden``: video tokens of a mixed plan. A native cell scores the mean of its four tokens."""
        direction = self.direction = self.direction.to(hidden.device)
        steps = sum(cells.numel() for cells in index) // (rows * cols)
        score = torch.zeros(steps * (rows // 2) * (cols // 2), device=hidden.device)
        used = (direction != 0).float()
        for cells, h in zip(index, hidden.split([cells.shape[0] for cells in index])):
            first = cells[:, 0]
            t, row, col = first // (rows * cols), first % (rows * cols) // cols, first % cols
            cell = t * (rows // 2) * (cols // 2) + row // 2 * (cols // 2) + col // 2
            part = []
            for piece in h.split(8192):
                piece = piece.float() * used
                part.append(piece @ direction / piece.square().mean(-1).sqrt().clamp(min=1e-6))
            score.index_add_(0, cell, torch.cat(part) * (cells.shape[1] / 4))
        self.score, self.sigma = score, sigma


class DetailMemory:
    """What the middle blocks add to each native token beyond the mean of its cell, kept from the last native step.

    Neighbouring steps of a deterministic sampler ask for nearly the same fine detail, so merged steps reuse it."""

    def __init__(self, every: int) -> None:
        self.every = int(every)
        self.runs: dict = {}

    def is_native(self, key, sigma: float, tokens: int) -> bool:
        """Counts the steps of this run; ``key`` tells positive and negative conditioning apart."""
        run = self.runs.get(key)
        if run is None or sigma > run.sigma + 1e-6 or run.tokens != tokens:
            run = self.runs[key] = SimpleNamespace(sigma=sigma, tokens=tokens, step=0, fine=None)
        elif sigma < run.sigma - 1e-6:
            run.sigma, run.step = sigma, run.step + 1
        return run.fine is None or run.step % self.every == 0

    def store(self, key, change: torch.Tensor, cells: torch.Tensor) -> None:
        mean = change[cells[:, 0]].clone()
        for part in range(1, cells.shape[1]):
            mean += change[cells[:, part]]
        mean /= cells.shape[1]
        for part in range(cells.shape[1]):
            change.index_add_(0, cells[:, part], mean, alpha=-1)
        self.runs[key].fine = change

    def fine(self, key) -> torch.Tensor:
        return self.runs[key].fine


class Hourglass:
    """Replacement of the blocks ``first .. blocks - last - 1``; one instance serves one patched model."""

    def __init__(self, dm, first: int, last: int, start_sigma: float = 1.0, end_sigma: float = 0.0, keep_norm: bool = False,
                 detail_percent: float = 0.0, faces: FaceProbe | None = None,
                 memory: DetailMemory | None = None, size_bias: float = 0.0, light: int = 0):
        self.dm, self.begin, self.stop = dm, first, len(dm.blocks) - last - 1
        self.start_sigma, self.end_sigma, self.keep_norm = start_sigma, end_sigma, keep_norm
        self.detail = DetailMap(detail_percent) if detail_percent > 0 else None
        self.faces, self.memory = faces, memory
        self.size_bias, self.light = float(size_bias), int(light)
        self.cells: tuple | None = None
        self.state: SimpleNamespace | None = None

    def merge(self, args: dict) -> SimpleNamespace | None:
        h, layout, options = args["img"], args["layout"], args["transformer_options"]
        sigmas = options.get("sigmas")
        if sigmas is not None and not self.end_sigma <= float(sigmas.flatten()[0]) <= self.start_sigma:
            return None
        _, steps, height, width, _ = layout.signature
        va, vb, _ = layout.segments[-1]
        rows, cols = height // 2, width // 2
        if vb - va != steps * rows * cols:
            return None
        groups = merged_groups(steps, height, width)
        mask_rows = args["mod_segments"][-1][2]
        mask_rows = mask_rows if torch.is_tensor(mask_rows) else None  # per-token rows of a denoise mask
        sigma = float(sigmas.flatten()[0]) if sigmas is not None else 0.0
        key = tuple(options.get("cond_or_uncond", ()))
        if self.memory is not None and self.memory.is_native(key, sigma, vb - va):
            return SimpleNamespace(native=True, fine=h[va:vb].clone(), va=va, key=key, cells=groups.index[0].to(h.device),
                                   rows=rows, cols=cols, sigma=sigma)
        keep = torch.zeros(groups.index[0].shape[0], dtype=torch.bool)
        if mask_rows is not None:
            # a cell whose four tokens run at different mask strengths stays native
            cells = mask_rows[groups.index[0].to(mask_rows.device)]
            keep |= (cells != cells[:, :1]).any(1).cpu()
        if self.detail is not None:
            x0 = self.detail.current((1, 24, steps, height, width), sigma)
            if x0 is not None:
                keep |= top_cells(detail_score(x0), self.detail.percent)
        if self.faces is not None:
            found = self.faces.cells(keep.numel(), sigma)
            if found is not None:
                keep |= found
        groups = split_cells(groups, keep)
        positions = torch.cat([layout.position_ids[:va], groups.positions(layout.position_ids[va:vb])])
        fine = h[va:vb]
        index = [cells.to(h.device) for cells in groups.index]
        merged = []
        for cells in index:
            parts = cells.shape[1]
            coarse = fine[cells[:, 0]].clone()
            for part in range(1, parts):
                coarse += fine[cells[:, part]]
            coarse /= parts
            if self.keep_norm and parts > 1:
                size = sum(fine[cells[:, part]].float().norm(dim=-1, keepdim=True) for part in range(parts)) / parts
                coarse *= (size / coarse.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)).to(coarse.dtype)
            merged.append(coarse)
        before = torch.cat(merged)
        attention = None
        if self.size_bias > 0:
            attention = override(torch.cat([h.new_zeros(va, dtype=torch.float32)] + [
                torch.full((cells.shape[0],), self.size_bias * math.log(cells.shape[1]), device=h.device) for cells in index]))
        self.cells = (index, va) if self.light else None
        a, _, row = args["mod_segments"][-1]
        if mask_rows is not None:
            row = torch.cat([mask_rows[cells[:, 0].to(mask_rows.device)] for cells in index])
        return SimpleNamespace(
            native=False, key=key, attention=attention, fine=fine.clone(), before=before, index=index, va=va, rows=rows, cols=cols, sigma=sigma, h=torch.cat([h[:va], before]),
            mod_segments=[*args["mod_segments"][:-1], (a, a + before.shape[0], row)],
            rope_freqs=rope_rotation_table(self.dm.rope_freqs(positions, h.device), h.dtype),
        )

    def split(self, state: SimpleNamespace, h: torch.Tensor) -> torch.Tensor:
        change = h[state.va :] - state.before
        change = change.split([cells.shape[0] for cells in state.index])
        for cells, delta in zip(state.index, change):
            for part in range(cells.shape[1]):
                state.fine.index_add_(0, cells[:, part], delta)
        if self.memory is not None:
            detail = self.memory.fine(state.key)
            for cells in state.index:
                if cells.shape[1] > 1:
                    for part in range(cells.shape[1]):
                        state.fine.index_add_(0, cells[:, part], detail[cells[:, part]])
        return torch.cat([h[: state.va], state.fine])

    def wrapper(self, executor, x, timestep, *args, **kwargs):
        """Closes the memory graph (merged blocks allocate other sizes) and keeps x0 to find the detail of the next step."""
        comfy.model_prefetch.malloc_graph_end()
        out = executor(x, timestep, *args, **kwargs)
        if self.detail is not None:
            self.detail.remember(x[0], out[0], float(timestep.flatten()[0]) / 1000.0)
        return out

    def block(self, index: int):
        def replace(args, extra):
            if index == self.begin:
                self.state = self.merge(args)
            state = self.state
            if state is None:
                return extra["original_block"](args)
            if state.native:
                if self.faces is not None and index == min(max(PROBE_BLOCK, self.begin), self.stop):
                    every = torch.arange(state.fine.shape[0], device=state.fine.device)[:, None]
                    self.faces.read(args["img"][state.va :], [every], state.rows, state.cols, state.sigma)
                out = extra["original_block"](args)
                if index == self.stop:
                    self.state = None
                    self.memory.store(state.key, out["img"][state.va :] - state.fine, state.cells)
                return out
            h = state.h if index == self.begin else args["img"]
            state.h = None
            if self.faces is not None and index == min(max(PROBE_BLOCK, self.begin), self.stop):
                self.faces.read(h[state.va :], state.index, state.rows, state.cols, state.sigma)
            inner = {**args, "img": h, "mod_segments": state.mod_segments, "rope_freqs": state.rope_freqs}
            if state.attention is not None:
                inner["transformer_options"] = {**args["transformer_options"], "optimized_attention_override": state.attention}
            h = extra["original_block"](inner)["img"]
            if index == self.stop:
                self.state = None
                h = self.split(state, h)
            return {"img": h}

        return replace

    def light_block(self, index: int):
        """Native tokens again, but every merged cell offers one key (another of its tokens in each block) counted as four."""

        def replace(args, extra):
            if self.cells is None:
                return extra["original_block"](args)
            groups, va = self.cells
            if index == self.stop + self.light:
                self.cells = None
            device = args["img"].device
            keys, sizes = [torch.arange(va, device=device)], [torch.zeros(va, device=device)]
            for cells in groups:
                keys.append(cells[:, index % cells.shape[1]] + va)
                sizes.append(torch.full((cells.shape[0],), math.log(cells.shape[1]), device=device))
            options = {**args["transformer_options"], "optimized_attention_override": override(torch.cat(sizes), torch.cat(keys))}
            return extra["original_block"]({**args, "transformer_options": options})

        return replace
