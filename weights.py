"""Pinned Grow checkpoints. Local models always take priority."""

import hashlib
import logging
import os
from pathlib import Path
import tempfile
import threading
import urllib.request

TAE = "taeh3.safetensors"
TAE_COPY = "taeh3_grow.safetensors"  # used when the user already has another file named TAE
H3 = "minimax_h3_latent_upscaler_3d_bf16.safetensors"
FILES = {
    TAE: (
        "https://raw.githubusercontent.com/madebyollin/taehv/62f7591f59dfbb4c3c02b7a621d180a9eeaba26c/safetensors/taeh3.safetensors",
        22709752,
        "4fd022bfcab08772fe0536b17ea1a3bbb5625be11e397868d1c5d891863d4c13",
    ),
    H3: (
        "https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/ac1ced10fad08fc720546129b2470cbc1d9979dc/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        690592992,
        "4f57821f5837f32f7142b67d815606dbd7550f194e5c769f7d6c3f83b146a5e6",
    ),
}
FILES[TAE_COPY] = FILES[TAE]
_lock = threading.Lock()
log = logging.getLogger(__name__)


def install(directory, name, progress=None):
    url, size, expected = FILES[name]
    dest = Path(directory) / name
    with _lock:
        if dest.is_file():
            return str(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        total = 0
        log.info("[Grow] Downloading %s (%.1f MiB)", name, size / 2**20)
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".grow-") as work:
            part = Path(work) / "download.part"
            with (
                urllib.request.urlopen(url, timeout=60) as response,
                part.open("wb") as out,
            ):
                while chunk := response.read(2**20):
                    total += len(chunk)
                    if total > size:
                        raise ValueError(f"Oversized download for {name}")
                    out.write(chunk)
                    digest.update(chunk)
                    if progress:
                        progress(total, size)
            if total != size or digest.hexdigest() != expected:
                raise ValueError(
                    f"Download failed size or SHA-256 verification for {name}"
                )
            try:
                os.link(
                    part, dest
                )  # Atomic publication without replacing a concurrent download.
            except FileExistsError:
                if not dest.is_file():
                    raise
        log.info("[Grow] Verified %s", name)
        return str(dest)


def resolve(name):
    import folder_paths
    import comfy.utils
    import comfy.model_management

    category = "vae_approx" if name in (TAE, TAE_COPY) else "latent_upscale_models"
    local = folder_paths.get_full_path(category, name)
    if local:
        return local
    if name not in FILES:
        raise FileNotFoundError(f"Install {name} in models/{category}.")
    directory = folder_paths.get_folder_paths(category)[0]
    bar = comfy.utils.ProgressBar(100)
    last = -1

    def progress(done, size):
        nonlocal last
        comfy.model_management.throw_exception_if_processing_interrupted()
        percent = done * 100 // size
        if percent != last:
            bar.update_absolute(percent)
            last = percent

    try:
        return install(directory, name, progress)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Could not install {name} in {directory}. Download manually from {FILES[name][0]} ({exc})"
        ) from exc


def load_tae():
    """TAEH3 as a ComfyUI VAE. An older file with the same name but another layout is left alone and replaced by a copy."""
    import comfy.sd
    import comfy.utils

    sd = comfy.utils.load_torch_file(resolve(TAE))
    if "decoder.22.bias" not in sd:
        log.warning("[Grow] %s is an older version that ComfyUI cannot open; using %s instead", TAE, TAE_COPY)
        sd = comfy.utils.load_torch_file(resolve(TAE_COPY))
    vae = comfy.sd.VAE(sd=sd)
    if vae.first_stage_model is None:
        raise RuntimeError("This ComfyUI version cannot open TAEH3. Update ComfyUI to 0.34 or newer, or select the H3 3D upscaler.")
    return vae
