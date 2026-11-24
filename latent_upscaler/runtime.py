"""Discovery and dispatch for MiniMax H3 latent upscalers.

Only the 2D convolution architecture is supported: the learned checkpoint lifts an
H3 video latent in latent space, so two-stage generation never needs a VAE
round trip. Checkpoints live in ``ComfyUI/models/latent_upscale_models`` and are
identified by their state-dict keys, not by their filename.
"""

from __future__ import annotations

import logging
import os

import comfy.model_management
import folder_paths

from . import arch_2d

FOLDER = "latent_upscale_models"
# The 2D checkpoints nest the network under a ``resizer`` module; the 3D variant
# and the unrelated LTX upscalers use a flat ``conv_in`` instead.
_ARCH_KEY = "resizer.conv_in.weight"
_PREFIXES = ("state_dict.", "module.", "model.", "upscaler.")
DEFAULT_PRECISION = "fp16"


def _canonical_key(name: str) -> str:
    key = str(name)
    changed = True
    while changed:
        changed = False
        for prefix in _PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
                break
    return key


def _model_path(model_name: str) -> str | None:
    try:
        folders = folder_paths.get_folder_paths(FOLDER)
    except KeyError:
        return None
    for folder in folders:
        candidate = os.path.join(folder, model_name)
        if os.path.isfile(candidate):
            return candidate
    return None


def _header_keys(model_name: str) -> set[str] | None:
    """Read only the safetensors header. Returns None when the format is opaque."""

    path = _model_path(model_name)
    if path is None:
        return None
    if os.path.splitext(path)[1].lower() != ".safetensors":
        return None
    try:
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            return {_canonical_key(key) for key in checkpoint.keys()}
    except Exception:
        logging.debug("[TimelineDirector upscaler] could not read %s header", model_name, exc_info=True)
        return None


def architecture(model_name: str) -> str | None:
    """Return ``"2d"`` for a compatible checkpoint, otherwise None."""

    # Presets travel between machines and may still carry a filename that is
    # not installed here; a missing file can never lift a latent, so reject it
    # before the filename heuristic gets a chance to guess.
    if _model_path(model_name) is None:
        return None
    keys = _header_keys(model_name)
    if keys is None:
        # PyTorch checkpoints have no cheap header reader; trust the filename so
        # the planner still lists them, and let the strict loader validate.
        label = str(model_name).lower()
        return "2d" if ("minimax" in label or "h3" in label) else None
    return "2d" if _ARCH_KEY in keys else None


def checkpoint_is_h3_compatible(model_name: str) -> bool:
    return architecture(model_name) is not None


def list_upscaler_models() -> list[str]:
    """Every checkpoint in the folder, with compatible H3 models first."""

    try:
        paths = folder_paths.get_folder_paths(FOLDER)
    except KeyError:
        return []
    names = []
    for base in paths:
        for root, _, files in os.walk(base):
            for filename in files:
                if os.path.splitext(filename)[1].lower() in (".pth", ".safetensors"):
                    names.append(os.path.relpath(os.path.join(root, filename), base))
    unique = sorted(set(names), key=lambda name: (not checkpoint_is_h3_compatible(name), name.lower()))
    return unique


def _device_label(device) -> str:
    if device is None:
        device = comfy.model_management.get_torch_device()
    if isinstance(device, str):
        return "cpu" if device == "cpu" else "cuda"
    return "cpu" if getattr(device, "type", "cuda") == "cpu" else "cuda"


def learned_lift_video(video, out_hw, model_name, tier: int = 1, device=None,
                       precision: str = DEFAULT_PRECISION):
    """Upscale one H3 video latent stream to ``out_hw`` in latent space."""

    if architecture(model_name) is None:
        raise ValueError(
            f"The selected latent upscaler is not a MiniMax H3 2D checkpoint: {model_name}. "
            "Place minimax_h3_latent_upscaler_2d_conv_v1_*.safetensors under "
            "ComfyUI/models/latent_upscale_models"
        )
    return arch_2d.lift_video(
        video, out_hw, model_name, tier=int(tier),
        device=_device_label(device), precision=precision,
    )
