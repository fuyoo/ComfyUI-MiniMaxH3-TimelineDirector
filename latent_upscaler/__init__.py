"""MiniMax H3 latent-space upscaler used by two-stage segment sampling."""

from .runtime import (
    DEFAULT_PRECISION,
    architecture,
    checkpoint_is_h3_compatible,
    learned_lift_video,
    list_upscaler_models,
)

__all__ = [
    "DEFAULT_PRECISION",
    "architecture",
    "checkpoint_is_h3_compatible",
    "learned_lift_video",
    "list_upscaler_models",
]
