# Third-party notice: MiniMax H3 latent upscaler (2D)

`arch_2d.py` in this directory is derived from
[LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler)
(`nodes/minimax_h3_latent_upscaler_2d.py`), which is licensed under the
Apache License 2.0. The checkpoint weights are published separately at
[LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)
and are **not** redistributed with this plugin.

Changes made here:

- Removed the ComfyUI node wrapper, its schema and the `comfy_api` import
  fallback, so the module can be imported outside a running ComfyUI node class
  registry.
- Added `lift_video()`, a direct inference entry point used by
  `MiniMaxH3LatentLift` inside the segment sampling graph.

The network definition, weight auto-detection and loading logic are otherwise
unchanged so inference stays numerically identical to the upstream node.
