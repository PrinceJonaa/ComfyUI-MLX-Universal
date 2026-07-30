## What was broken
- Custom nodes were incorrectly using `s` instead of `cls` for class methods `INPUT_TYPES` and `IS_CHANGED`.
- In `nodes/diffusion_nodes.py`, the return types for MLX custom inputs were written in lowercase (e.g. `mlx_model`, `mlx_vae`, `mlx_conditioning`) violating ComfyUI connection string conventions and failing to connect to loaders properly.

## How it was discovered
- While auditing the codebase for bugs and code health against the memory guidelines.

## How the fix was verified
- Verified syntax changes with tests using `make verify`.
- Checked `INPUT_TYPES` methods to conform to memory rules (`cls` first argument).
- Validated test outputs via mock runs showing the codebase still functions and builds.

## Issues resolved
- N/A
