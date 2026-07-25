## What This Fixes
This PR applies automated cleanliness and hygiene updates to ensure code quality is strictly maintained.

## Specific Changes
- **Type Checking (mypy)**: Fixed `mypy` issues related to `np.array` being used instead of `np.ndarray` and `list[int]` in `diffusionkit/utils.py` and `diffusionkit/mlx/tokenizer.py`.
- **Dynamic Attribute Access**: Corrected type-hinting issues where dynamic attributes were accessed on objects with `Any | None` types (like HuggingFace tokenizers). Wrapped with `getattr()` inside `runtime/generate_processing.py` to satisfy `mypy` checks.
- **Git Ignore**: Added `.ruff_cache/` to `.gitignore` to prevent tracking temporary files.
- **Test Environments**: Addressed attribute errors when mutating `sys.modules["torch"].Tensor` and `comfyui` mocks for testing environments using `# type: ignore[attr-defined]` inside `tests/test_helper.py`.

## Verification
- Pre-flight `make verify` script ran successfully, meaning tests, cyclomatic complexity, format, and ruff checks pass successfully.
- `mypy .` ran successfully returning 0 errors.
