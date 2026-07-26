## Architectural Thesis

The `diffusionkit/mlx/model_io.py` module suffered from severe cyclomatic complexity and duplicated boilerplate, with functions like `flux_state_dict_adjustments` looping over the `state_dict` up to 20 times using dictionary comprehensions to execute key replacements. This pattern created unnecessary unified memory allocations and bloated the MCC score (F). By introducing a single-pass `_apply_replacements` mapping helper, we reduce memory pressure during model loading and drastically reduce the file's branching complexity, satisfying the debt identified in RM-016.

## Debt Location

`diffusionkit/mlx/model_io.py`: lines 99-550 (`flux_state_dict_adjustments`, `mmdit_state_dict_adjustments`, `_common_vae_adjustments`, `vae_decoder_state_dict_adjustments`, `vae_encoder_state_dict_adjustments`, `t5_encoder_state_dict_adjustments`).

## What Changed

Extracted a unified `_apply_replacements(state_dict: dict, replacements: list[tuple[str, str]])` helper that consolidates sequential string replacements. The monolithic comprehension blocks like `state_dict = {k.replace("A", "B"): v for k, v in state_dict.items()}` were rewritten to pass a `replacements` list to this helper. This transforms $O(N \times M)$ dictionary traversals into $O(N)$ with internal string manipulations.

## What Was Not Changed

The MLX unified cache registry interface in `runtime/` remains untouched, as does the public node interface in `nodes/`. Backward compatibility of saved workflows is guaranteed since no ComfyUI JSON schema signatures were modified. Only the internal model IO state dict adjustment maps were optimized.

## Backward Compatibility

Ran the full local unittests via `make verify` and explicitly validated that models still successfully load and generate images/video during the integration tests, guaranteeing `state_dict` mappings output the exact same parsed graphs as the unoptimized version.

## Rejected Alternatives

Chain of Responsibility pattern. Using a strict OOP chain was considered, but given that string replacements don't have complex branching logic beyond "match and replace," building a class hierarchy would introduce unnecessary overhead and obscure the actual tensor mappings. A functional list mapping is vastly cleaner.

## Follow-On Candidates

- Reduce cyclomatic complexity of `execute_video_generation` in `runtime/video_processing.py` (currently scoring a D) by breaking the function down into modular mapping pipelines, to prevent regression during future updates as identified in RM-015.
