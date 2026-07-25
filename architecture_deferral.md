# Monthly Architecture Review: Deferral Document

## Overview
During the current monthly architecture review, no viable structural refactor was found that meets the strict debt payoff criteria without violating core architectural invariants. Therefore, all candidates have been deferred.

## Evaluated Candidates

### [RM-015] / [RM-016] Modularize model_io.py
- **Reason for Deferral:** Breaking up the sequential, linear state dictionary transformations in `flux_state_dict_adjustments` and others into arbitrary chunks degrades maintainability. Top-to-bottom conversions are easier to reason about, so the high cyclomatic complexity here is acceptable and preferred over fragmented mappers.

### [RM-014] Refactor dynamic LoRA fusion in MLXApplyLoRA
- **Reason for Deferral:** Fusing LoRA weights dynamically onto existing instances bypasses the unified memory cache registry. LoRA weights must be fused at load-time to ensure safe tracking and eviction within the MLX unified memory cache. This constraint is documented in `nodes/loader_nodes.py`, making a structural refactor here unsafe.

### [RM-004] Native SDXL / ControlNet pipelines
- **Reason for Deferral:** This is a major feature expansion, not a structural refactor to retire existing technical debt.

## Next Cycle Priorities
1. Identify true structural debt (e.g., duplicated boilerplate or leaking abstractions) outside of IO mapping files.
2. Evaluate caching registry for potential improvements without breaking invariants.
