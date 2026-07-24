## Doc-Code Discrepancies Found

*   **Doc lagging code:** `README.md` failed to mention Kokoro TTS (in `nodes/audio_nodes.py`), Text Embeddings (`MLXTextEmbedding` in `nodes/embedding_nodes.py`), and Batch VLM (`MLXBatchVLMDescribeImage` in `nodes/batch_nodes.py`). I found these by matching `class .*:` in the nodes directory against the claims in the `README.md`.
*   **Doc ahead of code:** N/A.

## Documentation Changes

*   Added Kokoro and Text Embeddings to the Core Capabilities table in `README.md`.
*   Updated the Architecture Map in `README.md` to reflect `UI_Embed`, `UI_BatchVLM`, and `UI_TTS`.

## Roadmap Changes

Added: [RM-018] Decouple Text Embedding loading from generation nodes
*   Evidence: `MLXTextEmbedding.generate_embedding` in `nodes/embedding_nodes.py` takes `model_path` directly instead of a pre-loaded model.
*   Why it matters: UI generation nodes should not handle IO. Embedding models should be loaded by a dedicated loader node to prevent redundant disk reads.
Updated: N/A
Deferred/Removed: N/A

## Code Annotations Added

*   `runtime/sam_processing.py:46` — `# ComfyUI natively expects image tensors scaled [0, 1] in (B, H, W, C) format instead of raw PIL objects.` — Explains why `pil_to_tensor` is used on the SAM3 output overlay instead of just returning the raw PIL object.

## Open Questions

N/A

## Verification

*   Confirm: zero logic changes, zero parameter key changes, `roadmap.md` header stamp updated to current HEAD commit (`9affdf7`).
