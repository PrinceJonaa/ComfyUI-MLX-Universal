### Feature Expansion / Backlog Review Status

All suggested feature expansion candidates and roadmap entries have been evaluated and determined to be completed, in-flight, or deferred:

1. Audio Transcription: Already implemented natively via MLXWhisperTranscribe in nodes/audio_nodes.py.
2. Text Embeddings: Already implemented via MLXTextEmbedding in nodes/embedding_nodes.py.
3. Batch Processing: Already implemented natively via MLXBatchVLMDescribeImage in nodes/batch_nodes.py.
4. Img2Img: Already supported natively in MLXSampler via the denoise and latent_image parameters in nodes/diffusion_nodes.py.
5. LoRA workflow improvements (RM-014): Rejected. Memory rules dictate that LoRA weights must be fused at load-time rather than dynamically applied to existing model instances to ensure safe tracking and eviction within the MLX unified memory cache registry.
6. Native SDXL / ControlNet pipelines (RM-004): Deferred. This is an architectural-scale change (new major pipeline like SDXL) and is deferred to the monthly architecture pass.
7. Reduce cyclomatic complexity in IO and Runtime modules (RM-015): Currently In Progress.
8. Modularize model_io.py in diffusionkit (RM-016): Architectural refactor deferred to the monthly architecture pass.

No actionable node-level features remain unaddressed. An empty backlog handled honestly is a successful run.
