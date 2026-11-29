# Inkling 2 Mini images on HIP (experimental)

The opt-in `vision.inkling_hip` path uses PolyStrata's existing inkling2v CPU/HIP tower and its native SVE1/GENI image injection. It does not start another language model service. Windows HIP builds use the same TheRock SDK and C++ toolchain as strata-poly, targeting the actual card (for example gfx1201).

Setup: `START-HERE.bat --family inkling --backend hip --vision gpu` (or `--vision cpu`). `--vision yes` selects a candidate by card budget; the on-demand reader can fall back to CPU when the expert cache cannot make room or encoding fails. Other families keep their existing defaults. No image is silently replaced by text.

The vision section must name the matching Inkling BF16 mmproj, not a Qwen projector. ISTA's `mmproj-Inkling-2-Mini-BF16.gguf` has projector `inkling2v`, width 1024, 23 layers, patch size 20, and output width 2304. The language model must have the same embedding width. Its own tower keeps the CLS row, resized learned positions, 2D RoPE and layer scales, then drops CLS and merges 2x2 patches before projection. No new external model implementation is imported; the Makdok llama.cpp inkling2v graph and Maya's separate-reader protocol were consulted as references.

For a custom run config, `vision` accepts the existing reader fields plus:

```json
{"inkling_hip": true, "mode": "auto", "gpu": true,
 "elastic": true, "elastic_mib": 3072, "elastic_idle_s": 10,
 "max_tokens": 4096}
```

Set `exe` to the HIP reader and `cpu_exe` to the independent CPU reader (CPU mode uses `gpu: false` and the CPU `exe`). Also set `mmproj`; `gpu_exe` can record the HIP reader for manual comparisons. This version requires `parallel: 1`; concurrent batch drain remains the separate work of PR #367. Use `--prompt-batch 4096` for a 4096-row image budget; an image is never split across prompt batches. The reader is loaded on demand and the expert cache's original reserve is restored with bare `VRAM` after unload. CPU fallback is logged. Existing text-only configs are unaffected.

## Manual acceptance (not run during development)

Unload GPU language models before the standalone embedding comparison. Supply two visibly different real images; no fixture image generation is needed:

```powershell
python terminal/tools/check_inkling_hip_vision.py embeddings --config run.json --image A.png --image B.png --output acceptance
python terminal/tools/check_inkling_hip_vision.py gateway --config run.json --image A.png --image B.png --engine-log engine.log
```

The first command loads CPU/HIP vision encoders only, checks SVE geometry and NaN/Inf, and reports cosine, relative L2 and maximum error. Default acceptance thresholds (cosine 0.99, relative L2 0.05) are configurable, not measured guarantees. The second uses `STRATA_API_KEY` from the environment; it sends single-image and mixed two-image streaming requests to the existing Gateway. For evidence of native injection, set the run config environment `STRATA_INKLING_VISION_TRACE=1` and pass the actual backend engine log. Different output alone is not a numerical correctness proof. Identical responses to insufficiently distinct images are inconclusive.

Reasoning, tools, JSON formats and HTTP image URLs keep the server's existing handling; they have not been runtime-validated by this change. JSON schema output remains prompt-and-validate, not constrained decoding. Build success does not establish correct visual inference, parity, memory fit, or performance.
