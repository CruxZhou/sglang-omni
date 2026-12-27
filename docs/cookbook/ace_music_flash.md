# ACE-Music-V1-Flash

ACE-Music-V1-Flash generates a complete song from lyrics and a style caption. The Omni pipeline runs the looped Qwen3.5 language model in an SGLang generation stage, then passes its plan and music tokens through the FlowText2Music DiT and the 48 kHz stereo decoder. The public endpoint is `/v1/audio/speech`.

The integration supports the official BF16 checkpoint on one CUDA device with tensor parallel size 1. The checkpoint is distributed under the [ACE Music V1 Flash community license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash).

## Checkpoint layout

Download the model repository and pass its root directory to Omni. The root manifest identifies the pipeline. The language model is loaded from `lm/`, and the acoustic components are loaded from `dit/` and `decoder/`.

```text
ACE-Music-V1-Flash/
├── config.json
├── lm/
│   ├── config.json
│   ├── model.safetensors
│   └── loop/
│       ├── config.json
│       └── weights.safetensors
├── dit/
└── decoder/
```

The supported BF16 component directories and their required files are published in the [official model repository](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/main). Quantized language-model variants are not covered by this integration.

## Start the server

The example config can be used directly. `--model-path` overrides the example path.

```bash
sgl-omni serve \
  --model-path /path/to/ACE-Music-V1-Flash \
  --config examples/configs/ace_music_flash.yaml \
  --port 8000
```

`flash-linear-attention` is optional. When installed in the Omni environment, the acoustic Qwen3.5 towers can use its fused GDN and causal convolution operators. Without it, the implementation uses the Transformers and PyTorch operations included in the regular runtime dependencies. DiT CUDA Graph capture is enabled by default. It can be disabled with `stages.ace_music_acoustic.factory.use_cudagraph: false`.

## DSpark decoding

The checkpoint includes a Qwen3 DSpark drafter under `drafter/`. Enable it through the regular SGLang engine settings:

```yaml
stages:
  ace_music_ar:
    engine:
      speculative_algorithm: DSPARK
```

SGLang reads the draft block size from the checkpoint. `speculative_dspark_block_size` can override it. ACE uses SGLang's DSpark worker and target verification path. The model exposes Qwen3.5's existing hidden-state capture hook so the drafter can consume target states.

ACE plan, ABC, and music-token constraints still run in the custom logits processor. SGLang applies the committed request's current-stage constraints to every verify row in a DSpark block. If a block crosses a stage delimiter, the stage changes for the next block, so a few tokens after that delimiter can still follow the preceding stage's constraints. Music-token duration accounting counts generated music tokens only. SGLang's sampled speculative path does not use the request sampling seed unless deterministic inference is enabled.

## Generate audio

Send lyrics through `input` and the style caption through `instructions`.

```bash
curl -fS -X POST http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "ace-music-v1-flash",
    "input": "[Verse]\\nLight comes over the hill\\nWe follow the morning road",
    "instructions": "Warm folk-pop, acoustic guitar, steady drums, bright lead vocal",
    "response_format": "wav",
    "stage_params": {
      "ace_music_ar": {
        "duration_seconds": 12,
        "use_abc": false
      }
    },
    "seed": 7
  }' \
  --output song.wav
```

The model first generates a bounded plan. With `use_abc: true`, it generates an ABC section after the plan and before the music tokens. The request's `duration_seconds` sets a music-token budget at 25 tokens per second, up to the model's ten-minute limit. Actual output duration depends on the number of music tokens emitted. The response is a complete 48 kHz stereo WAV file. Streaming, voice selection, speed control, quantized LM weights, and tensor parallelism are not supported by this integration.

## Adapter details

The root manifest is resolved through the normal Omni model-path registry. The language-model stage uses SGLang's Qwen3.5 implementation and model registry. The loop metadata declares 24 physical layers and a depth from one to three. The adapter writes expanded logical layer counts and layer types into a temporary config overlay that links the checkpoint files, maps checkpoint tensors to each physical layer's first logical occurrence, and shares parameters across repeated logical visits. This keeps the target loop config separate from the drafter config, which SGLang also loads during DSpark setup. Cache slots remain separate per logical visit. The learned recurrent boundary injection and initial-state tensors are loaded from `lm/loop/weights.safetensors`.

The request builder validates the speech request and constructs the ACE prompt. A SGLang custom logits processor enforces plan, optional ABC, and music-token boundaries, stage limits, sampling settings, and repetition penalties. Under regular decoding it sees one token row. Under DSpark the same processor handles the block's verify rows using the committed request history. The stage adapter serializes the condition and generated music tokens into the typed pipeline payload.

The acoustic stage loads the DiT and decoder from the checkpoint root. It encodes caption and lyrics, advances the FlowText2Music ODE sampler, captures compatible DiT shapes in CUDA Graphs, and decodes the resulting latent windows. The timeline blends overlap regions and trims codec tail samples before the scheduler returns WAV audio.

## Tests

Run the local unit tests with the repository environment:

```bash
pytest -q tests/unit_test/ace_music_flash \
  tests/unit_test/models/test_model_capabilities.py
pytest -q tests/unit_test/test_stage_device_contract.py -k ace_music_flash
```

The unit cases cover loop depths 1, 2, and 3; loop config overlays; bundled drafter discovery and speculative worker capability; plan, ABC, and music-token constraints; per-request batching; request validation; stage configuration; typed payload loop behavior; and overlap-add timeline output across a 300-token audio sequence.

For a full GPU and checkpoint check, point the test at a downloaded BF16 repository. It starts Omni with DSpark enabled, requests a 12-second non-ABC song and a 2-second ABC song, then checks WAV decoding, sample rate, stereo channels, finite values, and non-silent output.

```bash
ACE_MUSIC_MODEL_PATH=/path/to/ACE-Music-V1-Flash pytest -q \
  tests/test_model/test_ace_music_flash.py
```

The end-to-end case needs one CUDA device and the official BF16 checkpoint with `drafter/`. It skips when `ACE_MUSIC_MODEL_PATH` is unset. On the local RTX 3090, the updated case passed a 12-second non-ABC request and a 2-second ABC request in 53 seconds including server startup. SGLang loaded `Qwen3DSparkModel` with `gamma=8` and `verify_num_draft_tokens=9`, captured the draft verify CUDA Graph, and reported accepted lengths from 1.75 to 6.22 tokens during the two requests. The responses decoded as finite, non-silent 48 kHz stereo WAV files. This run verifies integration and output validity. It is not an interleaved performance comparison against vLLM-Omni.
