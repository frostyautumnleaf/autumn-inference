# autumn-inference

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that runs with the inference settings of
[Lamina](https://github.com/eddoursul/Lamina) switched on by default.

Lamina is a fast engine for a few model families on consumer NVIDIA cards. It cannot be moved into llama.cpp as a whole, but
the parts that fit are here: prompt lookup and MTP drafting, an 8-bit KV cache, bigger prompt batches, a larger prompt cache,
a VRAM cache for the experts of MoE models that do not fit, and tensor-core kernels for the small batches a verify window
makes. Everything else is llama.cpp, with all of its models, backends and tools.

**Tokens/s on an RTX 5070 Ti (16 GB), greedy, before → after:**

| Model | Edit (output quotes the prompt) | Thinking | Code |
| --- | --- | --- | --- |
| Qwen3.5-9B (MTP file) | 105 → 351 | 105 → 119 | 104 → 142 |
| Qwen3.8-27B UD-Q2_K_XL | 60 → 230 | 60 → 98 | 60 → 135 |
| Qwen3.6-35B-A3B UD-Q2_K_XL, 6.5 GB of VRAM for it | 79 → 140 | 61 → 106 | 61 → 107 |

"Before" is `--no-lamina-defaults`. The method and the rest of the numbers are in [docs/lamina.md](docs/lamina.md).

## Build

```sh
git clone https://github.com/frostyautumnleaf/autumn-inference
cd autumn-inference
git checkout lamina-inference-port

# NVIDIA GPU (set the architecture of your card; 120 is an RTX 50 series)
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Other backends and platforms build as in llama.cpp: [docs/build.md](docs/build.md).

## Run

```sh
build/bin/llama-server -m Qwen3.8-27B-UD-Q2_K_XL.gguf
```

Nothing else is needed: the server finds the model's MTP block (or an `mtp-*.gguf` beside the model file), sizes the KV cache,
and for a MoE model that does not fit your VRAM places the experts and their cache. It listens on `http://127.0.0.1:8080`
with llama.cpp's OpenAI-compatible API and its web chat.

## What is on by default

In `llama-server`. An option you give always wins over its default.

| Setting | Default | Options |
| --- | --- | --- |
| **Prompt lookup**: where the text's last 16 tokens occurred before, up to 7 of the tokens that followed are drafted. It replaces a draft model's chain only when it offers at least as many tokens. | on | `--spec-lookup N` (0: off), `--spec-lookup-max N` |
| **MTP drafting** with the model's own block, or an `mtp-*.gguf` beside the file | on | `--spec-type`, `--spec-auto` / `--no-spec-auto` |
| **Draft chain limit**: drafts continue while their *joint* probability stays above the floor; a dense model drafts up to 7 tokens at 0.3, a MoE model up to 3 at 0.5 | on | `--spec-draft-n-max`, `--spec-draft-p-min`, `--no-spec-draft-p-min-joint` |
| **8-bit KV cache** where the model's head sizes allow it (64, 128, 256); falls back to f16 if the context cannot be created | on | `-ctk`, `-ctv` |
| **Prompt chunks** of 2,048 tokens | on | `-ub`, `-b` |
| **Context checkpoints**: 16 a slot, thinned geometrically back from the end of the conversation | on | `--ctx-checkpoints` |
| **Prompt cache in RAM**: 16 GiB, or a quarter of the RAM if that is less | on | `--cache-ram` |
| **Runaway stop**: a reply that repeats one token 256 times ends as `length` | on | `--repeat-stop-tokens N` (0: off) |
| **MoE models larger than the VRAM**: every expert stays in RAM and the free VRAM caches the ones the conversation uses most | on | `--cpu-moe`, `--n-cpu-moe`, `-ot`, `--moe-cache-mib`, `-ngl` and `--fit off` keep your placement |
| **Draft head over 65,536 token ids** (Lamina's `--draft-vocab`) for dense models with an MTP block | on | `--spec-draft-vocab N` (0: all) |
| **Conversations parked on disk**: evicted prompt-cache states go to files and come back when a request continues them | off | `--cache-disk-dir DIR`, `--cache-disk-mib N` |
| **GPU clock lock** through NVML while the server works (needs root) | off | `--gpu-clocks MIN-MAX[/MEM]`, `--gpu-clocks-device`, `--gpu-clocks-hold` |
| **Few-column tensor-core kernels** for Q2_K and IQ3_XXS (and the types the fork already had) in verify windows of 3 or more tokens | on | none |

`--no-lamina-defaults` (or `LLAMA_ARG_LAMINA_DEFAULTS=0`) restores llama.cpp's own behaviour for all of them.

## Lamina's own Qwen engine

`third_party/lamina` is Lamina's source. A normal CUDA build (CUDA toolkit 13+, CMake 3.22, an RTX 30 series card or newer) builds it
beside llama-server, and `llama-server` then serves Qwen3.5 / 3.6 / 3.8 model files with it automatically (`--engine auto|llama|lamina`,
`-DLLAMA_LAMINA_ENGINE=OFF` leaves it out). Without them the build says so and llama.cpp's engine serves. See
[docs/lamina.md](docs/lamina.md#laminas-own-qwen-engine).

## What is not from Lamina

Lamina's other model engines (Flash-Next, Hy4-flash, Inkling 2), its multi-GPU expert tiers with adaptive swapping and two-stage prompts (both need several GPUs
to run or check), the retrained draft layer (a model file) and its Gyro-L quant types are not part of this fork; llama.cpp's own
graphs, scheduler and MoE cache do those jobs. [docs/lamina.md](docs/lamina.md) says what was ported, how it was measured and why
the rest was left out.

## Documentation

This fork:
- [docs/lamina.md](docs/lamina.md): the ported settings, measurements, and what was left out

llama.cpp:
- [llama-server](tools/server/README.md), [llama-cli](tools/cli/README.md), [llama-completion](tools/completion/README.md)
- [How to build](docs/build.md), [Docker](docs/docker.md), [Multi-GPU](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GBNF grammars](grammars/README.md), [Multimodal](docs/multimodal)

## Tests

```sh
cmake --build build --target test-prompt-lookup test-arg-parser test-backend-ops
build/bin/test-prompt-lookup
build/bin/test-arg-parser
build/bin/test-backend-ops test -o MUL_MAT -b CUDA0
```

## License and credits

MIT, as llama.cpp and Lamina.

- [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml) by Georgi Gerganov and
  contributors: everything not listed below.
- [Lamina](https://github.com/eddoursul/Lamina) by eddoursul (itself a fork of [Strata](https://github.com/Niko1221/Strata) by
  Niko1221): the prompt lookup drafter, the draft chain and its presets, the checkpoint and cache settings, the MoE expert placement
  and the few-column kernel approach.
- The libraries llama.cpp builds on: [cpp-httplib](https://github.com/yhirose/cpp-httplib),
  [stb](https://github.com/nothings/stb), [nlohmann/json](https://github.com/nlohmann/json),
  [miniaudio](https://github.com/mackron/miniaudio), [subprocess.h](https://github.com/sheredom/subprocess.h).
