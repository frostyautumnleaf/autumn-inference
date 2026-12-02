# Lamina's inference settings in llama.cpp

This branch ports what [Lamina](https://github.com/eddoursul/Lamina) (MIT; a fork of Strata) does to make inference fast
and that fits llama.cpp's architecture. Everything below is **on by default** in `llama-server`; an option given on the
command line always wins, and `--no-lamina-defaults` (`LLAMA_ARG_LAMINA_DEFAULTS=0`) turns the whole set off.

Lamina is a separate engine (hand-written CUDA engines for a few model families, its own server). It cannot be ported as
a whole into llama.cpp; this is the part that can, and what was left out is listed at the end.

## What is ported

| Lamina | llama.cpp here | Default |
| --- | --- | --- |
| Prompt lookup (`--spec-lookup 16`): where the text's last 16 tokens occurred before, up to 7 of the tokens that followed there are the step's drafts. Replaces a draft model's chain only when it offers at least as many tokens. | New speculative type `prompt-lookup` (`common/prompt-lookup.{h,cpp}`, Lamina's suffix drafter: a trigram index with undo, so a conversation's next request re-indexes only what changed). `--spec-lookup N` (0: off), `--spec-lookup-max N`. | on, 16 / 7 |
| The model's MTP block as the draft layer | The model's own MTP block, or an `mtp-*.gguf` beside the model file, is found without `--spec-type` (`--spec-auto`, `--no-spec-auto`). | on |
| `--spec-min-p`: drafts continue while their **joint** probability under the draft layer stays at the floor | `--spec-draft-p-min` compares the product of the chain's probabilities (`--no-spec-draft-p-min-joint` for each token alone) | joint |
| Presets by model kind: a dense model drafts up to 7 tokens at 0.3 (Qwen3.8-27B's preset), a MoE model up to 3 at 0.5 (Flash-Next's) | the same, unless `--spec-draft-n-max` / `--spec-draft-p-min` are given | on |
| 8-bit KV cache (`--kv int8` / `q8_0`) | `q8_0` K and V where the model's head sizes are 64, 128 or 256; a context that cannot be created with it falls back to f16 | on |
| Prompt chunks of 2,048+ tokens (`--prefill`) | `-ub 2048` | on |
| Checkpoints thinned geometrically back from the end of the conversation, the first kept (`--prompt-cache 16`) | the server's context checkpoints: 16 a slot, and past that the one whose neighbours are closest for its age is dropped (instead of the oldest) | on |
| Conversations parked in RAM, 16 GiB (`--conversation-cache-mib`) | `--cache-ram` 16 GiB, or a quarter of the RAM if that is less | on |
| `--repeat-stop-tokens 256` | a reply that repeats one token 256 times ends as `length` (`--repeat-stop-tokens N`, 0: off) | on |
| Experts in RAM, the free VRAM as a cache of the experts the conversation uses most | For a MoE model whose files do not fit beside a context: `--cpu-moe` and llama.cpp's MoE cache sized to the VRAM left once the context exists (not where `-ngl`, `-ot`, `--cpu-moe`, `--n-cpu-moe`, `--moe-cache-mib` or `--fit off` are given) | on |
| `--draft-vocab 65536`: the draft head scores the first N token ids only | `--spec-draft-vocab N` (the MTP head of Qwen3.5 / 3.6 / 3.8 computes the first N rows of the output matrix, the other tokens get a probability of 0) | 65,536 for dense models with an MTP block |
| Conversations parked on disk (`--conversation-spill-dir`) | `--cache-disk-dir DIR`, `--cache-disk-mib N`: a prompt-cache state the RAM limit evicts goes to a file (text prompts) and is read back when a request continues it | off, as in Lamina |
| GPU clock locks (a card's `clocks=MIN-MAX/MEM`, `--clocks-hold`) | `--gpu-clocks MIN-MAX[/MEM]`, `--gpu-clocks-device N`, `--gpu-clocks-hold S`: locked through NVML while the server works, released S seconds after the last request. Needs root | off, as in Lamina |
| Two-stage prompts (`--prompt-split L[,M]`, `--prompt-split-from N`, `--prompt-tiers N`): while one GPU runs a chunk's later layers, the other runs the next chunk's first | **On by default with 2+ GPUs** in both engines. llama.cpp's engine: prompt batches of 4 micro-batches (`-b` = 4 x `-ub`), which turns on its pipeline parallelism (every GPU works on a different micro-batch at once), the layers split by free VRAM; `--prompt-split L[,M]` puts the boundaries where you say (the layers from L on go to the second GPU, from M on to the third, the GPUs after the last boundary sharing the rest; `--tensor-split` still wins), `--prompt-split-from N` makes the micro-batch N/2 so that a prompt of N tokens or more is read as two halves, `--prompt-tiers` is taken and has no effect there (the layers run where they are); the boundaries were checked against llama.cpp's layer assignment in `test-arg-parser`. Lamina's Flash-Next engine: `--prompt-split` defaults to 26 of 48 layers (the same share of the model's layers) when `--device` names 2+ GPUs, and the three options are passed on; the other Lamina engine has no such option and drops them. (Lamina itself ships it off, its example configs leave it out, because its best layer depends on the GPUs and their links; here it is on, the layer is a guess to tune.) Written without a second GPU: **not measured**. It is off while the MoE cache is on (llama.cpp's pipeline does not work with it) | on with 2+ GPUs |
| Multi-GPU expert tiers (the main GPU holds the hottest experts, the tiers the next, all compute in the same layer) | **`--moe-cache-tier F`** (with the MoE cache on 2+ GPUs, default 0.5; 0: off): each GPU gives the share F of its cache budget to the *tier* of the previous GPU's layers. The misses that a full cache would not keep (the lowest CRF ones, half of them) are computed in the same layer, beside it, by the tier on the next GPU from a cache of its own (own LRFU, own slot map, filled from the host experts over its own link), and added to the main cache's output. Decode and verify windows only (up to 64 selected experts); layers with expert biases and large batches use the main cache alone. `LLAMA_MOE_CACHE_TIER_SELF=1` puts the tier on the GPU of its cache (a test mode: perplexity on Qwen3.6-35B-A3B with and without the tier is identical, 87.7042, with 7,463 misses sent to the tier and 2,381 tier hits). **The cross-GPU scheduling was not run: it needs 2+ GPUs; the speed is unknown** | on with 2+ GPUs and the MoE cache |
| Cache seeding: the GPUs' expert caches start from a ranking of the experts by use (the engine's built-in profile, or what earlier runs learned: `--expert-profile`, `--expert-profile-save`) | **`--moe-cache-profile FILE`** (default: one file per model in the cache directory, `none` turns it off): the cache counts which experts each layer routes to, writes the shares to the file every ten minutes and at exit (blended 1/2 with the profile it started from), and the next start fills its slots with the experts of the whole profile that rank highest (and the tier with the next ones), keeping 1/8 of the slots free for the conversation. Lamina's own built-in profiles are for Flash-Next and Inkling 2 (Lamina's engine uses them); for llama.cpp's models the profile is learned. Perplexity run twice on Qwen3.6-35B-A3B with a 2,500 MiB cache: hit rate 87.8% (empty start) -> 89.9% (seeded), perplexity unchanged | on with the MoE cache |
| The MoE cache over several GPUs | The auto MoE cache takes the free VRAM of all GPUs (split like the layers, as llama.cpp's cache is) and tries smaller sizes if a GPU cannot hold its share | on |
| Window kernels that decode each weight once for all of a verify window's tokens (`native_mma.cu`) | The few-column tensor-core MMQ of `ggml-cuda` (`mmq-few.cu`) gains **Q2_K** and **IQ3_XXS** decoders (it covered Q3_K..Q6_K, Q8_0, IQ3_S, IQ4_NL, IQ4_XS) | on (for 3+ / 5+ columns on NVIDIA Ampere and later) |

## Measured

RTX 5070 Ti (16 GB), greedy, 3 runs, 16K context, one request at a time; "before" is `--no-lamina-defaults`.
Edit: a Python file returned with a function renamed; think: an explanation; code: a function written from a short request.

| Model | | edit | think | code |
| --- | --- | --- | --- | --- |
| Qwen3.5-9B (MTP file, Q4) | before | 105 | 105 | 104 |
| | after | 351 | 119 | 142 |
| Qwen3.8-27B UD-Q2_K_XL (MTP block) | before | 60 | 60 | 60 |
| | after | 230 | 98 | 135 |
| Qwen3.8-27B GSQ-RCO IQ3_XXS (no MTP block) | before | 59 | 59 | 58 |
| | after | 120 | 58 | 58 |
| Qwen3.5-9B (MTP file), with `--draft-vocab` | after | 468 | 176 | 218 |
| Qwen3.6-35B-A3B UD-Q2_K_XL (no MTP block, fits in VRAM) | before | 189 | 189 | 189 |
| | after | 330 | 185 | 185 |
| the same with 6.5 GB for it (`--fit-target 8000`), layers by `--fit` | before | 79 | 61 | 61 |
| | after (MoE cache) | 140 | 106 | 107 |

Without matches, prompt lookup costs nothing measurable; the 8-bit KV cache costs about 2% of a fast model's tokens/s at a
short context and halves the cache. `ggml-cuda` kernel (4096 x 14336 product, microseconds, n = columns): Q2_K n=2..8
36 -> 25 (n=4), 40 -> 25 (n=8); IQ3_XXS n=8 63 -> 36.

The MTP + joint-probability chain, on Qwen3.8-27B UD-Q2_K_XL against llama.cpp's own MTP defaults (3 drafts): edit 134 -> 208
(prompt lookup), code 123 -> 126, think 107 -> 101 (within a run's noise).

Parked conversations (Qwen3.5-4B, a 4.4K-token conversation, the RAM cache holding one): written in 82 ms, read back in 79 ms;
the request then reads 4 tokens in 17 ms instead of 437 ms. `--draft-vocab 65536` on Qwen3.8-27B UD-Q2_K_XL: thinking 98 -> 111
tokens/s, code 134 -> 149. The clock lock could only be tested up to its refusal (the development PC's user is not root).

## Lamina's own Qwen engine

`third_party/lamina` is Lamina's source (MIT, `third_party/lamina/LICENSE`), unchanged. Lamina's engines are not code that can be
merged into llama.cpp's graphs, so it is built as the project it is, **as part of the normal CUDA build**, beside llama-server:

```sh
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j
```

It needs the CUDA toolkit 13.0 or newer, CMake 3.22 and an RTX 30 series card or newer; without a CUDA build or with an older
toolkit the configure says so and leaves it out (llama-server then keeps its own engine). `-DLLAMA_LAMINA_ENGINE=OFF` leaves it out
on purpose. Every `cmake --build` runs the nested build too (it is incremental: nothing is compiled when nothing changed), so an update of `third_party/lamina` reaches `lamina-server`. The first configure downloads the llama.cpp commit Lamina is built against (SHA-256 checked) into `build/lamina`; the
programs `lamina-server` and `lamina` land in `build/bin` beside `llama-server`.

`llama-server` then serves a Qwen3.5 / 3.6 / 3.8 model file with it, automatically (`--engine auto`, the default): it starts
`lamina-server` in its own place (`exec`), passing `-m`, `--host`, `--port`, `--api-key`, `--mmproj`, `-np`, `-c`, `-ctk`, `-ub` and
`--temp` as the options Lamina has for them (the log says "serving ... with Lamina's engine"). The model must be a local file (a `-hf`
model is not downloaded yet when the choice is made: download it first, or use `--engine lamina`). `--engine llama` keeps llama.cpp's engine. The options of llama.cpp that Lamina has an equivalent for are remapped: `-c` to
`--max-context`, `-ub` to `--prefill`, `-np` to `--parallel`, `-ctk`/`-ctv` (f16, q8_0) to `--kv`, `--repeat-penalty` to
`--repetition-penalty`, `-s` to `--seed`, `-a` to `--aliases`, `--reasoning-budget` to `--reasoning-budget-tokens`, `--ctx-checkpoints` to
`--prompt-cache`, `--cache-ram` to `--conversation-cache-mib`, `--cache-disk-dir` / `--cache-disk-mib` to `--conversation-spill-dir` /
`--conversation-spill-mib`, `--spec-draft-n-max` to `--drafts-per-step`, `--spec-draft-p-min` to `--spec-min-p`, `--spec-draft-vocab`
to `--draft-vocab`, `--spec-type none` to `--drafts-per-step 0`, `--sleep-idle-seconds` to `--idle-unload-s`, `--no-mmproj-offload` to
`--no-vision-gpu`, `--image-min/max-tokens` to `--vision-min/max-tokens`, `--log-file` to `--log`, and the ones named alike
(`-m`, `--host`, `--port`, `--api-key`, `--mmproj`, `--temp`, `--top-p`, `--top-k`, `--min-p`, the penalties, `--lora`,
`--lora-scaled`, `--chat-template-file`, `--offline`, `--cors-origins`, `--no-warmup`, `--repeat-stop-tokens`). **Flash-Next files with block-quantized hyper-connection matrices.** The engine serves the hyper-connection matrices in 8 bits (`--hc-q8`, on by default), from Q8_0, BF16, F16 or F32
files; a Q4_K_M-style file stores them in Q4_K and the engine stopped at its start (`hc q8: blk.0.hc_attn_down.weight has another shape or type (Q4_K)`, and the server started it
again). They are now widened block by block with the same dequantizers as above (Q4_0, Q5_0, Q5_1, Q3_K..Q6_K, IQ4_NL, IQ4_XS) and rounded to 8 bits as BF16 rows are.

**Speed in the log.** After each request, `lamina-server` prints llama.cpp's `print_timing` lines from the engine's own clock beside its "done"
line: `prompt eval time = ... ms / N tokens (... ms per token, ... tokens per second)`, `eval time = ... (... tokens per second)`, `total time`,
and `draft acceptance` where the engine drafts. The answers' `timings` object (`predicted_per_second`, `prompt_per_second`, ...) was already
llama.cpp's.

**The streaming speed fields.** A client written for llama.cpp that sends `"stream": true, "return_progress": true, "timings_per_token": true`
reads the same fields from `lamina-server`'s `/v1/chat/completions`: every streamed chunk of text (content, reasoning, tool calls) carries
`timings` (`cache_n`, `prompt_n`, `prompt_ms`, `prompt_per_token_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`, `predicted_per_token_ms`,
`predicted_per_second`) as they stand at that point, the progress chunks while the prompt is read carry `prompt_progress` (`total`, `cache`,
`processed`, `time_ms`) and `timings` too, and the last chunk has the request's own `timings` beside `usage`. Without `timings_per_token` only the
last chunk has them, as in llama.cpp. The stream is shaped as llama.cpp's is for a client like Autumn Natter (`stream_options.include_usage`, `return_progress`, `timings_per_token`): the first chunk has
`prompt_progress` at once (`total` the prompt's tokens, `cache`, `processed`, `time_ms` 0), the progress chunks follow as the engine reads, their `timings` count what has
been read so far (`prompt_n` is `processed - cache`, not the whole prompt), every text chunk has the live `timings`, and with `include_usage` the finish chunk is followed by a
chunk with `"choices": []`, the `usage` and the request's `timings`. All the numbers in these objects are integers where llama.cpp's are (`total`, `cache`, `processed`, `time_ms`,
`prompt_n`, `cache_n`, `predicted_n`) and floats in the `*_per_second` fields. Two differences: the progress chunks come at the engine's own beat while the prompt is read, not once per
micro-batch, and with `--parallel` (batch slots) the per-chunk timings are left out (the engine's status is one global line there).

**Flash-Next.** Qwen3.8-Flash-Next's engine (`qwen4exp`) has other options than the Qwen3.6 / 3.8-27B one: `--spec-draft-n-max N` becomes `--spec N+1`
(2 to 8), the KV cache pair becomes `--kv`: `f16`/`f16` fp16, `q8_0`/`q8_0` int8, `-ctk q8_0 -ctv q4_0` k8v4, `q4_0`/`q4_0` q4_0 (other pairs, such as bf16, are dropped and Lamina's fp16 stays), and `--draft-vocab`, `-np` and `--lora*`, which only the other engine has, are dropped. (Its first
start through this launcher failed with `lamina: unknown argument: --drafts-per-step`.)

**GPUs.** `--device` / `-dev` (with `--main-gpu`, the index in that list) becomes one `--gpu <PCI bus id>` for each card, the main one first
(Lamina's first `--gpu` runs the model, the others hold experts or layers): the bus id names the same card whatever order the CUDA runtime or
`nvidia-smi` numbers them in. Without `--device` Lamina picks (its own rule: the RTX 30 or newer with the most VRAM that drives no display).
`--tensor-split` and `--split-mode` are dropped. `--seed -1` (random in llama.cpp) is dropped: Lamina takes positive seeds only.

**CPUs.** `--cpu-range`, `--cpu-mask` (and their `-batch` forms) limit the whole process to those CPUs before `llama-server` is replaced
by `lamina-server` (`sched_setaffinity` on Linux, `SetProcessAffinityMask` on Windows, the first 64 CPUs); every thread of the engine
inherits the limit, Lamina's CPU pool takes its cores from the CPUs its process may run on, and its other threads (the host's, the CUDA
driver's, the auxiliary ones) stay in the set, so no other CPU is touched. If the limit cannot be set the start stops (`error: cannot
limit the process to the CPUs ...`) rather than run on the whole machine. `-t` (else `-tb`) becomes `--pool-workers`, the number of CPU
workers for the experts the GPUs do not hold. `--cpu-strict`, `--prio` and `--poll` need nothing more: the set is a limit, not a hint.
The limit was tested with a stand-in program (it ran on exactly the CPUs given); Lamina's pool was not run.

Every other option of llama.cpp is dropped, with its value: either Lamina's engine has no equivalent (`--slots`, `--cache-prompt`,
`--no-context-shift`, `-b`, `--n-predict`, `--spec-type ngram-mod`, a KV type other than f16 and q8_0, ...) or does it by itself (its web app
and `GET /props`, `--jinja`, flash attention, the placement over the GPUs: `-ngl`, `--fit*`, `--device`, `--split-mode`, `-lm`, the logging).
Nothing is an error: `--spec-type none` is `--drafts-per-step 0`, `draft-mtp` the engine's own. `--engine lamina` forces it (an error if it is not built); `--lamina-server PATH` names another program.
Written without building or running it: the launcher compiles with llama-server; the engine's own build and the options' mapping have
not been tried here.

## Not ported

- **Lamina's engines inside llama.cpp's graphs.** They are built beside it instead (above): the per-model CUDA engines with their
  CUDA-graph windows and host-memory spin hand-offs cannot be merged into llama.cpp's graphs and scheduler.
- **Multi-GPU expert tiers: the CPU-pool part and the prompt stages.** llama.cpp's MoE cache now has a GPU tier (above), but not Lamina's third
  compute site beside the GPUs (the CPU pool computing the experts no GPU holds *in the same layer as the GPUs*: llama.cpp's cache has its own `--moe-cache-cpu-share` for
  that, which the tier replaces in a graph that has one) or tiers of more than one GPU per layer (here one tier, on the next GPU); adaptive
  swaps by decayed counts are the cache's own LRFU, and Lamina's built-in expert profiles are for its own models.
- **The retrained draft layer.** It is a trained model file (Flash-Next's MTP layer), not code; llama.cpp has no graph for that
  model. The MTP blocks of Qwen3.5 / 3.6 / 3.8 files are used as they are.
- **Gyro-L's TQP5/6/7 types.** They are Agention's extension of the GGUF type ids (147-149), with a trellis codebook and
  their own dot-product kernels; there is no model file here to check a port against.
- **Lamina's CUDA kernels**, with the exception above. Most of them are llama.cpp's (`native_mmvq`, `mmvf`, `native_moe`,
  the router, rope and norm kernels are transcriptions of ggml-cuda at a pinned commit), written for Flash-Next's geometry
  (2,560 hidden, 512 experts / 10 used, head size 256, 12 query heads a KV head) and a bitwise contract; this fork's
  `gated_delta_net.cu`, `fwht.cu`, backend sampling and few-column MMQ already do what Lamina's `fused_gdn`, `kv_q4`,
  `sampler` and `native_mma` do, more generally.
- The sampled-draft pass chance (`draft_pass.hpp`, fitted to Lamina's own sampler), per-layer-embedding reads from the SSD,
  RAM-arena placement, tier sleep, the image encoder and Lamina's server extras (MCP, image generation).
