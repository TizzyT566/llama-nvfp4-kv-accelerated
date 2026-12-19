# llama.cpp • NVFP4 FlashAttention and CUDA Lightning Indexer for RTX 50 series

This fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) keeps keys and values packed in NVFP4 and uses Blackwell FP4 Tensor Cores for the query–key product on supported attention shapes. **The cache format is independent of the model weights.** You can use it with an IQ4_NL GGUF or a model that already has NVFP4 weights.

**The main benefit is capacity.** A block of 64 values occupies 36 bytes, including four scale bytes, compared with 128 bytes in FP16. That saves **71.875% of raw KV storage**. The overall VRAM reduction depends on weights, compute buffers and other model state.

On an RTX 5090, the NVFP4 kernel reduced attention latency by 20% in the tested prefill case and 10% at 8K decode. FP16 was faster at 512 and 4,096 tokens. [See all measurements](#benchmarks) before choosing a cache format.

[Quick start](#quick-start) · [How it works](#how-it-works) · [CUDA Lightning Indexer](#cuda-lightning-indexer) · [Tests](#tests) · [Benchmarks](#benchmarks) · [Troubleshooting](#troubleshooting)

## Quick start

The `rtx50` preset targets **Windows x64, AVX2 and CUDA SM 120a**. The tested machine used an RTX 5090 with 32 GB VRAM, an Intel Xeon E5-2699 v4, MSVC 14.44, CUDA 13.5 and CMake 4.4. Other RTX 50-series cards have different memory limits.

Open an x64 Visual Studio developer PowerShell with the Windows SDK, CMake 3.23 or newer, Ninja and a CUDA toolkit supporting `sm_120a`. From the repository root, run the following commands.

```powershell
cmake --preset rtx50
cmake --build --preset rtx50 --parallel 8
.\build-rtx50\bin\llama-server.exe --list-devices
```

The Release preset disables OpenSSL. Use a local GGUF file and keep the CUDA runtime and cuBLAS DLLs on PATH. The first build may download the prebuilt server UI.

Replace the model path and choose the CUDA device shown for your card.

```powershell
.\build-rtx50\bin\llama-server.exe -m ".\models\model.gguf" --device CUDA0 -ngl 99 -c 4096 -fa on -ctk nvfp4 -ctv nvfp4 --host 127.0.0.1 --port 8080
```

Open [the local server](http://127.0.0.1:8080) or use its [HTTP API](tools/server/README.md). The same cache flags work with `llama-cli`.

| Flag | Purpose |
| --- | --- |
| `-fa on` | Enable FlashAttention |
| `-ctk nvfp4` | Store keys in NVFP4 |
| `-ctv nvfp4` | Store values in NVFP4 |

Check the startup log for FlashAttention enabled and `K (nvfp4)` and `V (nvfp4)` on the main attention cache. The log confirms storage. To verify native FP4 execution for a particular workload, look for `flash_attn_nvfp4_mma` in a CUDA profiler trace.

## How it works

The [CUDA kernel](ggml/src/ggml-cuda/fattn-nvfp4.cu) processes tiles of 16 key positions across eight query heads sharing a KV head. It supports dense attention and Qwen4 sparse row lists.

| Stage | Computation |
| --- | --- |
| Query packing | Four residual FP4 fragments approximate each query, limiting rounding error |
| Query × key | Native block-scaled E2M1 FP4 Tensor Core operations with E4M3 scales and FP32 accumulation |
| Softmax | Online FP32 maximum and sum, without materializing the full attention matrix |
| Probabilities × value | Unpack NVFP4 values into registers and use FP16 Tensor Cores with FP32 accumulation |
| Output | Combine partial results when the context is split across blocks |

The attention kernel fuses scoring, softmax and the value product. Eligible single-token decode up to 4,096 keys also packs queries inside the kernel. Prefill and longer contexts use a separate query-packing pass.

The native path requires matching 64, 128 or 256 channel heads, a multiple of eight query heads per KV head, and a key count divisible by 16. Layout, mask and bias restrictions also apply. Dense single-token decode with 64 or 128 channels and fewer than 8,192 keys uses the vector path when available. The [dispatcher](ggml/src/ggml-cuda/fattn.cu) can select a packed vector kernel or an FP16 conversion fallback for other supported cases.

On the RTX 5090, CUDA traces confirmed the native kernel during Qwen4 generation. Disassembly of the SM 120a build showed `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` for the query–key product and `HMMA.16816.F32` for the value product.

### CUDA Lightning Indexer

[DeepSeek V4.1](src/models/deepseek41.cpp) uses `LIGHTNING_INDEXER` to score compressed cache rows before selecting the top rows for sparse attention. The [CUDA indexer](ggml/src/ggml-cuda/lightning-indexer.cu) reads packed NVFP4 keys directly from those rows, including keys that start after 512 values. This keeps scoring on the GPU without unpacking the entire cache into a separate buffer.

Use the same `-fa on -ctk nvfp4 -ctv nvfp4` flags and leave sparse attention enabled (the default). The fused indexer runs when compressed rows are visible and the mask is FP16. CUDA supports 128 channels per index head with 4, 16, 32 or 64 heads. The indexer unpacks keys inside the kernel to FP16 for matrix operations or FP32 for the vector and tiled paths.

### Muse Glimmer 1.5 vision on Blackwell

The CUDA backend can run the vision encoder's MXFP8 projections directly on Blackwell with CUDA 12.8 or newer and a compatible cuBLASLt library. Use the GGUF projector that stores E4M3 weights and E8M0 block scales. No launch flag is needed.

For each eligible projection the backend packs the existing weight scales into cuBLASLt tiles, quantizes each group of 32 activations to E4M3 with a shared E8M0 scale and accumulates in FP32. The normal FP16 decode path remains available when the device, tensor layout or cuBLASLt algorithm does not support the fused operation. This only affects the vision encoder.

Activation rounding can change image embeddings and generated answers. To compare with the FP16 path in PowerShell, set `$env:GGML_CUDA_DISABLE_MXFP8 = '1'` before starting the process. Set it to `'0'` to restore automatic selection. Debug logs include `native MXFP8` when the backend issues these operations or records them in a CUDA graph.

To check both paths, run the following command with each setting.

```powershell
.\build-rtx50\bin\test-backend-ops.exe test -b CUDA0 -o MUL_MAT_MXFP8,ggml_internal_mxfp8_to_f16
```

## Tests

Before this upstream update, the Windows Release build at `a9756bbf0` passed **56 supported CUDA backend cases** on the RTX 5090. The [attention and indexer cases](tests/test-backend-ops/attention.cpp) and [cache tests](tests/test-backend-ops/other.cpp) cover packed cache reads and writes, per-group scales, masked keys, partial query tiles, sparse rows, split reductions and an unpadded fallback. The 11 indexer cases cover all four head counts and include three tests with 4,097 strided keys and 1, 32 or 128 query tokens.

| Test group | Result |
| --- | ---: |
| `FLASH_ATTN_EXT` | 15/15 |
| `LIGHTNING_INDEXER` | 11/11 |
| `SET_ROWS`, `GET_ROWS`, `CPY` | 30/30 |

```powershell
.\build-rtx50\bin\test-backend-ops.exe test -b CUDA0 -o FLASH_ATTN_EXT -p nvfp4
.\build-rtx50\bin\test-backend-ops.exe test -b CUDA0 -o LIGHTNING_INDEXER -p 'type_K=nvfp4'
.\build-rtx50\bin\test-backend-ops.exe test -b CUDA0 -o "SET_ROWS,GET_ROWS,CPY" -p nvfp4
```

Check the printed device name and executed test counts. Unsupported variants may be skipped. A separate InternVL3.5-1B text-generation smoke test offloaded all 29 layers and generated a correct short answer with NVFP4 K and V. These checks do not establish model quality or long-context retrieval accuracy.

## Benchmarks

### Attention latency

Median microseconds per `FLASH_ATTN_EXT` operation across three benchmark runs on the RTX 5090. **Lower is better.** Each case used 16 query heads, two KV heads, 256 channels per head and a mask. The weights of a language model are outside this measurement.

| Operation | KV tokens | Query tokens | FP16 µs | NVFP4 µs | NVFP4 latency change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 512 | 32 | 20.71 | **16.56** | −20.0% |
| Decode | 512 | 1 | **15.56** | 18.86 | +21.2% |
| Decode | 4,096 | 1 | **11.47** | 13.06 | +13.9% |
| Decode | 8,192 | 1 | 13.62 | **12.20** | −10.4% |

Run the paired benchmark three times and take the median of the `us/run` values for each shape and cache type.

```powershell
$cases = 'hsk=256,hsv=256,nh=2,nr23=\[8,1\],kv=(512,nb=32|512,nb=1|4096,nb=1|8192,nb=1),'
1..3 | ForEach-Object {
    .\build-rtx50\bin\test-backend-ops.exe perf -b CUDA0 -o FLASH_ATTN_EXT -p $cases
}
```

### Qwen4 35B A3B server throughput

Both models fit with **1,048,576 context slots allocated**. Each measured request used a **145-token prompt and 128 generated tokens**. These are short-request results. A full million-token prompt was never evaluated.

The table reports median generation throughput over three requests after a short warmup. Higher is better. All rows used NVFP4 caches, so this comparison measures the effect of model selection and speculative decoding. It does not measure whole-model speedup over an FP16 cache.

| GGUF weights | MTP | Generation (tokens/s) | CUDA model buffer | KV buffers including indexer |
| --- | --- | ---: | ---: | ---: |
| Unsloth UD-IQ4_NL | Off | **99.72** | 19,732 MiB | 7,200 MiB |
| NVFP4-MTP-MID-HIGH | Off | 94.20 | 19,709 MiB | 7,200 MiB |
| Unsloth UD-IQ4_NL | Two draft tokens | 92.66 | 20,299 MiB | 7,920 MiB |

The buffer columns exclude compute scratch space and other allocations. The tests used the same CUDA implementation as this fork in a build that also included SM 86. The clean `rtx50` build was verified separately with the correctness suite and smoke test above.

<details>
<summary>Reproduce the server benchmark</summary>

The test host had 512 GiB of system RAM. The per-layer token embedding table and vision projector stayed on CPU. The requests used text only. Start with a smaller context if memory is limited. For a split GGUF, put both shards together and pass the first one.

```powershell
$model = '.\models\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf'
$serverArgs = @(
    '--model', $model, '--device', 'CUDA0', '-ngl', '999',
    '--host', '127.0.0.1', '--port', '8080', '--jinja',
    '--parallel', '1', '--no-kv-unified', '--ctx-size', '1048576',
    '--batch-size', '4096', '--ubatch-size', '128',
    '--cache-prompt', '--ctx-checkpoints', '32',
    '--load-mode', 'none', '--lazy-mode', 'off',
    '--override-tensor', 'per_layer_token_embd=CPU',
    '--mmproj', '.\models\mmproj-F32.gguf', '--mmproj-device', 'none',
    '--image-min-tokens', '2048', '--image-max-tokens', '8192',
    '-fa', 'on', '-ctk', 'nvfp4', '-ctv', 'nvfp4'
)
.\build-rtx50\bin\llama-server.exe @serverArgs
```

To compare weights, change `$model` to the path of `Qwen4-35B-A3B-NVFP4-MTP-MID-HIGH.gguf` before constructing `$serverArgs`. To test the embedded MTP head on IQ4_NL, append the following options before starting the server.

```powershell
$serverArgs += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', '2',
    '--spec-draft-type-k', 'nvfp4', '--spec-draft-type-v', 'nvfp4',
    '--spec-draft-device', 'CUDA0')
```

Run the requests from a second PowerShell window. The endpoint reports generation speed separately from prompt processing.

```powershell
function Invoke-LocalCompletion([string]$Text, [int]$Count) {
    $body = @{
        prompt = $Text
        n_predict = $Count
        temperature = 0
        cache_prompt = $false
        ignore_eos = $true
    } | ConvertTo-Json
    Invoke-RestMethod -Uri 'http://127.0.0.1:8080/completion' -Method Post -ContentType 'application/json' -Body $body
}
$null = Invoke-LocalCompletion 'The capital of France is' 12
$text = 'Continue this list of positive integers in ascending order. ' + ((1..36) -join ', ') + ','
$rates = 1..3 | ForEach-Object { (Invoke-LocalCompletion $text 128).timings.predicted_per_second }
$rates | Sort-Object | Select-Object -Index 1
```

The counting prompt is highly predictable. MTP accepted 83 of 86 draft tokens per measured request, yet generation was slower. About 1,530 MiB of VRAM remained after the MTP run with the server loaded. Acceptance and memory headroom vary by workload. See [speculative decoding](docs/speculative.md) for additional settings.

</details>

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| CUDA reports an unsupported architecture | Confirm `nvcc` supports `sm_120a` and the selected GPU is an RTX 50-series device. |
| The server cannot find a CUDA DLL | Add the CUDA runtime and cuBLAS directories to PATH and reopen the shell. |
| NVFP4 is missing from compiled cache pairs | Configure a fresh build directory or include `nvfp4-nvfp4` in `GGML_CUDA_FA_QUANTS`. |
| A profiler shows the vector kernel | Check the head dimensions, GQA ratio, context length and mask against the dispatch conditions above. |
| The server runs out of VRAM | Reduce `--ctx-size`, disable speculative decoding or reduce `--ubatch-size`. Check the actual context size in the startup log. |

## Project and license

Based on [ggml-org/llama.cpp at f863e4313](https://github.com/ggml-org/llama.cpp/commit/f863e4313525bee97d44bd79749cb347f129d511). The [vLLM Qwen4 NVFP4 implementation](https://github.com/vllm-project/vllm/blob/46d586a3fd4a1cfbde1e340c85cb19b230c2d7de/vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py) served as a reference. This implementation runs inside ggml without a vLLM dependency.

[RTX 50 build guide](docs/nvfp4-rtx50.md) · [General build options](docs/build.md) · [Server API](tools/server/README.md) · [MIT license](LICENSE)
