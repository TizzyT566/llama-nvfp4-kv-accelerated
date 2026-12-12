# NVFP4 FlashAttention on NVIDIA RTX 50 series

This fork is based on [llama.cpp at cbd157412](https://github.com/ggml-org/llama.cpp/commit/cbd1574123ad169b0cb8aaa6f0d477728418db36).
The [vLLM Qwen4 NVFP4 attention implementation](https://github.com/vllm-project/vllm/blob/46d586a3fd4a1cfbde1e340c85cb19b230c2d7de/vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py) served as a reference. The CUDA kernel runs inside ggml and requires no vLLM installation.

## Build on Windows x64

Use an x64 Visual Studio developer shell with MSVC, the Windows SDK, CMake 3.23 or newer, Ninja and a CUDA toolkit that supports `sm_120a`. The tested toolchain used MSVC 14.44, CUDA 13.5 and CMake 4.4. Make sure `cl`, `cmake`, `ninja` and `nvcc` are on PATH. The server build can download prebuilt UI assets.

Run these commands from the repository root.

```powershell
cmake --preset rtx50
cmake --build --preset rtx50 --parallel 8
.\build-rtx50\bin\llama-server.exe --list-devices
```

The preset builds Release binaries for AVX2 CPUs and SM 120a GPUs, with OpenSSL disabled. Keep the CUDA runtime and cuBLAS DLLs on PATH. Use local GGUF files for this configuration. For other build options see [the build guide](build.md).

## Run

Replace the example path with your local model. On systems with multiple GPUs select the device reported for the RTX 50 series card.

```powershell
.\build-rtx50\bin\llama-server.exe -m "models\model.gguf" --device CUDA0 -ngl 99 -fa on -ctk nvfp4 -ctv nvfp4 -c 4096 --host 127.0.0.1 --port 8080
```

The same cache flags work with `llama-cli`. For Qwen4 models with a large per-layer embedding table, `--override-tensor "per_layer_token_embd=CPU" --lazy-mode off` keeps the table in system RAM. Ensure the table fits in RAM. An embedded MTP head can optionally use `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-type-k nvfp4 --spec-draft-type-v nvfp4`. MTP consumes additional memory and can reduce throughput.

## Kernel selection

The server log should report FlashAttention enabled and both K and V in NVFP4. These settings select the cache format. To verify the actual kernel, look for `flash_attn_nvfp4_mma` in a CUDA profiler trace.

- Each 64 values use 36 bytes including four E4M3 scales. This saves 71.875% of the raw K/V storage compared with FP16. Total memory also includes weights, compute buffers and other model state.
- The native path supports head widths 64, 128 and 256 with query heads grouped in multiples of eight per KV head. It uses block-scaled FP4 Tensor Cores for QK, FP32 online softmax and FP16 Tensor Cores with FP32 accumulation for the value product.
- Short decode can pack queries inside the attention kernel. Prefill and long contexts use a separate packing pass. Multiple splits require a final reduction.
- Shape, alignment, context length and attention features affect dispatch. Other supported cases can use the packed vector kernel or an FP16 conversion fallback. Benchmark your own workloads.

## Check correctness

Run both commands on the intended GPU and confirm that the tests execute and pass.

```powershell
.\build-rtx50\bin\test-backend-ops.exe test -b CUDA0 -o FLASH_ATTN_EXT -p nvfp4
.\build-rtx50\bin\test-backend-ops.exe test -b CUDA0 -o "SET_ROWS,GET_ROWS,CPY" -p nvfp4
```

To compare FP16 and NVFP4 using 16 query heads and two KV heads of width 256, run the paired microbenchmarks.

```powershell
.\build-rtx50\bin\test-backend-ops.exe perf -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=256,hsv=256,nh=2,nr23=\[8,1\],kv=(512,nb=32|512,nb=1|4096,nb=1|8192,nb=1),'
```
