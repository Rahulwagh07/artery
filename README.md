# artery

<div align="center">
  <img src="assets/artery.webp" alt="Particle visualization of the chaotic three-body problem in Newtonian gravity: three glowing red cores, thousands of massless test particles, tidal streams, and a gravitational-wave ripple" width="900">
</div>

A GPT-2 inference engine written from scratch in [Blood](https://github.com/anomalyco/blood).

It loads GPT-2 safetensors weights from Hugging Face, implements byte-level BPE tokenization, runs
the transformer decoder with a KV cache, and generates text via greedy decoding or temperature,
top-k, and top-p sampling. The CPU path uses pure Blood `f32x8` SIMD kernels. The GPU
path adds custom CUDA kernels (`cuda/kernels.cu`) and a small CUDA Driver API bridge
(`cuda/bridge.c`) for weight upload, the forward pass, KV-cache attention, and the LM head.

## Quick start

Requires Blood, and for GPU inference an NVIDIA driver with CUDA support.

```bash
export PATH="$HOME/.local/blood:$PATH"

# Only if models/gpt2/ is empty:
./scripts/download_model.sh

# Compile CUDA kernels to cuda/kernels.cubin (targets sm_75 by default; override with CUDA_ARCH):
./scripts/build_cuda.sh
blood build --release -o artery

# Uses the GPU, with CPU fallback:
./artery --prompt "The capital of France is" --max-tokens 16
```

`scripts/build_cuda.sh` looks for `nvcc` on `PATH`, in `/usr/local/cuda/bin`, or in a pip
`nvidia-cuda-nvcc` installation. If `nvcc` is unavailable, install a CUDA toolkit or the pip
package.

## Usage

```text
artery --prompt TEXT [options]

--model DIR        model directory (default: models/gpt2)
--prompt TEXT      prompt text (empty starts from the BOS/EOS token)
--max-tokens N     maximum new tokens (default: 32)
--temperature T    sampling temperature; 0 = greedy (default: 0)
--top-k K          keep only the K best tokens (0 = all)
--top-p P          nucleus sampling probability (default: 1.0)
--seed S           RNG seed for sampling (default: 42)
--ignore-eos       do not stop at the EOS token
--device DEVICE    auto, gpu, or cpu (default: auto)
--cubin PATH       CUDA kernel module (default: cuda/kernels.cubin)
--help             show help
```

Examples:

```bash
# Force CPU inference:
./artery --device cpu --prompt "The capital of France is" --max-tokens 16

# Force GPU inference (fails if CUDA is unavailable):
./artery --device gpu --prompt "The capital of France is" --max-tokens 16

# Sampling:
./artery \
  --prompt "In a shocking finding, scientists discovered a herd of unicorns living in" \
  --max-tokens 32 --temperature 0.7 --top-k 40 --top-p 0.9 --seed 42
```

Output:

```text
In a shocking finding, scientists discovered a herd of unicorns living in the same area of the city.

The scientists, who studied the herd, found that the unicorns had an average lifespan of around 10 years, which
```

## Tests

```bash
blood check
blood lint
blood test
```

Run `blood test` after downloading the model weights. The full-model tests load the GPT-2 weights
from `models/gpt2`, and the GPU test also requires CUDA and `cuda/kernels.cubin`.

## Performance

Measured on the same machine with GPT-2 small (124M), prompt `"The capital of France is"`,
200 generated tokens, single GTX 1650 (4 GB):

| Metric                                 |                CPU |                GPU |
| -------------------------------------- | -------------------: | -------------------: |
| Greedy decoding                        |            ~38 tok/s |    ~224 tok/s (5.9x) |
| Temperature + top-k + top-p sampling   |            ~32 tok/s |    ~100 tok/s (3.1x) |
| First-token compute after model load   |               ~91 ms |        ~19 ms (4.8x) |
| Model load                             |               ~3.3 s |               ~2.9 s |
| Time to first token from process start |               ~3.4 s |               ~2.9 s |

## Note

This project was built for experimentation and learning purposes.
