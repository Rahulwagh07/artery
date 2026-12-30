#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "$script_dir/.." && pwd)"
source_file="$project_dir/cuda/kernels.cu"
output_file="$project_dir/cuda/kernels.cubin"
cuda_arch="${CUDA_ARCH:-sm_75}"

find_nvcc() {
    if command -v nvcc >/dev/null 2>&1; then
        command -v nvcc
        return 0
    fi
    if [ -x /usr/local/cuda/bin/nvcc ]; then
        echo /usr/local/cuda/bin/nvcc
        return 0
    fi
    local candidate
    for candidate in "$HOME"/.local/lib/python*/site-packages/nvidia/cu*/bin/nvcc; do
        if [ -x "$candidate" ]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

nvcc_path="$(find_nvcc || true)"
if [ -z "$nvcc_path" ]; then
    echo "error: nvcc not found" >&2
    echo "install CUDA toolkit or run: python3 -m pip install --user nvidia-cuda-nvcc" >&2
    exit 1
fi

echo "Compiling $source_file -> $output_file ($cuda_arch)"
"$nvcc_path" -O3 -arch="$cuda_arch" -cubin "$source_file" -o "$output_file"
echo "Built $output_file"
