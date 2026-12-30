extern "C" {

__device__ __forceinline__ float warp_reduce_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float gelu_new(float x) {
    const float sqrt_two_over_pi = 0.7978845608028654f;
    const float cubic_coefficient = 0.044715f;
    float inner = sqrt_two_over_pi * (x + cubic_coefficient * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__global__ void embed_kernel(
    const float* token_embeddings,
    const float* position_embeddings,
    float* hidden,
    int token_id,
    int position,
    int embedding_size
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < embedding_size) {
        hidden[index] =
            token_embeddings[(size_t)token_id * embedding_size + index] +
            position_embeddings[(size_t)position * embedding_size + index];
    }
}

__global__ void layernorm_kernel(
    const float* source,
    const float* gamma,
    const float* beta,
    float* destination,
    int size,
    float epsilon
) {
    __shared__ float warp_sums[8];
    int thread_index = threadIdx.x;
    int lane_index = thread_index & 31;
    int warp_index = thread_index >> 5;

    float local_sum = 0.0f;
    for (int index = thread_index; index < size; index += blockDim.x) {
        local_sum += source[index];
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane_index == 0) {
        warp_sums[warp_index] = local_sum;
    }
    __syncthreads();

    if (warp_index == 0) {
        float total = lane_index < 8 ? warp_sums[lane_index] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane_index == 0) {
            warp_sums[0] = total;
        }
    }
    __syncthreads();

    float mean = warp_sums[0] / (float)size;

    float local_variance_sum = 0.0f;
    for (int index = thread_index; index < size; index += blockDim.x) {
        float difference = source[index] - mean;
        local_variance_sum += difference * difference;
    }
    local_variance_sum = warp_reduce_sum(local_variance_sum);
    __syncthreads();
    if (lane_index == 0) {
        warp_sums[warp_index] = local_variance_sum;
    }
    __syncthreads();

    if (warp_index == 0) {
        float total = lane_index < 8 ? warp_sums[lane_index] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane_index == 0) {
            warp_sums[0] = total;
        }
    }
    __syncthreads();

    float variance = warp_sums[0] / (float)size;
    float inverse_std = rsqrtf(variance + epsilon);
    for (int index = thread_index; index < size; index += blockDim.x) {
        destination[index] = (source[index] - mean) * inverse_std * gamma[index] + beta[index];
    }
}

// y = x @ W + bias, with W row-major [input_size, output_size] (Hugging Face Conv1D layout).
// Each block computes 32 output columns. The 8 warps split the reduction over input_size.
__global__ void gemv_kernel(
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    int input_size,
    int output_size,
    int accumulate,
    int apply_gelu
) {
    __shared__ float partial_sums[8][32];
    int lane_index = threadIdx.x;
    int warp_index = threadIdx.y;
    int output_index = blockIdx.x * 32 + lane_index;

    float partial_sum = 0.0f;
    if (output_index < output_size) {
        for (int input_index = warp_index; input_index < input_size; input_index += 8) {
            partial_sum = fmaf(
                x[input_index],
                weight[(size_t)input_index * output_size + output_index],
                partial_sum
            );
        }
    }
    partial_sums[warp_index][lane_index] = partial_sum;
    __syncthreads();

    if (warp_index == 0 && output_index < output_size) {
        float total = 0.0f;
        #pragma unroll
        for (int reduction_index = 0; reduction_index < 8; ++reduction_index) {
            total += partial_sums[reduction_index][lane_index];
        }
        total += bias[output_index];
        if (accumulate) {
            total += y[output_index];
        }
        if (apply_gelu) {
            total = gelu_new(total);
        }
        y[output_index] = total;
    }
}

// Tied LM head: logits[token] = dot(final_norm, token_embeddings[token]).
// One warp computes one vocabulary row, so each load is coalesced.
__global__ void lm_head_kernel(
    const float* x,
    const float* token_embeddings,
    float* logits,
    int embedding_size,
    int vocabulary_size
) {
    int warp_index = threadIdx.x >> 5;
    int lane_index = threadIdx.x & 31;
    int warps_per_block = blockDim.x >> 5;
    int token_index = blockIdx.x * warps_per_block + warp_index;
    if (token_index >= vocabulary_size) {
        return;
    }

    const float* embedding_row = token_embeddings + (size_t)token_index * embedding_size;
    float partial_sum = 0.0f;
    for (int index = lane_index; index < embedding_size; index += 32) {
        partial_sum = fmaf(x[index], embedding_row[index], partial_sum);
    }
    partial_sum = warp_reduce_sum(partial_sum);
    if (lane_index == 0) {
        logits[token_index] = partial_sum;
    }
}

// Single-token causal attention with a KV cache. One warp (32 threads) per head.
// Shared memory holds `position + 1` attention scores for the head.
__global__ void attention_kernel(
    const float* query_key_value,
    const float* keys,
    const float* values,
    float* attention_output,
    int layer_index,
    int position,
    int embedding_size,
    int max_positions,
    int head_count,
    int head_size,
    float scale
) {
    extern __shared__ float attention_scores[];

    int head_index = blockIdx.x;
    int lane_index = threadIdx.x;
    if (head_index >= head_count) {
        return;
    }

    size_t layer_cache_elements = (size_t)layer_index * max_positions * embedding_size;
    const float* layer_keys = keys + layer_cache_elements;
    const float* layer_values = values + layer_cache_elements;
    size_t current_position_offset = (size_t)position * embedding_size;
    int head_offset = head_index * head_size;

    const float* query = query_key_value + head_offset;
    const float* new_key = query_key_value + embedding_size + head_offset;
    const float* new_value = query_key_value + 2 * embedding_size + head_offset;

    float* current_key = (float*)(layer_keys + current_position_offset + head_offset);
    float* current_value = (float*)(layer_values + current_position_offset + head_offset);
    for (int index = lane_index; index < head_size; index += 32) {
        current_key[index] = new_key[index];
        current_value[index] = new_value[index];
    }
    __syncwarp();

    for (int past_position = 0; past_position <= position; ++past_position) {
        const float* past_key =
            layer_keys + (size_t)past_position * embedding_size + head_offset;
        float partial_dot = 0.0f;
        for (int index = lane_index; index < head_size; index += 32) {
            partial_dot = fmaf(query[index], past_key[index], partial_dot);
        }
        float score = warp_reduce_sum(partial_dot);
        if (lane_index == 0) {
            attention_scores[past_position] = score * scale;
        }
    }
    __syncwarp();

    float local_maximum = -3.402823466e+38f;
    for (int past_position = lane_index; past_position <= position; past_position += 32) {
        local_maximum = fmaxf(local_maximum, attention_scores[past_position]);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_maximum = fmaxf(
            local_maximum,
            __shfl_xor_sync(0xffffffffu, local_maximum, offset)
        );
    }

    float local_sum = 0.0f;
    for (int past_position = lane_index; past_position <= position; past_position += 32) {
        float weight = expf(attention_scores[past_position] - local_maximum);
        attention_scores[past_position] = weight;
        local_sum += weight;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
    }
    float inverse_sum = 1.0f / local_sum;
    for (int past_position = lane_index; past_position <= position; past_position += 32) {
        attention_scores[past_position] *= inverse_sum;
    }
    __syncwarp();

    for (int index = lane_index; index < head_size; index += 32) {
        float accumulated_value = 0.0f;
        for (int past_position = 0; past_position <= position; ++past_position) {
            accumulated_value = fmaf(
                attention_scores[past_position],
                layer_values[(size_t)past_position * embedding_size + head_offset + index],
                accumulated_value
            );
        }
        attention_output[head_offset + index] = accumulated_value;
    }
}

}  // extern "C"
