#include <cuda_runtime.h>

__global__ void mean_variance_kernel(const float* input, float* mean_out, float* var_out, int N) {
    __shared__ float s_sum[256];
    __shared__ float s_sq[256];
    
    size_t thid = threadIdx.x;
    size_t i = threadIdx.x + blockDim.x * blockIdx.x;
    
    float v = (i < N) ? input[i] : 0.0f; 
    s_sum[thid] = v;
    s_sq[thid] = v * v;
    __syncthreads();

    for (size_t j = blockDim.x >> 1; j > 0; j >>= 1) {
        if (thid < j) {
            s_sum[thid] += s_sum[thid + j];
            s_sq[thid] += s_sq[thid + j];
        }
        __syncthreads();
    }

    if (thid == 0) {
        atomicAdd(mean_out, s_sum[thid]);
        atomicAdd(var_out, s_sq[thid]);
    }
}

__global__ void finalize_kernel(float* mean_out, float* var_out, int N) {
    float mean = *mean_out / N;
    *mean_out = mean;
    *var_out = (*var_out / N) - powf(mean, 2);
}


extern "C" void solve(const float* input, float* mean_out, float* var_out, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(mean_out, 0, sizeof(float));
    cudaMemset(var_out, 0, sizeof(float));
    mean_variance_kernel<<<blocks, threads>>>(input, mean_out, var_out, N);
    finalize_kernel<<<1, 1>>>(mean_out, var_out, N);
    cudaDeviceSynchronize();
}
