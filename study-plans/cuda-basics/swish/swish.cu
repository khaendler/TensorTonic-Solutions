#include <cuda_runtime.h>
#include <math.h>

__global__ void swish_kernel(const float* input, float* output, int N) {
    // Write the float32 results into output; this kernel returns no value.
    size_t thid = blockIdx.x * blockDim.x + threadIdx.x;
    if (thid < N) {
        output[thid] = input[thid] / (1 + expf(-input[thid]));
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    swish_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}
