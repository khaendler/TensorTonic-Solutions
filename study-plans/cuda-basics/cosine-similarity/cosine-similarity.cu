#include <cuda_runtime.h>
#include <math.h>

__global__ void cosine_partials_kernel(const float* A, const float* B, float* scratch, int N) {
    __shared__ float sdot[256];
    __shared__ float sa[256];
    __shared__ float sb[256];

    size_t thid = threadIdx.x;
    float dot = 0.0f;
    float a2 = 0.0f;
    float b2 = 0.0f;

    for (size_t i = blockIdx.x * blockDim.x + thid; i < N; i += blockDim.x * gridDim.x) {
        float a = A[i];
        float b = B[i];

        dot += a * b;
        a2 += a * a;
        b2 += b * b;
    }
    sdot[thid] = dot;
    sa[thid] = a2;
    sb[thid] = b2;
    __syncthreads();

    for (size_t j = blockDim.x >> 1; j > 0; j >>= 1) {
        if (thid < j) {
            sdot[thid] += sdot[thid + j];
            sa[thid] += sa[thid + j];
            sb[thid] += sb[thid + j];
        }
        __syncthreads();
    }

    if (thid == 0) {
        atomicAdd(&scratch[0], sdot[0]);
        atomicAdd(&scratch[1], sa[0]);
        atomicAdd(&scratch[2], sb[0]);
    }
}

__global__ void cosine_finalize_kernel(const float* scratch, float* result) {
    float dot = scratch[0];
    float na = sqrtf(scratch[1]);
    float nb = sqrtf(scratch[2]);
    *result = dot / (na * nb);
}

extern "C" void solve(const float* A, const float* B, float* result, int N) {
    float* scratch;
    cudaMalloc(&scratch, 3 * sizeof(float));
    cudaMemset(scratch, 0, 3 * sizeof(float));

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;

    cosine_partials_kernel<<<blocks, threads>>>(A, B, scratch, N);
    cosine_finalize_kernel<<<1, 1>>>(scratch, result);

    cudaDeviceSynchronize();
    cudaFree(scratch);
}