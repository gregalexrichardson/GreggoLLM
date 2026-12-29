#include <cuda_fp16.h>

// Both replicas differentiate their local sum divided by the global token count.
// Accumulate in float so the reduction itself cannot overflow half precision.
__device__ float gradient(const half *a, const half *b, int i) {
    return __half2float(a[i]) + (b ? __half2float(b[i]) : 0.f);
}

__global__ void squared_norm(const half *a, const half *b, int n, float *partials) {
    float sum = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float g = gradient(a, b, i);
        sum += g * g;
    }
    for (int offset = 16; offset; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (threadIdx.x % 32 == 0)
        partials[blockIdx.x * 8 + threadIdx.x / 32] = sum;
}

__global__ void adam(const half *a, const half *b, int n, float *w, float *m, float *v,
                     half *model, float factor, float lr, float correction1, float correction2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gradient(a, b, i) * factor;
    float first = m[i] = .9f * m[i] + .1f * g;
    float second = v[i] = .999f * v[i] + .001f * g * g;
    float value = w[i] * (1.f - lr * .1f)
        - lr * (first * correction1) / (sqrtf(second * correction2) + 1.e-8f);
    w[i] = value;
    model[i] = __float2half(value);
}

extern "C" int norm_cuda(const half *a, const half *b, int n, float *partials, cudaStream_t stream) {
    squared_norm<<<1024, 256, 0, stream>>>(a, b, n, partials);
    return cudaGetLastError();
}

extern "C" int adam_cuda(const half *a, const half *b, int n, float *w, float *m, float *v,
                         half *model, float factor, float lr, float c1, float c2, cudaStream_t stream) {
    adam<<<(n + 255) / 256, 256, 0, stream>>>(a, b, n, w, m, v, model, factor, lr, c1, c2);
    return cudaGetLastError();
}
