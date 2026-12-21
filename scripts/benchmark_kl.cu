// One block per token. BF16 input logits, stable fp32 log-softmax and KL.
__device__ float value(unsigned short x) {
    return __uint_as_float((unsigned)x << 16);
}

template<bool maximum>
__device__ float reduce(float x) {
    __shared__ float scratch[32];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    for (int offset = 16; offset; offset /= 2) {
        float y = __shfl_down_sync(0xffffffff, x, offset);
        x = maximum ? fmaxf(x, y) : x + y;
    }
    if (!lane) scratch[warp] = x;
    __syncthreads();
    x = lane < blockDim.x/32 ? scratch[lane] : (maximum ? -1.e30f : 0.f);
    __syncthreads();
    for (int offset = 16; offset; offset /= 2) {
        float y = __shfl_down_sync(0xffffffff, x, offset);
        x = maximum ? fmaxf(x, y) : x + y;
    }
    return __shfl_sync(0xffffffff, x, 0);
}

extern "C" __global__ void token_kl(const unsigned short *p, const unsigned short *q,
                                   const long long *targets, float *out, int width) {
    int token = blockIdx.x;
    p += token * width;
    q += token * width;
    float a = -1.e30f, b = -1.e30f;
    #pragma unroll 4
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        a = fmaxf(a, value(p[i]));
        b = fmaxf(b, value(q[i]));
    }
    a = reduce<true>(a);
    b = reduce<true>(b);
    float z = 0, w = 0;
    #pragma unroll 4
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        z += expf(value(p[i]) - a);
        w += expf(value(q[i]) - b);
    }
    z = logf(reduce<false>(z));
    w = logf(reduce<false>(w));
    float kl = 0;
    #pragma unroll 4
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float lp = (value(p[i]) - a) - z;
        float lq = (value(q[i]) - b) - w;
        kl += expf(lp) * (lp - lq);
    }
    kl = reduce<false>(kl);
    if (!threadIdx.x) {
        out[2*token] = kl;
        out[2*token+1] = targets ? w - (value(q[targets[token]]) - b) : 0.f;
    }
}
