// bf16 layers on a card without bf16 (the V100, sm_70): the kernels behind thaumaturge.bf16.
//
// The idea is examples/bf16-on-volta's mm_bf16_rowcol (read its README first): bf16 has 8 bits of precision and fp16
// has 11, so every bf16 number fits in fp16 exactly once it's moved into fp16's range by a power of two. Each row of
// the input and each column of the weights gets its own move; the tensor cores multiply in fp16 and add in fp32, and
// each answer is moved back once, at the end.
//
// The weights are moved once, when the layer is made, and kept that way: fp16, already in fp16's range, which is
// exact and takes the same 16 bits as bf16. So a call only moves its input, and the weights go to the tensor cores
// as they are.
//
// For a layer, y = x W^T + bias:
//   x   M x K bf16, row-major (M tokens, any number of them)
//   W   K x N fp16, row-major: the weight turned on its side and moved, column n by 2^-sw[n], once
//   y   M x N bf16 (rounded to nearest, ties to even), the bias (fp32, or none) added before rounding
// K must be a multiple of 32 and N of 128; the layer works anything else out the slow way.
//
// Two ways, picked by the number of tokens:
//   linear_few + finish_few   a few tokens (writing a reply, one token at a time): reading the weights is all the
//                             work, so it's spread over the whole card, each block a slice of K, summed in fp32; the
//                             slices' sums are added in a fixed order afterwards, so a call gives the same answer
//                             bit for bit every time.
//   linear_many               many tokens: the tensor cores, 128 x 128 of y per block, reading the next step of K
//                             from memory while the tensor cores work on this one. When that makes too few blocks
//                             to fill the card (17 to a few hundred tokens), K is split among more blocks too, and
//                             finish_few adds their sums in a fixed order, as for a few tokens.

#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

typedef unsigned short bf16;

#define PAD 8

__device__ __forceinline__ float bf16_to_f32(unsigned int b) { return __uint_as_float(b << 16); }

// fp32 -> bf16 bits, rounded to nearest with ties to even; NaN stays NaN.
__device__ __forceinline__ bf16 f32_to_bf16(float f)
{
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return (bf16)((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (bf16)(u >> 16);
}

__device__ __forceinline__ float pow2(int e) { return __int_as_float((e + 127) << 23); }   // e in -126..127

__device__ __forceinline__ int warp_max(int v)
{
    for (int o = 16; o > 0; o /= 2) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// The power of two that puts a largest number with these bits (sign left off) in [2^14, 2^15).
__device__ __forceinline__ int shift_for(int bits) { return max(bits >> 7, 1) - 127 - 14; }

// One block per row of X (rows x cols): that row's shift into s[row]. Infinity and NaN are left out of the largest.
extern "C" __global__ void shifts_rows(const bf16* X, int* s, int rows, int cols)
{
    __shared__ int most[32];
    int row = blockIdx.x, m = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        int b = X[(size_t)row * cols + c] & 0x7fff;
        if (b < 0x7f80) m = max(m, b);
    }
    m = warp_max(m);
    if (threadIdx.x % 32 == 0) most[threadIdx.x / 32] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        m = threadIdx.x < blockDim.x / 32 ? most[threadIdx.x] : 0;
        m = warp_max(m);
        if (threadIdx.x == 0) s[row] = shift_for(m);
    }
}

// 16 bf16 numbers moved down by f1 * f2 (all of them alike, or each its own) and written as fp16.
__device__ __forceinline__ void put_moved(half* dst, const uint4& p, const uint4& q, const float* f1, const float* f2,
                                          int each)
{
    unsigned int w[8] = {p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w};
    __align__(16) half h[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int a = each ? 2 * i : 0, b = each ? 2 * i + 1 : 0;
        h[2 * i] = __float2half_rn(bf16_to_f32(w[i] & 0xffff) * f1[a] * f2[a]);
        h[2 * i + 1] = __float2half_rn(bf16_to_f32(w[i] >> 16) * f1[b] * f2[b]);
    }
    ((uint4*)dst)[0] = ((uint4*)h)[0];
    ((uint4*)dst)[1] = ((uint4*)h)[1];
}

// Move factors 2^-s as two halves, each inside fp32's normal numbers (s runs from -113 to 140).
__device__ __forceinline__ void down(int s, float& f1, float& f2) { f1 = pow2(-s / 2); f2 = pow2(-s - (-s / 2)); }

// The answer moved back by 2^sum (sum runs from -280 to 226): two halves again. Below 2^-252 fp32 holds 0 anyway.
__device__ __forceinline__ float back(float v, int sum)
{
    int e1 = sum / 2, e2 = sum - e1;
    return v * pow2(max(e1, -126)) * pow2(min(max(e2, -126), 127));
}

// ------------------------------------------------------------------------------------------------------ a few tokens
#define FEW 16            // the most tokens linear_few takes
#define SLICE 64          // rows of K per block

// grid (N / 1024, ceil(K / SLICE)), 256 threads, each thread 4 columns of y for every token, over one slice of K.
// part[slice][m][n]: that slice's sum, still moved.
extern "C" __global__ void linear_few(const bf16* X, const half* W, const int* sx, float* part, int M, int N, int K)
{
    __shared__ float xs[FEW][SLICE];
    int t = threadIdx.x, k0 = blockIdx.y * SLICE, n = blockIdx.x * 1024 + t * 4;
    for (int i = t; i < FEW * SLICE; i += 256) {
        int m = i / SLICE, kk = i % SLICE;
        float v = 0.0f;
        if (m < M && k0 + kk < K) {
            float f1, f2;
            down(sx[m], f1, f2);
            v = bf16_to_f32(X[(size_t)m * K + k0 + kk]) * f1 * f2;
        }
        xs[m][kk] = v;
    }
    __syncthreads();
    if (n >= N) return;
    float acc[FEW][4];
    #pragma unroll
    for (int m = 0; m < FEW; m++)
        #pragma unroll
        for (int c = 0; c < 4; c++) acc[m][c] = 0.0f;
    int kend = min(SLICE, K - k0);
    #pragma unroll 8
    for (int kk = 0; kk < kend; kk++) {
        uint2 raw = *(const uint2*)(W + (size_t)(k0 + kk) * N + n);
        float2 w01 = __half22float2(*(half2*)&raw.x), w23 = __half22float2(*(half2*)&raw.y);
        #pragma unroll
        for (int m = 0; m < FEW; m++) {
            if (m < M) {
                float x = xs[m][kk];
                acc[m][0] = fmaf(x, w01.x, acc[m][0]);
                acc[m][1] = fmaf(x, w01.y, acc[m][1]);
                acc[m][2] = fmaf(x, w23.x, acc[m][2]);
                acc[m][3] = fmaf(x, w23.y, acc[m][3]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < FEW; m++)
        if (m < M)
            *(float4*)(part + ((size_t)blockIdx.y * M + m) * N + n) = make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
}

// One thread per answer: the slices' sums added in order, moved back, the bias, rounded to bf16.
extern "C" __global__ void finish_few(const float* part, int slices, const int* sx, const int* sw, const float* bias,
                                      bf16* Y, int M, int N)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * N) return;
    int m = i / N, n = i % N;
    float v = 0.0f;
    for (int s = 0; s < slices; s++) v += part[((size_t)s * M + m) * N + n];
    v = back(v, sx[m] + sw[n]);
    if (bias) v += bias[n];
    Y[i] = f32_to_bf16(v);
}

// ----------------------------------------------------------------------------------------------------- many tokens
#define TM 128
#define TN 128
#define TK 32

// 256 threads (8 warps, 2 down x 4 across, each 64 x 32 of y); grid (N / 128, ceil(M / 128), splits).
// Block z takes rows [z * kper, (z + 1) * kper) of K. With one split it writes y; with more, part[z][m][n] (its sum,
// still moved) for finish_few.
extern "C" __global__ void __launch_bounds__(256) linear_many(const bf16* X, const half* W, const int* sx,
                                                              const int* sw, const float* bias, bf16* Y,
                                                              float* part, int M, int N, int K, int kper)
{
    __shared__ __align__(32) half As[TM][TK + PAD];
    __shared__ __align__(32) half Bs[TK][TN + PAD];
    __shared__ __align__(32) float Cs[8][16 * 16];
    __shared__ int sxs[TM], sws[TN];
    int t = threadIdx.x, warp = t / 32, lane = t % 32;
    int wr = warp / 4, wc = warp % 4;
    int m0 = blockIdx.y * TM, n0 = blockIdx.x * TN;
    if (t < TM) sxs[t] = m0 + t < M ? sx[m0 + t] : 0;
    else sws[t - TM] = sw[n0 + t - TM];
    __syncthreads();
    int ar = t / 2, ac = (t % 2) * 16;                       // this thread's 16 of x: a row, half of the step
    int br = t / 8, bc = (t % 8) * 16;                       // and 16 of W: a row of the step, 16 columns
    bool in = m0 + ar < M;
    float a1, a2;
    down(sxs[ar], a1, a2);
    int kb = blockIdx.z * kper, ke = min(K, kb + kper);
    const bf16* xp = X + (size_t)(m0 + ar) * K + kb + ac;
    const half* wp = W + (size_t)(kb + br) * N + n0 + bc;
    uint4 xa = make_uint4(0, 0, 0, 0), xb = xa, wa, wb;
    if (in) { xa = ((const uint4*)xp)[0]; xb = ((const uint4*)xp)[1]; }
    wa = ((const uint4*)wp)[0];
    wb = ((const uint4*)wp)[1];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = 0; kb + k0 < ke; k0 += TK) {
        put_moved(&As[ar][ac], xa, xb, &a1, &a2, 0);
        ((uint4*)&Bs[br][bc])[0] = wa;
        ((uint4*)&Bs[br][bc])[1] = wb;
        __syncthreads();
        if (kb + k0 + TK < ke) {                              // the next step, on its way while this one is worked
            if (in) { xa = ((const uint4*)(xp + k0 + TK))[0]; xb = ((const uint4*)(xp + k0 + TK))[1]; }
            const half* np = wp + (size_t)(k0 + TK) * N;
            wa = ((const uint4*)np)[0];
            wb = ((const uint4*)np)[1];
        }
        #pragma unroll
        for (int kk = 0; kk < TK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b[2];
            #pragma unroll
            for (int i = 0; i < 4; i++) wmma::load_matrix_sync(a[i], &As[wr * 64 + i * 16][kk], TK + PAD);
            #pragma unroll
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(b[j], &Bs[kk][wc * 32 + j * 16], TN + PAD);
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++)
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        wmma::store_matrix_sync(Cs[warp], acc[i][j], 16, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < 256; e += 32) {
            int r = wr * 64 + i * 16 + e / 16, c = wc * 32 + j * 16 + e % 16;
            if (m0 + r >= M) continue;
            if (gridDim.z > 1) {
                part[((size_t)blockIdx.z * M + m0 + r) * N + n0 + c] = Cs[warp][e];
                continue;
            }
            float v = back(Cs[warp][e], sxs[r] + sws[c]);
            if (bias) v += bias[n0 + c];
            Y[(size_t)(m0 + r) * N + n0 + c] = f32_to_bf16(v);
        }
        __syncwarp();
    }
}
