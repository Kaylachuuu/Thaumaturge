// bf16 layers on a card without bf16 (the V100, sm_70): the kernels behind thaumaturge.bf16.
//
// The idea is examples/bf16-on-volta's mm_bf16_rowcol (read its README first): bf16 has 8 bits of precision and fp16
// has 11, so every bf16 number fits in fp16 exactly once it's moved into fp16's range by a power of two. Each row of
// the input and each column of the weights gets its own move; the tensor cores multiply in fp16 and add in fp32, and
// each answer is moved back once, at the end.
//
// For a layer, y = x W^T + bias:
//   x   M x K bf16, row-major (M tokens, any number of them)
//   Wt  K x N bf16, row-major: the weight turned on its side once, when the layer is made
//   y   M x N bf16 (rounded to nearest, ties to even), the bias (fp32, or none) added before rounding
// K must be a multiple of 32 and N of 64; the layer works anything else out the slow way.

#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

typedef unsigned short bf16;

#define BM 64
#define BN 64
#define BK 32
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

// 128 threads; a 64 x 64 piece of y per block, grid (N / 64, ceil(M / 64)).
extern "C" __global__ void linear_bf16(const bf16* X, const bf16* Wt, const int* sx, const int* sw, const float* bias,
                                       bf16* Y, int M, int N, int K)
{
    __shared__ __align__(32) half As[BM][BK + PAD];
    __shared__ __align__(32) half Bs[BK][BN + PAD];
    __shared__ __align__(32) float Cs[4][16 * 16];
    __shared__ int sws[BN], sxs[BM];
    __shared__ float down1[BN], down2[BN];
    int t = threadIdx.x, warp = t / 32, lane = t % 32;
    int wr = warp / 2, wc = warp % 2;
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    if (t < BN) {
        int v = sw[n0 + t];
        sws[t] = v;
        down1[t] = pow2(-v / 2);
        down2[t] = pow2(-v - (-v / 2));
    } else if (t - BN < BM) {
        int r = t - BN;
        sxs[r] = m0 + r < M ? sx[m0 + r] : 0;
    }
    __syncthreads();
    int ar = t / 2, ac = (t % 2) * 16;                      // the row (and half of it) of x this thread reads
    bool in = m0 + ar < M;
    float a1 = pow2(-sxs[ar] / 2), a2 = pow2(-sxs[ar] - (-sxs[ar] / 2));
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        {
            uint4 p = make_uint4(0, 0, 0, 0), q = p;            // rows past the last token: zeros
            if (in) {
                const uint4* src = (const uint4*)(X + (size_t)(m0 + ar) * K + k0 + ac);
                p = src[0];
                q = src[1];
            }
            put_moved(&As[ar][ac], p, q, &a1, &a2, 0);
        }
        {
            int r = lane, c = warp * 16;
            const uint4* src = (const uint4*)(Wt + (size_t)(k0 + r) * N + n0 + c);
            put_moved(&Bs[r][c], src[0], src[1], &down1[c], &down2[c], 1);
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b[2];
            #pragma unroll
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(a[i], &As[wr * 32 + i * 16][kk], BK + PAD);
            #pragma unroll
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(b[j], &Bs[kk][wc * 32 + j * 16], BN + PAD);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    // moved back once (in two halves, each inside fp32's normal numbers), the bias added, rounded to bf16
    #pragma unroll
    for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        wmma::store_matrix_sync(Cs[warp], acc[i][j], 16, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < 256; e += 32) {
            int r = wr * 32 + i * 16 + e / 16, c = wc * 32 + j * 16 + e % 16;
            if (m0 + r >= M) continue;
            int sum = sxs[r] + sws[c], e1 = sum / 2, e2 = sum - e1;
            float v = Cs[warp][e] * pow2(max(e1, -126)) * pow2(min(max(e2, -126), 127));
            if (bias) v += bias[n0 + c];
            Y[(size_t)(m0 + r) * N + n0 + c] = f32_to_bf16(v);
        }
        __syncwarp();
    }
}
