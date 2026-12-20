// bf16 on a card without bf16 (the V100, sm_70).
//
// A bf16 number is the top half of an fp32 number: 1 sign bit, 8 exponent bits (fp32's whole range), 7 fraction
// bits. The V100 can't do sums in bf16, but it can store it (16 bits is 16 bits) and three ways of multiplying
// matrices of it are here, each against the same C = A x B (A is M x K, B is K x N, both row-major, C in fp32):
//
//   mm_fp16          the yardstick: plain fp16 on the tensor cores. Fast, but fp16 tops out at 65,504, so a bf16
//                    model's numbers can't always go in as they are.
//   mm_bf16_wide     bf16 widened to fp32 (a shift of 16 bits, exact) and multiplied on the ordinary fp32 cores.
//                    Right for every number, about 8 times slower than the tensor cores could be.
//   mm_bf16_scaled   bf16 on the tensor cores. bf16 has only 8 bits of precision and fp16 has 11, so any bf16
//                    number fits in fp16 exactly *if it's moved into fp16's range*. Each 16 x 32 piece of A and
//                    32 x 16 piece of B finds its largest number and is moved by a power of two so that number
//                    sits just under 2^15; the tensor cores multiply the moved pieces, and the result is moved
//                    back in fp32. Powers of two lose nothing, so a number 2^28 times smaller than the largest in
//                    its piece still goes in exactly; only numbers smaller still lose bits (fp16's subnormals)
//                    or become 0.
//   mm_bf16_rowcol   the same, but each whole row of A and each whole column of B is moved by one power of two
//                    (found first by shifts_rows / shifts_cols: a weight matrix's once, when it is loaded), so the
//                    tensor cores' sum runs the whole of K untouched and is moved back once at the end. Cheaper than
//                    by piece; it loses more only when one row's numbers themselves span more than 2^28.
//
// All three use 64 x 64 tiles of C per block and read K in steps of 32 through shared memory, with nothing
// fancier (no reading ahead), so the fp16 and scaled kernels can be held against each other fairly.

//! block.mm_fp16 128
//! block.mm_bf16_scaled 128
//! block.mm_bf16_wide 256
//! block.mm_bf16_rowcol 128
//! block.shifts_rows 256
//! block.shifts_cols 256

#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

typedef unsigned short bf16;          // stored as its 16 bits; the card has no bf16 type to do sums in

#define BM 64
#define BN 64
#define BK 32
#define PAD 8                         // shifts each shared row onto other banks (lesson 7)

__device__ __forceinline__ float bf16_to_f32(unsigned int b) { return __uint_as_float(b << 16); }

// ---------------------------------------------------------------------------------------------- the yardstick
extern "C" __global__ void mm_fp16(const half* A, const half* B, float* C, int M, int N, int K)
{
    __shared__ __align__(32) half As[BM][BK + PAD];
    __shared__ __align__(32) half Bs[BK][BN + PAD];
    int t = threadIdx.x, warp = t / 32;
    int wr = warp / 2, wc = warp % 2;                       // this warp's 32 x 32 corner of the block's tile
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        {   // A: 64 rows x 32, each thread 16 halves of one row
            int r = t / 2, c = (t % 2) * 16;
            const uint4* src = (const uint4*)(A + (size_t)(m0 + r) * K + k0 + c);
            *(uint4*)&As[r][c] = src[0];
            *(uint4*)&As[r][c + 8] = src[1];
        }
        {   // B: 32 rows x 64, each thread 16 halves of one row
            int r = t / 4, c = (t % 4) * 16;
            const uint4* src = (const uint4*)(B + (size_t)(k0 + r) * N + n0 + c);
            *(uint4*)&Bs[r][c] = src[0];
            *(uint4*)&Bs[r][c + 8] = src[1];
        }
        __syncthreads();
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b[2];
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(a[i], &As[wr * 32 + i * 16][kk], BK + PAD);
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(b[j], &Bs[kk][wc * 32 + j * 16], BN + PAD);
            for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++)
        wmma::store_matrix_sync(C + (size_t)(m0 + wr * 32 + i * 16) * N + n0 + wc * 32 + j * 16, acc[i][j], N,
                                wmma::mem_row_major);
}

// ------------------------------------------------------------------------------- bf16 widened, on the fp32 cores
// 256 threads, each working out a 4 x 4 square of the block's 64 x 64, K in steps of 16.
extern "C" __global__ void mm_bf16_wide(const bf16* A, const bf16* B, float* C, int M, int N, int K)
{
    __shared__ float As[16][BM + 4];                         // A's tile turned on its side: As[k][row]
    __shared__ float Bs[16][BN + 4];
    int t = threadIdx.x, tx = t % 16, ty = t / 16;
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        {   // A: 64 rows x 16, each thread 4 of one row
            int r = t / 4, c = (t % 4) * 4;
            uint2 v = *(const uint2*)(A + (size_t)(m0 + r) * K + k0 + c);
            As[c + 0][r] = bf16_to_f32(v.x & 0xffff); As[c + 1][r] = bf16_to_f32(v.x >> 16);
            As[c + 2][r] = bf16_to_f32(v.y & 0xffff); As[c + 3][r] = bf16_to_f32(v.y >> 16);
        }
        {   // B: 16 rows x 64, each thread 4 of one row
            int r = t / 16, c = (t % 16) * 4;
            uint2 v = *(const uint2*)(B + (size_t)(k0 + r) * N + n0 + c);
            Bs[r][c + 0] = bf16_to_f32(v.x & 0xffff); Bs[r][c + 1] = bf16_to_f32(v.x >> 16);
            Bs[r][c + 2] = bf16_to_f32(v.y & 0xffff); Bs[r][c + 3] = bf16_to_f32(v.y >> 16);
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) a[i] = As[kk][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; j++) b[j] = Bs[kk][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; i++)
        *(float4*)(C + (size_t)(m0 + ty * 4 + i) * N + n0 + tx * 4) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
}

// ------------------------------------------------------------------------- bf16 moved into range, tensor cores
// The largest finite size among a warp's numbers, as bf16 bits without the sign (larger bits = larger number).
__device__ __forceinline__ int warp_max(int v)
{
    for (int o = 16; o > 0; o /= 2) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ int biggest(const uint4& p, const uint4& q)
{
    unsigned int w[8] = {p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w};
    int m = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int lo = w[i] & 0x7fff, hi = (w[i] >> 16) & 0x7fff;
        if (lo < 0x7f80) m = max(m, lo);                     // 0x7f80 and up: infinity or NaN, left out
        if (hi < 0x7f80) m = max(m, hi);
    }
    return m;
}

// How far to move a piece whose largest number has these bits: its largest lands in [2^14, 2^15).
__device__ __forceinline__ int shift_for(int bits)
{
    int e = max(bits >> 7, 1) - 127;                         // its power of two (subnormals counted as 2^-126)
    return e - 14;
}

// 2^e as an fp32, for e in -126..127, made from its bits.
__device__ __forceinline__ float pow2(int e) { return __int_as_float((e + 127) << 23); }

// 16 bf16 numbers (two uint4s) moved down by 2^s and written as fp16. s runs from -113 to 140, past what one fp32
// power of two can say, so the move is two multiplies (each exact: a power of two only changes the exponent).
__device__ __forceinline__ void put_moved(half* dst, const uint4& p, const uint4& q, int s)
{
    unsigned int w[8] = {p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w};
    float f1 = pow2(-s / 2), f2 = pow2(-s - (-s / 2));
    __align__(16) half h[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        h[2 * i] = __float2half_rn(bf16_to_f32(w[i] & 0xffff) * f1 * f2);
        h[2 * i + 1] = __float2half_rn(bf16_to_f32(w[i] >> 16) * f1 * f2);
    }
    ((uint4*)dst)[0] = ((uint4*)h)[0];
    ((uint4*)dst)[1] = ((uint4*)h)[1];
}

extern "C" __global__ void mm_bf16_scaled(const bf16* A, const bf16* B, float* C, int M, int N, int K)
{
    __shared__ __align__(32) half As[BM][BK + PAD];
    __shared__ __align__(32) half Bs[BK][BN + PAD];
    __shared__ int sA[4], sB[4];                             // how far each 16-row piece of A, 16-column piece of B moved
    int t = threadIdx.x, warp = t / 32, lane = t % 32;
    int wr = warp / 2, wc = warp % 2;
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2], part;
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        {   // A: warp w reads rows 16w..16w+15 (one piece), each thread 16 numbers of one row
            int r = t / 2, c = (t % 2) * 16;
            const uint4* src = (const uint4*)(A + (size_t)(m0 + r) * K + k0 + c);
            uint4 p = src[0], q = src[1];
            int s = shift_for(warp_max(biggest(p, q)));
            if (lane == 0) sA[warp] = s;
            put_moved(&As[r][c], p, q, s);
        }
        {   // B: warp w reads columns 16w..16w+15 (one piece), each thread those 16 columns of one row
            int r = lane, c = warp * 16;
            const uint4* src = (const uint4*)(B + (size_t)(k0 + r) * N + n0 + c);
            uint4 p = src[0], q = src[1];
            int s = shift_for(warp_max(biggest(p, q)));
            if (lane == 0) sB[warp] = s;
            put_moved(&Bs[r][c], p, q, s);
        }
        __syncthreads();
        for (int i = 0; i < 2; i++) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
            for (int kk = 0; kk < 2; kk++) wmma::load_matrix_sync(a[kk], &As[wr * 32 + i * 16][kk * 16], BK + PAD);
            int ea = sA[wr * 2 + i];
            for (int j = 0; j < 2; j++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                wmma::fill_fragment(part, 0.0f);
                for (int kk = 0; kk < 2; kk++) {
                    wmma::load_matrix_sync(b, &Bs[kk * 16][wc * 32 + j * 16], BN + PAD);
                    wmma::mma_sync(part, a[kk], b, part);
                }
                // moved back by 2^(sA + sB), which runs from -280 to 226: in two halves, each kept inside fp32's
                // normal numbers. (Below 2^-252 the answer is under fp32's smallest number anyway, so the clamp
                // changes nothing that fp32 could have kept.)
                int eb = sB[wc * 2 + j], e1 = (ea + eb) / 2, e2 = ea + eb - e1;
                float b1 = pow2(max(e1, -126)), b2 = pow2(min(max(e2, -126), 127));
                for (int e = 0; e < part.num_elements; e++) acc[i][j].x[e] += (part.x[e] * b1) * b2;
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++)
        wmma::store_matrix_sync(C + (size_t)(m0 + wr * 32 + i * 16) * N + n0 + wc * 32 + j * 16, acc[i][j], N,
                                wmma::mem_row_major);
}

// ------------------------------------------------------------------ bf16 moved into range row by row, tensor cores
// shifts_rows: one block per row of X (rows x cols), the row's shift into s[row].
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

// shifts_cols: one thread per column of X (rows x cols), walking down it (neighbouring threads read neighbouring
// columns, so each read of a warp is one piece of memory).
extern "C" __global__ void shifts_cols(const bf16* X, int* s, int rows, int cols)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    int m = 0;
    for (int r = 0; r < rows; r++) {
        int b = X[(size_t)r * cols + col] & 0x7fff;
        if (b < 0x7f80) m = max(m, b);
    }
    s[col] = shift_for(m);
}

// 16 bf16 numbers moved down, each by its own column's move (f1 * f2, worked out once per block).
__device__ __forceinline__ void put_moved_each(half* dst, const uint4& p, const uint4& q, const float* f1,
                                               const float* f2)
{
    unsigned int w[8] = {p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w};
    __align__(16) half h[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        h[2 * i] = __float2half_rn(bf16_to_f32(w[i] & 0xffff) * f1[2 * i] * f2[2 * i]);
        h[2 * i + 1] = __float2half_rn(bf16_to_f32(w[i] >> 16) * f1[2 * i + 1] * f2[2 * i + 1]);
    }
    ((uint4*)dst)[0] = ((uint4*)h)[0];
    ((uint4*)dst)[1] = ((uint4*)h)[1];
}

extern "C" __global__ void mm_bf16_rowcol(const bf16* A, const bf16* B, const int* sa, const int* sb, float* C,
                                          int M, int N, int K)
{
    __shared__ __align__(32) half As[BM][BK + PAD];
    __shared__ __align__(32) half Bs[BK][BN + PAD];
    __shared__ __align__(32) float Cs[4][16 * 16];            // one 16 x 16 tile per warp, on its way out
    __shared__ int sbs[BN];
    __shared__ float down1[BN], down2[BN];                   // each column's move down, in two halves
    int t = threadIdx.x, warp = t / 32, lane = t % 32;
    int wr = warp / 2, wc = warp % 2;
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    if (t < BN) {
        int v = sb[n0 + t];
        sbs[t] = v;
        down1[t] = pow2(-v / 2);
        down2[t] = pow2(-v - (-v / 2));
    }
    int my_sa = sa[m0 + t / 2];                              // the row this thread reads of A
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        {
            int r = t / 2, c = (t % 2) * 16;
            const uint4* src = (const uint4*)(A + (size_t)(m0 + r) * K + k0 + c);
            put_moved(&As[r][c], src[0], src[1], my_sa);
        }
        {
            int r = lane, c = warp * 16;
            const uint4* src = (const uint4*)(B + (size_t)(k0 + r) * N + n0 + c);
            put_moved_each(&Bs[r][c], src[0], src[1], &down1[c], &down2[c]);
        }
        __syncthreads();
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b[2];
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(a[i], &As[wr * 32 + i * 16][kk], BK + PAD);
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(b[j], &Bs[kk][wc * 32 + j * 16], BN + PAD);
            for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    // moved back once: each answer by its row's and its column's shift (in halves, as in mm_bf16_scaled)
    #pragma unroll
    for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        wmma::store_matrix_sync(Cs[warp], acc[i][j], 16, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < 256; e += 32) {
            int r = wr * 32 + i * 16 + e / 16, c = wc * 32 + j * 16 + e % 16;
            int sum = sa[m0 + r] + sbs[c], e1 = sum / 2, e2 = sum - e1;
            C[(size_t)(m0 + r) * N + n0 + c] = Cs[warp][e] * pow2(max(e1, -126)) * pow2(min(max(e2, -126), 127));
        }
        __syncwarp();
    }
}
