"""How close each way of multiplying bf16 matrices comes to the exact answer, worked out on the CPU (numpy only).

    python3 examples/bf16-on-volta/accuracy.py

The card kernels in kernel.cu are modelled here number for number where it matters (which numbers fp16 can hold,
how each piece is moved), with the sums done in fp32 the way the tensor cores keep them. It needs no card, so it
says what the kernels *should* give; check.py then holds the card's answers to the exact ones.

The ways:
  fp32 widened     bf16 -> fp32 and multiplied in fp32 (mm_bf16_wide)
  fp16 as is       bf16 -> fp16 directly (what converting a bf16 model to fp16 does): too-big numbers become inf
  fp16, one scale  the whole matrix moved by one power of two so its largest fits (like fp16 training's loss scale)
  fp16, by piece   each 16 x 32 piece of A and 32 x 16 piece of B moved by its own power of two (mm_bf16_scaled)
  fp16, by row/col each row of A and column of B moved by its own power of two (no kernel yet)

The error of each answer is measured against what the sum could have been at most, sum(|a| |b|): 1e-7 is fp32's own
rounding, 1e-3 is about fp16's, and 'bad' counts answers that came out inf, NaN, or off by more than 1%.
"""
import numpy as np


def to_bf16(x):
    """fp32 -> bf16 bits, rounded to nearest (ties to even), as numpy uint16 (as in check.py)."""
    b = np.ascontiguousarray(x, np.float32).view(np.uint32)
    b = b + 0x7FFF + ((b >> 16) & 1)
    return (b >> 16).astype(np.uint16)


def from_bf16(h):
    return (h.astype(np.uint32) << 16).view(np.float32)


def bf16(x):
    return from_bf16(to_bf16(x)).astype(np.float64)


def fp16(x):
    with np.errstate(over="ignore"):
        return x.astype(np.float16).astype(np.float64)


def matmul32(a, b, chunk=32):
    """a @ b with the running sum kept in fp32 (each 32 of K summed exactly, then added in fp32)."""
    acc = np.zeros((a.shape[0], b.shape[1]), np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(0, a.shape[1], chunk):
            acc += (a[:, k:k + chunk] @ b[k:k + chunk]).astype(np.float32)
    return acc.astype(np.float64)


def shift_for(x):
    """The kernel's shift_for: the power of two that puts this largest number in [2^14, 2^15)."""
    m = np.where(np.isfinite(x), np.abs(x), 0.0)
    with np.errstate(divide="ignore"):
        e = np.floor(np.log2(np.where(m > 0, m, 2.0 ** -126)))
    return np.maximum(e, -126) - 14


def by_piece(a, b):
    M, K = a.shape
    N = b.shape[1]
    sa = shift_for(np.abs(a).reshape(M // 16, 16, K // 32, 32).max(axis=(1, 3)))
    sb = shift_for(np.abs(b).reshape(K // 32, 32, N // 16, 16).max(axis=(1, 3)))
    a16 = fp16(a * np.exp2(-np.repeat(np.repeat(sa, 16, 0), 32, 1)))
    b16 = fp16(b * np.exp2(-np.repeat(np.repeat(sb, 32, 0), 16, 1)))
    acc = np.zeros((M, N), np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        for kc in range(K // 32):
            part = (a16[:, kc * 32:(kc + 1) * 32] @ b16[kc * 32:(kc + 1) * 32]).astype(np.float32)
            back = np.exp2(np.repeat(sa[:, kc], 16)[:, None] + np.repeat(sb[kc], 16)[None, :])
            acc += (part * back).astype(np.float32)
    return acc.astype(np.float64)


def by_row(a, b):
    """Each row of A and each column of B moved by its own power of two, over the whole of K; moved back once at the
    end. (Not a kernel yet: it would need a first pass to find each row's largest number.)"""
    sa = np.exp2(shift_for(np.abs(a).max(1)))[:, None]
    sb = np.exp2(shift_for(np.abs(b).max(0)))[None, :]
    return matmul32(fp16(a / sa), fp16(b / sb)) * sa * sb


def one_scale(x):
    m = np.max(np.abs(x[np.isfinite(x)]))
    return np.exp2(shift_for(np.array(m)))


def ways(a, b):
    sa, sb = one_scale(a), one_scale(b)
    return {"fp32 widened": matmul32(a, b),
            "fp16 as is": matmul32(fp16(a), fp16(b)),
            "fp16, one scale": matmul32(fp16(a / sa), fp16(b / sb)) * (sa * sb),
            "fp16, by piece": by_piece(a, b),
            "fp16, by row/col": by_row(a, b)}


def cases(rng, M=256, K=1024, N=256):
    r = lambda *s: rng.standard_normal(s)
    out = {}
    out["ordinary (N(0,1) x N(0,1))"] = (r(M, K), r(K, N))
    x = r(M, K)
    x[:, rng.choice(K, 6, replace=False)] *= 3000.0                   # a few huge channels, as LLM activations have
    out["outlier channels (x3000) x small weights"] = (x, r(K, N) * 0.02)
    out["big activations (up to ~1e6) x weights"] = (r(M, K) * np.exp2(rng.uniform(8, 20, (M, 1))), r(K, N) * 0.05)
    out["tiny, like gradients (~1e-9) x activations"] = (r(M, K) * 1e-9, r(K, N))
    drift = lambda n, p: np.exp2(np.round(46 * np.sin(2 * np.pi * (np.arange(n) / n * 1.5 + p))))
    out["drifting 2^-46..2^46 (check.py's, signed)"] = (r(M, K) * drift(M, .1)[:, None], r(K, N) * drift(N, .6)[None, :])
    y = r(M, K)
    y[:, ::37] *= 2.0 ** 32                                            # a few columns of A 2^32 bigger than the rest
    out["some columns 2^32 bigger"] = (y, r(K, N))
    out["one row 2^30 bigger in each piece"] = (r(M, K) * np.where(np.arange(M) % 16 == 0, 2.0 ** 30, 1)[:, None],
                                               r(K, N))
    return {k: (bf16(a), bf16(b)) for k, (a, b) in out.items()}


def score(got, a, b, exact):
    bound = np.abs(a) @ np.abs(b)
    err = np.abs(got - exact) / np.where(bound > 0, bound, 1)
    ok = np.isfinite(got)
    bad = (~ok) | (err > 1e-2)
    e = err[ok]
    return (np.median(e) if e.size else np.nan), (e.max() if e.size else np.nan), bad.mean()


def main():
    rng = np.random.default_rng(7)
    names = None
    for title, (a, b) in cases(rng).items():
        exact = a @ b
        res = ways(a, b)
        names = list(res)
        print(f"\n{title}")
        print(f"  {'way':18} {'typical error':>14} {'worst error':>12} {'bad':>8}")
        for name, got in res.items():
            med, worst, bad = score(got, a, b, exact)
            print(f"  {name:18} {med:14.1e} {worst:12.1e} {bad:8.1%}")


if __name__ == "__main__":
    main()
