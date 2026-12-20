"""bf16 on the V100: the three ways of multiplying in kernel.cu, checked and timed side by side.

    bitscryer examples/bf16-on-volta

shifts_rows and shifts_cols are timed on their own: add shifts_rows's time to mm_bf16_rowcol's for a model's
activations x weights (the weights' shifts are found once, when they're loaded).

The fp16 yardstick gets ordinary numbers (fp16 can hold them). The two bf16 kernels get numbers fp16 can't hold:
each row of A and each column of B is scaled by a power of two that drifts slowly from about 2^-46 to 2^46 down the
matrix, as a bf16 model's numbers might, and each column of A by up to 2^6 more. They are all positive here, so
that every answer can be held to the same small relative error; signed numbers, cancelling sums and real models'
kinds of numbers are measured by accuracy.py, on the CPU.
"""
import math

import numpy as np

from thaumaturge.bitscryer.spec import Part

TITLE = "bf16 on a card without bf16"
SOURCE = "kernel.cu"
NEEDS = ["tensor_cores"]
M = N = K = 2048
REPEAT_S = 0.5


def to_bf16(x):
    """fp32 -> bf16 bits, rounded to nearest (ties to even), as numpy uint16."""
    b = np.ascontiguousarray(x, np.float32).view(np.uint32)
    b = b + 0x7FFF + ((b >> 16) & 1)
    return (b >> 16).astype(np.uint16)


def from_bf16(h):
    return (h.astype(np.uint32) << 16).view(np.float32)


def shifts(x, axis):
    """What shifts_rows (axis 1) / shifts_cols (axis 0) should find: the power of two each row's or column's largest
    finite number is moved by to land in [2^14, 2^15)."""
    bits = (x & 0x7FFF).astype(np.int32)
    bits[bits >= 0x7F80] = 0
    return (np.maximum(bits.max(axis) >> 7, 1) - 127 - 14).astype(np.int32)


def drift(n, phase):
    """A power of two for each of n rows, drifting smoothly between about -46 and 46."""
    return np.round(46 * np.sin(2 * np.pi * (np.arange(n) / n * 1.5 + phase)))


def data(rng):
    a = rng.uniform(0.5, 1.5, (M, K)) * np.exp2(drift(M, 0.1))[:, None] * np.exp2(rng.integers(-6, 7, K))[None, :]
    b = rng.uniform(0.5, 1.5, (K, N)) * np.exp2(drift(N, 0.6))[None, :]
    A, B = to_bf16(a), to_bf16(b)
    return {"A": A, "B": B,
            "Cw": np.zeros((M, N), np.float32), "Cs": np.zeros((M, N), np.float32),
            "Cr": np.zeros((M, N), np.float32),
            "sa": np.zeros(M, np.int32), "sb": np.zeros(N, np.int32),
            "sa_in": shifts(A, 1), "sb_in": shifts(B, 0),
            "A16": (rng.standard_normal((M, K)) * 0.5).astype(np.float16),
            "B16": (rng.standard_normal((K, N)) * 0.5).astype(np.float16),
            "C16": np.zeros((M, N), np.float32),
            "M": np.int32(M), "N": np.int32(N), "K": np.int32(K)}


def expect(d):
    exact = from_bf16(d["A"]).astype(np.float64) @ from_bf16(d["B"]).astype(np.float64)
    return {"C16": d["A16"].astype(np.float64) @ d["B16"].astype(np.float64), "Cw": exact, "Cs": exact,
            "Cr": exact, "sa": d["sa_in"], "sb": d["sb_in"]}


def tiles(d, block):
    return (int(d["N"]) // 64, int(d["M"]) // 64, 1)


def flops(d):
    return 2.0 * int(d["M"]) * int(d["N"]) * int(d["K"])


def moved(d):
    return 2.0 * (int(d["M"]) + int(d["N"])) * int(d["K"]) + 4.0 * int(d["M"]) * int(d["N"])


PARTS = [
    Part(kernel="mm_fp16", args=["A16", "B16", "C16", "M", "N", "K"], outputs=["C16"], grid=tiles, block=128,
         rtol=1e-3, atol=1e-3, tensor=True, flops=flops, bytes_moved=moved,
         note="the yardstick: plain fp16 on the tensor cores (ordinary-sized numbers only)"),
    Part(kernel="mm_bf16_wide", args=["A", "B", "Cw", "M", "N", "K"], outputs=["Cw"], grid=tiles, block=256,
         rtol=1e-4, tensor=False, flops=flops, bytes_moved=moved,
         note="bf16 widened to fp32, on the fp32 cores (its % is of the fp32 cores' top speed)"),
    Part(kernel="mm_bf16_scaled", args=["A", "B", "Cs", "M", "N", "K"], outputs=["Cs"], grid=tiles, block=128,
         rtol=1e-4, tensor=True, flops=flops, bytes_moved=moved,
         note="bf16 moved into fp16's range piece by piece, on the tensor cores"),
    Part(kernel="shifts_rows", args=["A", "sa", "M", "K"], outputs=["sa"], grid=lambda d, b: (int(d["M"]), 1, 1),
         block=256, bytes_moved=lambda d: 2.0 * int(d["M"]) * int(d["K"]),
         note="each row of A: how far to move it (every call, for a model's activations)"),
    Part(kernel="shifts_cols", args=["B", "sb", "K", "N"], outputs=["sb"],
         grid=lambda d, b: (math.ceil(int(d["N"]) / b), 1, 1), block=256,
         bytes_moved=lambda d: 2.0 * int(d["K"]) * int(d["N"]),
         note="each column of B: how far to move it (once, for a model's weights)"),
    Part(kernel="mm_bf16_rowcol", args=["A", "B", "sa_in", "sb_in", "Cr", "M", "N", "K"], outputs=["Cr"], grid=tiles,
         block=128, rtol=1e-4, tensor=True, flops=flops, bytes_moved=moved,
         note="bf16 moved into fp16's range row by row and column by column, on the tensor cores"),
]
