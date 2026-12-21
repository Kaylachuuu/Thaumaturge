"""thaumaturge.bf16 without a card: python3 tests/test_bf16.py

1. shifts: the move for each row / column, infinity and NaN left out.
2. reference (the kernel's steps in PyTorch) is as right as bf16 can be, on numbers fp16 can't hold.
3. Bf16Linear: shapes, bias, any leading shape, bf16 out, warns once when it can't use the card, won't train.
4. convert swaps every nn.Linear (and leaves skipped ones).
5. If nvcc and ptxas are here: kernels.cu builds through the cache.
The card itself: python3 -m thaumaturge.bf16 --check
"""

import os
import sys
import tempfile
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
except ImportError:
    print("--  no PyTorch here: skipped (pip install torch)")
    sys.exit(0)

from thaumaturge.bf16 import Bf16Linear, convert, reference, shifts  # noqa: E402
from thaumaturge.bf16.layer import weights  # noqa: E402
from thaumaturge.bf16 import cuda as bcuda  # noqa: E402
from thaumaturge.bitscryer import build  # noqa: E402


def check(ok, what):
    print(("ok  " if ok else "BAD ") + what)
    if not ok:
        raise AssertionError(what)


def errors(y, x, w, b):
    exact = x.double() @ w.double().t() + (b.double() if b is not None else 0)
    bound = x.double().abs() @ w.double().abs().t() + (b.double().abs() if b is not None else 0)
    e = ((y.double() - exact).abs() / bound).max().item()
    floor = ((exact.to(torch.bfloat16).double() - exact).abs() / bound).max().item()
    return e, floor


def main():
    torch.manual_seed(0)
    s = shifts(torch.tensor([[3.0, -40000.0, float("inf")], [1e-30, 0.0, float("nan")]]).bfloat16(), 1)
    check(s.tolist() == [1, -114], f"shifts: rows ({s.tolist()})")
    check(shifts(torch.zeros(2, 3).bfloat16(), 0).tolist() == [-140] * 3, "shifts: all-zero columns")

    x = (torch.randn(37, 96) * torch.exp2(torch.randint(-40, 41, (37, 1)).float())).bfloat16()
    w = (torch.randn(128, 96) * 0.02 * torch.exp2(torch.randint(-8, 9, (128, 1)).float())).bfloat16()
    b = torch.randn(128)
    w16, sw = weights(w.t().contiguous())
    check(w16.dtype == torch.float16 and w16.abs().max() < 2 ** 15 and (w16.abs().amax(0) >= 2 ** 14).all(),
          "weights kept as fp16, each column's largest in [2^14, 2^15)")
    y = reference(x, w16, shifts(x, 1), sw, b)
    e, floor = errors(y, x, w, b)
    check(y.dtype == torch.bfloat16 and e <= floor * 1.01, f"reference as right as bf16 can be ({e:.2e} / {floor:.2e})")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y16 = torch.nn.functional.linear(x.half(), w.half(), b.half())
    check(not torch.isfinite(y16.float()).all(), "fp16 can't hold these numbers (that's the point)")

    layer = Bf16Linear(w, b)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        out = layer(x.view(37, 1, 96).expand(37, 2, 96))
        layer(x)
    check(out.shape == (37, 2, 128) and out.dtype == torch.bfloat16, "any leading shape, bf16 out")
    check(len(ws) == 1 and "not on a card" in str(ws[0].message), "warns once, and why, when it can't use the card")
    check(torch.equal(out[:, 0], y), "the layer gives the reference's answer")
    check(torch.equal(layer.weight, w), "weight reads back as nn.Linear's, exactly")
    check(layer.w16.element_size() * layer.w16.numel() + layer.sw.numel() * 4 == w.numel() * 2 + 128 * 4,
          "memory: the weight + 4 bytes an output")
    try:
        layer(x.float().requires_grad_(True)).float().sum().backward()
        check(False, "won't train")
    except RuntimeError as err:
        check("can't train" in str(err), "won't train, and says so")

    m = torch.nn.Sequential(torch.nn.Linear(96, 64), torch.nn.GELU(), torch.nn.Linear(64, 32, bias=False))
    m = m.bfloat16()
    want = m[2].weight.clone()
    check(convert(m, skip={"0"}) == 1 and isinstance(m[2], Bf16Linear) and isinstance(m[0], torch.nn.Linear),
          "convert swaps Linear layers, not skipped ones")
    check(torch.equal(m[2].weight, want), "convert keeps the weights")
    with torch.no_grad():
        check(m(x).shape == (37, 32), "a converted model runs")

    if build.cuda_home() and (build.cuda_home() / "bin" / "nvcc").exists():
        with tempfile.TemporaryDirectory() as t:
            bcuda.CACHE = Path(t)
            c = bcuda.cubin("sm_70")
            check(c.exists() and bcuda.cubin("sm_70") == c, "kernels.cu builds for sm_70, once")
    else:
        print("--  no nvcc here: building skipped")
    print("all ok")


if __name__ == "__main__":
    main()
