"""python3 -m thaumaturge.bf16 --check [--card N] [--quick]

On one card (one BitScryer's rules allow, with tensor cores): is Bf16Linear right, and how fast is it?

Right: for several shapes, its answers against the exact ones (worked out in fp64), against the same steps done by
PyTorch (`reference`), and against the best bf16 can hold (the exact answer rounded to bf16); and the same answer,
bit for bit, when asked twice. Up to 16 tokens and from 17 on go different ways, so both are checked. The inputs include
rows 2^30 apart in size, which fp16 can't hold, so PyTorch's fp16 layer is shown failing on the same numbers.

Fast: the time of one layer, against PyTorch's own ways on this card: bf16 (which the V100 can only do slowly),
fp16 (its tensor cores, through cuBLAS: the best this card does) and fp32.
"""

from __future__ import annotations

import argparse
import os
import sys


def pick(want: str | None):
    from ..artificer.runs import pick_card
    from ..bitscryer import cards
    card, notes = pick_card(want)
    if card is None:
        print("No card to use: " + "; ".join(notes))
        sys.exit(2)
    if not card.tensor_cores:
        print(f"{card.short()} has no tensor cores; pick a V100 or newer with --card")
        sys.exit(2)
    os.environ["CUDA_VISIBLE_DEVICES"] = cards.visible_uuid(card)
    return card


def bound_error(y, exact, bound):
    """The largest error, against the largest the answer could have been: sum |x||w| + |b|."""
    import torch
    err = (y.double() - exact).abs() / bound.clamp(min=1e-300)
    bad = ~torch.isfinite(y.double())
    e = err[~bad]
    return (e.max().item() if e.numel() else float("nan")), bad.float().mean().item()


def right(dev, quick: bool) -> bool:
    import torch
    from .layer import Bf16Linear, reference, shifts
    g = torch.Generator(device="cpu").manual_seed(0)
    shapes = [(1, 2048, 2048), (7, 2048, 2048), (16, 3840, 1536), (17, 1024, 4096), (100, 1024, 4096),
              (333, 3840, 1536), (40, 3840, 15360)]
    if not quick:
        shapes.append((2048, 3840, 15360))
    ok = True
    print("Right?  (error against the largest the answer could have been; bf16 itself can't do better than its floor)")
    print(f"  {'tokens x in x out':>22} {'numbers':>9} {'Bf16Linear':>11} {'bf16 floor':>11} {'vs same steps':>14} "
          f"{'fp16 layer: bad':>16}")
    for M, K, N in shapes:
        for kind in ("ordinary", "wide"):
            x = torch.randn(M, K, generator=g)
            if kind == "wide":                        # rows 2^-30 .. 2^30 apart: fp16 can't hold them
                x = x * torch.exp2(torch.randint(-30, 31, (M, 1), generator=g).float())
            w = torch.randn(N, K, generator=g) * 0.02
            b = torch.randn(N, generator=g)
            x, w = x.to(torch.bfloat16), w.to(torch.bfloat16)
            layer = Bf16Linear(w, b).to(dev)
            xd = x.to(dev)
            with torch.no_grad():
                y = layer(xd)
                same = reference(xd, layer.w16, shifts(xd, 1), layer.sw, layer.bias)
                again = layer(xd)
                y16 = torch.nn.functional.linear(xd.half(), w.to(dev).half(), b.to(dev).half())
            exact = x.double() @ w.double().t() + b.double()
            bound = x.double().abs() @ w.double().abs().t() + b.double().abs()
            e, bad = bound_error(y.cpu(), exact, bound)
            floor, _ = bound_error(exact.to(torch.bfloat16), exact, bound)
            vs = (y.float() - same.float()).abs().max().item() / max(same.float().abs().max().item(), 1e-30)
            _, bad16 = bound_error(y16.cpu(), exact, bound)
            good = bad == 0 and e <= 2 * floor + 1e-6 and torch.equal(y, again)
            ok = ok and good
            print(f"  {f'{M} x {K} x {N}':>22} {kind:>9} {e:11.1e} {floor:11.1e} {vs:14.1e} {bad16:15.0%}"
                  f"{'' if good else '   <- WRONG'}")
    return ok


def fast(dev, quick: bool) -> None:
    import torch
    from .layer import Bf16Linear
    F = torch.nn.functional

    def time(fn, n=20):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(n):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            b.synchronize()
            ts.append(a.elapsed_time(b))
        return sorted(ts)[n // 2]

    def graphed(fn):
        """fn captured once in a CUDA graph (as an engine runs a model): what's left is the card's own time."""
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        return g.replay

    shapes = [(1, 4096, 4096), (4, 4096, 4096), (16, 4096, 4096), (17, 4096, 4096), (64, 4096, 4096),
              (128, 4096, 4096), (256, 4096, 4096), (512, 4096, 4096), (2048, 4096, 4096), (1, 3840, 15360),
              (64, 3840, 15360), (2048, 3840, 15360)]
    if quick:
        shapes = shapes[:8]
    print("\nHow fast?  (ms for one layer, the middle of 20 runs)")
    print("  called from Python each time, as a plain PyTorch program does; and replayed from a CUDA graph, as an")
    print("  engine does, which takes away Python's own time per call (the last column: ours against fp16's, there)")
    print(f"  {'tokens x in x out':>22} {'Bf16Linear':>11} {'PT bf16':>9} {'PT fp16':>9} {'PT fp32':>9}   "
          f"{'graph: ours':>12} {'fp16':>7} {'ours/fp16':>10}")
    for M, K, N in shapes:
        x = torch.randn(M, K, device=dev).to(torch.bfloat16)
        w = (torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16)
        layer = Bf16Linear(w)
        cols = []
        with torch.no_grad():
            ours = time(lambda: layer(x))
            for dt in (torch.bfloat16, torch.float16, torch.float32):
                xx, ww = x.to(dt), w.to(dt)
                try:
                    cols.append(f"{time(lambda: F.linear(xx, ww)):9.3f}")
                except RuntimeError as e:
                    cols.append(f"{'refused':>9}")
                    print(f"    PyTorch {dt}: {str(e).splitlines()[0][:100]}")
                del xx, ww
            x16, w16 = x.half(), w.half()
            g_ours = time(graphed(lambda: layer(x)))
            g_16 = time(graphed(lambda: F.linear(x16, w16)))
            del x16, w16
        print(f"  {f'{M} x {K} x {N}':>22} {ours:11.3f} " + " ".join(cols) +
              f"   {g_ours:12.3f} {g_16:7.3f} {g_ours / g_16:9.1f}x")
        del x, w, layer
        torch.cuda.empty_cache()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m thaumaturge.bf16", description=__doc__.split("\n\n")[1])
    ap.add_argument("--check", action="store_true", help="right and how fast, on a card")
    ap.add_argument("--card", help="a card's GPU number or UUID (one BitScryer may use)")
    ap.add_argument("--quick", action="store_true", help="smaller shapes only")
    a = ap.parse_args(argv)
    if not a.check:
        ap.print_help()
        return 2
    card = pick(a.card)
    import torch
    print(f"Card: {card.short()}  PyTorch {torch.__version__}")
    dev = torch.device("cuda", 0)
    from . import cuda
    try:
        cuda.kernels(dev)
    except cuda.Unavailable as e:
        print(f"The kernels can't run here: {e}")
        return 1
    ok = right(dev, a.quick)
    fast(dev, a.quick)
    print("\nAll right." if ok else "\nSome answers were WRONG (marked above).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
