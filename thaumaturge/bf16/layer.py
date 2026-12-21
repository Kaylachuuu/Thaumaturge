"""Bf16Linear: a linear layer that keeps bf16 weights and does its sums on the V100's fp16 tensor cores.

    from thaumaturge.bf16 import Bf16Linear, convert
    layer = Bf16Linear.from_linear(nn_linear)          # one layer
    n = convert(model)                                 # every nn.Linear in a model, in place; how many

It takes bf16 in and gives bf16 out, so a bf16 model's numbers keep bf16's range (to about 3 x 10^38) where fp16
would overflow at 65,504. The weights take the same memory as before (16 bits each) plus 4 bytes per output.

How: each column of the weights is moved by a power of two into fp16's range once, when the layer is made, and kept
as fp16: that loses nothing (bf16's 8 bits of precision fit in fp16's 11). Each call moves each row of its input the
same way, multiplies (fp32 sums), and moves the answers back. A number more than 2^28 times smaller than the largest
in its row or column loses bits. See examples/bf16-on-volta. Up to 16 tokens go the way that reads the weights
fastest (one token at a time, writing a reply); more go to the tensor cores.

Only the layer's own multiply is done this way; everything else in the model (norms, attention, activations) is left
to PyTorch. It is for running a model (inference): it can't train yet, and says so if asked to.
When the kernels can't run (no card, no nvcc, a shape they don't take: in_features not a multiple of 32 or
out_features not of 64), the layer works the same answer out with PyTorch (`reference`), more slowly, and warns once.
"""

from __future__ import annotations

import warnings

import torch
from torch import nn

from . import cuda


def shifts(x: torch.Tensor, dim: int) -> torch.Tensor:
    """For bf16 x, the power of two (int32) that moves the largest finite number along dim into [2^14, 2^15), for each
    row (dim=1) or column (dim=0). Infinity and NaN are left out; an all-zero row gets the smallest move."""
    bits = x.contiguous().view(torch.int16).to(torch.int32) & 0x7FFF
    bits = torch.where(bits >= 0x7F80, torch.zeros_like(bits), bits)
    return (torch.clamp(bits.amax(dim) >> 7, min=1) - 127 - 14).to(torch.int32)


def move(a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """a * 2^-s in fp32, exact (two steps keep each factor inside fp32's normal numbers)."""
    h = torch.div(-s, 2, rounding_mode="trunc")
    return a.float() * torch.exp2(h.float()) * torch.exp2((-s - h).float())


def weights(wt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 weights turned on their side (K x N) -> (fp16 moved into range, each column's move): made once."""
    sw = shifts(wt, 0)
    return move(wt, sw[None, :]).half(), sw


def reference(x: torch.Tensor, w16: torch.Tensor, sx: torch.Tensor, sw: torch.Tensor,
              bias: torch.Tensor | None) -> torch.Tensor:
    """What the kernels work out, the same steps in PyTorch: x (M x K) bf16 moved into fp16's range and rounded to
    fp16, times the moved weights (K x N fp16) with fp32 sums, moved back, bias added, rounded to bf16. Any device."""
    a16 = move(x, sx[:, None]).half().float()
    y = a16 @ w16.float()
    total = sx[:, None] + sw[None, :]
    h = total // 2
    y = y * torch.exp2(h.clamp(min=-126).float()) * torch.exp2((total - h).clamp(-126, 127).float())
    if bias is not None:
        y = y + bias.float()
    return y.to(torch.bfloat16)


class _Forward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x2, w16, sw, bias):
        return _run(x2, w16, sw, bias)

    @staticmethod
    def backward(ctx, *grads):
        raise RuntimeError("Bf16Linear can't train yet (its backward pass isn't built); run it under torch.no_grad()")


_warned: set[str] = set()


def _warn(why: str) -> None:
    if why not in _warned:
        _warned.add(why)
        warnings.warn(f"Bf16Linear works this out with PyTorch, slowly: {why}", stacklevel=3)


FEW = 16                 # up to this many tokens: linear_few (as kernels.cu's FEW)
SLICE = 64               # rows of K a linear_few block takes (as kernels.cu's SLICE)
FILL = 160               # linear_many: at least this many blocks (two for each of a V100's 80 SMs), splitting K


def splits(M: int, N: int, K: int) -> tuple[int, int]:
    """For linear_many: (how many pieces K is split into, rows of K in each), so the card is filled."""
    tiles = (N // 128) * ((M + 127) // 128)
    want = max(1, min(-(-FILL // tiles), K // 128))         # no piece shorter than 128 rows of K
    kper = -(-K // want)
    kper = -(-kper // 32) * 32
    return -(-K // kper), kper


def fits(x2: torch.Tensor, w16: torch.Tensor) -> str:
    """Why the kernels can't take these, or "" if they can."""
    K, N = w16.shape
    if not x2.is_cuda:
        return "not on a card"
    if K % 32 or N % 128:
        return f"in_features {K} isn't a multiple of 32 or out_features {N} of 128"
    if x2.data_ptr() % 16 or w16.data_ptr() % 16:
        return "the numbers don't start on a 16-byte boundary"
    return ""


def _run(x2, w16, sw, bias):
    why = fits(x2, w16)
    k = None
    if not why:
        try:
            k = cuda.kernels(x2.device)
        except cuda.Unavailable as e:
            why = str(e)
    if k is None:
        _warn(why)
        return reference(x2, w16, shifts(x2, 1), sw, bias)
    import ctypes
    i32 = ctypes.c_int32
    M, K = x2.shape
    N = w16.shape[1]
    y = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
    if M == 0:
        return y
    sx = torch.empty(M, dtype=torch.int32, device=x2.device)
    b = bias.data_ptr() if bias is not None else 0
    stream = torch.cuda.current_stream(x2.device).cuda_stream
    with torch.cuda.device(x2.device):
        k.launch(k.shifts, (M, 1, 1), (256, 1, 1), [x2.data_ptr(), sx.data_ptr(), i32(M), i32(K)], stream)
        if M <= FEW:
            slices = (K + SLICE - 1) // SLICE
            part = torch.empty((slices, M, N), dtype=torch.float32, device=x2.device)
            k.launch(k.few, ((N + 1023) // 1024, slices, 1), (256, 1, 1),
                     [x2.data_ptr(), w16.data_ptr(), sx.data_ptr(), part.data_ptr(), i32(M), i32(N), i32(K)], stream)
            k.launch(k.finish, ((M * N + 255) // 256, 1, 1), (256, 1, 1),
                     [part.data_ptr(), i32(slices), sx.data_ptr(), sw.data_ptr(), b, y.data_ptr(), i32(M), i32(N)],
                     stream)
        else:
            n_split, kper = splits(M, N, K)
            part = torch.empty((n_split, M, N), dtype=torch.float32, device=x2.device) if n_split > 1 else None
            k.launch(k.many, (N // 128, (M + 127) // 128, n_split), (256, 1, 1),
                     [x2.data_ptr(), w16.data_ptr(), sx.data_ptr(), sw.data_ptr(), b, y.data_ptr(),
                      part.data_ptr() if part is not None else 0, i32(M), i32(N), i32(K), i32(kper)], stream)
            if part is not None:
                k.launch(k.finish, ((M * N + 255) // 256, 1, 1), (256, 1, 1),
                         [part.data_ptr(), i32(n_split), sx.data_ptr(), sw.data_ptr(), b, y.data_ptr(), i32(M),
                          i32(N)], stream)
    return y


class Bf16Linear(nn.Module):
    """y = x W^T + b with bf16 x, W and y; see the module's notes."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        w = weight.detach().to(torch.bfloat16)
        self.out_features, self.in_features = w.shape
        w16, sw = weights(w.t().contiguous())
        self.register_buffer("w16", w16)                                # K x N fp16, moved, made once
        self.register_buffer("sw", sw)                                  # each column's move
        self.register_buffer("bias", None if bias is None else bias.detach().float().contiguous())

    @classmethod
    def from_linear(cls, layer: nn.Linear) -> "Bf16Linear":
        return cls(layer.weight, layer.bias)

    @property
    def weight(self) -> torch.Tensor:
        """The weight as nn.Linear held it (out x in, bf16), worked back out of the one kept: a copy, for reading."""
        return move(self.w16, -self.sw[None, :]).to(torch.bfloat16).t()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x2 = x.to(torch.bfloat16).reshape(-1, self.in_features).contiguous()
        if torch.is_grad_enabled() and x.requires_grad:
            y = _Forward.apply(x2, self.w16, self.sw, self.bias)          # only to say it can't train
        else:
            y = _run(x2, self.w16, self.sw, self.bias)
        return y.reshape(*lead, self.out_features)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


def convert(model: nn.Module, skip=()) -> int:
    """Every nn.Linear in model (but those whose names are in skip) swapped for a Bf16Linear, in place; how many.
    Its old weights go, so the card holds no more than before."""
    n = 0
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and full not in skip:
                new = Bf16Linear.from_linear(child)
                setattr(mod, child_name, new.to(child.weight.device))
                n += 1
    return n
