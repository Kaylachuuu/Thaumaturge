"""Bf16Linear: a linear layer that keeps bf16 weights and does its sums on the V100's fp16 tensor cores.

    from thaumaturge.bf16 import Bf16Linear, convert
    layer = Bf16Linear.from_linear(nn_linear)          # one layer
    n = convert(model)                                 # every nn.Linear in a model, in place; how many

It takes bf16 in and gives bf16 out, so a bf16 model's numbers keep bf16's range (to about 3 x 10^38) where fp16
would overflow at 65,504. The weights take the same memory as before (16 bits each) plus 4 bytes per output.

How: each row of the input and each column of the weights is moved by a power of two into fp16's range, which loses
nothing (bf16's 8 bits of precision fit in fp16's 11), multiplied on the tensor cores with fp32 sums, and moved back.
A number more than 2^28 times smaller than the largest in its row loses bits. See examples/bf16-on-volta.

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


def reference(x: torch.Tensor, wt: torch.Tensor, sx: torch.Tensor, sw: torch.Tensor,
              bias: torch.Tensor | None) -> torch.Tensor:
    """What the kernel works out, the same steps in PyTorch: x (M x K) and wt (K x N) bf16, moved into fp16's range
    and rounded to fp16, multiplied with fp32 sums, moved back, bias added, rounded to bf16. Any device."""
    def move(a, s):          # a * 2^-s, exact (two steps keep each factor inside fp32)
        h = (-s) // 2
        return a.float() * torch.exp2(h.float()) * torch.exp2((-s - h).float())
    a16 = move(x, sx[:, None]).half().float()
    b16 = move(wt, sw[None, :]).half().float()
    y = a16 @ b16
    total = sx[:, None] + sw[None, :]
    h = total // 2
    y = y * torch.exp2(h.clamp(min=-126).float()) * torch.exp2((total - h).clamp(-126, 127).float())
    if bias is not None:
        y = y + bias.float()
    return y.to(torch.bfloat16)


class _Forward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x2, wt, sw, bias):
        return _run(x2, wt, sw, bias)

    @staticmethod
    def backward(ctx, *grads):
        raise RuntimeError("Bf16Linear can't train yet (its backward pass isn't built); run it under torch.no_grad()")


_warned: set[str] = set()


def _warn(why: str) -> None:
    if why not in _warned:
        _warned.add(why)
        warnings.warn(f"Bf16Linear works this out with PyTorch, slowly: {why}", stacklevel=3)


def fits(x2: torch.Tensor, wt: torch.Tensor) -> str:
    """Why the kernel can't take these, or "" if it can."""
    K, N = wt.shape
    if not x2.is_cuda:
        return "not on a card"
    if K % 32 or N % 64:
        return f"in_features {K} isn't a multiple of 32 or out_features {N} of 64"
    if x2.data_ptr() % 16 or wt.data_ptr() % 16:
        return "the numbers don't start on a 16-byte boundary"
    return ""


def _run(x2, wt, sw, bias):
    why = fits(x2, wt)
    k = None
    if not why:
        try:
            k = cuda.kernels(x2.device)
        except cuda.Unavailable as e:
            why = str(e)
    if k is None:
        _warn(why)
        return reference(x2, wt, shifts(x2, 1), sw, bias)
    M, K = x2.shape
    N = wt.shape[1]
    y = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
    if M == 0:
        return y
    sx = torch.empty(M, dtype=torch.int32, device=x2.device)
    stream = torch.cuda.current_stream(x2.device).cuda_stream
    i32 = __import__("ctypes").c_int32
    with torch.cuda.device(x2.device):
        k.launch(k.shifts, (M, 1, 1), (256, 1, 1), [x2.data_ptr(), sx.data_ptr(), i32(M), i32(K)], stream)
        k.launch(k.linear, (N // 64, (M + 63) // 64, 1), (128, 1, 1),
                 [x2.data_ptr(), wt.data_ptr(), sx.data_ptr(), sw.data_ptr(), bias.data_ptr() if bias is not None
                  else 0, y.data_ptr(), i32(M), i32(N), i32(K)], stream)
    return y


class Bf16Linear(nn.Module):
    """y = x W^T + b with bf16 x, W and y; see the module's notes."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        w = weight.detach().to(torch.bfloat16)
        self.out_features, self.in_features = w.shape
        self.register_buffer("wt", w.t().contiguous())                 # K x N, made once
        self.register_buffer("sw", shifts(self.wt, 0))                  # each column's move, made once
        self.register_buffer("bias", None if bias is None else bias.detach().float().contiguous())

    @classmethod
    def from_linear(cls, layer: nn.Linear) -> "Bf16Linear":
        return cls(layer.weight, layer.bias)

    @property
    def weight(self) -> torch.Tensor:
        """The weight as nn.Linear holds it (out x in), a view of the one kept: for reading, not changing."""
        return self.wt.t()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x2 = x.to(torch.bfloat16).reshape(-1, self.in_features).contiguous()
        y = _Forward.apply(x2, self.wt, self.sw, self.bias)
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
