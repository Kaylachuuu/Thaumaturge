"""The kernels in kernels.cu, built once with BitScryer's build (nvcc, ptxas) and run inside PyTorch's own program.

They are loaded with the card's driver (libcuda, through ctypes) into the context PyTorch already uses, and launched
on PyTorch's current stream, so they take their place in line with PyTorch's own work: no copies, no waiting.
The built kernel is kept in ~/.cache/thaumaturge/bf16/, named by what it was built from, so it's built again only
when kernels.cu changes.
"""

from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "kernels.cu"
CACHE = Path.home() / ".cache" / "thaumaturge" / "bf16"


class Unavailable(RuntimeError):
    """The kernels can't run here (no nvcc, no driver, a card older than tensor cores): the layer works it out the
    slow way instead, and says why once."""


def cubin(sm: str) -> Path:
    """kernels.cu built for this card (sm such as "sm_70"), from the cache if it's there."""
    from ..bitscryer import build
    text = SOURCE.read_bytes()
    key = hashlib.sha256(text + sm.encode()).hexdigest()[:16]
    out = CACHE / f"{sm}-{key}"
    done = out / "kernels.cubin"
    if done.exists():
        return done
    out.mkdir(parents=True, exist_ok=True)
    src = out / "kernels.cu"
    src.write_bytes(text)
    b = build.build(src, sm, out_dir=out / ".build")
    if not b.ok or not b.cubin:
        msg = "; ".join(m for _, m in b.errors[:3]) or (b.log.strip().splitlines() or ["?"])[-1]
        raise Unavailable(f"couldn't build kernels.cu ({b.stage}): {msg}")
    done.write_bytes(Path(b.cubin).read_bytes())
    return done


class Kernels:
    """The kernels, on one card."""

    def __init__(self, device):
        import torch
        major, minor = torch.cuda.get_device_capability(device)
        if (major, minor) < (7, 0):
            raise Unavailable(f"the card is sm_{major}{minor}: these kernels need tensor cores (sm_70 or newer)")
        try:
            self.lib = ctypes.CDLL("libcuda.so.1")
        except OSError as e:
            raise Unavailable(f"can't load the card's driver: {e}")
        image = cubin(f"sm_{major}{minor}").read_bytes()
        with torch.cuda.device(device):
            torch.empty(1, device=device)               # PyTorch's context made and current on this thread
            self.module = ctypes.c_void_p()
            self.ck(self.lib.cuModuleLoadData(ctypes.byref(self.module), ctypes.c_char_p(image)), "loading kernels")
            self.shifts = self.function("shifts_rows")
            self.few = self.function("linear_few")
            self.finish = self.function("finish_few")
            self.many = self.function("linear_many")

    def ck(self, r: int, what: str) -> None:
        if r:
            name = ctypes.c_char_p()
            self.lib.cuGetErrorName(r, ctypes.byref(name))
            raise RuntimeError(f"{what}: {name.value.decode() if name.value else r}")

    def function(self, name: str):
        f = ctypes.c_void_p()
        self.ck(self.lib.cuModuleGetFunction(ctypes.byref(f), self.module, name.encode()), f"finding {name}")
        return f

    def launch(self, f, grid, block, args, stream: int) -> None:
        vals = [a if isinstance(a, ctypes._SimpleCData) else ctypes.c_uint64(a) for a in args]
        arr = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
        self.ck(self.lib.cuLaunchKernel(f, *[ctypes.c_uint(g) for g in grid], *[ctypes.c_uint(b) for b in block],
                                        ctypes.c_uint(0), ctypes.c_void_p(stream), arr, None), "launching")


_loaded: dict[int, Kernels | Unavailable] = {}


def kernels(device) -> Kernels:
    """The kernels for this card (loaded the first time it's asked for); Unavailable if they can't run here."""
    import torch
    i = torch.device(device).index
    i = torch.cuda.current_device() if i is None else i
    if i not in _loaded:
        try:
            _loaded[i] = Kernels(i)
        except Unavailable as e:
            _loaded[i] = e
    k = _loaded[i]
    if isinstance(k, Unavailable):
        raise k
    return k
