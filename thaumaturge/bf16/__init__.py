"""bf16 on cards without bf16 (the V100): layers that keep bf16 numbers and do their sums on the fp16 tensor cores.

    python3 -m thaumaturge.bf16 --check [--card N]     right and how fast, on a card, against PyTorch's own ways
"""

from .layer import Bf16Linear, convert, reference, shifts  # noqa: F401
