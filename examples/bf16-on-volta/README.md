# bf16 on a card without bf16

The V100 (`sm_70`) has no bf16 arithmetic, and many models are published in bf16. This project is a set of
matrix-multiply kernels that take bf16 as it is and do the sums on the V100 anyway, and a check that holds each one
to the exact answer and times it. It is a BitScryer project: open it, change a kernel, Ctrl-S, see the numbers.

```
cp -r examples/bf16-on-volta ~/bf16-on-volta
bitscryer ~/bf16-on-volta              the screen
bitscryer --report ~/bf16-on-volta     run once, print the numbers, stop
python3 ~/bf16-on-volta/accuracy.py    the accuracy of each way, on the CPU (no card needed)
```

## The idea

A bf16 number is the top 16 bits of an fp32 number: fp32's whole range (about 10^-38 to 10^38), but only 8 bits of
precision. fp16 has 11 bits of precision but a range of only about 6 x 10^-8 to 65,504. So:

- **Storing** bf16 on the V100 is free: 16 bits is 16 bits. It takes the same memory as fp16, not less.
- **Widening** bf16 to fp32 is a shift of 16 bits, exact. The fp32 cores can then do anything with it, but they're
  about 8 times slower than the tensor cores at multiplying matrices (15.7 against 125 TFLOPS on a V100).
- **Every bf16 number fits in fp16 exactly, once it's moved into fp16's range**, because 8 bits of precision fit in
  11. Moving by a power of two is exact (only the exponent changes). So a block of bf16 numbers can be moved so its
  largest sits just under 2^15, multiplied on the fp16 tensor cores (which add up in fp32), and the answer moved
  back in fp32. Nothing is lost for numbers within 2^28 of the largest in their block; smaller ones lose bits, and
  ones below about 2^-38 of the largest become 0, which an fp32 sum of that block would barely notice anyway.

The last point means bf16 on the V100 needs **one** pass of the tensor cores, not the three that splitting each
number into a high and a low fp16 half would take (that trick is for emulating fp32, which has 24 bits).

## The kernels (kernel.cu)

| Kernel | What it does |
|---|---|
| `mm_fp16` | The yardstick: plain fp16 on the tensor cores. |
| `mm_bf16_wide` | bf16 widened to fp32, multiplied on the fp32 cores. Always right; the slow way. |
| `mm_bf16_scaled` | Each 16 x 32 piece of A and 32 x 16 piece of B moved by its own power of two, found as it's read; the tensor cores' sum of each piece moved back and added in fp32. Needs nothing beforehand. |
| `shifts_rows`, `shifts_cols` | Find how far each row of A / column of B must move. For a model, a weight matrix's columns once when it's loaded; the activations' rows on every call. |
| `mm_bf16_rowcol` | Each row of A and column of B moved by its own power of two, over the whole of K; the tensor cores' sum runs untouched and is moved back once at the end. Cheaper than by piece. |

All of them use the same simple shape (64 x 64 of C per block, K in steps of 32 through shared memory, no reading
ahead), so their times can be held against each other. None is as fast as cuBLAS; that's a later step for all of
them alike.

## Accuracy (accuracy.py, on the CPU)

Error measured against the largest the sum could have been, sum(|a||b|): 1e-7 is fp32's own rounding. "bad" is
answers that came out inf, NaN, or more than 1% off.

| Numbers | fp32 widened | fp16 as is | fp16, one scale | fp16, by piece | fp16, by row/col |
|---|---|---|---|---|---|
| ordinary N(0,1) | 4.8e-08 | 4.8e-08 | 4.8e-08 | 4.8e-08 | 4.8e-08 |
| a few channels x3000, small weights | 4.8e-07 | 4.8e-07 | 4.8e-07 | 4.8e-07 | 4.8e-07 |
| activations up to ~10^6 | 4.3e-08 | **50% bad** | 4.3e-08 | 4.3e-08 | 4.3e-08 |
| tiny, like gradients (~10^-9) | 4.9e-08 | **84% bad** | 4.9e-08 | 4.9e-08 | 4.9e-08 |
| drifting 2^-46 to 2^46 down the rows | 4.9e-08 | **88% bad** | **69% bad** | 2.3e-06 | 4.9e-08 |
| one row in 16 is 2^30 bigger | 4.5e-08 | **6% bad** | 4.5e-04 | 4.2e-04 | 4.5e-08 |

(worst error in each; the typical error is 10 to 20 times smaller.) What it says:

- Converting a bf16 model straight to fp16 breaks exactly where its numbers leave fp16's range: big activations
  overflow to inf, tiny ones (gradients when training) flush to 0.
- One power of two for a whole matrix (what fp16 training's loss scaling does) mends most of that. It fails only
  when one matrix holds numbers far apart in size.
- Moving each row and column by its own power of two was as good as fp32 on everything here.

## Speed

First run, 2026-12-20, on a V100-PCIE-16GB, 2048 x 2048 x 2048 (`bitscryer --report`); every answer right:

| Kernel | Time | TFLOPS | Against fp16 |
|---|---|---|---|
| `mm_fp16` (yardstick) | 0.627 ms | 27.4 | 1.00 |
| `mm_bf16_rowcol` | 0.752 ms | 22.9 | 0.83 |
| ... plus `shifts_rows` for the activations | +0.024 ms | | 0.81 |
| `mm_bf16_scaled` (by piece) | 0.891 ms | 19.3 | 0.70 |
| `mm_bf16_wide` (fp32 cores) | 1.623 ms | 10.6 | 0.39 |

`shifts_cols` took 0.109 ms, once per weight matrix. ("largest gap" in the report is in absolute numbers, and these
answers reach 2^100; all were within 1 part in 10,000 of the exact ones.)

What it says: bf16 by row and column on the tensor cores runs at about four-fifths of plain fp16. The wide kernel looks
closer than it is: it already gets 75% of the fp32 cores' top speed, while this simple tensor-core shape gets only
24% of theirs. A better tensor-core kernel (reading ahead, bigger tiles) would speed up fp16 and both bf16 tensor-core
kernels alike and leave the fp32 way behind, toward the 8 times the cards' top speeds allow.

## Not here yet

- Making it usable from PyTorch (a `Linear` that keeps bf16 weights), and the other steps of a model: norms,
  softmax, activations are cheap and can simply widen to fp32; attention is two more matrix multiplies.
- Training: the backward pass is the same multiplies with A or B turned around.
- Reading ahead and larger tiles, for all the kernels alike.
